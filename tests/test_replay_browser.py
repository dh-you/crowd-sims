"""Browser regressions for the replay selector; uses a local HTTP server."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import threading
import unittest
from urllib.parse import parse_qs, urlparse

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@unittest.skipIf(sync_playwright is None, "Install Playwright to run browser checks")
class ReplayBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = Path(__file__).resolve().parents[1]
        handler = partial(QuietHandler, directory=str(cls.repo))
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.runtime = sync_playwright().start()
        executable = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chrome")
        if not executable and os.name == "nt":
            chrome = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
            if chrome.exists():
                executable = str(chrome)
        options = {"headless": True, "args": ["--no-sandbox"]}
        if executable:
            options["executable_path"] = executable
        try:
            cls.browser = cls.runtime.chromium.launch(**options)
        except Exception:
            cls.runtime.stop()
            cls.server.shutdown()
            cls.server.server_close()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.runtime.stop()
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.context = self.browser.new_context(viewport={"width": 1100, "height": 1000})
        self.page = self.context.new_page()
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.addCleanup(self.context.close)

    def open(self, query):
        self.page.goto(f"{self.base}/pages/replay.html?{query}")

    def wait_for_run(self, layout, count):
        self.page.wait_for_function(
            "([layout, count]) => !document.querySelector('#play').disabled && "
            "document.querySelector('#layout').value === layout && "
            "Number(document.querySelector('#count').value) === count && "
            "document.querySelector('#status').textContent.includes(count + ' agents')",
            arg=[layout, count],
        )
        # Freeze each loaded run before checking frame-specific indicators.
        # This also avoids continuous GPU work during layout comparisons.
        self.page.evaluate("""() => {
            const play = document.querySelector('#play');
            if (play.dataset.paused === 'false') play.click();
        }""")

    def cabin_data(self, layout, count):
        directory = self.repo / "data/replays"
        entries = json.loads((directory / "manifest.json").read_text())["replays"]
        entry, = [r for r in entries if r.get("layout") == layout and r["count"] == count]
        self.assertIsInstance(entry.get("cabin"), str)
        data = json.loads((directory / entry["cabin"]).read_text())
        self.assertEqual((data["layout"], data["agent_count"], data["variant"]), (layout, count, "E"))
        return data

    def assert_variants(self, active="E", available="AE"):
        visible = self.page.locator("#comparison [data-variant]:visible")
        self.assertEqual(visible.evaluate_all("buttons => buttons.map(b => b.dataset.variant)"),
                         list(available))
        self.assertEqual(self.page.locator('[data-variant][aria-pressed="true"]').get_attribute("data-variant"),
                         active)
        self.assertEqual(parse_qs(urlparse(self.page.url).query)["variant"], [active])
        self.assertEqual(self.page.locator("#activity [role=group]").is_visible(), active == "E")

    def seek(self, frame):
        self.page.locator("#timeline").evaluate(
            "(el, frame) => { el.value = frame; el.dispatchEvent(new Event('input')); }", frame
        )

    def fixture(self, layouts=("3x3", "2x2"), legacy=False, incomplete=None):
        entries = [
            {"scene": "airplane", "count": 24, "file": f"fixture-{layout}-24.json",
             **({} if legacy else {"layout": layout})}
            for layout in layouts
        ]
        self.page.route(
            "**/data/replays/manifest.json",
            lambda route: route.fulfill(content_type="application/json", body=json.dumps(
                {"version": 1 if legacy else 2, "replays": entries})),
        )
        for layout in layouts:
            replay = {
                "scene": "airplane", "agent_count": 24, "width": 600, "height": 600,
                "complete": layout != incomplete, "fps": 0.01, "walls": [],
                "frames": [[[index, 100 + 10 * (index % 4), 100 + 10 * (index // 4), 3]
                            for index in range(24)], []],
                **({} if legacy else {"layout": layout}),
            }
            body = json.dumps(replay)
            def reply_with(payload):
                return lambda route: route.fulfill(content_type="application/json", body=payload)
            self.page.route(
                f"**/data/replays/fixture-{layout}-24.json",
                reply_with(body),
            )

    def test_all_checked_in_layouts_load_and_reach_an_empty_final_frame(self):
        self.open("scene=airplane&count=102")
        self.wait_for_run("3x3", 102)
        layouts = self.page.locator("#layout option").evaluate_all("options => options.map(o => o.value)")
        self.assertEqual(layouts, ["2x1", "2x2", "3x2", "3x3", "3x4", "3x4x3"])
        capacities = {"2x1": 51, "2x2": 68, "3x2": 85, "3x3": 102, "3x4": 119, "3x4x3": 170}
        for layout, count in capacities.items():
            with self.subTest(layout=layout):
                self.page.select_option("#layout", layout)
                self.wait_for_run(layout, count)
                self.assert_variants(available="ABCDE" if layout == "3x3" else "AE")
                data = self.cabin_data(layout, count)
                self.assertEqual(int(self.page.get_attribute("#timeline", "max")), len(data["frames"]) - 1)
                self.assertTrue(self.page.locator("#cabin").is_visible())
                self.assertIn("3–7", self.page.locator("#details").inner_text())
                self.page.locator("#timeline").evaluate(
                    "slider => { slider.value = slider.max; slider.dispatchEvent(new Event('input')); }"
                )
                self.assertIn("· 0 remaining", self.page.locator("#status").inner_text())
                self.assertEqual(self.page.locator("#activity b").all_inner_texts(), ["0", "0", "0"])
                self.page.click("#restart")
                self.assertEqual(self.page.inner_text("#play"), "Pause")
                self.assertIn(f"{count} remaining", self.page.locator("#status").inner_text())
        self.assertEqual(self.errors, [])

    def test_old_url_defaults_to_3x3_and_preserves_agent_count_selection(self):
        self.open("scene=airplane&count=102")
        self.wait_for_run("3x3", 102)
        self.assertEqual(self.page.locator("#count option").evaluate_all("options => options.map(o => o.value)"),
                         ["24", "60", "102"])
        self.assert_variants(available="ABCDE")
        for count in (24, 60):
            self.page.select_option("#count", str(count))
            self.wait_for_run("3x3", count)
            self.assert_variants()
            data = self.cabin_data("3x3", count)
            self.assertEqual(int(self.page.get_attribute("#timeline", "max")), len(data["frames"]) - 1)
            self.page.click("#next-bag")
            self.assertGreater(int(self.page.inner_text("#retrieving")), 0)
            self.assertEqual(parse_qs(urlparse(self.page.url).query)["layout"], ["3x3"])
        self.assertEqual(self.errors, [])

    def test_widebody_deep_link_selects_two_aisles(self):
        self.open("scene=airplane&layout=3x4x3&count=170")
        self.wait_for_run("3x4x3", 170)
        self.assertIn("two aisles", self.page.locator("#layout option:checked").inner_text())
        self.assertIn("3–4–3 seating", self.page.locator("#status").inner_text())
        self.assert_variants()
        data = self.cabin_data("3x4x3", 170)
        dt = data["frame_stride"] * data["timestep"]
        # Pick a moment with people in both aisles so a centerline count or
        # an implementation that handles only one of them cannot pass.
        for i, frame in enumerate(data["frames"]):
            counts = [sum(abs(x - center) <= 6 for _, x, *_ in frame) for center in (270, 330)]
            bags = sum(e["bagStart"] is not None and e["bagStart"] <= i * dt < e["bagEnd"]
                       for e in data["events"])
            if all(counts) and bags:
                break
        else:
            self.fail("No simultaneous aisle occupancy during luggage handling")
        self.seek(i)
        self.assertEqual(self.page.inner_text("#aisle-caption"), "in aisles")
        self.assertEqual(int(self.page.inner_text("#in-aisle")), sum(counts))
        self.assertEqual(int(self.page.inner_text("#retrieving")), bags)
        self.page.click("#next-bag")
        self.assertGreater(int(self.page.inner_text("#retrieving")), 0)
        self.assertTrue(self.page.locator("#cabin").is_visible())
        self.assertEqual(self.errors, [])
        if os.environ.get("REPLAY_SCREENSHOT"):
            self.page.screenshot(path=os.environ["REPLAY_SCREENSHOT"], full_page=True)

    def test_queue_selection_hides_layout_and_removes_it_from_url(self):
        self.open("scene=airplane&layout=2x2&count=68")
        self.wait_for_run("2x2", 68)
        self.assert_variants()
        self.page.click('[data-variant="A"]')
        self.assert_variants("A")
        self.page.select_option("#layout", "3x2")
        self.wait_for_run("3x2", 85)
        self.assert_variants("A")
        self.page.click('[data-variant="E"]')
        self.assert_variants()
        self.page.select_option("#scene", "queue")
        self.page.wait_for_function("() => !document.querySelector('#play').disabled && "
                                    "document.querySelector('#status').textContent.startsWith('queue')")
        self.assertTrue(self.page.locator("#layout-control").is_hidden())
        self.assertTrue(self.page.locator("#details").is_hidden())
        self.assertTrue(self.page.locator("#views").is_hidden())
        self.assertTrue(self.page.locator("#simulation").is_visible())
        self.assertTrue(self.page.locator("#comparison").is_hidden())
        self.assertTrue(self.page.locator("#activity [role=group]").is_hidden())
        self.assertNotIn("variant", parse_qs(urlparse(self.page.url).query))
        self.assertNotIn("layout", parse_qs(urlparse(self.page.url).query))
        self.assertEqual(self.errors, [])

    def test_passengers_render_and_scrub_at_recorded_speeds(self):
        self.open("scene=airplane&layout=3x3&count=102&variant=A&t=50")
        self.wait_for_run("3x3", 102)
        self.assertTrue(self.page.locator("#cabin").is_visible())
        self.assertGreaterEqual(int(self.page.input_value("#timeline")), 600)

        # Check the framebuffer during the seek, before WebGL discards it.
        def seek(frame):
            return self.page.evaluate("""frame => {
                const slider = document.querySelector('#timeline');
                slider.value = frame;
                slider.dispatchEvent(new Event('input'));
                const canvas = document.createElement('canvas');
                canvas.width = 80;
                canvas.height = 48;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(document.querySelector('#cabin'), 0, 0, 80, 48);
                const pixels = ctx.getImageData(0, 0, 80, 48).data;
                return pixels.filter((_, i) => i % 4 === 3 && pixels[i] > 0).length;
            }""", frame)

        self.assertGreater(seek(600), 1000)
        speeds = self.page.locator("#labels span:visible")
        self.assertEqual(speeds.all_inner_texts(), ["3.8", "4.7", "6.0"])
        self.page.select_option("#speed", "4")
        seek(1200)
        seek(600)
        self.assertEqual(speeds.all_inner_texts(), ["3.8", "4.7", "6.0"])
        self.page.uncheck("#show-speed")
        self.assertEqual(speeds.count(), 0)
        self.page.click('[data-view="discs"]')
        self.assertTrue(self.page.locator("#simulation").is_visible())
        self.page.click('[data-view="cabin"]')
        self.assertTrue(self.page.locator("#cabin").is_visible())
        self.assertEqual(self.page.input_value("#timeline"), "600")
        self.assertEqual(self.errors, [])

    def test_full_cabin_versions_preserve_playback_and_share_paths_in_pairs(self):
        self.open("scene=airplane&count=102&variant=D")
        self.wait_for_run("3x3", 102)
        self.assertEqual(parse_qs(urlparse(self.page.url).query)["variant"], ["D"])
        self.page.select_option("#speed", "2")
        self.seek(600)
        discs = {}
        for version in "ABCDE":
            button = self.page.locator(f'[data-variant="{version}"]')
            button.click()
            self.assert_variants(version, "ABCDE")
            self.assertEqual(self.page.locator("#play").inner_text(), "Play")
            self.assertEqual(self.page.input_value("#speed"), "2")
            self.assertEqual(self.page.locator("#time").inner_text(), "0:50")
            self.assertTrue(self.page.locator("#cabin").is_visible())
            self.page.click('[data-view="discs"]')
            discs[version] = self.page.locator("#simulation").evaluate("el => el.toDataURL()")
            self.page.click('[data-view="aisle"]')
        self.assertEqual(discs["A"], discs["B"])
        self.assertEqual(discs["C"], discs["D"])
        self.assertNotEqual(discs["A"], discs["D"])
        self.assertNotEqual(discs["D"], discs["E"])
        self.page.click('[data-variant="D"]')
        self.page.select_option("#count", "24")
        self.wait_for_run("3x3", 24)
        self.assert_variants()
        self.page.select_option("#count", "102")
        self.wait_for_run("3x3", 102)
        self.assert_variants("D", "ABCDE")
        self.assertEqual(self.errors, [])

    def test_cabin_activity_and_bag_shortcut_follow_recorded_times(self):
        self.page.set_viewport_size({"width": 320, "height": 720})
        self.open("scene=airplane&count=102")
        self.wait_for_run("3x3", 102)
        self.assert_variants(available="ABCDE")
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        self.page.select_option("#speed", "4")
        data = self.cabin_data("3x3", 102)
        events = data["events"]
        dt = data["timestep"] * data["frame_stride"]
        self.seek(10)
        packing = sum(e["prepare"] <= 10 * dt < e["prepare"] + p["prepTime"]
                      for e, p in zip(events, data["profiles"]))
        self.assertEqual(int(self.page.inner_text("#packing")), packing)
        self.page.click('[data-view="cabin"]')
        self.page.click("#next-bag")
        self.assertEqual(self.page.inner_text("#play"), "Play")
        self.assertEqual(self.page.locator('[data-view="aisle"]').get_attribute("aria-pressed"), "true")
        frame = int(self.page.input_value("#timeline"))
        busy = sum(e["bagStart"] is not None and e["bagStart"] <= frame * dt < e["bagEnd"]
                   for e in events)
        aisle = sum(abs(x - 300) <= 6 for _, x, *_ in data["frames"][frame])
        self.assertGreater(busy, 0)
        self.assertEqual(int(self.page.inner_text("#retrieving")), busy)
        self.assertEqual(self.page.inner_text("#aisle-caption"), "in aisle")
        self.assertEqual(int(self.page.inner_text("#in-aisle")), aisle)
        self.page.click('[data-variant="D"]')
        self.assertTrue(self.page.locator("#activity [role=group]").is_hidden())
        self.assertEqual(int(self.page.input_value("#timeline")), frame)
        self.assertEqual(self.errors, [])

    def test_missing_cabin_recording_falls_back_to_individual(self):
        self.page.route("**/airplane-3x3-102-cabin.json", lambda route: route.abort())
        self.open("scene=airplane&count=102&variant=E")
        self.wait_for_run("3x3", 102)
        self.assert_variants("D", "ABCD")
        self.assertTrue(self.page.locator("#comparison-error").is_visible())
        self.assertEqual(self.errors, [])

    def test_missing_individual_recording_falls_back_to_original(self):
        self.page.route("**/airplane-3x3-102-individual.json", lambda route: route.abort())
        self.open("scene=airplane&count=102&variant=C")
        self.wait_for_run("3x3", 102)
        self.assert_variants("A")
        self.assertTrue(self.page.locator("#comparison-error").is_visible())
        self.page.click('[data-variant="E"]')
        self.assert_variants()
        self.assertEqual(self.errors, [])

    def test_missing_luggage_recording_leaves_other_layouts_usable(self):
        self.page.route("**/airplane-2x1-51-cabin.json", lambda route: route.abort())
        self.open("scene=airplane&layout=2x1&count=51")
        self.wait_for_run("2x1", 51)
        self.assertEqual(parse_qs(urlparse(self.page.url).query)["variant"], ["A"])
        self.assertTrue(self.page.locator("#comparison-error").is_visible())
        self.assertTrue(self.page.locator("#comparison").is_hidden())
        self.assertTrue(self.page.locator("#activity [role=group]").is_hidden())
        self.page.select_option("#layout", "2x2")
        self.wait_for_run("2x2", 68)
        self.assertTrue(self.page.locator("#comparison-error").is_hidden())
        self.assert_variants()
        self.assertEqual(self.errors, [])

    def test_no_webgl_uses_original_disc_replay(self):
        self.page.add_init_script("""
            const original = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function(type, ...rest) {
                return type.startsWith('webgl') ? null : original.call(this, type, ...rest);
            };
        """)
        self.open("scene=airplane&count=24")
        self.wait_for_run("3x3", 24)
        self.assertTrue(self.page.locator("#fallback").is_visible())
        self.assertTrue(self.page.locator("#simulation").is_visible())
        self.assertTrue(self.page.locator("#views").is_hidden())
        self.assertEqual(self.errors, [])

    def test_walk_cycle_tracks_ids_and_handles_fractional_exit(self):
        self.open("scene=queue&count=3")
        samples = self.page.evaluate("""async () => {
            const {buildMotion, samplePassenger} = await import('../js/passenger-motion.js');
            const a = [7, 1, 1, 3], b = [9, 6, 2, 3], c = [9, 6, 3, 3];
            const replay = {fps: 12, frame_stride: 5, frames: [[a,b],[a,b],[a,b],[c],[]]};
            const {tracks} = buildMotion(replay);
            const sample = (id, i, f) => samplePassenger(tracks.get(id), i, f, replay.fps);
            return [sample(7, 0, 0), sample(7, 2, 1 - Number.EPSILON / 2),
                    sample(9, 2, 0), sample(9, 2, 0.5), sample(9, 3, 0)];
        }""")
        idle, last, start, middle, end = samples
        self.assertEqual(last["phase"], idle["phase"])
        self.assertEqual(last["speed"], 0)
        self.assertEqual(middle["speed"], 4)
        self.assertEqual(middle["z"], 2.5)
        self.assertLess(start["phase"], middle["phase"])
        self.assertLess(middle["phase"], end["phase"])

    def test_individual_pose_uses_simulation_clock_and_preserves_recorded_motion(self):
        self.open("scene=queue&count=3")
        samples = self.page.evaluate("""async () => {
            const {buildMotion, samplePassenger} = await import('../js/passenger-motion.js');
            const replay = {
                fps: 12, frame_stride: 5,
                frames: Array.from({length: 20}, (_, i) => [[0, 10, 20 + Math.max(0, i - 14), 3]]),
                profiles: [{height: 1.1, width: 0.87, stride: 1.1, armSwing: 1, backpack: true,
                            standDuration: 2, prepTime: 1}],
                events: [{prepare: 0, stand: 1, ready: 3}],
            };
            return [false, true].map(enabled => {
                const track = buildMotion(replay, enabled).tracks.get(0);
                return [4, 8, 12, 15].map(i => {
                    const {x, z, speed, scale, stand} = samplePassenger(track, i, 0, replay.fps);
                    return {x, z, speed, scale, stand};
                });
            });
        }""")
        original, individual = samples
        self.assertEqual([pose["stand"] for pose in individual], [0, 0.5, 1, 1])
        self.assertTrue(all(pose["scale"] == 1.1 for pose in individual))
        self.assertNotEqual(original[1]["stand"], individual[1]["stand"])
        for original_pose, new_pose in zip(original, individual):
            for key in ("x", "z", "speed"):
                self.assertEqual(original_pose[key], new_pose[key])

    def test_equal_counts_select_the_correct_layout_file(self):
        self.fixture()
        self.open("scene=airplane&layout=2x2&count=24")
        self.wait_for_run("2x2", 24)
        self.assertIn("2–2 seating", self.page.locator("#status").inner_text())
        self.page.select_option("#layout", "3x3")
        self.wait_for_run("3x3", 24)
        self.assertIn("3–3 seating", self.page.locator("#status").inner_text())

    def test_legacy_catalog_and_recording_without_layout_still_load(self):
        self.fixture(layouts=("3x3",), legacy=True)
        self.open("scene=airplane&count=24")
        self.wait_for_run("3x3", 24)
        self.assertIn("3–3 seating", self.page.locator("#status").inner_text())
        self.assertTrue(self.page.locator("#comparison").is_hidden())
        self.assertTrue(self.page.locator("#activity [role=group]").is_hidden())
        self.assertTrue(self.page.locator("#comparison-error").is_hidden())
        self.assertNotIn("variant", parse_qs(urlparse(self.page.url).query))
        self.assertEqual(self.errors, [])

    def test_older_slow_response_does_not_replace_latest_selection(self):
        self.fixture()
        self.page.add_init_script("""
            const originalFetch = window.fetch;
            window.fetch = async (...args) => {
                const response = await originalFetch(...args);
                if (String(args[0]).includes('fixture-2x2')) {
                    await new Promise(resolve => setTimeout(resolve, 700));
                }
                return response;
            };
        """)
        self.open("scene=airplane&layout=3x3&count=24")
        self.wait_for_run("3x3", 24)
        self.page.select_option("#layout", "2x2")
        self.page.select_option("#layout", "3x3")
        self.wait_for_run("3x3", 24)
        self.page.wait_for_timeout(1000)
        self.assertIn("3–3 seating", self.page.locator("#status").inner_text())
        self.assertEqual(parse_qs(urlparse(self.page.url).query)["layout"], ["3x3"])
        self.assertEqual(self.errors, [])

    def test_incomplete_recording_is_rejected_and_another_selection_recovers(self):
        self.fixture(incomplete="2x2")
        self.open("scene=airplane&layout=2x2&count=24")
        self.page.wait_for_function("() => document.querySelector('#status').textContent.includes('Could not load')")
        self.assertTrue(self.page.locator("#play").is_disabled())
        self.page.select_option("#layout", "3x3")
        self.wait_for_run("3x3", 24)


if __name__ == "__main__":
    unittest.main()
