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
            "document.querySelector('#status').textContent.includes(count + ' agents')",
            arg=[layout, count],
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
                self.assertIn("3–7", self.page.locator("#details").inner_text())
                self.page.locator("#timeline").evaluate(
                    "slider => { slider.value = slider.max; slider.dispatchEvent(new Event('input')); }"
                )
                self.assertIn("0 remaining", self.page.locator("#status").inner_text())
                self.page.click("#restart")
                self.assertIn(f"{count} remaining", self.page.locator("#status").inner_text())
        self.assertEqual(self.errors, [])

    def test_old_url_defaults_to_3x3_and_preserves_agent_count_selection(self):
        self.open("scene=airplane&count=102")
        self.wait_for_run("3x3", 102)
        self.assertEqual(self.page.locator("#count option").evaluate_all("options => options.map(o => o.value)"),
                         ["24", "60", "102"])
        self.page.select_option("#count", "24")
        self.wait_for_run("3x3", 24)
        self.assertEqual(parse_qs(urlparse(self.page.url).query)["layout"], ["3x3"])

    def test_widebody_deep_link_selects_two_aisles(self):
        self.open("scene=airplane&layout=3x4x3&count=170")
        self.wait_for_run("3x4x3", 170)
        self.assertIn("two aisles", self.page.locator("#layout option:checked").inner_text())
        self.assertIn("3–4–3 seating", self.page.locator("#status").inner_text())
        if os.environ.get("REPLAY_SCREENSHOT"):
            self.page.screenshot(path=os.environ["REPLAY_SCREENSHOT"], full_page=True)

    def test_queue_selection_hides_layout_and_removes_it_from_url(self):
        self.open("scene=airplane&layout=2x2&count=68")
        self.wait_for_run("2x2", 68)
        self.page.select_option("#scene", "queue")
        self.page.wait_for_function("() => !document.querySelector('#play').disabled && "
                                    "document.querySelector('#status').textContent.startsWith('queue')")
        self.assertTrue(self.page.locator("#layout-control").is_hidden())
        self.assertTrue(self.page.locator("#details").is_hidden())
        self.assertTrue(self.page.locator("#views").is_hidden())
        self.assertTrue(self.page.locator("#simulation").is_visible())
        self.assertNotIn("layout", parse_qs(urlparse(self.page.url).query))
        self.assertEqual(self.errors, [])

    def test_passengers_render_and_scrub_at_recorded_speeds(self):
        self.open("scene=airplane&layout=3x3&count=102&t=50")
        self.wait_for_run("3x3", 102)
        self.page.click("#play")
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
