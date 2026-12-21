"""Cabin-wide preparation and aisle interactions in version E."""

import json
import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import individual_deboarding as experiment
from compare_deboarding import cabin_activity, measure
from scenes import cabin, individual


class CabinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = json.loads(experiment.CABIN_REPLAY.read_text())

    def test_seeded_preparation_starts_before_seats_are_available(self):
        def schedule(seed):
            return [p.prepare for p in cabin.Cabin(seed).people]

        run = cabin.Cabin(42)
        self.assertEqual([p.prepare for p in run.people], schedule(42))
        self.assertNotEqual(schedule(42), schedule(43))
        people, states = run.snapshot()
        self.assertFalse(people)
        self.assertEqual(states.shape, (0, len(individual.STATE_NAMES)))
        # Every row can pack. Nobody in a middle or window seat can
        # stand before the neighbor between them and the aisle moves.
        run.frame = int(60 / individual.DT)
        run.snapshot()
        self.assertTrue(all(p.prepare < 60 for p in run.people))
        self.assertTrue(all(math.isinf(p.stand) for p in run.people if p.distance > individual.PITCH))

    def test_aisle_entry_needs_room_in_front_and_behind(self):
        run = cabin.Cabin(10, rows=2)
        walker, entrant = run.people[2], run.people[8]
        run.active = [walker, entrant]
        run.activity[walker.agent.id].courteous = False
        run.frame = int(60 / individual.DT)
        walker.agent.position.x = individual.plane.AISLE_X
        entrant.stand = entrant.ready = 0.
        for offset, allowed in [(-9, False), (7, False), (-13, True), (20, True)]:
            with self.subTest(offset=offset):
                walker.agent.position.y = entrant.agent.position.y + offset
                entrant.opening = 0.
                people, states = run.snapshot()
                self.assertEqual(bool(states[people.index(entrant), 4]), allowed)

    def test_courtesy_pause_has_a_deadline_and_does_not_repeat(self):
        run = cabin.Cabin(4, rows=2)
        walker = run.people[2]
        task = run.activity[walker.agent.id]
        task.courteous = True
        waiting = {1: walker.agent.position.y + 11}
        self.assertEqual(run._walk_gap(walker, 60, waiting, 0.), 0.)
        self.assertEqual(run._walk_gap(walker, 60, waiting, 1.), 0.)
        self.assertEqual(run._walk_gap(walker, 60, waiting, cabin.MAX_YIELD_SECONDS), 60)
        self.assertEqual(task.yields, 1)

    def test_recorded_profiles_timing_and_exits(self):
        replay = self.replay
        original = json.loads(experiment.REPLAY.read_text())
        self.assertEqual(replay["frames"][0], original["frames"][0])
        self.assertEqual(replay["checkpoint"], original["checkpoint"])
        for profile, old, event in zip(replay["profiles"], original["profiles"], replay["events"], strict=True):
            self.assertEqual({key: profile[key] for key in old}, old)
            self.assertGreaterEqual(event["stand"], event["prepare"] + profile["prepTime"])
            self.assertAlmostEqual(event["ready"] - event["stand"], profile["standDuration"])
            self.assertGreaterEqual(event["move"], event["ready"] + profile["reactionDelay"])
            self.assertLess(event["move"], event["aisle"])
            self.assertLess(event["aisle"], event["exit"])
        activity = cabin_activity(replay)
        self.assertEqual(activity["Rows preparing by 10 playback s"], 17)
        self.assertGreater(activity["Rows with interleaved exits"], 0)
        self.assertGreater(activity["Peak passengers packing"], 6)
        metrics = measure(replay)
        self.assertTrue(metrics["Complete"])
        self.assertEqual(metrics["Saved frames with disc overlap"], 0)

    def test_luggage_physically_holds_position_in_aisle(self):
        data = self.replay
        dt = data["frame_stride"] * data["timestep"]
        bags = 0
        for pid, (event, profile) in enumerate(zip(data["events"], data["profiles"], strict=True)):
            start, end = event["bagStart"], event["bagEnd"]
            if not profile["bagDuration"]:
                self.assertIsNone(start)
                self.assertIsNone(end)
                continue
            bags += 1
            self.assertEqual(start, event["aisle"])
            self.assertAlmostEqual(end - start, profile["bagDuration"])
            self.assertLess(end, event["exit"])
            frames = data["frames"][math.ceil(start / dt):math.ceil(end / dt)]
            positions = [next((x, y) for i, x, y, _ in frame if i == pid) for frame in frames]
            self.assertGreater(len(positions), 1)
            self.assertEqual(len(set(positions)), 1)
            self.assertEqual(positions[0][0], data["width"] / 2)
        self.assertTrue(0 < bags < data["agent_count"])

    def test_widebody_crossings_do_not_block_the_other_aisle(self):
        run = cabin.Cabin(42, rows=1, layout="3x4x3")
        run.frame = int(60 / individual.DT)
        # Only the four aisle-seat passengers are ready for a contest.
        for p in run.people:
            if p.distance == individual.PITCH:
                p.stand = p.ready = p.opening = 0.
        people, observations = run.snapshot()
        decisions = individual.expert(observations)[:, 0]
        winners = [p for p, decision in zip(people, decisions) if decision]
        self.assertEqual(sorted(p.agent.getData("aisle_x") for p in winners), [270., 330.])
        self.assertTrue(all(p.distance == individual.PITCH for p in winners))

    def test_every_catalog_selection_has_a_matched_cabin_replay(self):
        folder = experiment.REPLAY.parent
        entries = json.loads((folder / "manifest.json").read_text())["replays"]
        for entry in entries:
            if entry["scene"] != "airplane":
                self.assertNotIn("cabin", entry)
                continue
            with self.subTest(layout=entry["layout"], count=entry["count"]):
                original = json.loads((folder / entry["file"]).read_text())
                replay = json.loads((folder / entry["cabin"]).read_text())
                self.assertEqual(replay["variant"], "E")
                for key in ("layout", "agent_count", "seed", "walls"):
                    self.assertEqual(replay[key], original[key])
                self.assertEqual(replay["frames"][0], original["frames"][0])
                self.assertEqual(replay["frames"][-1], [])
                self.assertEqual(len(replay["events"]), entry["count"])
                self.assertTrue(all(event["exit"] is not None for event in replay["events"]))
                self.assertTrue(any(event["bagStart"] is not None for event in replay["events"]))
                for key in ("contacts", "blocked_starts", "unresolved_overlaps"):
                    self.assertEqual(replay[key], 0)
                if entry["layout"] == "3x4x3":
                    self.assert_widebody_exits(replay)

    def assert_widebody_exits(self, replay):
        assigned = {i: 270 if x < 300 else 330 for i, x, *_ in replay["frames"][0]}
        last_x = {}
        for frame in replay["frames"]:
            last_x.update({i: x for i, x, *_ in frame})
        self.assertEqual(last_x, assigned)

    def test_policy_finishes_short_cabin(self):
        model = experiment.make_policy()
        model.load_state_dict(torch.load(experiment.MODEL, map_location="cpu", weights_only=True))
        result = experiment.rollout(57, model.eval(), record=True, rows=2, cabin_class=cabin.Cabin)
        self.assertEqual(result["frames"][-1], [])
        self.assertEqual(result["contacts"], 0)
        self.assertEqual(result["unresolved_overlaps"], 0)
        self.assertEqual(result["blocked_starts"], 0)


if __name__ == "__main__":
    unittest.main()
