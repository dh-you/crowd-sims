"""Regression checks for local decisions and the experimental replay."""

from dataclasses import replace
import json
import math
from pathlib import Path
import random
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import individual_deboarding as experiment
from scenes import individual as scene


class IndividualDeboardingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = experiment.make_policy()
        cls.policy.load_state_dict(torch.load(experiment.MODEL, map_location="cpu", weights_only=True))
        cls.policy.eval()

    def test_profiles_are_persistent_and_keep_original_preferred_speeds(self):
        people = scene.profiles(42, 102)
        self.assertEqual(people, scene.profiles(42, 102))
        self.assertNotEqual(people, scene.profiles(43, 102))
        rng = random.Random(42)
        for profile in people:
            self.assertEqual(profile.preferredSpeed, rng.uniform(3, 7))
            self.assertTrue(20 <= profile.preferredGap <= 35)
            self.assertTrue(.2 <= profile.reactionDelay <= 1.2)
        self.assertEqual({p.backpack for p in people}, {True, False})

    def test_preparation_waits_for_the_next_row_and_seat(self):
        cabin = scene.Cabin(3)
        observed, _ = cabin.snapshot()
        self.assertEqual({p.agent.id for p in observed}, {98, 101})
        self.assertTrue(math.isinf(cabin.people[97].prepare))
        self.assertTrue(math.isinf(cabin.people[92].prepare))

    def test_reaction_timer_restarts_when_opening_closes(self):
        p = scene.Cabin(5, rows=1).people[2]
        p.ready = 0.
        p.observe_opening(0., True)
        self.assertTrue(p.reacted(2.))
        p.observe_opening(2., False)
        self.assertFalse(p.reacted(4.))
        p.observe_opening(4., True)
        self.assertFalse(p.reacted(4.1))
        self.assertTrue(p.reacted(4. + p.profile.reactionDelay))

    def test_ready_first_can_go_from_either_side_and_tie_has_one_winner(self):
        for first_side in (-1, 1, None):
            with self.subTest(first_side=first_side):
                cabin = scene.Cabin(9, rows=1)
                for p in cabin.people:
                    p.profile = replace(p.profile, standDuration=2., reactionDelay=.5,
                                        prepTime=1. if p.side == first_side else 2.)
                cabin.snapshot()
                cabin.frame = int(5 / scene.DT)
                people, x = cabin.snapshot()
                expected = [p.side == (first_side or -1) for p in people]
                self.assertEqual(list(scene.expert(x)[:, 0] > .5), expected)
                output = self.policy(torch.from_numpy(x)).detach().numpy()
                self.assertEqual(list(output[:, 0] > .5), expected)
                cabin.step(people, x, output)
                winner = people[expected.index(True)]
                observed, x = cabin.snapshot()
                # The next seat starts preparing. Only the original winner
                # can move while crossing into the aisle.
                expected = [p is winner for p in observed]
                self.assertEqual(list(scene.expert(x)[:, 0] > .5), expected)
                self.assertEqual(list(self.policy(torch.from_numpy(x))[:, 0] > .5), expected)

    def test_more_cautious_followers_move_slower_at_the_same_distance(self):
        states = np.array([[0, 1, 1.5, .55, 0, 0, gap / scene.SIGHT, 1] for gap in (20, 27, 35)],
                          dtype=np.float32)
        target = scene.expert(states)[:, 1]
        actual = self.policy(torch.from_numpy(states)).detach().numpy()[:, 1]
        self.assertTrue(actual[0] > actual[1] > actual[2])
        np.testing.assert_allclose(actual, target, atol=.05)

    def test_model_reaches_exit_and_has_curved_turns(self):
        result = experiment.rollout(101, self.policy, record=True, rows=2)
        self.assertEqual(result["frames"][-1], [])
        self.assertEqual(result["contacts"], 0)
        self.assertEqual(result["unresolved_overlaps"], 0)
        self.assertEqual(result["blocked_starts"], 0)
        previous = {}
        turned = set()
        for frame in result["frames"]:
            for pid, x, y, radius in frame:
                if pid in previous:
                    px, py = previous[pid]
                    self.assertGreaterEqual(y, py)
                    if abs(px - x) > .01 and y - py > .01:
                        turned.add(pid)
                previous[pid] = (x, y)
        self.assertEqual(len(turned), 12)

    def test_recorded_comparison_starts_from_the_same_seats_and_uses_local_events(self):
        replay = json.loads(experiment.REPLAY.read_text())
        baseline = json.loads(experiment.REPLAY.with_name("airplane-3x3-102.json").read_text())
        self.assertEqual(replay["frames"][0], baseline["frames"][0])
        self.assertEqual(replay["walls"], baseline["walls"])
        self.assertEqual(replay["seed"], baseline["seed"])
        self.assertEqual(replay["frames"][-1], [])
        self.assertEqual(len(replay["events"]), 102)
        for profile, event in zip(replay["profiles"], replay["events"], strict=True):
            self.assertAlmostEqual(event["stand"] - event["prepare"], profile["prepTime"])
            self.assertAlmostEqual(event["ready"] - event["stand"], profile["standDuration"])
            self.assertGreaterEqual(event["move"], event["ready"] + profile["reactionDelay"])


if __name__ == "__main__":
    unittest.main()
