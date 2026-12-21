import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_deboarding import cabin_activity, measure


def sample():
    seats = [[7, 38, 100, 3], [6, 62, 100, 3], [8, 38, 120, 3], [9, 62, 120, 3]]
    return {
        "scene": "airplane", "layout": "1x1", "width": 100, "agent_count": 4,
        "frame_stride": 5, "simulation_frames": 27, "fps": 12, "complete": True,
        "frames": [
            seats,
            [seats[0], seats[1], seats[2], [9, 50, 120, 3]],
            [seats[1], seats[0], [8, 50, 120, 3], [9, 50, 140, 3]],
            [seats[1], [7, 50, 100, 3], [8, 50, 130, 3]],
            [[7, 50, 130, 3], [6, 50, 100, 3]],
            [[6, 50, 130, 3]],
            [],
        ],
    }


class CompareDeboardingTests(unittest.TestCase):
    def test_unprofiled_run_reports_only_observable_activity(self):
        result = cabin_activity(sample())
        self.assertEqual(result["Peak aisle passengers"], 2)
        self.assertEqual(result["Rows with interleaved exits"], 0)
        self.assertIsNone(result["Rows preparing by 10 playback s"])
        self.assertIsNone(result["Peak passengers packing"])
        self.assertIsNone(result["Passengers retrieving bags"])

    def test_widebody_same_aisle_spacing_and_order(self):
        # One row, with both groups leaving at the same times. The first
        # seats are to the right of aisle 270 and to the left of aisle 330.
        seats = [[i, x, 100, 3] for i, x in enumerate(
            [234, 246, 258, 282, 294, 306, 318, 342, 354, 366]
        )]
        frames = [seats, [p.copy() for p in seats]]
        for pid, x, y in [(3, 270, 110), (2, 270, 100), (6, 330, 130), (7, 330, 100)]:
            frames[1][pid][1:3] = [x, y]
        for pair in [(3, 6), (2, 7), (1, 8), (0, 9), (4, 5)]:
            frames.append([p for p in frames[-1] if p[0] not in pair])
        data = sample()
        data.update(layout="3x4x3", width=600, agent_count=10, frames=frames,
                    events=[{"prepare": 0} for _ in seats],
                    profiles=[{"prepTime": 1} for _ in seats])
        metrics = measure(data)
        self.assertEqual(metrics["Median aisle spacing (units)"], 20)  # gaps of 10 and 30
        self.assertEqual(metrics["Rows with resolved exit order"], 2)
        self.assertEqual(metrics["Distinct within-row exit orders"], 2)
        self.assertEqual(metrics["Rows with right side first"], 1)
        activity = cabin_activity(data)
        self.assertEqual(activity["Rows preparing by 10 playback s"], 1)
        self.assertEqual(activity["Peak aisle passengers"], 4)
        self.assertEqual(activity["Rows with interleaved exits"], 0)

    def test_widebody_interleaving_ignores_other_aisle(self):
        data = sample()
        seats = [[0, 258, 100, 3], [1, 282, 100, 3], [2, 318, 115, 3]]
        # 0, 2, 1. Passenger 2 goes through the other aisle.
        data.update(layout="3x4x3", width=600, agent_count=3,
                    frames=[seats, seats[1:], [seats[1]], []])
        self.assertEqual(cabin_activity(data)["Rows with interleaved exits"], 0)
        seats[2][1] = 258
        self.assertEqual(cabin_activity(data)["Rows with interleaved exits"], 1)

    def test_preparation_uses_playback_clock_and_half_open_intervals(self):
        data = sample()
        # One sample spans 15 simulated seconds and 5 seconds of playback.
        data.update(frame_stride=300, simulation_frames=1650, fps=0.2)
        data["events"] = [{"prepare": t} for t in range(10)]
        data["profiles"] = [{"prepTime": 1} for _ in range(10)]
        data["events"][6]["prepare"] = 31
        data["events"][7]["prepare"] = 30
        result = cabin_activity(data)
        self.assertEqual(result["Rows preparing by 10 playback s"], 2)
        self.assertEqual(result["Peak passengers packing"], 1)
        self.assertEqual(result["Peak aisle passengers"], 2)
        self.assertEqual(result["Rows with interleaved exits"], 0)
        self.assertEqual(result["Passengers retrieving bags"], 0)

        data["events"][7]["prepare"] = 30.5
        data["events"][8]["bagStart"] = None
        data["events"][9]["bagStart"] = 15
        result = cabin_activity(data)
        self.assertEqual(result["Rows preparing by 10 playback s"], 1)
        self.assertEqual(result["Peak passengers packing"], 2)
        self.assertEqual(result["Passengers retrieving bags"], 1)

    def test_interleaving_requires_another_rows_exit_strictly_between(self):
        data = sample()
        data["events"] = [{"prepare": 0} for _ in range(10)]
        data["profiles"] = [{"prepTime": 1} for _ in range(10)]
        # Exit order 9, 7, 8, 6 splits both rows.
        data["frames"][4][0][0] = 8
        self.assertEqual(cabin_activity(data)["Rows with interleaved exits"], 2)
        # 7 and 8 now disappear together. No within-interval exit is known.
        data["frames"][4].pop(0)
        self.assertEqual(cabin_activity(data)["Rows with interleaved exits"], 0)

    def test_exit_orders_use_geometry_and_simulated_time(self):
        result = measure(sample())
        self.assertEqual(result["Distinct within-row exit orders"], 2)
        self.assertEqual(result["Rows with right side first"], 1)
        self.assertEqual(result["Median first movement (s)"], 0.625)
        self.assertEqual(result["Elapsed simulation time (s)"], 1.35)
        self.assertEqual(result["Median aisle spacing (units)"], 30)
        self.assertEqual(result["Saved frames with disc overlap"], 0)

    def test_missing_exit_and_overlap(self):
        data = sample()
        data["frames"].pop()
        data["frames"][2][-1][2] = 124
        result = measure(data)
        self.assertFalse(result["Complete"])
        self.assertEqual(result["Passengers remaining"], 1)
        self.assertEqual(result["Saved frames with disc overlap"], 1)
        self.assertEqual(result["Rows with resolved exit order"], 1)

    def test_tied_exit_frames_are_excluded(self):
        data = sample()
        data["frames"][-2] = []
        result = measure(data)
        self.assertEqual(result["Rows with resolved exit order"], 1)
        self.assertEqual(result["Rows with right side first"], 1)

    def test_reappearing_passenger_is_rejected(self):
        data = sample()
        data["frames"][1].pop()
        with self.assertRaisesRegex(ValueError, "reappearing"):
            measure(data)


if __name__ == "__main__":
    unittest.main()
