"""Compare airplane replays using recorded trajectories, independent of animation.

Each exit-order observation covers the seats in one row served by one aisle.
For 3x4x3 these are two groups of five seats per row, split at the cabin center.
Seat positions are signed offsets from the group's aisle, positive to the right.
"""

import argparse
from collections import defaultdict
import json
from math import hypot
from pathlib import Path
from statistics import median


REPLAYS = Path(__file__).resolve().parents[1] / "data" / "replays"
AISLE_HALF_WIDTH = 6


def aisle_geometry(replay):
    """Return aisle centers and each passenger's original (aisle, row) group."""
    center = replay["width"] / 2
    layout = replay["layout"]
    if replay["scene"] != "airplane":
        raise ValueError("Expected an airplane replay")
    if layout == "3x4x3":
        aisles = (center - 30, center + 30)
    elif layout.count("x") == 1:
        aisles = (center,)
    else:
        raise ValueError(f"Unsupported airplane layout: {layout}")
    groups = {pid: (min(aisles, key=lambda a: abs(x - a)), y)
              for pid, x, y, _ in replay["frames"][0]}
    return aisles, groups


def has_overlap(frame):
    """Check discs in the snapshot. Coordinates are rounded to 0.001 on export."""
    ordered = sorted(frame, key=lambda p: p[2])
    diameter = 2 * max((p[3] for p in ordered), default=0)
    for i, (_, x, y, radius) in enumerate(ordered):
        for j in range(i + 1, len(ordered)):
            _, x2, y2, r2 = ordered[j]
            if y2 - y >= diameter:
                break
            if hypot(x2 - x, y2 - y) < radius + r2 - 0.002:
                return True
    return False


def measure(replay):
    """Use simulation time, including the possibly short final export interval."""
    frames = replay["frames"]
    dt = replay.get("timestep", 0.05)
    stride = replay["frame_stride"]
    steps = replay["simulation_frames"]
    aisles, groups = aisle_geometry(replay)
    row_size = sum(map(int, replay["layout"].split("x"))) // len(aisles)
    rows = defaultdict(list)
    previous = {}
    for pid, x, y, _ in frames[0]:
        rows[groups[pid]].append(pid)
        previous[pid] = (x, y)
    if len(previous) != replay["agent_count"]:
        raise ValueError("Passenger count differs from the initial frame")
    seats = {pid: pos[0] - groups[pid][0] for pid, pos in previous.items()}

    starts, exits = {}, {}
    gaps = []
    overlaps = 0
    last_time = 0
    for index, frame in enumerate(frames):
        current = {pid: (x, y) for pid, x, y, _ in frame}
        if len(current) != len(frame) or current.keys() - previous.keys():
            raise ValueError(f"Duplicate, new or reappearing passenger at frame {index}")
        for pid in previous.keys() - current.keys():
            exits[pid] = index
        elapsed = min(index * stride, steps) * dt
        for pid in current.keys() - starts.keys():
            x, y = current[pid]
            px, py = previous[pid]
            if hypot(x - px, y - py) > 0.05 * (elapsed - last_time):
                starts[pid] = elapsed
        previous = current
        last_time = elapsed
        for aisle in aisles:
            longitudinal = sorted(y for x, y in current.values() if abs(x - aisle) <= AISLE_HALF_WIDTH)
            gaps.extend(b - a for a, b in zip(longitudinal, longitudinal[1:]))
        overlaps += has_overlap(frame)

    orders = []
    for row in rows.values():
        # Exclude partial rows and simultaneous disappearances. Never break
        # an unresolved exit tie by passenger ID or by array order.
        if len(row) != row_size or any(pid not in exits for pid in row):
            continue
        if len({exits[pid] for pid in row}) == row_size:
            orders.append(tuple(seats[pid] for pid in sorted(row, key=exits.get)))

    return {
        "Complete": replay["complete"] and not previous,
        "Passengers remaining": len(previous),
        "Saved frames with disc overlap": overlaps,
        "Elapsed simulation time (s)": round(steps * dt, 3),
        "Median first movement (s)": round(median(starts.values()), 3) if starts else None,
        "Median aisle spacing (units)": round(median(gaps), 3) if gaps else None,
        "Rows with resolved exit order": len(orders),
        "Distinct within-row exit orders": len(set(orders)),
        "Rows with right side first": sum(order[0] > 0 for order in orders),
    }


def cabin_activity(replay):
    """Combine sampled activity with event measures, unavailable in original runs."""
    aisles, groups = aisle_geometry(replay)
    frames = replay["frames"]
    profiled = "events" in replay and "profiles" in replay
    early_rows = set()
    changes = []
    bags = 0
    if profiled:
        cutoff = 10 * replay["fps"] * replay["frame_stride"] * replay.get("timestep", 0.05)
        for pid, (_, row) in groups.items():
            event = replay["events"][pid]
            start = event["prepare"]
            if start <= cutoff:
                early_rows.add(row)
            changes.extend([(start, 1), (start + replay["profiles"][pid]["prepTime"], -1)])
            bags += event.get("bagStart") is not None
    packing = peak_packing = 0
    # Sort simultaneous ends before starts so packing intervals are half-open.
    for _, delta in sorted(changes):
        packing += delta
        peak_packing = max(packing, peak_packing)

    # Use the same sampled positions and disappearances even when exact aisle
    # and exit events are available for one of the two runs.
    peak_aisle = 0
    previous = set(groups)
    exits = defaultdict(list)
    for i, frame in enumerate(frames):
        current = {pid for pid, *_ in frame}
        for pid in previous - current:
            exits[groups[pid]].append(i)
        previous = current
        occupancy = sum(abs(x - aisle) <= AISLE_HALF_WIDTH
                        for aisle in aisles for _, x, _, _ in frame)
        peak_aisle = max(peak_aisle, occupancy)
    split_rows = sum(
        any(times[0] < t < times[-1]
            for (lane, other), group in exits.items()
            if lane == aisle and other != row for t in group)
        for (aisle, row), times in exits.items()
    )
    return {
        "Rows preparing by 10 playback s": len(early_rows) if profiled else None,
        "Peak passengers packing": peak_packing if profiled else None,
        "Peak aisle passengers": peak_aisle,
        "Rows with interleaved exits": split_rows,
        "Passengers retrieving bags": bags if profiled else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", nargs="?", type=Path, default=REPLAYS / "airplane-3x3-102.json")
    parser.add_argument("second", nargs="?", type=Path, default=REPLAYS / "airplane-3x3-102-individual.json")
    args = parser.parse_args()
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in (args.first, args.second)]
    if sorted(runs[0]["frames"][0]) != sorted(runs[1]["frames"][0]):
        parser.error("Compare recordings with matching initial passengers and seats")
    activity = any("events" in run and "profiles" in run for run in runs)
    results = [measure(run) for run in runs]
    labels = []
    for result, run in zip(results, runs):
        if activity:
            result.update(cabin_activity(run))
        if "events" not in run:
            labels.append("Baseline")
        else:
            labels.append("Cabin" if "bagStart" in run["events"][0] else "Individual")
    print(f'{"Metric":36} {labels[0]:>12} {labels[1]:>12}')
    for name in results[0]:
        left, right = ("n/a" if result[name] is None else str(result[name]) for result in results)
        print(f"{name:36} {left:>12} {right:>12}")
    print("First movement is the first sample above 0.05 units/s since simulation start.")
    print("Spacing pools longitudinal gaps between neighbors within 6 units of the same aisle center.")
    print("Orders use full rows with distinct recorded exit frames. Right means increasing x.")
    if runs[0]["layout"] == "3x4x3":
        print("Exit order and interleaving use two five-seat groups per row, one per aisle.")
        print("Orders use signed seat offsets relative to each aisle. Only same-aisle exits interleave.")
        print("Early preparation counts physical rows. Peak occupancy combines both aisles.")
    print("Overlap means disc penetration above 0.002 units in a saved frame only.")
    if activity:
        print("Early rows have at least one preparation start by 10 s at 1× playback.")
        print("Packing runs from prepare through prepTime. Missing events are shown as n/a.")
        print("An interleaved row has another row's exit strictly between its first and last exits.")


if __name__ == "__main__":
    main()
