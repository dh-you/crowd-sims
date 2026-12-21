"""Train and verify an optional eight-input cloning experiment alongside the baseline."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from compare_deboarding import cabin_activity, measure
from replay_export import capture_frame, _write_json
from scenes import cabin, individual as scene
from train_bc import BCPolicy

HERE = Path(__file__).resolve().parent
MODEL = HERE / "airplane/bc_policy.individual.pt"
REPLAY = HERE.parent / "data/replays/airplane-3x3-102-individual.json"
CABIN_REPLAY = REPLAY.with_name("airplane-3x3-102-cabin.json")
STRIDE = 5


def make_policy():
    return BCPolicy(len(scene.STATE_NAMES), 2, scene.HIDDEN)


@torch.inference_mode()
def rollout(seed, model=None, *, record=False, rows=17, samples=None, cabin_class=scene.Cabin):
    cabin = cabin_class(seed, rows)
    frames = []
    last_change = 0
    while cabin.active:
        if record and cabin.frame % STRIDE == 0:
            frames.append(capture_frame([p.agent for p in cabin.active]))
        people, states = cabin.snapshot()
        if samples is not None and cabin.frame % STRIDE == 0:
            samples.append(states)
        if model is None:
            actions = scene.expert(states)
        else:
            actions = model(torch.from_numpy(states)).numpy()
        cabin.step(people, states, actions)
        if any(p.agent.velocity.length_squared() > .001 for p in people):
            last_change = cabin.frame
        if cabin.frame > 40000 or cabin.frame - last_change > 1000:
            raise RuntimeError(f"seed {seed}, stalled at frame {cabin.frame}: {states}")
    result = cabin.metadata()
    if record:
        frames.append([])
        result.update({
            "version": 2, "scene": "airplane", "layout": cabin.layout.label,
            "width": scene.plane.SCREEN_WIDTH, "height": scene.plane.SCREEN_HEIGHT,
            "agent_count": len(cabin.people), "fps": 60 / STRIDE, "frame_stride": STRIDE,
            "complete": True, "seed": seed, "checkpoint": MODEL.name if model else "expert",
            "preferred_speed_range": [3, 7], "frames": frames,
            "walls": [list(wall.rect) for wall in cabin.walls],
        })
    return result


def examples(seed, n):
    """Balance rare two-sided contests, stalled gaps and free walking."""
    rng = np.random.default_rng(seed)
    gap = rng.uniform(20, 35, n)
    ahead = rng.uniform(0, 60, n)
    distance = rng.choice([scene.AISLE, scene.MERGING, scene.EDGE, scene.OUTER],
                          size=n, p=[.3, .1, .45, .15])
    clear = (distance != scene.OUTER) | (rng.random(n) < .7)
    other = rng.choice([scene.MERGING, scene.EDGE, scene.OUTER], size=n)
    reacted = rng.random(n) < .6
    # The opening timer resets on a closed gap or blocked path.
    reacted &= clear & ((distance != scene.EDGE) | ((ahead >= gap) & (other != scene.MERGING)))
    return np.column_stack((distance, clear, other, ahead / scene.SIGHT, reacted,
                            rng.integers(2, size=n), gap / scene.SIGHT,
                            rng.choice([-1, 1], n))).astype(np.float32)


def train():
    torch.manual_seed(42)
    samples = []
    for seed in range(4):
        rollout(seed, rows=3, samples=samples)
    real = np.concatenate(samples)
    print(f"Collected {len(real)} observations from four expert episodes.")
    x = np.concatenate((real, examples(42, 64000)))
    y = scene.expert(x)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    policy = make_policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=.004)
    for epoch in range(50):
        if epoch in (32, 44):
            optimizer.param_groups[0]["lr"] *= .25
        for idx in torch.randperm(len(x)).split(1024):
            error = policy(x[idx]) - y[idx]
            loss = error.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 10 == 9:
            print(f"epoch {epoch + 1}, last batch loss {loss.item():.7f}")
    return policy.eval()


@torch.no_grad()
def validate(policy):
    x = examples(123, 30000)
    prediction = policy(torch.from_numpy(x)).numpy()
    expected = scene.expert(x)
    mistakes = np.sum((prediction[:, 0] > .5) != expected[:, 0])
    forward = x[:, 0] == scene.AISLE
    rmse = np.sqrt(np.mean((prediction[forward, 1] - expected[forward, 1]) ** 2))
    print(f"Held-out synthetic observations: {mistakes}/{len(x)} lateral errors, "
          f"normalized aisle speed RMSE {rmse:.5f}")
    if mistakes or not rmse < .025:
        raise RuntimeError("candidate failed local checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="retrain the separate individual model")
    parser.add_argument("--cabin", action="store_true", help="run E with the saved D policy")
    parser.add_argument("--all-layouts", action="store_true",
                        help="run E for every airplane layout and count in the replay catalog")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 10, 11, 12, 13])
    parser.add_argument("--report", type=Path, help="write a CSV of all evaluated seeds")
    parser.add_argument("--export", action="store_true", help="export the matched seed-42 replay")
    args = parser.parse_args()
    if args.export and 42 not in args.seeds:
        parser.error("the comparison needs seed 42")
    if args.cabin and args.train:
        parser.error("train D separately before running E with the same weights")
    if args.all_layouts and not args.cabin:
        parser.error("--all-layouts requires --cabin")
    if args.all_layouts:
        catalog_path = REPLAY.parent / "manifest.json"
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        entries = [entry for entry in catalog["replays"] if entry["scene"] == "airplane"]
    else:
        entries = [{"layout": "3x3", "count": 102}]
    torch.set_num_threads(1)
    if args.train:
        policy = train()
    else:
        policy = make_policy()
        policy.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
        policy.eval()
    validate(policy)
    results = []
    for entry in entries:
        layout, count = entry["layout"], entry["count"]
        factory = partial(cabin.Cabin, layout=layout, count=count) if args.cabin else scene.Cabin
        for seed in args.seeds:
            record = args.export and seed == 42
            data = rollout(seed, policy, record=record or bool(args.report), cabin_class=factory)
            checks = {name: data[name] for name in ("contacts", "unresolved_overlaps", "blocked_starts")}
            print(f"{layout} ({count}), seed {seed}, {data['simulation_frames']} steps, "
                  f"{checks['contacts']} contacts, {checks['unresolved_overlaps']} unresolved, "
                  f"{checks['blocked_starts']} blocked starts")
            if any(checks.values()):
                raise RuntimeError(f"unsafe rollout for {layout} ({count}), seed {seed}")
            if args.report:
                metrics = {"layout": layout, "passengers": count} if args.all_layouts else {}
                metrics.update({"seed": seed, **checks, **measure(data)})
                if args.cabin:
                    metrics.update(cabin_activity(data))
                results.append(metrics)
            if record:
                replay = data
        if args.export:
            destination = REPLAY
            if args.cabin:
                destination = REPLAY.with_name(f"airplane-{layout}-{count}-cabin.json")
            if args.all_layouts:
                baseline = json.loads((REPLAY.parent / entry["file"]).read_text(encoding="utf-8"))
                if (baseline["frames"][0] != replay["frames"][0] or
                        baseline["walls"] != replay["walls"] or baseline["seed"] != replay["seed"]):
                    raise ValueError(f"Unmatched baseline for {layout} ({count})")
                entry["cabin"] = destination.name
            _write_json(destination, replay, compact=True)
            print(f"Saved {destination}")
    if args.export and args.all_layouts:
        _write_json(catalog_path, catalog)
    if args.report:
        with args.report.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    if args.train:
        torch.save(policy.state_dict(), MODEL)


if __name__ == "__main__":
    main()
