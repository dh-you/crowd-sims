"""Variant E. Apply D's learned policy to a cabin that prepares concurrently.

Packing, standing, courtesies and baggage handling are explicit events.
The network still chooses lateral movement and forward speed. There is no
front-to-back release schedule, and the model never sees a passenger ID.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math
import random

import numpy as np

from scenes import individual as base

# E uses closer spacing for both walking and stopped queues.
# The simulated diameter is 6 and adjacent rows are 15 units apart.
QUEUE_SCALE = .45
REAR_SPACE = 10.
TURN_SPACE = 8.
YIELD_DISTANCE = 12.
MAX_YIELD_SECONDS = 30.


@dataclass
class Activity:
    wait_seated: bool
    bag_duration: float
    courteous: bool
    aisle: float | None = None
    bag_start: float | None = None
    bag_end: float | None = None
    exit_time: float | None = None
    yield_row: int | None = None
    yield_until: float = 0.
    yields: int = 0


class Cabin(base.Cabin):
    def __init__(self, seed, rows=17, *, layout=None, count=None):
        self._load_seats(seed, rows, layout, count)
        rng = random.Random(f"cabin/{seed}")
        self.activity = []
        for p in self.people:
            # Independent of nearby departures. Some passengers take their
            # time, others begin settling their belongings almost immediately.
            p.prepare = rng.triangular(0., 18., 1.) if rng.random() < .82 else rng.uniform(18., 52.)
            bag = rng.uniform(5., 14.) if rng.random() < .45 else 0.
            self.activity.append(Activity(rng.random() < .28, bag, rng.random() < .82))

    def _walk_gap(self, p, ahead, waiting, now):
        task = self.activity[p.agent.id]
        if task.bag_end is not None and now < task.bag_end:
            return 0.
        # Offer a brief opening to a waiting neighbor. Limit to one pause
        # per row, ending earlier if someone takes the gap.
        if task.courteous:
            y = p.agent.position.y
            for row, cross in waiting.items():
                distance = cross - y
                if not REAR_SPACE < distance <= YIELD_DISTANCE:
                    continue
                if task.yield_row != row:
                    # A walker may already be passing the crossing. Keep
                    # their usual gap until it is possible to make an offer.
                    if ahead < distance:
                        continue
                    task.yield_row = row
                    task.yield_until = now + MAX_YIELD_SECONDS
                    task.yields += 1
                if now < task.yield_until:
                    return 0.
        return ahead

    def snapshot(self):
        if len(self.aisles) == 1:
            return self._aisle_snapshot(self.active)
        # Queueing, yielding and seat contests are local to each aisle.
        # Combine observations before inference and the shared physics step.
        groups = {aisle: [] for aisle in self.aisles}
        for p in self.active:
            groups[p.agent.getData("start_aisle")].append(p)
        passengers, batches = [], []
        for group in groups.values():
            observed, states = self._aisle_snapshot(group)
            passengers.extend(observed)
            batches.append(states)
        return passengers, np.concatenate(batches)

    def _aisle_snapshot(self, active):
        now = self.frame * base.DT
        lines = {}
        lane = []
        waiting = {}
        merging = set()
        for p in active:
            x, y = p.distance, p.agent.position.y
            # Include the turn as soon as someone commits, so approaching
            # walkers can stop before reaching the crossing.
            if x < base.PITCH:
                lane.append(y)
            if 0 < x < base.PITCH:
                merging.add(p.row)
            if x > 0:
                lines.setdefault((p.row, p.side), []).append(p)
            if x == base.PITCH and now >= p.ready:
                waiting[p.row] = y
        for row in merging:
            waiting.pop(row, None)
        lane.sort()
        for line in lines.values():
            line.sort(key=lambda p: p.distance)

        observations = []
        for p in active:
            x, y = p.distance, p.agent.position.y
            if x == 0:
                i = bisect_right(lane, y)
                ahead = lane[i] - y if i < len(lane) else base.SIGHT
                # End an accepted offer when the first passenger starts crossing.
                task = self.activity[p.agent.id]
                if task.yield_row in merging:
                    task.yield_until = now
                observations.append((p, True, None, self._walk_gap(p, ahead, waiting, now)))
                continue

            line = lines[p.row, p.side]
            index = line.index(p)
            neighbor = line[index - 1] if index else None
            clear = neighbor is None or x - neighbor.distance >= base.PITCH
            if now < p.prepare + p.profile.prepTime:
                continue
            other = lines.get((p.row, -p.side))
            rival = other[0] if other else None
            i = bisect_left(lane, y)
            ahead = lane[i] - y if i < len(lane) else base.SIGHT
            rear_clear = not i or y - lane[i - 1] >= REAR_SPACE
            # Do not step in front of an approaching passenger or turn
            # into the back of someone paused at the overhead bin.
            opening = (rear_clear and ahead >= max(
                TURN_SPACE + 5. * p.profile.stride, QUEUE_SCALE * p.profile.preferredGap
            ) and (rival is None or rival.distance >= base.PITCH))
            if p.stand == math.inf:
                if neighbor and neighbor.moved == math.inf:
                    continue
                if self.activity[p.agent.id].wait_seated and (
                    not clear or (x == base.PITCH and not opening)
                ):
                    continue
                p.stand = now
                p.ready = now + p.profile.standDuration

            space = clear and (x > base.PITCH or opening)
            p.observe_opening(now, space)
            observations.append((p, clear, rival, ahead))

        states = []
        for p, clear, rival, ahead in observations:
            longer = rival is None or (p.ready, p.side) < (rival.ready, rival.side)
            # Express physical spacing on the scale used during D's training.
            states.append((
                base.zone(p.distance), float(clear), base.zone(rival.distance) if rival else base.OUTER,
                min(ahead / (QUEUE_SCALE * base.SIGHT), 1.), float(p.reacted(now)),
                float(rival is not None and rival.reacted(now)),
                p.profile.preferredGap / base.SIGHT, 1. if longer else -1.,
            ))
        return [p for p, *_ in observations], np.asarray(states, dtype=np.float32).reshape(-1, len(base.STATE_NAMES))

    def step(self, passengers, states, actions):
        # Luggage stays in the lane for the full handling interval. A zero
        # headway is a hard stop even if the model predicts a tiny velocity.
        actions[states[:, 3] == 0, 1] = 0.
        super().step(passengers, states, actions)
        now = self.frame * base.DT
        for p in passengers:
            task = self.activity[p.agent.id]
            if p.distance == 0 and task.aisle is None:
                task.aisle = now
                if task.bag_duration:
                    task.bag_start = now
                    task.bag_end = now + task.bag_duration
            if not base.plane.filter_agent(p.agent):
                task.exit_time = now

    def metadata(self):
        result = super().metadata()
        result.update(variant="E", queue_scale=QUEUE_SCALE)
        for task, event, profile in zip(self.activity, result["events"], result["profiles"]):
            profile.update(waitSeated=task.wait_seated, bagDuration=task.bag_duration,
                           courteous=task.courteous)
            event.update(aisle=task.aisle, bagStart=task.bag_start, bagEnd=task.bag_end,
                         exit=task.exit_time, yields=task.yields)
        return result
