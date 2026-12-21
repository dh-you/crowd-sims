"""Local observations and demonstrations for the 3–3 deboarding experiment.

Positions, velocities and event clocks are in the original simulator's units.
Each passenger observes a snapshot taken before anybody moves. There is no
list of assigned turns. Aisle entry is a decision of the policy.
"""
from dataclasses import asdict, dataclass
import math
import random

import numpy as np

from core.physics import advance_velocity_agents
from scenes import airplane as plane

DT = plane.TIMESTEP
PITCH = 12.0  # distance between seats across the cabin
SIGHT = 60.0
STATE_NAMES = (
    "aisle_distance", "row_clear", "opposite_distance", "forward_clearance",
    "reacted", "opposite_reacted", "preferred_gap", "waiting_longer",
)
HIDDEN = (32, 32)
# Categorical distances to distinguish people in the aisle, turning into
# the aisle, at the edge and approaching along a row. Mirror both sides.
AISLE, MERGING, EDGE, OUTER = 0., 0.5, 1., 1.5


@dataclass(frozen=True)
class Profile:
    preferredSpeed: float
    preferredGap: float
    reactionDelay: float
    prepTime: float
    standDuration: float
    height: float
    width: float
    stride: float
    armSwing: float
    backpack: bool


def profiles(seed, count):
    # Reproduce the original preferred-speed sequence even as traits are added.
    speed = random.Random(seed)
    rng = random.Random(f"passengers/{seed}")
    return [
        Profile(speed.uniform(3, 7), rng.uniform(20, 35), rng.uniform(.2, 1.2),
                rng.uniform(.5, 4), rng.uniform(1.8, 4.5), rng.uniform(.88, 1.12),
                rng.uniform(.8, 1.2), rng.uniform(.85, 1.15), rng.uniform(.55, 1.25),
                rng.random() < .3)
        for _ in range(count)
    ]


def expert(states):
    """Demonstrate lateral speed and forward speed as fractions of preference."""
    distance, clear, other, ahead, reacted, rival, gap, longer = states.T
    # Let a person already crossing finish. When both are ready, compare
    # how long each has waited. Either side can take the opening.
    yield_to_other = (other == MERGING) | ((other == EDGE) & (rival > 0) & (longer < 0))
    opening = (ahead >= gap) & ~yield_to_other
    go = (distance == MERGING) | (
        (clear > 0) & (reacted > 0) &
        ((distance == OUTER) | ((distance == EDGE) & opening))
    )
    forward = (distance == AISLE) * np.clip((ahead - gap) * SIGHT / 16., 0., 1.)
    return np.column_stack((go, forward)).astype(np.float32)


def zone(x):
    if x > PITCH:
        return OUTER
    if x == PITCH:
        return EDGE
    return MERGING if x > 0 else AISLE


@dataclass
class Passenger:
    agent: plane.Agent
    profile: Profile
    row: int
    side: int
    prepare: float = math.inf
    stand: float = math.inf
    ready: float = math.inf
    opening: float = math.inf
    moved: float = math.inf

    @property
    def distance(self):
        return abs(self.agent.position.x - self.agent.getData("aisle_x"))

    def observe_opening(self, now, space):
        if space:
            self.opening = min(self.opening, now)
        else:
            self.opening = math.inf

    def reacted(self, now):
        return now >= max(self.ready, self.opening) + self.profile.reactionDelay

    def events(self):
        return dict(prepare=self.prepare, stand=self.stand, ready=self.ready, move=self.moved)


def row_velocity(passenger, distance):
    """Accelerate along a row and take a tangent quarter-turn within the aisle."""
    speed = min(passenger.profile.preferredSpeed, passenger.agent.velocity.length() + 6 * DT)
    radius = 5. * passenger.profile.stride
    if distance > radius:
        # Touch the aisle seat for a fresh merge decision before entering.
        remaining = distance - PITCH if distance > PITCH else distance
        return -passenger.side * min(speed, remaining / DT), 0.
    angle = math.asin((radius - distance) / radius)
    turn = min(math.pi / 2 - angle, speed * DT / radius)
    nx = radius * (1. - math.sin(angle + turn))
    vx = -passenger.side * (distance - nx) / DT
    vy = radius * (math.cos(angle) - math.cos(angle + turn)) / DT
    return vx, vy


class Cabin:
    """Use the same geometry and collision solver as the four-input baseline."""

    def __init__(self, seed, rows=17):
        self._load_seats(seed, rows, plane.DEFAULT_LAYOUT)

    def _load_seats(self, seed, rows, layout, count=None):
        self.layout = plane.parse_layout(layout)
        if not 1 <= rows <= self.layout.rows:
            raise ValueError("row count outside the cabin")
        if count is not None and (count < 1 or rows != self.layout.rows):
            raise ValueError("use a positive count with the full cabin geometry")
        agents, geometry = plane.build_agents(seed=seed, layout=self.layout, count=count)
        self.aisles = geometry["aisle_positions"]
        # Short training runs keep the front rows near the exit. A partial
        # replay instead uses exactly the same seat order as the catalog.
        if rows < self.layout.rows:
            agents = [a for a in agents if a.getData("start_row") >= self.layout.rows - rows]
        self.people = []
        for i, (agent, profile) in enumerate(zip(agents, profiles(seed, len(agents)))):
            agent.id = i
            agent.max_speed = profile.preferredSpeed
            agent.setData("preferred_speed", profile.preferredSpeed)
            self.people.append(Passenger(agent, profile, agent.getData("start_row"),
                                         agent.getData("start_side")))
        self.active = self.people.copy()
        self.walls = plane.build_walls(self.layout)
        self.frame = 0
        self.contacts = self.overlaps = self.blocked_starts = 0

    def snapshot(self):
        """Update all clocks first, then read both sides of every merge."""
        now = self.frame * DT
        seats = {}
        occupied = {}
        aisle = []
        for p in self.active:
            if p.distance == 0:
                aisle.append(p.agent.position.y)
            else:
                key = p.row, p.side
                seats.setdefault(key, []).append(p)
                occupied[p.row] = occupied.get(p.row, 0) + 1
        for queue in seats.values():
            queue.sort(key=lambda p: p.distance)
        observed = []
        for p in self.active:
            x = p.distance
            y = p.agent.position.y
            if x == 0:
                ahead = min((v - y for v in aisle if v > y), default=SIGHT)
                observed.append((p, True, None, ahead))
                continue
            line = seats[p.row, p.side]
            index = line.index(p)
            preceding = line[index - 1] if index else None
            # A chance to prepare is local. Start as the adjacent row clears
            # and the person between this seat and the aisle begins to move.
            if p.prepare == math.inf:
                if occupied.get(p.row + 1, 0) > 2:
                    continue
                if preceding and preceding.moved == math.inf:
                    continue
                p.prepare = now
                p.stand = now + p.profile.prepTime
                p.ready = p.stand + p.profile.standDuration
            clear = preceding is None or x - preceding.distance >= PITCH
            rival = seats.get((p.row, -p.side), [None])[0]
            ahead = min((v - y for v in aisle if v >= y), default=SIGHT)
            if occupied.get(p.row + 1, 0):
                ahead = min(ahead, 15.)  # next row still occupies the corridor
            space = clear and (x > PITCH or (
                ahead >= p.profile.preferredGap and
                (rival is None or rival.distance >= PITCH)))
            p.observe_opening(now, space)
            observed.append((p, clear, rival, ahead))
        states = []
        for p, clear, rival, ahead in observed:
            # Stable geometric tie-break only for equally long waits.
            longer = rival is None or (p.ready, p.side) < (rival.ready, rival.side)
            states.append((
                zone(p.distance), float(clear), zone(rival.distance) if rival else OUTER,
                min(ahead / SIGHT, 1.), float(p.reacted(now)),
                float(rival is not None and rival.reacted(now)),
                p.profile.preferredGap / SIGHT, 1. if longer else -1.,
            ))
        return [p for p, *_ in observed], np.asarray(states, dtype=np.float32)

    def step(self, passengers, states, actions):
        velocities = []
        for p, state, (lateral, forward) in zip(passengers, states, actions):
            v = p.profile.preferredSpeed
            x = p.distance
            vx = vy = 0.
            if not x:
                # Smooth accelerations, preserving a full stop at a closed gap.
                target = max(0., min(1., float(forward))) * v
                if target < .04 * v:
                    target = 0.
                vy = min(target, p.agent.velocity.y + 5 * DT)
            elif lateral > .5:
                if p.moved == math.inf:
                    self.blocked_starts += int(not state[1] or not state[4])
                    p.moved = self.frame * DT
                vx, vy = row_velocity(p, x)
            velocities.append((vx, vy))
        # Unobserved passengers are still seated at least one seat pitch
        # apart and outside the aisle. They cannot be in a contact pair.
        diagnostics = advance_velocity_agents(
            [p.agent for p in passengers], velocities, self.walls, DT,
        )
        self.contacts += diagnostics["contacts"]
        self.overlaps += diagnostics["unresolved_overlaps"]
        self.frame += 1
        self.active = [p for p in self.active if plane.filter_agent(p.agent)]

    def metadata(self):
        return {
            "profiles": [asdict(p.profile) for p in self.people],
            "events": [p.events() for p in self.people],
            "simulation_frames": self.frame, "timestep": DT,
            "contacts": self.contacts, "unresolved_overlaps": self.overlaps,
            "blocked_starts": self.blocked_starts,
        }
