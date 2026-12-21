# Crowd Simulations

Interactive crowd simulations with browser-based visualizations and Python
implementations. The `imitation` package adds a behavioral-cloning workflow for
collecting expert trajectories, training policies, and replaying learned
behavior.

## Setup

Create a virtual environment and install the Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Browser simulations

Start the local server from the repository root:

```powershell
python server.py
```

Then open <http://localhost:1337>. Individual simulations are available under
`pages/`.

## Python simulations

Run a scene directly:

```powershell
python py\room.py
python py\airplane.py
python py\queue.py
```

Press Space to pause or resume a simulation.

## Behavioral cloning

Scenes used by the learning workflow live in `imitation/scenes/`. Each scene
provides a common interface for building the environment, extracting state and
action vectors, and determining when agents leave.

Run the three workflow stages from the repository root:

```powershell
python imitation\collect_data.py --scene queue
python imitation\train_bc.py --scene queue
python imitation\inference.py --scene queue
```

Replace `queue` with `airplane` to use the other configured scene.
Generated datasets, normalization statistics, and model weights are stored in
`imitation/<scene>/`.

Useful options:

```powershell
python imitation\collect_data.py --scene queue --episodes 8
python imitation\train_bc.py --scene queue --epochs 100 --hidden 64
python imitation\inference.py --scene queue --alpha 0.7 --count 10
```

Airplane training uses a gated candidate workflow. It collects complete expert
episodes, trains the four-input velocity policy, checks seat-row motion across
multiple crowd sizes and random seeds, and promotes artifacts only when every
check passes:

```powershell
python imitation\retrain_airplane.py
```

For a quicker smoke run, reduce the episode, epoch, and evaluation-seed counts:

```powershell
python imitation\retrain_airplane.py --episodes 2 --epochs 10 --evaluation-seeds 1
```

### Compare passenger behavior and animation

Open the [live airplane replay](https://dh-you.github.io/crowd-sims/pages/replay.html?scene=airplane&layout=3x3&count=102&variant=E)
or run `python server.py` and open the [local viewer](http://localhost:1337/pages/replay.html).
E is the default for all six layouts. Choose **A** to compare against the
original run at the same playback time. The full 3–3 cabin offers A through E.
Try [3–4–3 with two aisles](https://dh-you.github.io/crowd-sims/pages/replay.html?scene=airplane&layout=3x4x3&count=170&variant=E)
to watch passengers collect bags in both queues.

Pause near the first aisle merge and switch between versions. The
viewer keeps the playback time, speed and view when switching. A shorter
recording stops at its last frame.

| Version | Recorded trajectories | Animation |
| --- | --- | --- |
| A · Original | Original four-input model | Original |
| B · Animation only | Same as A | Individual builds, gait, posture and accessories |
| C · Behavior only | New eight-input model | Original |
| D · Both | Same as C | Individual animation with recorded preparation and standing times |
| E · Cabin + Luggage (default) | D's network with cabin-wide preparation, closer following, yielding and luggage stops | Seated packing, reaching up for a case, lowering it and carrying it |

Start with **Cabin** in E to see several rows getting ready at once. Pause
around 5 seconds and switch to D to compare the same seats. **Next bag**
pauses on an active pickup in E. A gold arrow points to the passenger. The
counts cover the whole plane, including people outside the current view.
Anyone within six units of the aisle center counts as in the aisle, including
passengers retrieving a bag.

A/B and C/D each use a single set of coordinates. Use **Discs** to check
each pair. B and D share the same visual profiles. In B, the renderer works
backward from the first movement to estimate when to stand. D uses the
simulator's event times. A and C use the original fixed standing animation.
E covers all eight airplane selections, including 24, 60 and 102 passengers
in 3–3 seating. In 3–4–3 each half of the middle block uses its nearer aisle.
The two queues share a clock and collision solver. Space checks and yielding
are local to each aisle. The viewer counts passengers in both aisles together.

To create a portable file, run `python tools/package_replay.py Airplane-Replay.html`
and open the result in a modern browser with WebGL 2. The file embeds Three.js
and all cataloged recordings. It uses import maps and gzip decompression.

#### What changes in the simulation

The models in A, C and E use the same cabin geometry, collision solver and
0.05-second timestep. All three recordings start with the same
seats and the same seeded sequence of preferred speeds. Separate random draws
set each person's preparation time (0.5–4 simulated seconds), standing duration
(1.8–4.5 seconds), reaction delay (0.2–1.2 seconds), preferred following gap
(20–35 units), build, gait and accessories. The replay shows three simulated
seconds per second at 1× playback. Body width and backpacks affect appearance
only. All collision discs still have radius 3.

In C and D, passengers prepare as the neighboring row clears and the passenger
between them and the aisle starts moving. A closing gap resets the reaction
timer. The model observes the local approach zone, clear path along the row,
opposite passenger's zone, forward clearance, both passengers' readiness
after reacting, preferred gap and who has waited longer. The observations
mirror the two sides. The expert favors the longer wait in a contest and
uses the left side only to break exact ties. The trained network supplies
a lateral go/stop decision and a forward speed fraction. The simulator
applies acceleration limits and guides the turn along a quarter circle
whose radius varies with stride. Preparation rules, turning geometry and
the steering constraints are programmed parts of the experiment.

#### How E works

In [E's simulation](imitation/scenes/cabin.py), each passenger has a separate
packing start time from the beginning of the run. About 82% start within
18 simulated seconds, with most early starts close to the signal. The rest
start between 18 and 52 seconds. People further inside a row wait for their
neighbor to start moving before they stand. About 28% also wait seated for
space to open.

The simulator checks for space ahead of the turn and behind the passenger
before allowing a merge. About 82% of walkers will offer a gap to someone
waiting at a row. They can pause once per row, for up to 30 simulated
seconds or until someone takes the opening. The model chooses between
competing passengers and controls following speed. About 45% of passengers
stop in the aisle for 5–14 simulated seconds to retrieve a bag. This holds
up traffic behind them. The overhead bin is implied and the case is a visual
prop. Only the passenger's disc participates in collisions.

E reuses D's trained weights and passenger profiles. Its explicit rules
supply the packing, standing, yielding and luggage events. To allow a queue
in a cabin with 15 units between rows, E scales following distances to 45%
of D's values, including during walking. All these settings are synthetic.
The change in total exit time combines several effects and cannot be
attributed to early packing alone.

#### Reproduce the comparison

From the repository root, run these commands with the project dependencies installed.

```sh
python imitation/compare_deboarding.py
python imitation/individual_deboarding.py --report imitation/airplane/individual_evaluation.csv
```

To generate E and compare it to D using the saved weights, run these commands.

```sh
python imitation/individual_deboarding.py --cabin --export --report imitation/airplane/cabin_evaluation.csv
python imitation/compare_deboarding.py data/replays/airplane-3x3-102-individual.json data/replays/airplane-3x3-102-cabin.json
```

To rebuild E for every airplane selection, run the following commands.
The exporter checks each initial seat map, walls and seed against the original.
It adds a `cabin` filename to each airplane entry in the catalog and preserves
the original `file`. The comparison measures gaps within each aisle. In 3–4–3,
exit orders and interleaving use the five seats sharing an aisle in each row.

```sh
python imitation/individual_deboarding.py --cabin --all-layouts --export --seeds 42
python imitation/compare_deboarding.py data/replays/airplane-3x4x3-170.json data/replays/airplane-3x4x3-170-cabin.json
```

To retrain and export the individual replay, use the following command.

```sh
python imitation/individual_deboarding.py --train --export --report imitation/airplane/individual_evaluation.csv
```

The script clones an expert using four three-row episodes and 64,000 synthetic
examples. It checks lateral decisions and following speeds on 30,000 separate
synthetic observations and tests five full cabins by default. With `--export`
it records seed 42 after validation. Use `--seeds 42` for a shorter check.
The model `imitation/airplane/bc_policy.individual.pt` and replay
`data/replays/airplane-3x3-102-individual.json` are separate from the baseline
checkpoint and catalog entry. The original training and evaluation workflow
continues to test the original fixed yielding rule.

| Seed 42, 17 complete rows | Original | Individual |
| --- | ---: | ---: |
| Distinct seat orders within a row | 1 | 8 |
| Rows where the right side exited first | 0 | 4 |
| Median first movement from start (simulated seconds) | 417.75 | 468.00 |
| Median longitudinal spacing in the aisle (simulation units) | 35.26 | 39.92 |
| Time until everyone exited (simulated seconds) | 1042.70 | 1111.65 |
| Recorded frames containing overlapping discs | 0 | 0 |

The [five individual runs](imitation/airplane/individual_evaluation.csv)
produced 7–10 distinct seat orders per cabin. All 102 passengers exited in
each run. The solver reported zero disc contacts and zero unresolved overlaps
at its simulation steps. The original run only has sampled positions for
comparison. These synthetic profiles demonstrate variation. Real deboarding
data or a viewer study would be needed to validate realism.

#### What changes from D to E

| Seed 42, 17 complete rows | D | E |
| --- | ---: | ---: |
| Rows where someone started packing by 10 seconds of playback | 1 | 17 |
| Most passengers packing at once | 3 | 24 |
| Most passengers in the aisle at once | 7 | 19 |
| Passengers who stopped for luggage | 0 | 46 |
| Rows where someone from another row exited between the first and last passenger | 0 | 17 |
| Median aisle spacing (simulation units) | 39.92 | 15.03 |
| Time until everyone exited (simulated seconds) | 1111.65 | 806.95 |

In [all five E runs](imitation/airplane/cabin_evaluation.csv), all 102 passengers
exited. Each run recorded zero contacts, unresolved overlaps or blocked starts.
These checks concern the simulated discs. They do not test whether an arm or
a case clips a seat in the animation.

### Web replays

Export an inference run to the generic browser replay viewer:

```powershell
python imitation\inference.py --scene queue --count 10 --export-json
python server.py
```

Open <http://localhost:1337/pages/replay.html?scene=queue&count=10>. The
exporter runs without opening a Pygame window, continues until every agent has
exited, and registers completed recordings in `data/replays/manifest.json`.

For airplanes, the viewer has separate **Layout** and **Agents** selectors.
Supported seating configurations are 2–1, 2–2, 3–2, 3–3, 3–4, and the two-aisle
3–4–3 cabin. The original airplane recordings in the catalog use the existing
`heterogeneous_closer` learned checkpoint, seed 42, and preferred speeds sampled
uniformly from 3–7. No retraining is required.

Open the [3–3 replay at 50 seconds](http://localhost:1337/pages/replay.html?scene=airplane&layout=3x3&count=102&variant=A&t=50)
to compare passengers moving at different speeds. **Aisle** follows the moving
group, **Cabin** shows all rows, and **Discs** restores the original overhead
recording. Switching views keeps the playback position. Use **Speeds** to
toggle the ground rings and numbers above moving passengers.

The numbers measure distance between consecutive recorded positions divided
by the simulated interval (`frame_stride × 0.05` seconds for these exports).
Playback rate changes how quickly you see the recording. The measured speeds
stay the same. Passengers can move below their preferred speeds while queuing.
The original replay files contain only the preferred range for the group.

The 3D view interpolates positions by passenger ID. Distance traveled drives
the walk cycle. Sitting, standing and joint poses are visual estimates.
The original models use local Three.js 0.178.0 modules in `js/vendor/three/`
(MIT license included). Browsers without WebGL 2 use the disc view.

For example, open
<http://localhost:1337/pages/replay.html?scene=airplane&layout=3x4x3&count=170>.
Existing links such as `?scene=airplane&count=102` still select the 3–3 cabin.
The page plays exported trajectories; changing or pushing a checkpoint alone
does not update an existing recording.

Export or replace a specific learned-model replay with:

```powershell
python imitation\inference.py --scene airplane --layout 2x2 --candidate --artifact-tag heterogeneous_closer --preferred-speed-min 3 --preferred-speed-max 7 --frame-stride 5 --export-json
```

Omit `--count` to fill the selected cabin, or specify a smaller passenger count.
Airplane filenames include layout and count, such as `airplane-2x2-68.json`, so
different layouts with equal counts can coexist. Other scenes retain filenames
such as `queue-10.json`. `--frame-stride 5` keeps recordings smaller by storing
every fifth simulation step and adjusting playback FPS to preserve duration;
the model and physics still run at every simulation step.

To export every full cabin using the same checkpoint and speed range:

```powershell
"2x1", "2x2", "3x2", "3x3", "3x4", "3x4x3" | ForEach-Object {
    python imitation\inference.py --scene airplane --layout $_ --candidate --artifact-tag heterogeneous_closer --preferred-speed-min 3 --preferred-speed-max 7 --frame-stride 5 --export-json
}
```

Use `--max-frames` only as an optional safety limit. An export that hits the
limit with agents remaining is marked incomplete and is not added to the web
viewer. In `data/replays`, it is saved as `*.incomplete.json` so it cannot replace
a previously completed run. Provide a path after `--export-json` to override
the output location; explicit paths inside `data/replays` are also cataloged.
The retraining workflow now exports directly into this same web directory.

Run the Python checks with `python -m unittest discover -s imitation/tests`.
Browser checks are in `tests/test_replay_browser.py`; install Playwright and
Chromium (`python -m pip install playwright`, then
`python -m playwright install chromium`) and run
`python -m unittest discover -s tests`. An installed system Chromium is also
supported. The browser checks start their own local HTTP server.

## Repository layout

- `js/`, `pages/`, `resources/`: browser simulations and assets
- `py/`: standalone Python simulations
- `imitation/core/`: shared Python simulation primitives
- `imitation/scenes/`: behavioral-cloning scene adapters
- `imitation/collect_data.py`: expert trajectory collection
- `imitation/train_bc.py`: policy training
- `imitation/inference.py`: trained-policy playback
