// The airplane exporter advances physics by 0.05 s per step, but plays
// 60 steps per second. Playback rate must never change measured speeds.
const AIRPLANE_STEP = 0.05;
export const mix = (a, b, t) => a + (b - a) * t;
export const clamp = (x, low, high) => Math.max(low, Math.min(high, x));

export function smooth(x) {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
}

// Older recordings have no profile data. Use an independent, repeatable
// appearance per ID so scrubbing and reloading cannot change the cast.
function defaultProfile(id) {
  let seed = Math.imul(id + 1, 2654435761);
  const draw = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  return {
    height: 0.88 + 0.24 * draw(), width: 0.8 + 0.4 * draw(),
    stride: 0.85 + 0.3 * draw(), armSwing: 0.55 + 0.7 * draw(),
    backpack: draw() < 0.3, standDuration: 1.8 + 2.7 * draw(), prepTime: 0.5 + 3.5 * draw(),
  };
}

function prepare(track, dt) {
  const { points } = track;
  const length = points.length;
  track.firstMove = Infinity;
  track.speed = new Float32Array(length);
  track.heading = new Float32Array(length);
  track.phase = new Float64Array(length);
  // Use a stable starting foot and slightly different natural stride per person.
  track.phase[0] = (track.id * 0.618034) % 1;
  track.scale = track.profile?.height ?? (0.94 + ((track.id * 0.754878) % 1) * 0.12);
  track.strideScale = track.scale * (track.profile?.stride ?? 1);
  for (let i = 0; i < length - 1; i++) {
    const [, x, z] = points[i];
    const [, nx, nz] = points[i + 1];
    const distance = Math.hypot(nx - x, nz - z);
    const speed = distance / dt;
    if (speed > 0.05 && track.firstMove === Infinity) track.firstMove = i;
    track.speed[i] = speed;
    track.phase[i + 1] = track.phase[i] + distance / stride(speed, track.strideScale);
  }
  // Face the tangent through a turn, retaining the last heading at a stop.
  const span = track.profile ? Math.max(2, Math.round(0.9 / dt)) : 2;
  let yaw = 0;
  for (let i = 0; i < length; i++) {
    const a = points[Math.max(0, i - span)];
    const b = points[Math.min(length - 1, i + span)];
    const dx = b[1] - a[1], dz = b[2] - a[2];
    if (Math.hypot(dx, dz) > 0.015) {
      const delta = Math.atan2(dx, dz) - yaw;
      yaw += Math.atan2(Math.sin(delta), Math.cos(delta));
    }
    track.heading[i] = yaw;
  }
  if (Number.isFinite(track.firstMove)) {
    track.aisleSide = Math.sign(Math.sin(track.heading[track.firstMove]));
    track.heading.fill(track.heading[track.firstMove], 0, track.firstMove);
  }
}

function stride(speed, scale) {
  return scale * (5.5 + Math.min(7, speed) * 1.24);
}

// Individualized gait anchors the stance foot in world space, even during
// turns or speed changes. End each walk on a whole step so that both feet
// are on the ground during pauses. The recorded body trajectory is untouched.
function plantFeet(track) {
  const { points, heading, phase, speed } = track;
  const steps = track.steps = [];
  let next = 0;
  for (let i = 0; i < speed.length;) {
    const start = i;
    const first = phase[i];
    while (speed[i] > 0.05) i++;
    if (i === start) {
      phase[i++] = next / 2;
      continue;
    }
    const travel = phase[i] - first;
    const count = Math.max(1, Math.round(2 * travel));
    let cursor = start;
    for (let k = 0; k <= count; k++) {
      const target = first + travel * k / count;
      while (cursor < i - 1 && phase[cursor + 1] < target) cursor++;
      const f = (target - phase[cursor]) / (phase[cursor + 1] - phase[cursor]);
      steps[next + k] = {
        x: mix(points[cursor][1], points[cursor + 1][1], f),
        z: mix(points[cursor][2], points[cursor + 1][2], f),
        yaw: mix(heading[cursor], heading[cursor + 1], f),
        rest: k === 0 || k === count,
      };
    }
    for (let j = start; j < i; j++) {
      phase[j] = (next + count * (phase[j] - first) / travel) / 2;
    }
    next += count;
  }
}

// Index by ID, not position in a frame. Exited passengers leave the array.
// Precompute phase and camera targets so a seek and normal playback agree.
export function buildMotion(replay, individualized = false) {
  const tracks = new Map();
  const dt = (replay.frame_stride ?? 1) * (replay.timestep ?? AIRPLANE_STEP);
  replay.frames.forEach((frame, i) => {
    for (const point of frame) {
      const id = point[0];
      if (!tracks.has(id)) tracks.set(id, { id, start: i, points: [] });
      tracks.get(id).points.push(point);
    }
  });

  const sum = new Float64Array(replay.frames.length);
  const weights = new Float64Array(sum.length);
  for (const track of tracks.values()) {
    if (individualized) {
      track.profile = { ...defaultProfile(track.id), ...replay.profiles?.[track.id] };
    }
    prepare(track, dt);
    const events = replay.events?.[track.id];
    if (individualized) {
      const duration = track.profile.standDuration;
      // Recorded events are in simulation seconds. For the visual-only
      // comparison, infer the end of the stand from the first movement.
      const start = events?.stand ?? ((track.start + track.firstMove) * dt - duration);
      track.prepare = (events?.prepare ?? (start - track.profile.prepTime)) / dt;
      track.stand = start / dt;
      track.ready = (events?.ready ?? (start + duration)) / dt;
      if (replay.variant === "E" && events) {
        track.packEnd = Math.min(track.stand, track.prepare + track.profile.prepTime / dt);
        if (events.bagStart != null && events.bagEnd > events.bagStart) {
          track.bagStart = events.bagStart / dt;
          track.bagEnd = events.bagEnd / dt;
        }
      }
      plantFeet(track);
    }
    track.speed.forEach((speed, i) => {
      // C and D share the same camera. Include preparation, so the camera
      // finds the first row even before a passenger has started walking.
      const t = (i + track.start) * dt;
      const handling = track.bagStart <= i + track.start && i + track.start < track.bagEnd;
      const preparing = events && t >= (track.packEnd == null ? events.prepare : events.stand) && t < events.ready;
      // In E, many rows pack simultaneously. Keep the close-up on the
      // active merge and bag pickup instead of averaging over the cabin.
      if (speed < 0.05 && !preparing && !handling) return;
      const weight = handling ? 36 : 1;
      sum[i + track.start] += weight * track.points[i][2];
      weights[i + track.start] += weight;
    });
  }
  // A centered time window keeps the close-up steady when someone exits.
  const focus = new Float32Array(sum.length);
  // Pickups can occur far apart at once. A wider window softens travel
  // between them while the individual pickup shortcut still centers on one.
  const window = Math.ceil((replay.variant === "E" ? 4.5 : 2.5) * replay.fps);
  for (let i = 0; i < sum.length; i++) {
    let mass = 0, z = 0;
    for (let j = Math.max(0, i - window); j <= Math.min(i + window, sum.length - 1); j++) {
      const w = window + 1 - Math.abs(i - j);
      mass += w * weights[j];
      z += w * sum[j];
    }
    focus[i] = mass ? z / mass : (focus[i - 1] ?? replay.height / 2);
  }
  return { tracks, focus, fps: replay.fps };
}

export function samplePassenger(track, index, fraction, fps) {
  // Keep the integer index separate. Adding a fraction very close to one
  // can round into the next frame, where this passenger may have exited.
  const i = index - track.start;
  const j = Math.min(i + 1, track.points.length - 1);
  const a = track.points[i], b = track.points[j], f = fraction;
  const speed = track.speed[i];
  const position = index + f;
  const profile = track.profile;
  const stand = profile && Number.isFinite(track.stand)
    ? smooth((position - track.stand) / Math.max(0.001, track.ready - track.stand))
    : smooth(1 + (i + f - track.firstMove) / (0.75 * fps));
  const pack = track.packEnd == null ? 0 :
    clamp((position - track.prepare) / Math.max(0.001, track.packEnd - track.prepare), 0, 1);
  const prepare = profile && Number.isFinite(track.prepare)
    ? track.packEnd != null ? smooth(1 + (position - track.stand) / (0.4 * fps))
      : smooth((position - track.prepare) / Math.max(0.001, track.stand - track.prepare))
    : 0;
  const bag = track.bagStart == null ? 0 :
    clamp((position - track.bagStart) / (track.bagEnd - track.bagStart), 0, 1);
  const turn = smooth(bag / 0.24) * smooth((1 - bag) / 0.23);
  const heading = mix(track.heading[i], track.heading[j], f) * stand;
  const activity = mix(speed, track.speed[j], f);
  return {
    profile, steps: track.steps, prepare, seconds: position / fps, aisleSide: track.aisleSide ?? 0,
    id: track.id, scale: track.scale, radius: a[3],
    x: mix(a[1], b[1], f), z: mix(a[2], b[2], f),
    pack, bag, turn,
    yaw: mix(heading, -(track.aisleSide ?? 0) * Math.PI / 2, turn),
    stand, speed, walking: smooth(activity / 1.5),
    phase: mix(track.phase[i], track.phase[j], f),
    stride: stride(activity, track.strideScale),
  };
}
