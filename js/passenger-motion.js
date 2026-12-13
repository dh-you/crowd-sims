// The airplane exporter advances physics by 0.05 s per step, but plays
// 60 steps per second. Playback rate must never change measured speeds.
const AIRPLANE_STEP = 0.05;
export const mix = (a, b, t) => a + (b - a) * t;
export const clamp = (x, low, high) => Math.max(low, Math.min(high, x));

function smooth(x) {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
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
  track.scale = 0.94 + ((track.id * 0.754878) % 1) * 0.12;
  for (let i = 0; i < length - 1; i++) {
    const [, x, z] = points[i];
    const [, nx, nz] = points[i + 1];
    const distance = Math.hypot(nx - x, nz - z);
    const speed = distance / dt;
    if (speed > 0.05 && track.firstMove === Infinity) track.firstMove = i;
    track.speed[i] = speed;
    track.phase[i + 1] = track.phase[i] + distance / stride(speed, track.scale);
  }
  // Face the tangent through a turn, retaining the last heading at a stop.
  let yaw = 0;
  for (let i = 0; i < length; i++) {
    const a = points[Math.max(0, i - 2)];
    const b = points[Math.min(length - 1, i + 2)];
    const dx = b[1] - a[1], dz = b[2] - a[2];
    if (Math.hypot(dx, dz) > 0.015) {
      const delta = Math.atan2(dx, dz) - yaw;
      yaw += Math.atan2(Math.sin(delta), Math.cos(delta));
    }
    track.heading[i] = yaw;
  }
  if (Number.isFinite(track.firstMove)) {
    track.heading.fill(track.heading[track.firstMove], 0, track.firstMove);
  }
}

function stride(speed, scale) {
  return scale * (5.5 + Math.min(7, speed) * 1.24);
}

// Index by ID, not position in a frame. Exited passengers leave the array.
// Precompute phase and camera targets so a seek and normal playback agree.
export function buildMotion(replay) {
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
    prepare(track, dt);
    track.speed.forEach((speed, i) => {
      if (speed < 0.05) return;
      sum[i + track.start] += track.points[i][2];
      weights[i + track.start]++;
    });
  }
  // A centered time window keeps the close-up steady when someone exits.
  const focus = new Float32Array(sum.length);
  const window = Math.ceil(2.5 * replay.fps);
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
  const stand = smooth(1 + (i + f - track.firstMove) / (0.75 * fps));
  const activity = mix(speed, track.speed[j], f);
  return {
    id: track.id, scale: track.scale, radius: a[3],
    x: mix(a[1], b[1], f), z: mix(a[2], b[2], f),
    yaw: mix(track.heading[i], track.heading[j], f) * stand,
    stand, speed, walking: smooth(activity / 1.5),
    phase: mix(track.phase[i], track.phase[j], f),
    stride: stride(activity, track.scale),
  };
}
