// Original articulated passenger models. Local +Z is forward, +Y is up.
import { mix, smooth } from "./passenger-motion.js?v=6";

const shirts = [0x167b83, 0xd65d45, 0x35539b, 0xe8a83e, 0x4696cd, 0x7755a1,
  0x34856a, 0x9d394f, 0xe28258, 0x305474, 0x638951, 0xcd6995];
const trousers = [0x242d41, 0x36526b, 0x484248, 0x34425d, 0x655e50];
const complexions = [0x925238, 0xb5704b, 0xf2b78a, 0x77432e, 0xe09a68, 0xffcca0];
const hairColors = [0x29212a, 0x663824, 0xb57b41, 0x34272a, 0x4d332b, 0x29212a, 0x8d8480];

export function outfit(id) {
  let seed = (id + 1) * 31337;
  function pick(palette) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return palette[Math.floor(seed / 4294967296 * palette.length)];
  }
  return {
    shirt: pick(shirts), pants: pick(trousers), skin: pick(complexions),
    hair: pick(hairColors), style: pick([0, 1, 2, 3, 4]), sleeves: pick([true, false]),
    shoes: pick([0xf5f2e9, 0x252637, 0x3e332f]),
    pack: pick([0x243e53, 0xa14123, 0x543763, 0x205249, 0x384267]),
    accessory: pick(["cap", "headphones", "glasses", "hood", "", "", ""]),
    lean: pick([-0.03, 0.09, 0.02, 0.18]), hands: pick([0, 1, 2]),
    lead: pick([-1, 1]),
    caseColor: pick([0xffae34, 0x009a97, 0xd34a35, 0x5085c9, 0xcd5383]),
  };
}

// On the supporting side the ankle stays above a fixed point on the floor.
// The other leg swings between its last and next plants. At a stop, both
// feet settle side by side instead of freezing partway through a stride.
function foot(pose, side, lead) {
  const t = pose.phase * 2, i = Math.round(t);
  const target = pose.steps[i];
  const width = pose.profile.width, lateral = 0.98 * side * width;
  if (!target || (target.rest && t === i)) return { x: 0.98 * side, z: 0, lift: 0 };
  const planted = (i % 2 === 0 ? lead : -lead) === side;
  const from = planted || (target.rest && t >= i) ? target : pose.steps[i - 1];
  const to = planted || (target.rest && t <= i) ? target : pose.steps[i + 1];
  const progress = planted ? 0 : target.rest ? (t < i ? 1 : 0) + 2 * (t - i) : t - i + 0.5;
  const f = progress * progress * (3 - 2 * progress);
  const dx = mix(from.x + Math.cos(from.yaw) * lateral, to.x + Math.cos(to.yaw) * lateral, f) - pose.x;
  const dz = mix(from.z - Math.sin(from.yaw) * lateral, to.z - Math.sin(to.yaw) * lateral, f) - pose.z;
  const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
  return {
    x: (c * dx - s * dz) / width,
    z: (s * dx + c * dz) / pose.scale,
    lift: Math.sin(Math.PI * progress) * Math.min(1.15, pose.stride / 11) * pose.walking,
  };
}

// Equal-length thigh and shin. Solve the forward-bending knee for a target
// ankle so the supporting foot stays grounded even as the hip bobs.
function leg(mesh, pose, look, side, hip, sway, step) {
  const { phase, walking, stride, stand, scale } = pose;
  const p = (phase + (side > 0 ? 0.5 : 0)) % 1;
  const swing = Math.max(0, 2 * p - 1);
  const x = side * 0.98;
  const ankleX = step?.x ?? x;
  const travel = stride / scale * walking;
  // The foot travels backward at body speed during stance, then recovers.
  const offset = p < 0.5 ? 0.25 - p : (0.5 - Math.cos(Math.PI * swing) * 0.5) * 0.5 - 0.25;
  const ankleZ = mix(1.65, step?.z ?? offset * travel, stand);
  const ankleY = 0.82 + (step?.lift ?? Math.sin(Math.PI * swing) * 1.36 * walking);
  const dy = hip.y - ankleY, dz = ankleZ - hip.z;
  const distance = Math.hypot(dy, dz);
  const offsetX = step ? x + sway - ankleX : 0;
  const bend = Math.sqrt(Math.max(0, 4.04 ** 2 - (distance ** 2 + offsetX ** 2) / 4)) / distance;
  const kneeX = ankleX + offsetX / 2;
  const kneeY = (ankleY + hip.y) / 2 + bend * dz;
  const kneeZ = (ankleZ + hip.z) / 2 + bend * dy;
  mesh.bone(look.pants, x + sway, hip.y, hip.z, kneeX, kneeY, kneeZ, 1.78);
  mesh.ball(look.pants, kneeX, kneeY, kneeZ, 1.55, 1.57, 1.56);
  mesh.bone(look.pants, kneeX, kneeY, kneeZ, ankleX, ankleY, ankleZ, 1.46);
  mesh.box(look.shoes, ankleX, ankleY - 0.24, ankleZ + 0.46, 1.52, 0.91, 2.68);
  mesh.box(0xebe9e1, ankleX, ankleY - 0.65, ankleZ + 0.46, 1.55, 0.32, 2.73);
}

function arm(mesh, look, side, topY, topZ, sway, swing, stand, rest = 0, reach = 0, grip = null) {
  const x = sway + side * 2.18;
  const z = topZ + 0.34 * swing;
  const angle = mix(0.19 + rest * 0.18, swing * 0.55 - 0.09, stand) - 0.4 * reach;
  let elbowY = topY - 2.92 * Math.cos(angle);
  let elbowZ = z + 2.92 * Math.sin(angle);
  const forearm = angle + mix(1.24 + 0.28 * rest, 0.33 + Math.abs(swing) * 0.13, stand) + 1.7 * reach;
  let handY = elbowY - 2.74 * Math.cos(forearm);
  let handZ = elbowZ + 2.74 * Math.sin(forearm);
  let handX = x * mix(0.54 - 0.24 * rest, 1.05, stand) - side * 0.62 * reach;
  let elbowX = x * 1.1;
  if (grip) {
    const { weight } = grip;
    handX = mix(handX, grip.x, weight);
    handY = mix(handY, grip.y, weight);
    handZ = mix(handZ, grip.z, weight);
    // Bend in the vertical plane with an outward elbow as the hands
    // change from supporting the case to gripping the top handle.
    const dx = handX - x, dy = handY - topY, dz = handZ - z;
    const span = Math.hypot(dy, dz);
    const bend = Math.sqrt(Math.max(0, 2.88 ** 2 - (span ** 2 + dx ** 2) / 4));
    elbowX = mix(elbowX, x + dx * 0.5 + side * 0.22 * bend, weight);
    elbowY = mix(elbowY, topY + dy * 0.5 - bend * dz / span, weight);
    elbowZ = mix(elbowZ, z + dz * 0.5 + bend * dy / span, weight);
  }
  mesh.ball(look.shirt, x, topY, z, 1.44, 1.52, 1.54);
  mesh.bone(look.shirt, x, topY, z, elbowX, elbowY, elbowZ, 1.45);
  const sleeve = look.sleeves ? look.shirt : look.skin;
  mesh.ball(sleeve, elbowX, elbowY, elbowZ, 1.2, 1.2, 1.2);
  mesh.bone(sleeve, elbowX, elbowY, elbowZ, handX, handY, handZ, 1.16);
  mesh.ball(look.skin, handX, handY - 0.21, handZ, 1.06, 1.51, 1.19);
}

function head(mesh, look, x, y, z, accessory) {
  const { skin, hair, style } = look;
  mesh.ball(skin, x, y - 1.79, z, 1.56, 2.3, 1.56);
  mesh.ball(skin, x, y, z, 3.43, 4.02, 3.55);
  for (const side of [-1, 1]) {
    mesh.ball(skin, x + side * 1.6, y - 0.15, z - 0.02, 0.54, 0.82, 0.58);
    mesh.ball(0x36272b, x + side * 0.64, y + 0.02, z + 1.64, 0.28, 0.38, 0.22);
  }
  mesh.ball(skin, x, y - 0.37, z + 1.69, 0.48, 0.57, 0.51);
  mesh.ball(hair, x, y + 1.1, z - 0.19, 3.65, style === 1 ? 3.05 : 2.39, 3.79);
  mesh.ball(hair, x, y + 0.24, z - 0.94, 3.44, 3.28, 2.07);
  if (style === 1 || style === 2) {
    mesh.ball(hair, x, y - 0.81, z - 1.12, 3.68, 4.56, 2.06);
  }
  if (style === 2 && accessory !== "cap") mesh.ball(hair, x, y + 2, z - 1.28, 2.2, 2.23, 2.32);
  if (style === 3) mesh.ball(hair, x - 0.6, y + 1.25, z + 0.83, 2.58, 1.74, 2.11);
  if (accessory === "cap") {
    mesh.ball(look.pack, 0, 1.58, 0, 4.01, 2.66, 4.3);
    mesh.ball(look.pack, 0, 1.01, 1.56, 3.86, 0.27, 3.1);
    mesh.box(0xf1ede4, 0, 1.67, 2.12, 0.96, 0.51, 0.13);
  } else if (accessory === "headphones") {
    mesh.ball(0x25293b, 0, 1.2, 0, 4.14, 3.15, 0.71);
    for (const side of [-1, 1]) {
      mesh.ball(0x222436, 1.91 * side, 0.15, 0, 1.03, 1.88, 1.66);
      mesh.ball(0xd4dddc, 2.21 * side, 0.15, 0, 0.55, 1.37, 1.28);
    }
  } else if (accessory === "glasses") {
    mesh.box(0x37303d, 0, 0.16, 1.79, 2.65, 0.13, 0.22);
    for (const side of [-1, 1]) {
      mesh.box(0x37303d, 1.39 * side, 0.13, 1.1, 0.14, 0.14, 1.48);
      mesh.ball(0x3f4858, 0.72 * side, -0.07, 1.74, 1.24, 1.06, 0.34);
    }
  }
}

function backpack(mesh, look) {
  mesh.box(look.pack, 0, 2.51, -2.12, 4, 5.23, 1.86);
  mesh.box(0x262e41, 0, 1.6, -3.06, 3.45, 2.45, 1.21);
  mesh.box(0xe4b36b, 0, 2.31, -3.68, 2.89, 0.15, 0.11);
  for (const side of [-1, 1]) {
    mesh.bone(look.pack, side * 1.6, 5.07, -1.75, side * 1.36, 5.11, 0.92, 0.53);
    mesh.bone(look.pack, side * 1.36, 5.11, 0.92, side * 1.57, 0.75, 1.07, 0.51);
  }
}

// Retrieve the case from the seat side, lower it with both hands, then
// rotate the handle into one hand as the passenger turns down the aisle.
function belongings(mesh, pose, look, packing, swing) {
  const { pack, bag } = pose;
  if (packing > 0) {
    const zip = Math.sin(pack * 3 * Math.PI);
    const y = 1.99 + packing * 0.62;
    mesh.box(look.pack, 0, y, 3.45, 3.91, 1.83 * packing, 2.48);
    mesh.box(0xe8e4dc, 0, y + 0.89 * packing, 3.45, 3.73, 0.12 * packing, 0.23);
    mesh.box(0xfab042, 1.36 * zip, y + 0.99 * packing, 3.45, 0.47, 0.18 * packing, 0.49);
    return side => ({
      x: side === look.lead ? zip * 1.36 : side * 1.83,
      y: y + (side === look.lead ? 1.1 : 0.6), z: 3.43, weight: packing,
    });
  }
  if (bag <= 0.1) return null;
  const reach = smooth((bag - 0.1) / 0.19);
  const lower = smooth((bag - 0.37) / 0.29);
  const carry = smooth((bag - 0.64) / 0.29);
  const hand = -pose.aisleSide;
  const x = hand * 3.98 * Math.sin(Math.PI * carry / 2);
  const y = mix(11.02, 1.91, lower) - carry * 5.17;
  const z = mix(5.45, 3.42, reach) + 0.6 * lower + 1.11 * Math.sin(lower * Math.PI)
    - 3.72 * (1 - Math.cos(Math.PI * carry / 2)) + swing * hand * 0.53;
  // Reveal the luggage at the overhead opening, then keep it visible
  // for the entire walk. All timing comes from replay events.
  const reveal = smooth((bag - 0.18) / 0.11);
  if (reveal > 0) {
    const h = 3.14 * reveal;
    mesh.prop(x, y + (3.14 - h) / 2, z, 0.15 * Math.sin(lower * Math.PI), hand * carry * Math.PI / 2, -hand * 0.09 * carry);
    mesh.box(look.caseColor, 0, 0, 0, 5.47, h, 2.84);
    for (const side of [-1, 1]) {
      mesh.box(0x262c44, side * 1.66, 0, 0, 0.37, h + 0.08 * reveal, 2.95);
      mesh.box(0x262c44, side * 0.87, h / 2 + 0.38 * reveal, 0, 0.25, 0.82 * reveal, 0.35);
      mesh.ball(0x30364d, side * 2.08, -h / 2, 0, 0.55, 0.55 * reveal, 1.84);
    }
    mesh.box(0x262c44, 0, h / 2 + 0.79 * reveal, 0, 1.95, 0.33 * reveal, 0.42);
    mesh.box(0xfff1c6, 1.08, 0.47 * reveal, 1.45, 0.53, 1.03 * reveal, 0.12);
    mesh.endProp();
  }
  return side => ({
    x: mix(side * 2.43, x, carry),
    y: mix(9.31, 2.09, lower) - 2.71 * carry,
    z: mix(2.91 + 0.62 * lower, z, carry),
    weight: reach * (side === hand ? 1 : smooth((0.74 - bag) / 0.1)),
  });
}

function individual(mesh, pose, look) {
  const { x, z, yaw, scale, stand, walking, prepare, seconds, profile } = pose;
  const cycle = pose.phase * Math.PI * 2;
  const rise = Math.sin(stand * Math.PI);
  // Use replay time and a per-person phase for posture changes and glances.
  // No wall clock or random draws here, so a paused seek is reproducible.
  const idle = seconds * (0.71 + 0.07 * (pose.id % 7)) + pose.id * 4.361;
  const packing = smooth(pose.pack / 0.21) * smooth((1 - pose.pack) / 0.21);
  const shift = (1 - walking) * Math.sin(idle) * (1 - pose.turn) * (1 - packing);
  const glance = (1 - walking) * Math.pow(Math.sin(idle * 0.58), 5) * (1 - pose.turn) * (1 - packing);
  const seated = (1 - stand) * (1 - prepare);
  const sway = 0.26 * look.lead * Math.cos(cycle) * walking + shift * 0.32 * stand;
  const hip = {
    z: -3.05 * (1 - stand) / scale,
    y: mix(5.03 / scale, 8.07 + 0.21 * Math.cos(cycle * 2) * walking, stand),
  };
  const feet = [-1, 1].map(side => foot(pose, side, look.lead));
  if (pose.turn > 0 && pose.turn < 1) {
    const pivot = pose.aisleSide * (pose.bag < 0.5 ? 1 : -1);
    feet[pivot < 0 ? 0 : 1].lift += 0.72 * Math.sin(Math.PI * pose.turn);
  }
  // Bend slightly into long steps and outside turns, keeping each leg
  // within the reach of its two segments rather than stretching the shin.
  for (const [i, step] of feet.entries()) {
    const dx = (i ? 0.98 : -0.98) + sway - step.x;
    const dz = mix(1.65, step.z, stand) - hip.z;
    const reach = Math.sqrt(Math.max(0, 8.08 ** 2 - dx * dx - dz * dz));
    hip.y = Math.min(hip.y, 0.82 + step.lift + reach);
  }
  mesh.origin(x, 0, z, yaw, scale, profile.width);
  mesh.ball(look.pants, sway, hip.y, hip.z, 4.04, 2.18, 2.97);
  leg(mesh, pose, look, -1, hip, sway, feet[0]);
  leg(mesh, pose, look, 1, hip, sway, feet[1]);

  const pitch = mix(look.lean + 0.13 * walking + 0.38 * rise + 0.21 * prepare * (1 - stand)
    + (profile.backpack ? 0.09 : 0) + 0.035 * Math.cos(idle * 2.15)
    + packing * (0.27 + 0.09 * Math.sin(3 * Math.PI * pose.pack)), 0.04, pose.turn);
  const swing = Math.sin(cycle) * walking * look.lead;
  mesh.pivot(sway, hip.y, hip.z, pitch, -0.14 * swing + 0.16 * glance, 0.085 * shift);
  mesh.bone(look.shirt, 0, 4.33, 0, 0, 0.23, 0, 4.43, 3.04);
  mesh.ball(look.shirt, 0, 4.33, 0, 4.54, 2.18, 3.12);
  if (profile.backpack) backpack(mesh, look);
  else if (look.accessory === "hood") mesh.ball(look.shirt, 0, 4.52, -1.21, 4.54, 2, 2.38);
  const rest = (look.hands - 1) * seated;
  const grip = belongings(mesh, pose, look, packing, swing);
  for (const side of [-1, 1]) {
    const reach = profile.backpack && side === look.lead ? rise : 0;
    arm(mesh, look, side, 4.33, 0, 0, side * swing * profile.armSwing, stand, rest, reach, grip?.(side));
  }
  const gaze = 0.53 * glance + (1 - stand) * prepare * pose.aisleSide * 0.39;
  const nod = 0.15 * rest + Math.sin(idle * 1.31) * 0.062 - 0.52 * pitch + 0.42 * packing
    + pose.turn * mix(-0.85, 0.43, smooth((pose.bag - 0.36) / 0.3));
  const lookUp = pose.turn * smooth((0.57 - pose.bag) / 0.18);
  mesh.pivot(0, 7.59, 0.17 - 0.43 * lookUp, nod, gaze, -0.06 * shift, scale / profile.width);
  head(mesh, look, 0, 0, 0, look.accessory);
}

export function drawPassenger(mesh, pose, look) {
  if (pose.profile) return individual(mesh, pose, look);
  const { x, z, scale, yaw, phase, stand, walking } = pose;
  const cycle = phase * Math.PI * 2;
  const sway = Math.sin(cycle) * 0.22 * walking;
  const rise = Math.sin(Math.PI * stand);
  const hip = {
    z: -3.05 * (1 - stand),
    y: mix(4.85, 8.03 - 0.24 * Math.cos(cycle * 2) * walking, stand),
  };
  const lean = 1.58 * rise + 0.37 * walking;
  const topY = hip.y + 4.33 - rise * 0.58;
  const topZ = hip.z + lean;
  mesh.origin(x, 0, z, yaw, scale);
  mesh.ball(look.pants, sway, hip.y, hip.z, 4.04, 2.18, 2.97);
  mesh.bone(look.shirt, sway, topY, topZ, sway, hip.y + 0.23, hip.z, 4.43, 3.04);
  mesh.ball(look.shirt, sway, topY, topZ, 4.54, 2.18, 3.12);
  for (const side of [-1, 1]) {
    leg(mesh, pose, look, side, hip, sway);
    arm(mesh, look, side, topY, topZ, sway, side * Math.cos(cycle) * walking, stand);
  }
  head(mesh, look, sway, topY + 3.26, topZ + 0.14 + lean * 0.45);
}
