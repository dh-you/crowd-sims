// Original articulated passenger models. Local +Z is forward, +Y is up.
import { mix } from "./passenger-motion.js";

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
  };
}

// Equal-length thigh and shin. Solve the forward-bending knee for a target
// ankle so the supporting foot stays grounded even as the hip bobs.
function leg(mesh, pose, look, side, hip, sway) {
  const { phase, walking, stride, stand, scale } = pose;
  const p = (phase + (side > 0 ? 0.5 : 0)) % 1;
  const swing = Math.max(0, 2 * p - 1);
  const x = side * 0.98;
  const travel = stride / scale * walking;
  // The foot travels backward at body speed during stance, then recovers.
  const offset = p < 0.5 ? 0.25 - p : (0.5 - Math.cos(Math.PI * swing) * 0.5) * 0.5 - 0.25;
  const ankleZ = mix(1.65, offset * travel, stand);
  const ankleY = 0.82 + Math.sin(Math.PI * swing) * 1.36 * walking;
  const dy = hip.y - ankleY, dz = ankleZ - hip.z;
  const distance = Math.hypot(dy, dz);
  const bend = Math.sqrt(Math.max(0, 4.04 ** 2 - distance ** 2 / 4)) / distance;
  const kneeY = (ankleY + hip.y) / 2 + bend * dz;
  const kneeZ = (ankleZ + hip.z) / 2 + bend * dy;
  mesh.bone(look.pants, x + sway, hip.y, hip.z, x, kneeY, kneeZ, 1.78);
  mesh.ball(look.pants, x, kneeY, kneeZ, 1.55, 1.57, 1.56);
  mesh.bone(look.pants, x, kneeY, kneeZ, x, ankleY, ankleZ, 1.46);
  mesh.box(look.shoes, x, ankleY - 0.24, ankleZ + 0.46, 1.52, 0.91, 2.68);
  mesh.box(0xebe9e1, x, ankleY - 0.65, ankleZ + 0.46, 1.55, 0.32, 2.73);
}

function arm(mesh, look, side, topY, topZ, sway, swing, stand) {
  const x = sway + side * 2.18;
  const z = topZ + 0.34 * swing;
  const angle = mix(0.19, swing * 0.55 - 0.09, stand);
  const elbowY = topY - 2.92 * Math.cos(angle);
  const elbowZ = z + 2.92 * Math.sin(angle);
  const forearm = angle + mix(1.24, 0.33 + Math.abs(swing) * 0.13, stand);
  const handY = elbowY - 2.74 * Math.cos(forearm);
  const handZ = elbowZ + 2.74 * Math.sin(forearm);
  const handX = x * mix(0.54, 1.05, stand);
  mesh.ball(look.shirt, x, topY, z, 1.44, 1.52, 1.54);
  mesh.bone(look.shirt, x, topY, z, x * 1.1, elbowY, elbowZ, 1.45);
  const sleeve = look.sleeves ? look.shirt : look.skin;
  mesh.ball(sleeve, x * 1.1, elbowY, elbowZ, 1.2, 1.2, 1.2);
  mesh.bone(sleeve, x * 1.1, elbowY, elbowZ, handX, handY, handZ, 1.16);
  mesh.ball(look.skin, handX, handY - 0.21, handZ, 1.06, 1.51, 1.19);
}

function head(mesh, look, x, y, z) {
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
  if (style === 2) mesh.ball(hair, x, y + 2, z - 1.28, 2.2, 2.23, 2.32);
  if (style === 3) mesh.ball(hair, x - 0.6, y + 1.25, z + 0.83, 2.58, 1.74, 2.11);
}

export function drawPassenger(mesh, pose, look) {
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
