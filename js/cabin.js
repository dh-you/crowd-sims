import * as THREE from "./vendor/three/three.module.min.js";
import { clamp, mix, samplePassenger } from "./passenger-motion.js?v=6";
import { drawPassenger, outfit } from "./passengers.js?v=6";

// A handful of instanced draws for the entire crowd, including the widebody.
// Positions and dimensions passed to these helpers are in simulator units.
class Parts {
  constructor(scene, count, geometries, material) {
    this.base = new THREE.Matrix4();
    this.torso = new THREE.Matrix4();
    this.local = new THREE.Object3D();
    this.matrix = new THREE.Matrix4();
    this.color = new THREE.Color();
    this.up = new THREE.Vector3(0, 1, 0);
    this.direction = new THREE.Vector3();
    this.batches = geometries.map(([shape, capacity]) => {
      const batch = new THREE.InstancedMesh(shape, material, count * capacity);
      batch.frustumCulled = false;
      scene.add(batch);
      return batch;
    });
    this.reset();
  }

  reset() {
    for (const batch of this.batches) batch.count = 0;
    this.base.identity();
  }

  origin(x, y, z, angle = 0, scale = 1, width = scale) {
    this.base.makeRotationY(angle).scale(this.direction.set(width, scale, scale)).setPosition(x, y, z);
  }

  // Descend from the hips to the shoulders and then to the head. Each
  // passenger starts with a fresh origin, and the batches remain shared.
  pivot(x, y, z, pitch, yaw, roll, width = 1) {
    this.local.position.set(x, y, z);
    this.local.rotation.set(pitch, yaw, roll, "YXZ");
    this.local.scale.set(width, 1, 1);
    this.local.updateMatrix();
    this.base.multiply(this.local.matrix);
  }

  // A rigid prop has its own local rotation underneath the torso.
  prop(x, y, z, pitch, yaw, roll) {
    this.torso.copy(this.base);
    this.pivot(x, y, z, pitch, yaw, roll);
  }

  endProp() {
    this.base.copy(this.torso);
  }

  add(index, color, x, y, z, w, h, d) {
    const batch = this.batches[index];
    this.local.position.set(x, y, z);
    this.local.scale.set(w, h, d);
    this.local.updateMatrix();
    batch.setMatrixAt(batch.count, this.matrix.multiplyMatrices(this.base, this.local.matrix));
    batch.setColorAt(batch.count, this.color.setHex(color));
    batch.count++;
  }

  box(color, x, y, z, w, h, d) {
    this.local.quaternion.identity();
    this.add(0, color, x, y, z, w, h, d);
  }

  ball(color, x, y, z, w, h, d) {
    this.local.quaternion.identity();
    this.add(1, color, x, y, z, w, h, d);
  }

  bone(color, x, y, z, ex, ey, ez, w, d = w) {
    const dir = this.direction.set(ex - x, ey - y, ez - z);
    const length = dir.length();
    this.local.quaternion.setFromUnitVectors(this.up, dir.normalize());
    this.add(2, color, (x + ex) / 2, (y + ey) / 2, (z + ez) / 2, w, length, d);
  }

  finish() {
    for (const batch of this.batches) {
      batch.instanceMatrix.needsUpdate = true;
      if (batch.instanceColor) batch.instanceColor.needsUpdate = true;
    }
  }
}

function roundedBox() {
  const box = new THREE.BoxGeometry(1, 1, 1, 3, 3, 3);
  const p = box.attributes.position;
  const n = box.attributes.normal;
  const v = new THREE.Vector3(), core = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    // Keep a flat face between the rounded edges.
    v.set(...v.toArray().map(c => Math.abs(c) < 0.4 ? Math.sign(c) * 0.385 : c));
    core.copy(v).clampScalar(-0.385, 0.385);
    v.sub(core).normalize();
    n.setXYZ(i, v.x, v.y, v.z);
    v.multiplyScalar(0.115).add(core);
    p.setXYZ(i, v.x, v.y, v.z);
  }
  return box;
}

function buildCabin(mesh, shell, shadows, replay) {
  const cx = replay.width / 2;
  const [left, middle, right] = replay.layout.split("x").map(Number);
  const aisles = right ? [cx - 30, cx + 30] : [cx];
  const xs = [];
  const seats = (aisle, side, count) => {
    for (let i = 1; i <= count; i++) xs.push(aisle + side * i * 12);
  };
  seats(aisles[0], -1, left);
  seats(aisles.at(-1), 1, right ?? middle);
  if (right) {
    seats(aisles[0], 1, middle / 2);
    seats(aisles[1], -1, middle / 2);
  }
  const walls = replay.walls;
  const minX = Math.min(...walls.map(w => w[0]));
  const maxX = Math.max(...walls.map(w => w[0] + w[2]));
  const width = maxX - minX;
  const start = Math.min(...walls.map(w => w[1]));
  const end = Math.max(...walls.map(w => w[1] + w[3]));
  const length = end - start;
  const center = (start + end) / 2;
  shell.box(0x637891, cx, -2.15, center, width, 3.2, length);
  shell.box(0xb3c7d6, cx, -0.63, center, width, 1.2, length);
  for (const x of aisles) {
    shell.box(0x586d85, x, 0, center, 14, 0.12, length);
    for (const side of [-1, 1]) {
      shell.box(0xe6c799, x + side * 6.65, 0.08, center, 0.34, 0.1, length);
    }
    // Exit threshold and inset chevrons.
    mesh.box(0x167665, x, 0.09, end - 4, 14, 0.1, 7);
    for (const side of [-1, 1]) {
      mesh.origin(x + side * 1.25, 0.17, end - 4, side * 0.57);
      mesh.box(0xffffff, 0, 0, 0, 3.5, 0.09, 0.72);
    }
    mesh.origin(0, 0, 0);
  }
  for (const [x, z, w, d] of walls) {
    const high = (x + w === maxX && d > w);
    const h = high ? 13 : 2.45;
    shell.box(0xe0e9ee, x + w / 2, h / 2, z + d / 2, w, h, d);
  }
  for (let row = 0; row < 17; row++) {
    const z = start + 11 + row * 15;
    mesh.box(0x96aebf, maxX - 4.1, 8.2, z, 0.62, 6.74, 5.31);
    mesh.box(0xe8fcff, maxX - 4.47, 8.2, z, 0.5, 5.62, 4.17);
    for (const x of xs) {
      // The walking line is just ahead of each cushion, at the exported z.
      shadows.box(0xffffff, x + 0.7, 0.12, z - 4.8, 17, 1, 13);
      mesh.box(0x5e7488, x, 1.7, z - 4.5, 6.7, 3.45, 4.5);
      mesh.box(0x365474, x, 3.44, z - 4.37, 9.26, 1.43, 6.26);
      mesh.box(0x294966, x, 6.37, z - 7.08, 9.3, 10.32, 1.72);
      mesh.box(0x496c91, x, 7.55, z - 6.2, 8.74, 7.55, 1.46);
      mesh.box(0x96b6ca, x, 10.58, z - 6.01, 6.9, 2.13, 1.81);
      for (const side of [-1, 1]) {
        mesh.box(0x263f5a, x + side * 4.62, 5.42, z - 4.52, 0.86, 1.04, 5.72);
      }
    }
  }
  mesh.finish();
  shell.finish();
  shadows.finish();
  return { width, start, end, length, center, cx };
}

function contactTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext("2d");
  const fade = ctx.createRadialGradient(32, 32, 4, 32, 32, 32);
  fade.addColorStop(0, "#11244399");
  fade.addColorStop(1, "#11244300");
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, 64, 64);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

export class Cabin {
  constructor(canvas, labels) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 1200);
    this.labels = labels;
    this.projection = new THREE.Vector3();
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xfffcf9, 0xc7d9f3, 1.84));
    const sun = new THREE.DirectionalLight(0xfff3dc, 2.12);
    sun.position.set(-110, 200, 98);
    this.scene.add(sun);
    const rim = new THREE.DirectionalLight(0xe3f5ff, 0.94);
    rim.position.set(100, 90, -80);
    this.scene.add(rim);

    const material = new THREE.MeshLambertMaterial();
    const box = roundedBox();
    this.shell = new Parts(this.scene, 1, [[new THREE.BoxGeometry(), 16]], material);
    this.interior = new Parts(this.scene, 1, [[box, 1500]], material);
    this.people = new Parts(this.scene, 170, [
      [box, 24], [new THREE.SphereGeometry(0.5, 12, 8), 32],
      [new THREE.CylinderGeometry(0.5, 0.425, 1, 10), 13],
    ], material);
    const plane = new THREE.PlaneGeometry().rotateX(-Math.PI / 2);
    const shadow = new THREE.MeshBasicMaterial({ map: contactTexture(), transparent: true, depthWrite: false });
    this.seatShadows = new Parts(this.scene, 170, [[plane, 1]], shadow);
    this.shadows = new Parts(this.scene, 170, [[plane, 1]], shadow);
    const circle = new THREE.RingGeometry(0.405, 0.5, 36).rotateX(-Math.PI / 2);
    this.rings = new Parts(this.scene, 170, [[circle, 1]], new THREE.MeshBasicMaterial());
  }

  load(replay, motion) {
    this.motion = motion;
    this.interior.reset();
    this.shell.reset();
    this.seatShadows.reset();
    this.bounds = buildCabin(this.interior, this.shell, this.seatShadows, replay);
    this.looks = new Map();
    this.tags = new Map();
    this.labels.replaceChildren();
    for (const id of motion.tracks.keys()) {
      this.looks.set(id, outfit(id));
      const tag = document.createElement("span");
      tag.hidden = true;
      this.tags.set(id, tag);
      this.labels.append(tag);
    }
  }

  // A fixed cabin overview and a closer camera centered on the moving group.
  positionCamera(index, fraction, close, focusId) {
    const { clientWidth: w, clientHeight: h } = this.renderer.domElement;
    if (!w || !h) return;
    if (this.w !== w || this.h !== h) {
      this.w = w;
      this.h = h;
      this.renderer.setSize(w, h, false);
    }
    const { cx, width, start, end, length, center } = this.bounds;
    const narrow = w < h;
    const watching = focusId != null && close;
    const angle = narrow ? -0.25 : watching ? -0.63 : close ? -1.04 : -1.24;
    const elevation = narrow ? 0.99 : watching ? 0.54 : close ? 0.68 : 0.81;
    const s = Math.abs(Math.sin(angle)), c = Math.cos(angle);
    const focus = this.motion.focus;
    const track = this.motion.tracks.get(focusId);
    const target = track?.points[index - track.start]?.[2] ?? mix(focus[index], focus[index + 1] ?? focus[index], fraction);
    const z = close ? clamp(target, start + 33, end - 33) : center;
    const fullWidth = width * c + length * s;
    const fullHeight = (width * s + length * c) * Math.sin(elevation) + 21 * Math.cos(elevation);
    const aspect = w / h;
    const closeSize = narrow ? (width + 8) / aspect : Math.max(74, (width + 54) / aspect);
    const size = close ? closeSize : Math.max(fullWidth / aspect, fullHeight) * 1.1;
    const camera = this.camera;
    camera.left = -size * aspect / 2;
    camera.right = -camera.left;
    camera.top = size / 2;
    camera.bottom = -camera.top;
    camera.position.set(cx - s * 400, 7 + 400 * Math.tan(elevation), z + c * 400);
    camera.lookAt(cx, 7, z);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
  }

  draw(frame, index, fraction, close, showSpeed, focusId = null) {
    this.positionCamera(index, fraction, close, focusId);
    this.people.reset();
    this.shadows.reset();
    this.rings.reset();
    for (const tag of this.tags.values()) {
      if (!tag.hidden) tag.hidden = true;
    }
    const placed = [];
    for (const [id] of frame) {
      const pose = samplePassenger(this.motion.tracks.get(id), index, fraction, this.motion.fps);
      drawPassenger(this.people, pose, this.looks.get(id));
      const { x, z, speed, radius, scale } = pose;
      this.shadows.box(0xffffff, x, 0.23, z, 9, 1, 7);
      if (id === focusId) {
        this.rings.box(0xffc658, x, 0.24, z, radius * 2.6, 1, radius * 2.6);
        // Above the lifted case, visible even when the floor is occluded.
        this.people.origin(x, 24 * scale, z, Math.atan2(this.camera.position.x - this.bounds.cx, this.camera.position.z - z));
        for (const side of [-1, 1]) {
          this.people.bone(0x334056, 0, 0, 0, side * 2.2, 2, 0, 1.62);
          this.people.bone(0xffc442, 0, 0, 0.52, side * 2.2, 2, 0.52, 1.33);
        }
      }
      if (!showSpeed || speed < 0.05 || id === focusId) continue;
      const value = speed.toFixed(1);
      const color = Number(value) < 3 ? 0x87deff : Number(value) < 5 ? 0x7cffcc : 0xffcf55;
      this.rings.box(color, x, 0.24, z, radius * 2, 1, radius * 2);
      const p = this.projection.set(x, 18.9 * scale, z).project(this.camera);
      const left = (p.x + 1) * this.w / 2;
      const top = (1 - p.y) * this.h / 2 - 4;
      if (left < 17 || left > this.w - 17 || top < 24 || top > this.h) continue;
      // Keep the ring when two labels would obscure one another.
      if (placed.some(([px, py]) => Math.abs(px - left) < 34 && Math.abs(py - top) < 25)) continue;
      placed.push([left, top]);
      const tag = this.tags.get(id);
      tag.hidden = false;
      tag.style.left = left + "px";
      tag.style.top = top + "px";
      tag.style.color = "#" + color.toString(16);
      tag.textContent = value;
    }
    this.shadows.finish();
    this.rings.finish();
    this.people.finish();
    this.renderer.render(this.scene, this.camera);
  }
}
