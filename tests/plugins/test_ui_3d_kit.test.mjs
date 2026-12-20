import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const JS_ROOT = path.join(REPO_ROOT, "app", "ui", "js");
const EDITOR_ROOT = path.join(REPO_ROOT, "plugins", "lowpoly", "ui", "editor");

// Load the shared kit, then the Character editor viewer in page order.
const VIEWER_SCRIPTS = [
  "viewer/kit.js",
  "viewer/state.js",
  "viewer/stamps.js",
  "viewer/detail.js",
  "viewer/weights.js",
  "viewer/overlay.js",
  "viewer/light.js",
  "viewer/surface.js",
  "viewer/core.js",
  "viewer/mirror_center.js",
  "viewer/loader.js",
  "viewer/joints.js",
  "viewer/paint.js",
  "viewer/hidden_fill.js",
  "viewer/sculpt.js",
  "viewer/input.js",
  "viewer/knife.js",
  "viewer/history.js",
  "viewer/playback.js",
  "viewer/parts.js",
  "viewer/part_tool.js",
  "viewer/vertex_select.js",
  "viewer/api.js",
];

// ---- Lightweight Three.js + DOM stubs for deterministic headless testing ----

function createThreeStub() {
  class Vector2 {
    constructor(x = 0, y = 0) {
      this.x = x;
      this.y = y;
    }
    set(x, y) { this.x = x; this.y = y; return this; }
    copy(v) { this.x = v.x; this.y = v.y; return this; }
    clone() { return new Vector2(this.x, this.y); }
  }

  class Vector3 {
    constructor(x = 0, y = 0, z = 0) {
      this.x = x;
      this.y = y;
      this.z = z;
    }
    set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
    setScalar(s) { this.x = s; this.y = s; this.z = s; return this; }
    copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; }
    clone() { return new Vector3(this.x, this.y, this.z); }
    add(v) { this.x += v.x; this.y += v.y; this.z += v.z; return this; }
    sub(v) { this.x -= v.x; this.y -= v.y; this.z -= v.z; return this; }
    subVectors(a, b) { return this.set(a.x - b.x, a.y - b.y, a.z - b.z); }
    addScaledVector(v, s) { this.x += v.x * s; this.y += v.y * s; this.z += v.z * s; return this; }
    multiplyScalar(s) { this.x *= s; this.y *= s; this.z *= s; return this; }
    divideScalar(s) { return s ? this.multiplyScalar(1 / s) : this.set(0, 0, 0); }
    negate() { return this.multiplyScalar(-1); }
    dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z; }
    cross(v) { return this.crossVectors(this.clone(), v); }
    crossVectors(a, b) {
      const ax = a.x, ay = a.y, az = a.z;
      const bx = b.x, by = b.y, bz = b.z;
      this.x = ay * bz - az * by;
      this.y = az * bx - ax * bz;
      this.z = ax * by - ay * bx;
      return this;
    }
    lengthSq() { return this.x * this.x + this.y * this.y + this.z * this.z; }
    length() { return Math.sqrt(this.lengthSq()); }
    normalize() { return this.divideScalar(this.length() || 1); }
    distanceTo(v) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); }
    distanceToSquared(v) {
      const dx = this.x - v.x, dy = this.y - v.y, dz = this.z - v.z;
      return dx * dx + dy * dy + dz * dz;
    }
    min(v) { this.x = Math.min(this.x, v.x); this.y = Math.min(this.y, v.y); this.z = Math.min(this.z, v.z); return this; }
    max(v) { this.x = Math.max(this.x, v.x); this.y = Math.max(this.y, v.y); this.z = Math.max(this.z, v.z); return this; }
    fromArray(a, off = 0) { this.x = a[off] || 0; this.y = a[off + 1] || 0; this.z = a[off + 2] || 0; return this; }
    fromBufferAttribute(attr, idx) {
      const b = idx * (attr.itemSize || 3);
      return this.set(attr.array[b] || 0, attr.array[b + 1] || 0, attr.array[b + 2] || 0);
    }
    toArray() { return [this.x, this.y, this.z]; }
    applyAxisAngle(axis, angle) {
      const q = new Quaternion().setFromAxisAngle(axis, angle);
      return this.applyQuaternion(q);
    }
    applyQuaternion(q) {
      const x = this.x, y = this.y, z = this.z;
      const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
      const ix = qw * x + qy * z - qz * y;
      const iy = qw * y + qz * x - qx * z;
      const iz = qw * z + qx * y - qy * x;
      const iw = -qx * x - qy * y - qz * z;
      this.x = ix * qw + iw * -qx + iy * -qz - iz * -qy;
      this.y = iy * qw + iw * -qy + iz * -qx - ix * -qz;
      this.z = iz * qw + iw * -qz + ix * -qy - iy * -qx;
      return this;
    }
    applyMatrix4(m) {
      const e = m.elements;
      const x = this.x, y = this.y, z = this.z;
      const w = 1 / (e[3] * x + e[7] * y + e[11] * z + e[15] || 1);
      this.x = (e[0] * x + e[4] * y + e[8] * z + e[12]) * w;
      this.y = (e[1] * x + e[5] * y + e[9] * z + e[13]) * w;
      this.z = (e[2] * x + e[6] * y + e[10] * z + e[14]) * w;
      return this;
    }
    transformDirection(m) {
      const e = m.elements;
      const x = this.x, y = this.y, z = this.z;
      this.x = e[0] * x + e[4] * y + e[8] * z;
      this.y = e[1] * x + e[5] * y + e[9] * z;
      this.z = e[2] * x + e[6] * y + e[10] * z;
      return this.normalize();
    }
    setFromMatrixPosition(m) {
      const e = m.elements;
      return this.set(e[12], e[13], e[14]);
    }
    setFromSpherical(s) {
      const sinPhiRadius = Math.sin(s.phi) * s.radius;
      this.x = sinPhiRadius * Math.sin(s.theta);
      this.y = Math.cos(s.phi) * s.radius;
      this.z = sinPhiRadius * Math.cos(s.theta);
      return this;
    }
    project() { return this; }
  }

  class Vector4 {
    constructor(x = 0, y = 0, z = 0, w = 0) {
      this.x = x; this.y = y; this.z = z; this.w = w;
    }
    set(x, y, z, w) { this.x = x; this.y = y; this.z = z; this.w = w; return this; }
    copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; this.w = v.w; return this; }
    clone() { return new Vector4(this.x, this.y, this.z, this.w); }
  }

  class Spherical {
    constructor(radius = 1, phi = 0, theta = 0) {
      this.radius = radius; this.phi = phi; this.theta = theta;
    }
    setFromVector3(v) {
      this.radius = v.length();
      if (this.radius === 0) { this.theta = 0; this.phi = 0; }
      else {
        this.theta = Math.atan2(v.x, v.z);
        this.phi = Math.acos(Math.max(-1, Math.min(1, v.y / this.radius)));
      }
      return this;
    }
  }

  class Quaternion {
    constructor(x = 0, y = 0, z = 0, w = 1) {
      this.x = x; this.y = y; this.z = z; this.w = w;
    }
    set(x, y, z, w) { this.x = x; this.y = y; this.z = z; this.w = w; return this; }
    copy(q) { this.x = q.x; this.y = q.y; this.z = q.z; this.w = q.w; return this; }
    clone() { return new Quaternion(this.x, this.y, this.z, this.w); }
    setFromAxisAngle(axis, angle) {
      const half = angle * 0.5;
      const s = Math.sin(half);
      this.x = axis.x * s;
      this.y = axis.y * s;
      this.z = axis.z * s;
      this.w = Math.cos(half);
      return this;
    }
    multiply(b) {
      const ax = this.x, ay = this.y, az = this.z, aw = this.w;
      const bx = b.x, by = b.y, bz = b.z, bw = b.w;
      this.x = ax * bw + aw * bx + ay * bz - az * by;
      this.y = ay * bw + aw * by + az * bx - ax * bz;
      this.z = az * bw + aw * bz + ax * by - ay * bx;
      this.w = aw * bw - ax * bx - ay * by - az * bz;
      return this;
    }
    invert() { this.x = -this.x; this.y = -this.y; this.z = -this.z; return this; }
  }

  class Euler {
    constructor(x = 0, y = 0, z = 0, order = "XYZ") {
      this.x = x; this.y = y; this.z = z; this.order = order;
    }
    set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
    copy(e) { this.x = e.x; this.y = e.y; this.z = e.z; return this; }
  }

  class Matrix3 {
    constructor() { this.elements = [1, 0, 0, 0, 1, 0, 0, 0, 1]; }
    getNormalMatrix() { return this; }
  }

  class Matrix4 {
    constructor() {
      this.elements = [
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
      ];
    }
    copy(m) { this.elements = m.elements.slice(); return this; }
    clone() { return new Matrix4().copy(this); }
    makeTranslation(x, y, z) {
      this.elements = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];
      return this;
    }
    compose(pos, q, scale) {
      const x = q.x, y = q.y, z = q.z, w = q.w;
      const x2 = x + x, y2 = y + y, z2 = z + z;
      const xx = x * x2, xy = x * y2, xz = x * z2;
      const yy = y * y2, yz = y * z2, zz = z * z2;
      const wx = w * x2, wy = w * y2, wz = w * z2;
      const sx = scale.x, sy = scale.y, sz = scale.z;
      const te = this.elements;
      te[0] = (1 - (yy + zz)) * sx;
      te[1] = (xy + wz) * sx;
      te[2] = (xz - wy) * sx;
      te[3] = 0;
      te[4] = (xy - wz) * sy;
      te[5] = (1 - (xx + zz)) * sy;
      te[6] = (yz + wx) * sy;
      te[7] = 0;
      te[8] = (xz + wy) * sz;
      te[9] = (yz - wx) * sz;
      te[10] = (1 - (xx + yy)) * sz;
      te[11] = 0;
      te[12] = pos.x;
      te[13] = pos.y;
      te[14] = pos.z;
      te[15] = 1;
      return this;
    }
    multiplyMatrices(a, b) {
      const ae = a.elements, be = b.elements, te = new Array(16);
      for (let col = 0; col < 4; col++) {
        for (let row = 0; row < 4; row++) {
          te[col * 4 + row] =
            ae[0 * 4 + row] * be[col * 4 + 0] +
            ae[1 * 4 + row] * be[col * 4 + 1] +
            ae[2 * 4 + row] * be[col * 4 + 2] +
            ae[3 * 4 + row] * be[col * 4 + 3];
        }
      }
      this.elements = te;
      return this;
    }
    invert() {
      // Exact inverse for rigid/uniform-scale TRS matrices (sufficient for stub hierarchy).
      const e = this.elements;
      const sx2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2] || 1;
      const sy2 = e[4] * e[4] + e[5] * e[5] + e[6] * e[6] || 1;
      const sz2 = e[8] * e[8] + e[9] * e[9] + e[10] * e[10] || 1;
      const inv = [
        e[0] / sx2, e[4] / sy2, e[8] / sz2, 0,
        e[1] / sx2, e[5] / sy2, e[9] / sz2, 0,
        e[2] / sx2, e[6] / sy2, e[10] / sz2, 0,
        0, 0, 0, 1,
      ];
      const tx = e[12], ty = e[13], tz = e[14];
      inv[12] = -(inv[0] * tx + inv[4] * ty + inv[8] * tz);
      inv[13] = -(inv[1] * tx + inv[5] * ty + inv[9] * tz);
      inv[14] = -(inv[2] * tx + inv[6] * ty + inv[10] * tz);
      this.elements = inv;
      return this;
    }
    getMaxScaleOnAxis() {
      const e = this.elements;
      return Math.max(
        Math.hypot(e[0], e[1], e[2]),
        Math.hypot(e[4], e[5], e[6]),
        Math.hypot(e[8], e[9], e[10])
      );
    }
  }

  class Plane {
    constructor(normal = new Vector3(0, 1, 0), constant = 0) {
      this.normal = normal.clone();
      this.constant = constant;
    }
    setFromNormalAndCoplanarPoint(normal, point) {
      this.normal.copy(normal);
      this.constant = -point.dot(this.normal);
      return this;
    }
  }

  class Ray {
    constructor(origin = new Vector3(), direction = new Vector3(0, 0, -1)) {
      this.origin = origin.clone();
      this.direction = direction.clone().normalize();
    }
    intersectPlane(plane, target) {
      const denom = plane.normal.dot(this.direction);
      if (Math.abs(denom) < 1e-8) return null;
      const t = -(this.origin.dot(plane.normal) + plane.constant) / denom;
      if (t < 0) return null;
      return target.copy(this.origin).addScaledVector(this.direction, t);
    }
  }

  class Raycaster {
    constructor() {
      this.ray = new Ray();
      this._stubHits = null;
    }
    setFromCamera(ndc, camera) {
      this.lastNdc = ndc.clone();
      this.lastCamera = camera;
      if (camera && camera.position) {
        this.ray.origin.copy(camera.position);
      }
      if (camera && typeof camera.getWorldDirection === "function") {
        camera.getWorldDirection(this.ray.direction);
      }
    }
    intersectObjects(objects, recursive = false) {
      if (typeof this._stubIntersect === "function") {
        return this._stubIntersect(objects, recursive, this.lastNdc, this.lastCamera);
      }
      if (Array.isArray(this._stubHits)) return this._stubHits.slice();
      return [];
    }
  }

  class Box3 {
    constructor(min = new Vector3(Infinity, Infinity, Infinity), max = new Vector3(-Infinity, -Infinity, -Infinity)) {
      this.min = min.clone();
      this.max = max.clone();
    }
    isEmpty() {
      return this.max.x < this.min.x || this.max.y < this.min.y || this.max.z < this.min.z;
    }
    expandByPoint(p) {
      this.min.min(p);
      this.max.max(p);
      return this;
    }
    expandByObject(obj) {
      if (!obj) return this;
      obj.traverse((n) => {
        if (n.isMesh) {
          const wp = new Vector3();
          n.getWorldPosition(wp);
          this.expandByPoint(new Vector3(wp.x - 0.5, wp.y, wp.z - 0.5));
          this.expandByPoint(new Vector3(wp.x + 0.5, wp.y + 1.6, wp.z + 0.5));
        }
      });
      return this;
    }
    setFromObject(obj) {
      this.min.set(Infinity, Infinity, Infinity);
      this.max.set(-Infinity, -Infinity, -Infinity);
      return this.expandByObject(obj);
    }
    getSize(out) {
      if (this.isEmpty()) return out.set(0, 0, 0);
      return out.set(this.max.x - this.min.x, this.max.y - this.min.y, this.max.z - this.min.z);
    }
    getCenter(out) {
      if (this.isEmpty()) return out.set(0, 0, 0);
      return out.set((this.min.x + this.max.x) * 0.5, (this.min.y + this.max.y) * 0.5, (this.min.z + this.max.z) * 0.5);
    }
    getBoundingSphere(out) {
      const c = this.getCenter(out.center);
      const sz = this.getSize(new Vector3());
      out.radius = sz.length() * 0.5;
      return out;
    }
  }

  class Sphere {
    constructor(center = new Vector3(), radius = 0) {
      this.center = center.clone();
      this.radius = radius;
    }
  }

  class Color {
    constructor(hex = 0xffffff) { this.hex = typeof hex === "number" ? hex : 0xffffff; this.r = 1; this.g = 1; this.b = 1; }
    setHex(h) { this.hex = h; return this; }
    setRGB(r, g, b) { this.r = r; this.g = g; this.b = b; return this; }
    clone() { const c = new Color(this.hex); c.r = this.r; c.g = this.g; c.b = this.b; return c; }
    copy(c) { this.hex = c.hex; this.r = c.r; this.g = c.g; this.b = c.b; return this; }
    convertSRGBToLinear() { return this; }
    getHexString() { return this.hex.toString(16).padStart(6, "0"); }
  }

  class BufferAttribute {
    constructor(array, itemSize) {
      this.array = array;
      this.itemSize = itemSize;
      this.count = Math.floor(array.length / itemSize);
      this.needsUpdate = false;
    }
  }

  class BufferGeometry {
    constructor() {
      this.attributes = {};
      this.index = null;
      this.disposed = false;
    }
    setAttribute(name, attr) { this.attributes[name] = attr; return this; }
    setIndex(idx) { this.index = idx; return this; }
    setFromPoints(pts) {
      const arr = new Float32Array(pts.length * 3);
      pts.forEach((p, i) => { arr[i * 3] = p.x; arr[i * 3 + 1] = p.y; arr[i * 3 + 2] = p.z; });
      this.setAttribute("position", new BufferAttribute(arr, 3));
      return this;
    }
    computeBoundingBox() {}
    computeBoundingSphere() {}
    dispose() { this.disposed = true; }
  }

  class BoxGeometry extends BufferGeometry { constructor(w = 1, h = 1, d = 1) { super(); this.params = { w, h, d }; } }
  class CylinderGeometry extends BufferGeometry { constructor(rt = 1, rb = 1, h = 1) { super(); this.params = { rt, rb, h }; } }
  class ConeGeometry extends BufferGeometry { constructor(r = 1, h = 1) { super(); this.params = { r, h }; } }
  class TorusGeometry extends BufferGeometry { constructor(r = 1, t = 0.1) { super(); this.params = { r, t }; } }
  class PlaneGeometry extends BufferGeometry { constructor(w = 1, h = 1) { super(); this.params = { w, h }; } }
  class SphereGeometry extends BufferGeometry { constructor(r = 1) { super(); this.params = { r }; } }

  class Material {
    constructor(opts = {}) {
      this.color = new Color(opts.color !== undefined ? opts.color : 0xffffff);
      this.transparent = !!opts.transparent;
      this.opacity = opts.opacity !== undefined ? opts.opacity : 1;
      this.visible = opts.visible !== undefined ? !!opts.visible : true;
      this.side = opts.side || 0;
      this.map = opts.map || null;
      this.wireframe = !!opts.wireframe;
      this.flatShading = !!opts.flatShading;
      this.skinning = !!opts.skinning;
      this.userData = {};
      this.needsUpdate = false;
      this.disposed = false;
    }
    clone() { return new Material({ color: this.color.hex, transparent: this.transparent, opacity: this.opacity, visible: this.visible }); }
    dispose() { this.disposed = true; }
  }
  class MeshBasicMaterial extends Material {}
  class MeshStandardMaterial extends Material {}
  class LineBasicMaterial extends Material {}
  class LineDashedMaterial extends Material {}

  class CanvasTexture {
    constructor(img) {
      this.image = img;
      this.repeat = new Vector2(1, 1);
      this.disposed = false;
    }
    dispose() { this.disposed = true; }
  }

  class Object3D {
    constructor() {
      this.name = "";
      this.children = [];
      this.parent = null;
      this.position = new Vector3();
      this.rotation = new Euler();
      this.quaternion = new Quaternion();
      this.scale = new Vector3(1, 1, 1);
      this.up = new Vector3(0, 1, 0);
      this.visible = true;
      this.userData = {};
      this.matrix = new Matrix4();
      this.matrixWorld = new Matrix4();
      this.renderOrder = 0;
      this.frustumCulled = true;
    }
    add(...objs) {
      for (const o of objs) {
        if (!o) continue;
        if (o.parent) o.parent.remove(o);
        o.parent = this;
        this.children.push(o);
      }
      return this;
    }
    remove(o) {
      const i = this.children.indexOf(o);
      if (i >= 0) {
        this.children.splice(i, 1);
        o.parent = null;
      }
      return this;
    }
    traverse(fn) {
      fn(this);
      for (const c of this.children.slice()) c.traverse(fn);
    }
    updateMatrixWorld() {
      this.matrix.compose(this.position, this.quaternion, this.scale);
      if (this.parent) {
        this.matrixWorld.multiplyMatrices(this.parent.matrixWorld, this.matrix);
      } else {
        this.matrixWorld.copy(this.matrix);
      }
      for (const c of this.children) c.updateMatrixWorld();
    }
    getWorldPosition(out) {
      this.updateMatrixWorld();
      return out.setFromMatrixPosition(this.matrixWorld);
    }
    getWorldQuaternion(out) {
      return out.copy(this.quaternion);
    }
    lookAt(target) {
      this._lastLookAt = target.clone();
    }
  }

  class Group extends Object3D {}
  class Scene extends Object3D { constructor() { super(); this.background = null; } }
  class Mesh extends Object3D {
    constructor(geometry = new BufferGeometry(), material = new MeshBasicMaterial()) {
      super();
      this.isMesh = true;
      this.geometry = geometry;
      this.material = material;
    }
  }
  class Line extends Object3D {
    constructor(geometry, material) { super(); this.geometry = geometry; this.material = material; }
  }
  class LineLoop extends Line {}
  class LineSegments extends Line {}
  class GridHelper extends Object3D {
    constructor() { super(); this.isHelper = true; this.material = new LineBasicMaterial(); }
  }
  class Bone extends Object3D { constructor() { super(); this.isBone = true; } }

  class Light extends Object3D { constructor(c, i) { super(); this.isLight = true; this.color = new Color(c); this.intensity = i; } }
  class AmbientLight extends Light {}
  class DirectionalLight extends Light {}

  class PerspectiveCamera extends Object3D {
    constructor(fov = 42, aspect = 1, near = 0.01, far = 500) {
      super();
      this.isPerspectiveCamera = true;
      this.fov = fov;
      this.aspect = aspect;
      this.near = near;
      this.far = far;
      this.projectionUpdates = 0;
    }
    updateProjectionMatrix() { this.projectionUpdates += 1; }
    clearViewOffset() {}
    getWorldDirection(out) {
      const tgt = this._lastLookAt || new Vector3(0, 0, 0);
      return out.subVectors(tgt, this.position).normalize();
    }
  }

  class OrthographicCamera extends Object3D {
    constructor(left = -1, right = 1, top = 1, bottom = -1, near = -100, far = 100) {
      super();
      this.isOrthographicCamera = true;
      this.left = left;
      this.right = right;
      this.top = top;
      this.bottom = bottom;
      this.near = near;
      this.far = far;
      this.zoom = 1;
      this.projectionUpdates = 0;
    }
    updateProjectionMatrix() { this.projectionUpdates += 1; }
    clearViewOffset() {}
    getWorldDirection(out) {
      const tgt = this._lastLookAt || new Vector3(0, 0, 0);
      return out.subVectors(tgt, this.position).normalize();
    }
  }

  class OrbitControls extends EventTarget {
    constructor(object, domElement) {
      super();
      this.object = object;
      this.domElement = domElement;
      this.target = new Vector3();
      this.enableDamping = false;
      this.dampingFactor = 0.08;
      this.enabled = true;
      this.updates = 0;
      this.disposed = false;
    }
    update() { this.updates += 1; }
    dispose() { this.disposed = true; }
  }

  class WebGLRenderTarget {
    constructor(width, height, opts = {}) {
      this.width = width;
      this.height = height;
      this.opts = opts;
      this.texture = { encoding: 0 };
      this.disposed = false;
    }
    dispose() { this.disposed = true; }
  }

  class WebGLRenderer {
    constructor() {
      this.domElement = createCanvasStub(320, 240);
      this._pixelRatio = 1;
      this._size = new Vector2(320, 240);
      this._renderTarget = null;
      this._viewport = new Vector4(0, 0, 320, 240);
      this._scissor = new Vector4(0, 0, 320, 240);
      this._scissorTest = false;
      this._clearColor = new Color(0x000000);
      this._clearAlpha = 0;
      this.autoClear = true;
      this.outputEncoding = 3001;
      this.capabilities = { getMaxAnisotropy: () => 4 };
      this.setSizeCalls = [];
      this.renderCalls = [];
      this.renderThrow = null;
      this.pixelFill = null;
      this.disposed = false;
    }
    setPixelRatio(pr) { this._pixelRatio = pr; }
    getPixelRatio() { return this._pixelRatio; }
    setSize(w, h) {
      this._size.set(w, h);
      this.domElement.width = Math.round(w * this._pixelRatio);
      this.domElement.height = Math.round(h * this._pixelRatio);
      this.setSizeCalls.push([w, h]);
    }
    getSize(out) { return out.copy(this._size); }
    setClearColor(color, alpha = 1) {
      this._clearColor = color instanceof Color ? color.clone() : new Color(color);
      this._clearAlpha = alpha;
    }
    getClearColor(out) { return out.copy(this._clearColor); }
    getClearAlpha() { return this._clearAlpha; }
    setRenderTarget(rt) { this._renderTarget = rt; }
    getRenderTarget() { return this._renderTarget; }
    setViewport(x, y, w, h) {
      if (x instanceof Vector4) this._viewport.copy(x);
      else this._viewport.set(x, y, w, h);
    }
    getViewport(out) { return out.copy(this._viewport); }
    setScissor(x, y, w, h) {
      if (x instanceof Vector4) this._scissor.copy(x);
      else this._scissor.set(x, y, w, h);
    }
    getScissor(out) { return out.copy(this._scissor); }
    setScissorTest(b) { this._scissorTest = !!b; }
    getScissorTest() { return this._scissorTest; }
    clear() {}
    render(scene, camera) {
      const snapshot = [];
      if (scene && Array.isArray(scene.children)) {
        for (const ch of scene.children) snapshot.push({ obj: ch, visible: ch.visible });
      }
      this.renderCalls.push({
        scene,
        camera,
        renderTarget: this._renderTarget,
        clearAlpha: this._clearAlpha,
        viewport: this._viewport.clone(),
        childVisibility: snapshot,
      });
      if (this.renderThrow) throw this.renderThrow;
    }
    readRenderTargetPixels(rt, x, y, w, h, buf) {
      if (typeof this.pixelFill === "function") {
        this.pixelFill(rt, w, h, buf);
        return;
      }
      // Encode row index y into R channel so tests can verify bottom-up -> top-down flip.
      for (let row = 0; row < h; row++) {
        for (let col = 0; col < w; col++) {
          const i = (row * w + col) * 4;
          buf[i] = row & 0xff;
          buf[i + 1] = col & 0xff;
          buf[i + 2] = 128;
          buf[i + 3] = 255;
        }
      }
    }
    dispose() { this.disposed = true; }
    forceContextLoss() {}
  }

  class Clock {
    constructor() { this.deltaCalls = 0; }
    getDelta() { this.deltaCalls += 1; return 0.016; }
  }

  class AnimationClip {
    constructor(name, duration = 1, tracks = []) {
      this.name = name;
      this.duration = duration;
      this.tracks = tracks;
    }
    static findByName(clips, name) {
      return (clips || []).find((c) => c.name === name) || null;
    }
  }

  class AnimationAction {
    constructor(clip) {
      this._clip = clip;
      this.time = 0;
      this.enabled = true;
      this.paused = false;
      this.clampWhenFinished = false;
      this._running = false;
    }
    getClip() { return this._clip; }
    reset() { this.time = 0; return this; }
    setLoop() { return this; }
    setEffectiveWeight() { return this; }
    stopFading() { return this; }
    stopWarping() { return this; }
    play() { this._running = true; return this; }
    stop() { this._running = false; return this; }
    isRunning() { return this._running; }
    crossFadeTo() { return this; }
  }

  class AnimationMixer {
    constructor(root) {
      this._root = root;
      this._actions = [];
      this.timeScale = 1;
    }
    getRoot() { return this._root; }
    clipAction(clip) {
      let a = this._actions.find((x) => x.getClip() === clip);
      if (!a) {
        a = new AnimationAction(clip);
        this._actions.push(a);
      }
      return a;
    }
    stopAllAction() { this._actions.forEach((a) => a.stop()); }
    uncacheRoot() {}
    update(dt) {
      this._actions.forEach((a) => {
        if (a.isRunning() && !a.paused) a.time += dt * this.timeScale;
      });
    }
  }

  class GLTFLoader {
    load(url, onLoad, _onProg, onErr) {
      const fn = GLTFLoader._stubLoad;
      if (typeof fn === "function") return fn(url, onLoad, onErr);
      onLoad({ scene: new Group(), animations: [] });
    }
    parse(buf, _path, onLoad, onErr) {
      const fn = GLTFLoader._stubParse;
      if (typeof fn === "function") return fn(buf, onLoad, onErr);
      const root = new Group();
      const mesh = new Mesh(new BoxGeometry(1, 1.6, 1), new MeshStandardMaterial());
      mesh.geometry.setAttribute("position", new BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
      root.add(mesh);
      onLoad({ scene: root, animations: [] });
    }
  }

  return {
    Vector2,
    Vector3,
    Vector4,
    Spherical,
    Quaternion,
    Euler,
    Matrix3,
    Matrix4,
    Plane,
    Ray,
    Raycaster,
    Box3,
    Sphere,
    Color,
    BufferAttribute,
    BufferGeometry,
    BoxGeometry,
    CylinderGeometry,
    ConeGeometry,
    TorusGeometry,
    PlaneGeometry,
    SphereGeometry,
    MeshBasicMaterial,
    MeshStandardMaterial,
    LineBasicMaterial,
    LineDashedMaterial,
    CanvasTexture,
    Object3D,
    Group,
    Scene,
    Mesh,
    Line,
    LineLoop,
    LineSegments,
    GridHelper,
    Bone,
    AmbientLight,
    DirectionalLight,
    PerspectiveCamera,
    OrthographicCamera,
    OrbitControls,
    WebGLRenderTarget,
    WebGLRenderer,
    Clock,
    AnimationClip,
    AnimationMixer,
    GLTFLoader,
    MathUtils: {
      degToRad: (d) => (d * Math.PI) / 180,
      radToDeg: (r) => (r * 180) / Math.PI,
    },
    sRGBEncoding: 3001,
    NearestFilter: 1003,
    LinearFilter: 1006,
    LinearMipmapLinearFilter: 1008,
    RGBAFormat: 1023,
    UnsignedByteType: 1009,
    RepeatWrapping: 1000,
    FrontSide: 0,
    BackSide: 1,
    DoubleSide: 2,
    LoopOnce: 2200,
    LoopRepeat: 2201,
    LoopPingPong: 2202,
    MOUSE: { ROTATE: 0, DOLLY: 1, PAN: 2 },
  };
}

function createEventTarget() {
  const listeners = new Map();
  return {
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn);
    },
    dispatchEvent(ev) {
      const set = listeners.get(ev.type);
      if (!set) return;
      for (const fn of Array.from(set)) fn(ev);
    },
    listenerCount(type) {
      return listeners.get(type)?.size || 0;
    },
  };
}

function createCanvasStub(w = 320, h = 240) {
  const et = createEventTarget();
  let lastImageData = null;
  let clearRectCount = 0;
  let drawImageCalls = [];
  const ctx2d = {
    imageSmoothingEnabled: true,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    fillRect() {},
    clearRect(x, y, cw, ch) { clearRectCount += 1; },
    createRadialGradient() { return { addColorStop() {} }; },
    createImageData(iw, ih) { return { width: iw, height: ih, data: new Uint8ClampedArray(iw * ih * 4) }; },
    putImageData(imgData) { lastImageData = imgData; },
    getImageData(x, y, iw, ih) { return { width: iw, height: ih, data: new Uint8ClampedArray(iw * ih * 4) }; },
    drawImage(src, dx, dy, dw, dh) {
      drawImageCalls.push({ src, dx, dy, dw, dh });
      if (src && src._ctx && src._ctx._lastImageData) {
        lastImageData = src._ctx._lastImageData;
      }
    },
    get _lastImageData() { return lastImageData; },
    get _clearRectCount() { return clearRectCount; },
    get _drawImageCalls() { return drawImageCalls; },
  };
  return {
    ...et,
    tagName: "CANVAS",
    width: w,
    height: h,
    clientWidth: w,
    clientHeight: h,
    style: {},
    dataset: {},
    parentNode: null,
    _rect: { left: 0, top: 0, width: w, height: h, right: w, bottom: h },
    getBoundingClientRect() { return this._rect; },
    getContext() { return ctx2d; },
    toDataURL() { return "data:image/png;base64,stub"; },
    _ctx: ctx2d,
  };
}

function createElementStub(tag = "DIV", width = 800, height = 600) {
  const et = createEventTarget();
  const classes = new Set();
  const children = [];
  const attrs = new Map();
  const el = {
    ...et,
    tagName: tag.toUpperCase(),
    clientWidth: width,
    clientHeight: height,
    isConnected: true,
    tabIndex: -1,
    style: {},
    dataset: {},
    children,
    setAttribute(k, v) { attrs.set(k, String(v)); },
    getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
    classList: {
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
      contains: (c) => classes.has(c),
      toggle: (c, on) => (on === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : on ? classes.add(c) : classes.delete(c)),
    },
    append(...nodes) {
      for (const n of nodes) el.appendChild(n);
    },
    appendChild(child) {
      child.parentNode = el;
      children.push(child);
      return child;
    },
    removeChild(child) {
      const i = children.indexOf(child);
      if (i >= 0) children.splice(i, 1);
      child.parentNode = null;
      return child;
    },
    contains(other) {
      return other === el || children.includes(other);
    },
    getBoundingClientRect() {
      return { left: 0, top: 0, width: el.clientWidth, height: el.clientHeight, right: el.clientWidth, bottom: el.clientHeight };
    },
  };
  return el;
}

function plain(v) {
  return JSON.parse(JSON.stringify(v));
}

function createSandbox({ loadViewer = true, loadStage3D = true, viewportW = 800, viewportH = 600 } = {}) {
  const THREE = createThreeStub();
  const viewportEl = createElementStub("div", viewportW, viewportH);
  const winTarget = createEventTarget();

  let rafSeq = 0;
  const rafQueue = new Map();
  const rafStats = { requested: 0, cancelled: 0 };

  const requestAnimationFrame = (cb) => {
    const id = ++rafSeq;
    rafStats.requested += 1;
    rafQueue.set(id, cb);
    return id;
  };
  const cancelAnimationFrame = (id) => {
    if (rafQueue.delete(id)) rafStats.cancelled += 1;
  };
  const flushRaf = (count = 1) => {
    for (let i = 0; i < count; i++) {
      const entries = Array.from(rafQueue.entries());
      rafQueue.clear();
      for (const [, cb] of entries) cb(performance.now());
    }
  };

  const doc = {
    documentElement: { dataset: {} },
    body: createElementStub("body", viewportW, viewportH),
    getElementById: (id) => (id === "viewport" ? viewportEl : null),
    createElement: (tag) => (String(tag).toLowerCase() === "canvas" ? createCanvasStub(64, 64) : createElementStub(tag, 320, 240)),
    createElementNS: (_ns, tag) => createElementStub(tag, 320, 240),
    querySelector: () => null,
    activeElement: null,
  };

  const sandbox = {
    THREE,
    document: doc,
    console,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Map,
    Set,
    WeakMap,
    Promise,
    Error,
    Uint8Array,
    Uint8ClampedArray,
    Uint16Array,
    Uint32Array,
    Int16Array,
    Int32Array,
    Float32Array,
    Float64Array,
    ArrayBuffer,
    JSON,
    RegExp,
    ImageData: class ImageData {
      constructor(data, w, h) { this.data = data; this.width = w; this.height = h; }
    },
    devicePixelRatio: 1,
    getComputedStyle: () => ({ position: "relative", getPropertyValue: () => "" }),
    requestAnimationFrame,
    cancelAnimationFrame,
    addEventListener: winTarget.addEventListener,
    removeEventListener: winTarget.removeEventListener,
    dispatchEvent: winTarget.dispatchEvent,
    setTimeout,
    clearTimeout,
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);

  const loadScript = (rel) => {
    const full = path.join(rel.startsWith("viewer/") && rel !== "viewer/kit.js" ? EDITOR_ROOT : JS_ROOT, rel);
    const code = fs.readFileSync(full, "utf8");
    vm.runInContext(code, ctx, { filename: full });
  };

  if (loadViewer) {
    for (const rel of VIEWER_SCRIPTS) loadScript(rel);
  } else {
    loadScript("viewer/kit.js");
  }
  if (loadStage3D) {
    loadScript("stage3d.js");
  }

  return { ctx, sandbox, THREE, viewportEl, rafQueue, rafStats, flushRaf };
}

// ============================================================================
// 1. LiteViewer lifecycle: resize 0x0 guard, suspend/resume, pub/sub .on()
// ============================================================================

test("Weight readout stays inside the view at every corner", () => {
  const pane = createElementStub();
  const label = createElementStub("DIV", 240, 20);
  const ctx = { uiState: { editTool: "weights" }, $: () => label, document: { querySelector: () => pane } };
  vm.runInNewContext(fs.readFileSync(path.join(EDITOR_ROOT, "weights.js"), "utf8"), ctx);
  for (const clientX of [0, pane.clientWidth]) {
    for (const clientY of [0, pane.clientHeight]) {
      ctx.showWeightCursor({ clientX, clientY, text: "Hand.L 0.99, Forearm.L 0.01" });
      const x = parseFloat(label.style.left);
      const y = parseFloat(label.style.top);
      assert.ok(!label.hidden && x >= 0 && x + label.clientWidth <= pane.clientWidth);
      assert.ok(y >= 0 && y + label.clientHeight <= pane.clientHeight);
    }
  }
});

test("Part preserves locked weights on both the target and the source", () => {
  const { ctx } = createSandbox({ loadStage3D: false });
  const assign = vm.runInContext("wpAssignIsland", ctx);
  const J = new Uint16Array([0, 1, 0, 0]);
  const W = new Float32Array([0.75, 0.25, 0, 0]);
  const model = { clusterMembersList: [[0]], wp: { J, W, bones: [{}, {}, {}], locked: new Set([1]) } };
  assert.equal(assign(model, [0], 1), false);
  assert.deepEqual([...W], [0.75, 0.25, 0, 0]);
  assert.equal(assign(model, [0], 2), true);
  assert.equal(assign(model, [0], 2), false);
  assert.deepEqual([...J], [2, 1, 0, 0]);
  assert.deepEqual([...W], [0.75, 0.25, 0, 0]);
});

test("LiteViewer.resize() no-ops cleanly on 0x0 container dimensions", () => {
  const { ctx, sandbox, viewportEl } = createSandbox({ loadViewer: true, loadStage3D: false });
  const LV = vm.runInContext("LiteViewer", sandbox);
  LV.init();

  const renderer = vm.runInContext("renderer", ctx);
  const persp = vm.runInContext("perspCamera", ctx);
  const ortho = vm.runInContext("orthoCamera", ctx);

  assert.equal(persp.aspect, 800 / 600);
  const prevSizeCount = renderer.setSizeCalls.length;
  const prevPerspUpdates = persp.projectionUpdates;
  const prevOrthoUpdates = ortho.projectionUpdates;

  // Collapse container to 0x0 (hidden tab / collapsed pane).
  viewportEl.clientWidth = 0;
  viewportEl.clientHeight = 0;
  assert.equal(LV.resize(), false);
  assert.equal(renderer.setSizeCalls.length, prevSizeCount);
  assert.equal(persp.projectionUpdates, prevPerspUpdates);
  assert.equal(ortho.projectionUpdates, prevOrthoUpdates);
  assert.ok(Number.isFinite(persp.aspect) && persp.aspect > 0);
  assert.ok(Number.isFinite(ortho.left) && ortho.left < 0);

  // Also guard half-collapsed dimensions (width > 0, height === 0).
  viewportEl.clientWidth = 640;
  viewportEl.clientHeight = 0;
  assert.equal(LV.resize(), false);
  assert.equal(renderer.setSizeCalls.length, prevSizeCount);

  // Restoring valid dimensions resizes and re-renders cleanly.
  viewportEl.clientWidth = 1024;
  viewportEl.clientHeight = 512;
  assert.equal(LV.resize(), true);
  assert.equal(persp.aspect, 2);
  assert.deepEqual(renderer.setSizeCalls.at(-1), [1024, 512]);
});

test("LiteViewer.suspend() and resume() pause/restart RAF idempotently, preserve state, and resize + render once", () => {
  const { ctx, sandbox, viewportEl, rafQueue, rafStats, flushRaf } = createSandbox({ loadViewer: true, loadStage3D: false });
  const LV = vm.runInContext("LiteViewer", sandbox);
  LV.init();

  const renderer = vm.runInContext("renderer", ctx);
  const camera = vm.runInContext("camera", ctx);
  assert.equal(LV.isSuspended(), false);
  assert.equal(rafQueue.size, 1);

  // Move camera to custom state so we can verify preservation across suspend/resume.
  LV.setCameraView(25, 135);
  const camPosBefore = camera.position.toArray();

  // First suspend cancels pending RAF.
  LV.suspend();
  assert.equal(LV.isSuspended(), true);
  assert.equal(rafQueue.size, 0);
  assert.equal(rafStats.cancelled, 1);

  // Second suspend is idempotent.
  LV.suspend();
  assert.equal(LV.isSuspended(), true);
  assert.equal(rafStats.cancelled, 1);

  const rendersWhileSuspended = renderer.renderCalls.length;
  flushRaf(3);
  assert.equal(renderer.renderCalls.length, rendersWhileSuspended);
  assert.deepEqual(camera.position.toArray(), camPosBefore);

  // Resize container while suspended -> resume triggers fresh resize() + single render + restarts RAF.
  viewportEl.clientWidth = 1280;
  viewportEl.clientHeight = 720;
  const reqBeforeResume = rafStats.requested;
  LV.resume();
  assert.equal(LV.isSuspended(), false);
  assert.deepEqual(renderer.setSizeCalls.at(-1), [1280, 720]);
  assert.equal(renderer.renderCalls.length, rendersWhileSuspended + 1);
  assert.equal(rafQueue.size, 1);
  assert.equal(rafStats.requested, reqBeforeResume + 1);
  assert.deepEqual(camera.position.toArray(), camPosBefore);

  // Second resume is idempotent (no duplicate render or stacked RAF).
  LV.resume();
  assert.equal(renderer.renderCalls.length, rendersWhileSuspended + 1);
  assert.equal(rafQueue.size, 1);

  // Suspend + resume WITHOUT container size change still triggers a single fresh render.
  LV.suspend();
  const rendersBeforeSameResume = renderer.renderCalls.length;
  LV.resume();
  assert.equal(renderer.renderCalls.length, rendersBeforeSameResume + 1);
  assert.equal(rafQueue.size, 1);
});

test("ViewKit is exposed on window.ViewKit in isolated 3D kit frame and syncOrtho/orbitStep work deterministically", () => {
  const { sandbox, THREE } = createSandbox({ loadViewer: false, loadStage3D: true });
  assert.ok(sandbox.ViewKit, "window.ViewKit must be exposed");
  const K = sandbox.ViewKit;

  // syncOrtho
  const persp = new THREE.PerspectiveCamera(60, 16 / 9, 0.01, 500);
  persp.position.set(0, 1, 5);
  const ortho = new THREE.OrthographicCamera();
  const controls = new THREE.OrbitControls(persp, null);
  controls.target.set(0, 1, 0);

  K.syncOrtho(ortho, persp, controls, 16 / 9);
  const expectedHalfH = 5 * Math.tan((60 * Math.PI) / 360);
  assert.ok(Math.abs(ortho.top - expectedHalfH) < 1e-6);
  assert.ok(Math.abs(ortho.bottom + expectedHalfH) < 1e-6);
  assert.ok(Math.abs(ortho.right - expectedHalfH * (16 / 9)) < 1e-6);
  assert.ok(Math.abs(ortho.left + expectedHalfH * (16 / 9)) < 1e-6);
  assert.equal(ortho.zoom, 1);
  assert.deepEqual(ortho.position.toArray(), [0, 1, 5]);
  assert.equal(ortho.projectionUpdates, 1);

  // orbitStep: deterministic yaw & pitch preserving orbit radius and clamping near poles
  persp.position.set(0, 1, 4);
  controls.target.set(0, 1, 0);
  assert.equal(K.orbitStep(controls, Math.PI / 2, 0), true);
  assert.ok(Math.abs(persp.position.x - 4) < 1e-6);
  assert.ok(Math.abs(persp.position.y - 1) < 1e-6);
  assert.ok(Math.abs(persp.position.z) < 1e-6);

  // Step pitch up by 30 deg -> y rises by 4 * sin(30deg) = 2, total radius remains 4
  assert.equal(K.orbitStep(controls, 0, Math.PI / 6), true);
  assert.ok(Math.abs(persp.position.y - 3) < 1e-6);
  assert.ok(Math.abs(persp.position.distanceTo(controls.target) - 4) < 1e-6);

  // Overshooting polar angle clamps cleanly without NaN or inversion
  assert.equal(K.orbitStep(controls, 0, Math.PI * 2), true);
  assert.ok(Number.isFinite(persp.position.x) && Number.isFinite(persp.position.y) && Number.isFinite(persp.position.z));
  assert.ok(persp.position.y > controls.target.y);
  assert.ok(Math.abs(persp.position.distanceTo(controls.target) - 4) < 1e-5);
});

test("ViewKit.bindCameraHotkeys handles 1/3/7/5/0/F/R, respects text inputs and defaultPrevented, and unbinds cleanly", () => {
  const { sandbox } = createSandbox({ loadViewer: false, loadStage3D: false });
  const K = sandbox.ViewKit;
  const target = createEventTarget();
  const log = [];

  const unbind = K.bindCameraHotkeys(target, {
    front: () => log.push("front"),
    back: () => log.push("back"),
    right: () => log.push("right"),
    left: () => log.push("left"),
    top: () => log.push("top"),
    bottom: () => log.push("bottom"),
    toggleOrtho: () => log.push("ortho"),
    camera: () => log.push("camera"),
    fit: () => log.push("fit"),
    reset: () => log.push("reset"),
  });

  const fire = (opts) => {
    let prevented = false;
    target.dispatchEvent({
      type: "keydown",
      key: "",
      code: "",
      ctrlKey: false,
      shiftKey: false,
      altKey: false,
      metaKey: false,
      defaultPrevented: false,
      target,
      preventDefault() { prevented = true; },
      ...opts,
    });
    return prevented;
  };

  assert.equal(fire({ key: "1", code: "Digit1" }), true);
  assert.equal(fire({ key: "1", code: "Digit1", ctrlKey: true }), true);
  assert.equal(fire({ key: "3", code: "Digit3" }), true);
  assert.equal(fire({ key: "3", code: "Numpad3", ctrlKey: true }), true);
  assert.equal(fire({ key: "7", code: "Numpad7" }), true);
  assert.equal(fire({ key: "7", code: "Digit7", shiftKey: true }), true);
  assert.equal(fire({ key: "5", code: "Digit5" }), true);
  assert.equal(fire({ key: "0", code: "Digit0" }), true);
  assert.equal(fire({ key: "f", code: "KeyF" }), true);
  assert.equal(fire({ key: "R", code: "KeyR" }), true);
  assert.deepEqual(log, ["front", "back", "right", "left", "top", "bottom", "ortho", "camera", "fit", "reset"]);

  // Respects text inputs & contentEditable
  assert.equal(fire({ key: "f", code: "KeyF", target: { tagName: "INPUT", type: "text" } }), false);
  assert.equal(fire({ key: "r", code: "KeyR", target: { tagName: "TEXTAREA" } }), false);
  assert.equal(fire({ key: "5", code: "Digit5", target: { tagName: "SELECT" } }), false);
  assert.equal(fire({ key: "1", code: "Digit1", target: { tagName: "DIV", isContentEditable: true } }), false);
  assert.equal(log.length, 10);

  // Respects defaultPrevented
  assert.equal(fire({ key: "f", code: "KeyF", defaultPrevented: true }), false);
  assert.equal(log.length, 10);

  // Unbinds cleanly
  unbind();
  unbind();
  assert.equal(target.listenerCount("keydown"), 0);
  assert.equal(fire({ key: "f", code: "KeyF" }), false);
  assert.equal(log.length, 10);
});

test("ViewKit.createGizmo supports translate, rotate, scale, raycast highlight, plane/axis drag, and dispose", () => {
  const { sandbox, THREE } = createSandbox({ loadViewer: false, loadStage3D: false });
  const K = sandbox.ViewKit;
  const scene = new THREE.Scene();
  const obj = new THREE.Group();
  obj.position.set(1, 2, 3);
  scene.add(obj);

  const gizmo = K.createGizmo(scene, { mode: "translate", size: 1 });
  assert.ok(scene.children.includes(gizmo.group));
  assert.equal(gizmo.group.visible, false);

  gizmo.setTarget(obj);
  assert.equal(gizmo.group.visible, true);
  assert.deepEqual(gizmo.group.position.toArray(), [1, 2, 3]);

  // Raycast picks X axis handle and highlights it
  const rc = new THREE.Raycaster();
  rc._stubIntersect = (pickables) => {
    const xHandle = pickables.find((m) => m.userData.axis === "x" && !m.userData.isHit);
    return xHandle ? [{ object: xHandle, point: new THREE.Vector3(1.5, 2, 3), distance: 2 }] : [];
  };
  const hitX = gizmo.raycast(rc);
  assert.ok(hitX);
  assert.equal(hitX.axis, "x");
  assert.equal(hitX.mode, "translate");
  assert.equal(gizmo.getHoveredAxis(), "x");

  // Axis translate along X: diagonal ray delta in X and Y moves target strictly along X
  const rayStart = new THREE.Ray(new THREE.Vector3(1.5, 2, 10), new THREE.Vector3(0, 0, -1));
  assert.equal(gizmo.beginDrag(hitX, rayStart), true);
  const rayMove = new THREE.Ray(new THREE.Vector3(4.0, 5.5, 10), new THREE.Vector3(0, 0, -1));
  const trRes = gizmo.drag(rayMove);
  assert.ok(trRes);
  assert.ok(Math.abs(obj.position.x - 3.5) < 1e-6);
  assert.ok(Math.abs(obj.position.y - 2.0) < 1e-6);
  assert.ok(Math.abs(obj.position.z - 3.0) < 1e-6);
  const trEnd = gizmo.endDrag();
  assert.equal(trEnd.changed, true);
  assert.equal(gizmo.getHoveredAxis(), null);
  assert.equal(gizmo.drag(rayMove), null);

  // Plane translate on XZ: preserves Y while translating both X and Z
  assert.equal(gizmo.beginDrag({ axis: "xz", mode: "translate" }, new THREE.Ray(new THREE.Vector3(3.5, 10, 3.0), new THREE.Vector3(0, -1, 0))), true);
  const plRes = gizmo.drag(new THREE.Ray(new THREE.Vector3(5.0, 10, 1.0), new THREE.Vector3(0, -1, 0)));
  assert.ok(plRes);
  assert.ok(Math.abs(obj.position.x - 5.0) < 1e-6);
  assert.ok(Math.abs(obj.position.y - 2.0) < 1e-6);
  assert.ok(Math.abs(obj.position.z - 1.0) < 1e-6);
  gizmo.endDrag();

  // Rotate around Y by +90 deg
  gizmo.setMode("rotate");
  assert.equal(gizmo.getMode(), "rotate");
  const rotStart = new THREE.Ray(new THREE.Vector3(6.0, 10, 1.0), new THREE.Vector3(0, -1, 0));
  assert.equal(gizmo.beginDrag({ axis: "y", mode: "rotate" }, rotStart), true);
  const rotEndRay = new THREE.Ray(new THREE.Vector3(5.0, 10, 0.0), new THREE.Vector3(0, -1, 0));
  const rotRes = gizmo.drag(rotEndRay);
  assert.ok(rotRes);
  assert.ok(Math.abs(rotRes.angle - Math.PI / 2) < 1e-6);
  const vTest = new THREE.Vector3(1, 0, 0).applyQuaternion(obj.quaternion);
  assert.ok(Math.abs(vTest.x) < 1e-5 && Math.abs(vTest.z + 1) < 1e-5);
  gizmo.endDrag();

  // Scale along X axis
  gizmo.setMode("scale");
  assert.equal(gizmo.getMode(), "scale");
  const scStart = new THREE.Ray(new THREE.Vector3(6.0, 2.0, 10), new THREE.Vector3(0, 0, -1));
  assert.equal(gizmo.beginDrag({ axis: "x", mode: "scale" }, scStart), true);
  const scMove = new THREE.Ray(new THREE.Vector3(7.0, 2.0, 10), new THREE.Vector3(0, 0, -1));
  const scRes = gizmo.drag(scMove);
  assert.ok(scRes);
  assert.ok(Math.abs(obj.scale.x - 2.0) < 1e-6);
  assert.equal(obj.scale.y, 1);
  assert.equal(obj.scale.z, 1);
  gizmo.endDrag();

  // setVisible(false) hides gizmo and prevents raycasting
  gizmo.setVisible(false);
  assert.equal(gizmo.group.visible, false);
  assert.equal(gizmo.raycast(rc), null);

  // dispose removes from scene and frees meshes
  gizmo.dispose();
  assert.equal(scene.children.includes(gizmo.group), false);
});

// ============================================================================
// 3. Stage3D Public API: pickActor, renderView, listActors, getActor
// ============================================================================

test("Stage3D listActors, getActor, pickActor, and renderView (including hideHelpers restore on error)", async () => {
  // Runs in an isolated 3D frame sandbox (NO LiteViewer loaded!)
  const { sandbox, THREE } = createSandbox({ loadViewer: false, loadStage3D: true });
  assert.equal(typeof sandbox.LiteViewer, "undefined");

  const container = createElementStub("div", 640, 480);
  const stage = new sandbox.Stage3D(container, { showGrid: true, contactShadow: true, captureKeys: true });

  // Stub GLTF parser to return distinct meshes & bones per actor
  let parseSeq = 0;
  THREE.GLTFLoader._stubParse = (_buf, onLoad) => {
    parseSeq += 1;
    const root = new THREE.Group();
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1.6, 1), new THREE.MeshStandardMaterial());
    mesh.name = `mesh_${parseSeq}`;
    mesh.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
    root.add(mesh);
    if (parseSeq === 1) {
      const hand = new THREE.Bone();
      hand.name = "Hand.R";
      root.add(hand);
    }
    onLoad({ scene: root, animations: [] });
  };

  const hero = await stage.addActor("hero", new ArrayBuffer(8), {
    name: "Hero Knight",
    position: [0, 0, 0],
    meta: { role: "player", team: 1 },
  });
  const sword = await stage.addActor("sword", new ArrayBuffer(8), {
    name: "Iron Sword",
    attachTo: { actorId: "hero", bone: "Hand.R", offset: [0.1, 0, 0] },
    meta: { role: "weapon" },
  });

  // getActor & listActors public descriptor contract
  assert.equal(stage.getActor("missing"), null);
  assert.equal(hero.id, "hero");
  assert.equal(hero.name, "Hero Knight");
  assert.equal(hero.visible, true);
  assert.ok(hero.object && hero.object === hero.group);
  assert.deepEqual(plain(hero.meta), { role: "player", team: 1 });
  assert.equal(sword.id, "sword");
  assert.equal(sword.name, "Iron Sword");
  assert.deepEqual(plain(sword.attachedTo), { actorId: "hero", bone: "Hand.R" });

  const list = stage.listActors();
  assert.equal(list.length, 2);
  assert.deepEqual(
    plain(list.map((a) => [a.id, a.name, a.visible, a.meta.role])),
    [
      ["hero", "Hero Knight", true, "player"],
      ["sword", "Iron Sword", true, "weapon"],
    ]
  );

  // pickActor resolves attached child actor first when child mesh is hit, and returns public hit shape
  const swordMesh = sword.meshes[0];
  stage.canvas._rect = { left: 0, top: 0, width: 640, height: 480, right: 640, bottom: 480 };
  stage._raycaster._stubIntersect = (roots) => {
    // Only unattached top-level root ("hero") should be raycasted so child isn't tested twice.
    assert.equal(roots.length, 1);
    return [{
      object: swordMesh,
      point: new THREE.Vector3(0.2, 1.1, 0.3),
      face: { normal: new THREE.Vector3(0, 0, 1) },
      distance: 2.5,
    }];
  };
  const picked = stage.pickActor(320, 240);
  assert.ok(picked);
  assert.equal(picked.id, "sword");
  assert.equal(picked.actor.id, "sword");
  assert.equal(picked.mesh, swordMesh);
  assert.equal(picked.distance, 2.5);
  assert.deepEqual(picked.point.toArray(), [0.2, 1.1, 0.3]);
  assert.deepEqual(picked.normal.toArray(), [0, 0, 1]);

  // pickActor skips hidden actors and returns null on miss
  stage.setActorTransform("sword", { visible: false });
  assert.equal(stage.getActor("sword").visible, false);
  assert.equal(stage.pickActor(320, 240), null);
  stage.setActorTransform("sword", { visible: true });

  // renderView with hideHelpers = true hides grid, shadow, and custom scene helpers, then restores them
  const customHelper = new THREE.GridHelper();
  customHelper.visible = true;
  stage.scene.add(customHelper);

  const loupeCam = new THREE.PerspectiveCamera(34, 4 / 3, 0.01, 100);
  const targetCanvas = createCanvasStub(4, 3);
  const prevTarget = new THREE.WebGLRenderTarget(16, 16);
  stage.renderer.setRenderTarget(prevTarget);
  stage.renderer.setClearColor(0x112233, 0.5);
  stage.renderer.setViewport(10, 20, 300, 200);
  stage.renderer.setScissorTest(true);

  assert.equal(stage.renderView(loupeCam, targetCanvas, { hideHelpers: true, clearAlpha: 0 }), true);
  const lastRender = stage.renderer.renderCalls.at(-1);
  assert.equal(lastRender.camera, loupeCam);
  assert.equal(lastRender.clearAlpha, 0);
  // During render, grid, contact shadows, and customHelper were hidden
  const visDuring = new Map(lastRender.childVisibility.map((e) => [e.obj, e.visible]));
  assert.equal(visDuring.get(stage._gridHelper), false);
  assert.equal(visDuring.get(stage._shadowGroup), false);
  assert.equal(visDuring.get(customHelper), false);
  // After return, helpers and renderer state are fully restored
  assert.equal(stage._gridHelper.visible, true);
  assert.equal(stage._shadowGroup.visible, true);
  assert.equal(customHelper.visible, true);
  assert.equal(stage.renderer.getRenderTarget(), prevTarget);
  assert.equal(stage.renderer.getClearAlpha(), 0.5);
  assert.equal(stage.renderer.getScissorTest(), true);
  assert.deepEqual(
    [stage.renderer._viewport.x, stage.renderer._viewport.y, stage.renderer._viewport.z, stage.renderer._viewport.w],
    [10, 20, 300, 200]
  );

  // Verify bottom-up -> top-down flip into targetCanvas (WebGL row 2 -> Canvas2D top row 0)
  const img = targetCanvas._ctx._lastImageData;
  assert.ok(img);
  assert.equal(img.data[0], 2); // top row came from WebGL bottom-up row h-1 = 2
  assert.equal(img.data[(2 * 4) * 4], 0); // bottom row came from WebGL row 0

  // renderView with hideHelpers = false keeps helpers visible during render
  assert.equal(stage.renderView(loupeCam, targetCanvas, { hideHelpers: false, width: 8, height: 6, clearAlpha: 1 }), true);
  assert.equal(targetCanvas.width, 8);
  assert.equal(targetCanvas.height, 6);
  const visKept = new Map(stage.renderer.renderCalls.at(-1).childVisibility.map((e) => [e.obj, e.visible]));
  assert.equal(visKept.get(stage._gridHelper), true);
  assert.equal(visKept.get(stage._shadowGroup), true);

  // renderView restores helpers AND renderer state in finally even if renderer.render() throws!
  stage.renderer.renderThrow = new Error("simulated WebGL failure");
  assert.throws(() => stage.renderView(loupeCam, targetCanvas, { hideHelpers: true }), /simulated WebGL failure/);
  stage.renderer.renderThrow = null;
  assert.equal(stage._gridHelper.visible, true);
  assert.equal(stage._shadowGroup.visible, true);
  assert.equal(customHelper.visible, true);
  assert.equal(stage.renderer.getRenderTarget(), prevTarget);
  assert.equal(stage.renderer.getClearAlpha(), 0.5);
  assert.equal(stage.renderer.getScissorTest(), true);

  // Clean dispose frees cached render target & unbinds hotkeys
  const cachedRT = stage._viewRT;
  stage.dispose();
  assert.equal(cachedRT.disposed, true);
  assert.equal(container.listenerCount("keydown"), 0);
});

test("ViewKit.createGizmo supports local space transforms and uniform xyz scale", () => {
  const { sandbox, THREE } = createSandbox({ loadViewer: false, loadStage3D: false });
  const K = sandbox.ViewKit;
  const scene = new THREE.Scene();
  const obj = new THREE.Group();
  obj.position.set(0, 0, 0);
  // Rotate target 90 deg around +Y so local +X points along world -Z
  obj.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2);
  scene.add(obj);

  const gizmo = K.createGizmo(scene, { mode: "translate", space: "local" });
  gizmo.setTarget(obj);

  // Drag along local X (which is world -Z)
  assert.equal(
    gizmo.beginDrag({ axis: "x", mode: "translate" }, new THREE.Ray(new THREE.Vector3(0, 10, 0), new THREE.Vector3(0, -1, 0))),
    true
  );
  const res = gizmo.drag(new THREE.Ray(new THREE.Vector3(5, 10, -2), new THREE.Vector3(0, -1, 0)));
  assert.ok(res);
  // Motion is constrained strictly to local X (world -Z), ignoring the +5 in world X
  assert.ok(Math.abs(obj.position.x) < 1e-5);
  assert.ok(Math.abs(obj.position.y) < 1e-5);
  assert.ok(Math.abs(obj.position.z + 2) < 1e-5);
  gizmo.endDrag();

  // Uniform xyz scale clamps cleanly to >= 0.05 and scales all 3 axes equally
  gizmo.setMode("scale");
  assert.equal(
    gizmo.beginDrag({ axis: "xyz", mode: "scale" }, new THREE.Ray(new THREE.Vector3(1, 0, 10), new THREE.Vector3(0, 0, -1))),
    true
  );
  const scRes = gizmo.drag(new THREE.Ray(new THREE.Vector3(2, 0, 10), new THREE.Vector3(0, 0, -1)));
  assert.ok(scRes);
  assert.ok(scRes.factor > 1.5);
  assert.equal(obj.scale.x, obj.scale.y);
  assert.equal(obj.scale.y, obj.scale.z);
  gizmo.endDrag();
  gizmo.dispose();
});

test("Stage3D captureKeys integrates ViewKit.bindCameraHotkeys cleanly", () => {
  const { sandbox } = createSandbox({ loadViewer: false, loadStage3D: true });
  const container = createElementStub("div", 640, 480);
  const stage = new sandbox.Stage3D(container, { captureKeys: true });

  assert.equal(stage.getOptions().ortho, false);
  let prevented = false;
  container.dispatchEvent({
    type: "keydown",
    key: "5",
    code: "Digit5",
    ctrlKey: false,
    shiftKey: false,
    altKey: false,
    metaKey: false,
    defaultPrevented: false,
    target: container,
    preventDefault() { prevented = true; },
  });
  assert.equal(prevented, true);
  assert.equal(stage.getOptions().ortho, true);
  assert.equal(stage.camera, stage._orthoCamera);

  // Key inside text input inside stage is ignored
  prevented = false;
  container.dispatchEvent({
    type: "keydown",
    key: "5",
    code: "Digit5",
    ctrlKey: false,
    shiftKey: false,
    altKey: false,
    metaKey: false,
    defaultPrevented: false,
    target: { tagName: "INPUT", type: "text" },
    preventDefault() { prevented = true; },
  });
  assert.equal(prevented, false);
  assert.equal(stage.getOptions().ortho, true);

  stage.dispose();
});
