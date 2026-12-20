import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const JS_ROOT = path.join(REPO_ROOT, "app", "ui", "js");

function createThreeAndStageHarness() {
  class Vector2 {
    constructor(x = 0, y = 0) { this.x = x; this.y = y; }
    set(x, y) { this.x = x; this.y = y; return this; }
    copy(v) { this.x = v.x; this.y = v.y; return this; }
    clone() { return new Vector2(this.x, this.y); }
  }

  class Vector3 {
    constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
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
    dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z; }
    crossVectors(a, b) {
      const ax = a.x, ay = a.y, az = a.z;
      const bx = b.x, by = b.y, bz = b.z;
      return this.set(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
    }
    lengthSq() { return this.x * this.x + this.y * this.y + this.z * this.z; }
    length() { return Math.sqrt(this.lengthSq()); }
    normalize() { return this.divideScalar(this.length() || 1); }
    distanceToSquared(v) {
      const dx = this.x - v.x, dy = this.y - v.y, dz = this.z - v.z;
      return dx * dx + dy * dy + dz * dz;
    }
    min(v) { this.x = Math.min(this.x, v.x); this.y = Math.min(this.y, v.y); this.z = Math.min(this.z, v.z); return this; }
    max(v) { this.x = Math.max(this.x, v.x); this.y = Math.max(this.y, v.y); this.z = Math.max(this.z, v.z); return this; }
    fromBufferAttribute(attr, idx) {
      const b = idx * (attr.itemSize || 3);
      return this.set(attr.array[b] || 0, attr.array[b + 1] || 0, attr.array[b + 2] || 0);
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
    setFromMatrixPosition(m) { return this.set(m.elements[12], m.elements[13], m.elements[14]); }
  }

  class Vector4 {
    constructor(x = 0, y = 0, z = 0, w = 0) { this.x = x; this.y = y; this.z = z; this.w = w; }
    set(x, y, z, w) { this.x = x; this.y = y; this.z = z; this.w = w; return this; }
    copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; this.w = v.w; return this; }
    clone() { return new Vector4(this.x, this.y, this.z, this.w); }
  }

  class Quaternion {
    constructor(x = 0, y = 0, z = 0, w = 1) { this.x = x; this.y = y; this.z = z; this.w = w; }
    set(x, y, z, w) { this.x = x; this.y = y; this.z = z; this.w = w; return this; }
    copy(q) { this.x = q.x; this.y = q.y; this.z = q.z; this.w = q.w; return this; }
    clone() { return new Quaternion(this.x, this.y, this.z, this.w); }
  }

  class Euler {
    constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
    set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  }

  class Matrix4 {
    constructor() { this.elements = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]; }
    copy(m) { this.elements = m.elements.slice(); return this; }
    compose(pos, q, scale) {
      const te = this.elements;
      te[0] = scale.x; te[1] = 0; te[2] = 0; te[3] = 0;
      te[4] = 0; te[5] = scale.y; te[6] = 0; te[7] = 0;
      te[8] = 0; te[9] = 0; te[10] = scale.z; te[11] = 0;
      te[12] = pos.x; te[13] = pos.y; te[14] = pos.z; te[15] = 1;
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
  }

  class Box3 {
    constructor() { this.min = new Vector3(Infinity, Infinity, Infinity); this.max = new Vector3(-Infinity, -Infinity, -Infinity); }
    isEmpty() { return this.max.x < this.min.x; }
    expandByPoint(p) { this.min.min(p); this.max.max(p); return this; }
    expandByObject(obj) {
      obj?.traverse((n) => {
        if (n.isMesh) {
          this.expandByPoint(new Vector3(-1, 0, -1));
          this.expandByPoint(new Vector3(1, 2, 1));
        }
      });
      return this;
    }
    setFromObject(obj) { this.min.set(Infinity, Infinity, Infinity); this.max.set(-Infinity, -Infinity, -Infinity); return this.expandByObject(obj); }
    getSize(out) { return this.isEmpty() ? out.set(0, 0, 0) : out.set(this.max.x - this.min.x, this.max.y - this.min.y, this.max.z - this.min.z); }
    getCenter(out) { return this.isEmpty() ? out.set(0, 0, 0) : out.set((this.min.x + this.max.x) * 0.5, (this.min.y + this.max.y) * 0.5, (this.min.z + this.max.z) * 0.5); }
  }

  class Color {
    constructor(hex = 0xffffff) { this.hex = hex; }
    clone() { return new Color(this.hex); }
    copy(c) { this.hex = c.hex; return this; }
    convertSRGBToLinear() { return this; }
  }

  class BufferAttribute {
    constructor(array, itemSize) { this.array = array; this.itemSize = itemSize; this.count = Math.floor(array.length / itemSize); }
  }

  class BufferGeometry {
    constructor() { this.attributes = {}; this.index = null; }
    setAttribute(n, a) { this.attributes[n] = a; return this; }
    setIndex(i) { this.index = i; return this; }
    dispose() {}
  }
  class PlaneGeometry extends BufferGeometry {}

  class Material {
    constructor(opts = {}) {
      this.color = new Color(opts.color ?? 0xffffff);
      this.transparent = !!opts.transparent;
      this.opacity = opts.opacity ?? 1;
      this.side = opts.side ?? 0;
      this.map = opts.map || null;
      this.wireframe = !!opts.wireframe;
      this.flatShading = !!opts.flatShading;
      this.skinning = !!opts.skinning;
      this.userData = {};
      this.needsUpdate = false;
    }
    dispose() {}
  }
  class MeshBasicMaterial extends Material {}
  class MeshStandardMaterial extends Material {}
  class LineBasicMaterial extends Material {}
  class CanvasTexture { constructor() { this.repeat = new Vector2(1, 1); } dispose() {} }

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
      if (i >= 0) { this.children.splice(i, 1); o.parent = null; }
      return this;
    }
    traverse(fn) {
      fn(this);
      for (const c of this.children.slice()) c.traverse(fn);
    }
    updateMatrixWorld() {
      this.matrix.compose(this.position, this.quaternion, this.scale);
      if (this.parent) this.matrixWorld.multiplyMatrices(this.parent.matrixWorld, this.matrix);
      else this.matrixWorld.copy(this.matrix);
      for (const c of this.children) c.updateMatrixWorld();
    }
    getWorldPosition(out) { this.updateMatrixWorld(); return out.setFromMatrixPosition(this.matrixWorld); }
    getWorldQuaternion(out) { return out.copy(this.quaternion); }
    lookAt() {}
  }
  class Group extends Object3D {}
  class Scene extends Object3D {}
  class Mesh extends Object3D {
    constructor(geo = new BufferGeometry(), mat = new MeshStandardMaterial()) {
      super();
      this.isMesh = true;
      this.geometry = geo;
      this.material = mat;
    }
  }
  class SkinnedMesh extends Mesh {
    constructor(geo, mat, boneOffset = [0, 0, 0]) {
      super(geo, mat);
      this.isSkinnedMesh = true;
      this._boneOffset = boneOffset;
      this.skeletonUpdates = 0;
      this.skeleton = { bones: [], update: () => { this.skeletonUpdates += 1; } };
    }
    boneTransform(_idx, target) {
      target.x += this._boneOffset[0];
      target.y += this._boneOffset[1];
      target.z += this._boneOffset[2];
      return target;
    }
  }
  class Line extends Object3D { constructor(g, m) { super(); this.geometry = g; this.material = m; } }
  class GridHelper extends Object3D { constructor() { super(); this.material = new LineBasicMaterial(); } }
  class Light extends Object3D { constructor() { super(); this.isLight = true; this.color = new Color(); } }
  class AmbientLight extends Light {}
  class DirectionalLight extends Light {}
  class PerspectiveCamera extends Object3D { constructor() { super(); this.isPerspectiveCamera = true; this.fov = 42; } updateProjectionMatrix() {} }
  class OrthographicCamera extends Object3D { constructor() { super(); this.isOrthographicCamera = true; this.top = 1; this.zoom = 1; } updateProjectionMatrix() {} }
  class OrbitControls {
    constructor(cam, dom) { this.object = cam; this.domElement = dom; this.target = new Vector3(); this.enabled = true; }
    update() {}
    dispose() {}
  }
  class Clock { getDelta() { return 0.016; } }
  class Raycaster {
    setFromCamera(ndc, camera) { this.lastNdc = ndc.clone(); this.lastCamera = camera; }
    intersectObjects(objects, recursive) {
      return typeof this._stubIntersect === "function" ? this._stubIntersect(objects, recursive, this.lastNdc) : [];
    }
  }
  class GLTFLoader {
    parse(_buf, _path, onLoad) {
      const fn = GLTFLoader._stubParse;
      if (typeof fn === "function") return fn(onLoad);
      const root = new Group();
      const geo = new BufferGeometry();
      geo.setAttribute("position", new BufferAttribute(new Float32Array([0, 0, 0, 2, 0, 0, 0, 2, 0]), 3));
      root.add(new Mesh(geo, new MeshStandardMaterial()));
      onLoad({ scene: root, animations: [] });
    }
  }

  function makeEl(tag = "div") {
    const listeners = new Map();
    const el = {
      tagName: tag.toUpperCase(),
      style: {},
      dataset: {},
      classList: { add() {}, remove() {}, toggle() {} },
      clientWidth: 400,
      clientHeight: 300,
      width: 400,
      height: 300,
      isConnected: true,
      children: [],
      captured: new Set(),
      appendChild(c) { c.parentNode = el; el.children.push(c); return c; },
      removeChild(c) { el.children = el.children.filter((x) => x !== c); c.parentNode = null; },
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 400, height: 300 }),
      setPointerCapture(id) { el.captured.add(id); },
      releasePointerCapture(id) { el.captured.delete(id); },
      getContext: () => ({
        fillStyle: "",
        fillRect() {},
        createRadialGradient: () => ({ addColorStop() {} }),
      }),
      addEventListener(t, fn, cap) {
        const k = `${t}:${cap ? "c" : "b"}`;
        if (!listeners.has(k)) listeners.set(k, new Set());
        listeners.get(k).add(fn);
      },
      removeEventListener(t, fn, cap) { listeners.get(`${t}:${cap ? "c" : "b"}`)?.delete(fn); },
      dispatch(t, ev = {}) {
        const e = {
          type: t, target: el, defaultPrevented: false,
          preventDefault() { this.defaultPrevented = true; },
          stopPropagation() { this._stopped = true; },
          stopImmediatePropagation() { this._stopped = true; },
          ...ev,
        };
        for (const p of ["c", "b"]) {
          const set = listeners.get(`${t}:${p}`);
          if (set) for (const fn of Array.from(set)) fn(e);
        }
        return e;
      },
    };
    return el;
  }

  class WebGLRenderer {
    constructor() {
      this.domElement = makeEl("canvas");
      this._pr = 1;
      this.capabilities = { getMaxAnisotropy: () => 4 };
    }
    setClearColor() {}
    setPixelRatio(p) { this._pr = p; }
    getPixelRatio() { return this._pr; }
    setSize(w, h) { this.domElement.width = w; this.domElement.height = h; }
    render() {}
    dispose() {}
    forceContextLoss() {}
  }

  const THREE = {
    Vector2, Vector3, Vector4, Quaternion, Euler, Matrix4, Box3, Color,
    BufferAttribute, BufferGeometry, PlaneGeometry, Material, MeshBasicMaterial,
    MeshStandardMaterial, LineBasicMaterial, CanvasTexture, Object3D, Group, Scene,
    Mesh, SkinnedMesh, Line, GridHelper, AmbientLight, DirectionalLight,
    PerspectiveCamera, OrthographicCamera, OrbitControls, Clock, Raycaster, GLTFLoader,
    WebGLRenderer,
    NearestFilter: 1003, LinearFilter: 1006, LinearMipmapLinearFilter: 1008,
    RepeatWrapping: 1000, sRGBEncoding: 3001, FrontSide: 0, DoubleSide: 2,
    MathUtils: { degToRad: (d) => (d * Math.PI) / 180, radToDeg: (r) => (r * 180) / Math.PI },
  };

  const winListeners = new Map();
  const windowObj = {
    devicePixelRatio: 1,
    addEventListener(t, fn) { if (!winListeners.has(t)) winListeners.set(t, new Set()); winListeners.get(t).add(fn); },
    removeEventListener(t, fn) { winListeners.get(t)?.delete(fn); },
    dispatch(t, ev = {}) {
      const e = { type: t, target: {}, preventDefault() {}, stopPropagation() {}, ...ev };
      const set = winListeners.get(t);
      if (set) for (const fn of Array.from(set)) fn(e);
      return e;
    },
    listenerCount(t) { return winListeners.get(t)?.size || 0; },
  };

  const document = {
    documentElement: { dataset: {} },
    createElement: (tag) => makeEl(tag),
  };

  const sandbox = {
    THREE,
    window: windowObj,
    document,
    console,
    ArrayBuffer,
    Float32Array,
    Uint8Array,
    Uint16Array,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
  };
  windowObj.window = windowObj;
  windowObj.document = document;

  for (const rel of ["viewer/kit.js", "stage3d.js"]) {
    const src = fs.readFileSync(path.join(JS_ROOT, rel), "utf8");
    vm.runInNewContext(src, sandbox, { filename: rel });
  }
  return { THREE, Stage3D: sandbox.window.Stage3D, ViewKit: sandbox.window.ViewKit, window: windowObj, makeEl };
}

test("Stage3D.raycastSurface returns posed barycentric/normal/uv/vertexIndex for static and SkinnedMesh actors", async () => {
  const { THREE, Stage3D, makeEl } = createThreeAndStageHarness();
  const stage = new Stage3D(makeEl("div"));

  // Static actor at x = +1
  let staticMesh = null;
  THREE.GLTFLoader._stubParse = (onLoad) => {
    const root = new THREE.Group();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array([0, 0, 0, 2, 0, 0, 0, 2, 0]), 3));
    staticMesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial());
    root.add(staticMesh);
    onLoad({ scene: root, animations: [] });
  };
  await stage.addActor("prop1", new ArrayBuffer(8), { position: [1, 0, 0] });

  // Skinned actor whose boneTransform shifts all vertices by (0, +5, 0)
  let skinnedMesh = null;
  THREE.GLTFLoader._stubParse = (onLoad) => {
    const root = new THREE.Group();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array([0, 0, 0, 2, 0, 0, 0, 2, 0]), 3));
    skinnedMesh = new THREE.SkinnedMesh(geo, new THREE.MeshStandardMaterial(), [0, 5, 0]);
    root.add(skinnedMesh);
    onLoad({ scene: root, animations: [] });
  };
  await stage.addActor("hero", new ArrayBuffer(8));

  // Hit static mesh near vertex 1: world vertices are (1,0,0), (3,0,0), (1,2,0)
  stage._raycaster._stubIntersect = () => [{
    object: staticMesh,
    point: new THREE.Vector3(2.6, 0.2, 0),
    face: { a: 0, b: 1, c: 2, normal: new THREE.Vector3(0, 0, 1) },
    faceIndex: 0,
    uv: new THREE.Vector2(0.8, 0.1),
    distance: 3.5,
  }];
  const hit1 = stage.raycastSurface(200, 150, { actorId: "prop1" });
  assert.ok(hit1);
  assert.equal(hit1.actorId, "prop1");
  assert.equal(hit1.object, staticMesh);
  assert.deepEqual(Array.from(hit1.point), [2.6, 0.2, 0]);
  assert.deepEqual(Array.from(hit1.normal), [0, 0, 1]);
  assert.equal(hit1.faceIndex, 0);
  assert.deepEqual(Array.from(hit1.uv), [0.8, 0.1]);
  assert.equal(hit1.vertexIndex, 1);
  assert.ok(Math.abs(hit1.barycentric[0] - 0.1) < 1e-5);
  assert.ok(Math.abs(hit1.barycentric[1] - 0.8) < 1e-5);
  assert.ok(Math.abs(hit1.barycentric[2] - 0.1) < 1e-5);

  // Hit posed SkinnedMesh near vertex 2: posed vertices are (0,5,0), (2,5,0), (0,7,0)
  stage._raycaster._stubIntersect = () => [{
    object: skinnedMesh,
    point: new THREE.Vector3(0.2, 6.6, 0),
    face: { a: 0, b: 1, c: 2, normal: new THREE.Vector3(0, 0, 1) },
    faceIndex: 0,
    uv: null,
    distance: 4.0,
  }];
  const hit2 = stage.raycastSurface(200, 150, { actorId: "hero" });
  assert.ok(hit2);
  assert.equal(hit2.actorId, "hero");
  assert.ok(skinnedMesh.skeletonUpdates >= 1, "skeleton.update() called before raycast");
  assert.equal(hit2.vertexIndex, 2);
  assert.equal(hit2.uv, null);
  assert.ok(Math.abs(hit2.barycentric[2] - 0.8) < 1e-5);
  assert.deepEqual(Array.from(hit2.normal), [0, 0, 1]);

  // Miss returns null
  stage._raycaster._stubIntersect = () => [];
  assert.equal(stage.raycastSurface(10, 10), null);

  stage.dispose();
});

test("Stage3D.surfaceStroke captures pointer, suppresses orbit during stroke, invokes callbacks, and cleans up on dispose", async () => {
  const { THREE, Stage3D, window, makeEl } = createThreeAndStageHarness();
  const stage = new Stage3D(makeEl("div"));

  let mesh = null;
  THREE.GLTFLoader._stubParse = (onLoad) => {
    const root = new THREE.Group();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
    mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial());
    root.add(mesh);
    onLoad({ scene: root, animations: [] });
  };
  await stage.addActor("a", new ArrayBuffer(8));

  let hitNow = true;
  stage._raycaster._stubIntersect = (_objs, _rec, ndc) => hitNow ? [{
    object: mesh,
    point: new THREE.Vector3(ndc.x, ndc.y, 0),
    face: { a: 0, b: 1, c: 2, normal: new THREE.Vector3(0, 0, 1) },
    faceIndex: 0,
    uv: new THREE.Vector2(0.5, 0.5),
    distance: 2,
  }] : [];

  const log = [];
  const handle = stage.surfaceStroke({
    onStart: (h) => log.push(["start", h.actorId]),
    onMove: (h) => log.push(["move", h ? h.actorId : null]),
    onEnd: (h) => log.push(["end", h ? h.actorId : null]),
  });
  assert.equal(handle.isActive(), true);
  assert.equal(stage.controls.enabled, true);

  // Miss passes through to orbit (does not start stroke)
  hitNow = false;
  stage.canvas.dispatch("pointerdown", { button: 0, pointerId: 1, clientX: 50, clientY: 50 });
  assert.equal(log.length, 0);
  assert.equal(stage.controls.enabled, true);

  // Hit starts stroke, suppresses orbit, moves, and restores orbit on pointerup
  hitNow = true;
  stage.canvas.dispatch("pointerdown", { button: 0, pointerId: 2, clientX: 200, clientY: 150 });
  assert.equal(stage.controls.enabled, false);
  assert.ok(stage.canvas.captured.has(2));
  window.dispatch("pointermove", { pointerId: 2, clientX: 220, clientY: 160 });
  window.dispatch("pointerup", { pointerId: 2, clientX: 220, clientY: 160 });
  assert.equal(stage.controls.enabled, true);
  assert.deepEqual(log, [["start", "a"], ["move", "a"], ["end", "a"]]);

  // setActive(false) pauses strokes
  handle.setActive(false);
  assert.equal(handle.isActive(), false);
  stage.canvas.dispatch("pointerdown", { button: 0, pointerId: 3, clientX: 200, clientY: 150 });
  assert.equal(log.length, 3);

  // dispose() tears down active surfaceStroke handles cleanly
  const moveCount = window.listenerCount("pointermove");
  stage.dispose();
  assert.equal(window.listenerCount("pointermove"), moveCount - 1);
});

test("Stage3D.patchActorMaterial hooks materials, persists across shading mode changes, and unpatches cleanly", async () => {
  const { THREE, Stage3D, makeEl } = createThreeAndStageHarness();
  const stage = new Stage3D(makeEl("div"));

  let mesh = null;
  THREE.GLTFLoader._stubParse = (onLoad) => {
    const root = new THREE.Group();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
    mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial());
    root.add(mesh);
    onLoad({ scene: root, animations: [] });
  };
  await stage.addActor("hero", new ArrayBuffer(8));

  let calls = 0;
  const unpatch = stage.patchActorMaterial("hero", (mat, node) => {
    calls += 1;
    mat.userData.customTag = "tinted";
    assert.equal(node, mesh);
  });
  assert.equal(calls, 1);
  assert.equal(mesh.material.userData.customTag, "tinted");

  // Switching shading mode rebuilds/updates material and re-applies the plugin patch automatically
  stage.setOptions({ wireframe: true });
  assert.equal(calls, 2);
  assert.equal(mesh.material.userData.customTag, "tinted");

  // Unpatch removes the hook so subsequent option updates don't call it
  unpatch();
  assert.equal(calls, 2);
  stage.setOptions({ wireframe: false });
  assert.equal(calls, 2);

  stage.dispose();
});

test("playback binds bare humanoid clip tracks onto GLTFLoader-sanitized mixamorig* bones and resets root motion", () => {
  const threeSrc = fs.readFileSync(path.join(REPO_ROOT, "app", "ui", "vendor", "three.min.js"), "utf8");
  const kitSrc = fs.readFileSync(path.join(JS_ROOT, "viewer", "kit.js"), "utf8");
  const playbackSrc = fs.readFileSync(path.join(REPO_ROOT, "plugins", "lowpoly", "ui", "editor", "viewer", "playback.js"), "utf8");

  const sandbox = {
    console,
    Math,
    Float32Array,
    Uint16Array,
    Uint8Array,
    Int32Array,
    ArrayBuffer,
    Map,
    Set,
    WeakMap,
    window: {},
    document: {},
    self: {},
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);
  vm.runInContext(threeSrc, ctx, { filename: "three.min.js" });
  vm.runInContext(kitSrc, ctx, { filename: "viewer/kit.js" });

  // Build a real Three.js 22-bone Mixamo humanoid rig whose bone names were sanitized by GLTFLoader
  // ("mixamorig:Hips" -> "mixamorigHips", etc.).
  const THREE = sandbox.THREE;
  const BONES = [
    ["Hips", null, [0, 0.92, 0]],
    ["Spine", "Hips", [0, 0.12, 0]],
    ["Spine1", "Spine", [0, 0.14, 0]],
    ["Spine2", "Spine1", [0, 0.14, 0]],
    ["Neck", "Spine2", [0, 0.12, 0]],
    ["Head", "Neck", [0, 0.12, 0]],
    ["LeftShoulder", "Spine2", [0.08, 0.06, 0]],
    ["LeftArm", "LeftShoulder", [0.10, -0.02, 0]],
    ["LeftForeArm", "LeftArm", [0.24, 0, 0]],
    ["LeftHand", "LeftForeArm", [0.22, 0, 0]],
    ["RightShoulder", "Spine2", [-0.08, 0.06, 0]],
    ["RightArm", "RightShoulder", [-0.10, -0.02, 0]],
    ["RightForeArm", "RightArm", [-0.24, 0, 0]],
    ["RightHand", "RightForeArm", [-0.22, 0, 0]],
    ["LeftUpLeg", "Hips", [0.10, -0.04, 0]],
    ["LeftLeg", "LeftUpLeg", [0, -0.40, 0]],
    ["LeftFoot", "LeftLeg", [0, -0.40, 0]],
    ["LeftToeBase", "LeftFoot", [0, -0.06, 0.12]],
    ["RightUpLeg", "Hips", [-0.10, -0.04, 0]],
    ["RightLeg", "RightUpLeg", [0, -0.40, 0]],
    ["RightFoot", "RightLeg", [0, -0.40, 0]],
    ["RightToeBase", "RightFoot", [0, -0.06, 0.12]],
  ];

  const root = new THREE.Group();
  root.name = "Scene";
  const bonesByBare = new Map();
  const boneList = [];
  for (const [bare, parentBare, pos] of BONES) {
    const bone = new THREE.Bone();
    bone.name = THREE.PropertyBinding.sanitizeNodeName("mixamorig:" + bare);
    assert.equal(bone.name, "mixamorig" + bare);
    bone.position.set(pos[0], pos[1], pos[2]);
    if (parentBare) bonesByBare.get(parentBare).add(bone);
    else root.add(bone);
    bonesByBare.set(bare, bone);
    boneList.push(bone);
  }
  const meshGeo = new THREE.BufferGeometry();
  meshGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array([0, 0, 0, 0, 1, 0, 1, 0, 0]), 3));
  const skinned = new THREE.SkinnedMesh(meshGeo, new THREE.MeshStandardMaterial());
  skinned.add(bonesByBare.get("Hips"));
  root.add(skinned);
  const skeleton = new THREE.Skeleton(boneList);
  skinned.bind(skeleton);

  const currentGroup = new THREE.Group();
  currentGroup.add(root);
  sandbox.ViewKit.captureRestPose(root);

  // Mount playback.js in a minimal viewer closure around currentGroup.
  const notifications = [];
  const harness = vm.runInContext(
    `(function(currentGroup, notifyLog) {
      let mixer = null;
      let activeAction = null;
      let currentClips = [];
      let skeletonHelper = null;
      let baseOverlayState = {};
      let layeredOutfits = new Map();
      let brush = { tool: "orbit" };
      let state = {
        currentAnimation: "bind",
        animSpeed: 1,
        animPaused: false,
        animLoop: true,
        animSteppedFps: null,
        animStepAccum: 0,
        skeletonVisible: false,
      };
      function notifyAnimationState(reason) { notifyLog.push({ ...getAnimationState(), reason }); }
      function syncRefLayerToPlayback() {}
      function updateContactShadow() {}
      ${playbackSrc}
      return {
        playAnimation, playClipData, stopClipData, setAnimationInPlace, getAnimationState,
        advance(dt) { if (mixer) mixer.update(dt); },
        getActiveClip() { return activeAction ? activeAction.getClip() : null; },
      };
    })`,
    ctx,
    { filename: "viewer/playback.js" },
  )(currentGroup, notifications);

  // Build a clip with bare bone names, limb rotations, and forward root motion.
  const frames = 30;
  const qRot = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 3);
  const makeClip = (name, dz) => {
    const joints = {};
    for (const [bare] of BONES) {
      const r = [];
      for (let i = 0; i < frames; i++) {
        const t = i / (frames - 1);
        const q = new THREE.Quaternion().slerp(qRot, t);
        r.push([q.x, q.y, q.z, q.w]);
      }
      joints[bare] = { r };
    }
    const rootTrack = Array.from({ length: frames }, (_, i) => [0, 0.05 * Math.sin(i / 5), (dz * i) / (frames - 1)]);
    return { name, fps: 30, loop: false, play: "once", in_place: false, joints, root: rootTrack };
  };

  assert.equal(harness.playClipData(makeClip("Walk take 1", 2.0)), true);
  const threeClip = harness.getActiveClip();
  const quatTracks = threeClip.tracks.filter((t) => t.name.endsWith(".quaternion"));
  assert.equal(quatTracks.length, BONES.length, "all 22 humanoid bones must bind quaternion tracks");
  assert.ok(quatTracks.some((t) => t.name === "mixamorigLeftArm.quaternion"));
  assert.ok(quatTracks.some((t) => t.name === "mixamorigRightUpLeg.quaternion"));

  // Advance to end of clip: both limbs rotate AND Hips translates forward by +2.0m.
  harness.advance(1.0);
  const hips = bonesByBare.get("Hips");
  const leftArm = bonesByBare.get("LeftArm");
  const rightUpLeg = bonesByBare.get("RightUpLeg");
  assert.ok(Math.abs(hips.position.z - 2.0) < 0.05, `expected hips.z ~ 2.0, got ${hips.position.z}`);
  assert.ok(leftArm.quaternion.angleTo(new THREE.Quaternion()) > 0.9, "LeftArm must rotate during playback");
  assert.ok(rightUpLeg.quaternion.angleTo(new THREE.Quaternion()) > 0.9, "RightUpLeg must rotate during playback");

  // Previewing a second take must NOT compound root motion on top of Take 1's displaced position.
  assert.equal(harness.playClipData(makeClip("Walk take 2", 1.5)), true);
  assert.ok(Math.abs(hips.position.z) < 1e-4, `frame 0 of take 2 should start at rest z=0, got ${hips.position.z}`);
  harness.advance(1.0);
  assert.ok(Math.abs(hips.position.z - 1.5) < 0.05, `expected hips.z ~ 1.5 (not 3.5), got ${hips.position.z}`);

  // Toggling In Place keeps Hips XZ at rest while preserving limb rotation.
  harness.setAnimationInPlace(true);
  assert.ok(Math.abs(hips.position.z) < 1e-4, `in_place must keep hips.z at rest 0, got ${hips.position.z}`);
  assert.ok(leftArm.quaternion.angleTo(new THREE.Quaternion()) > 0.9, "in_place must keep limb rotations");

  // Stopping preview must completely reset root motion AND all limb rotations back to bind pose.
  assert.equal(harness.stopClipData(), true);
  assert.ok(Math.abs(hips.position.x) < 1e-6 && Math.abs(hips.position.y - 0.92) < 1e-6 && Math.abs(hips.position.z) < 1e-6,
    `stopClipData must reset Hips position to [0, 0.92, 0], got ${hips.position.toArray()}`);
  assert.ok(leftArm.quaternion.angleTo(new THREE.Quaternion()) < 1e-6, "stopClipData must reset LeftArm rotation");
  assert.ok(rightUpLeg.quaternion.angleTo(new THREE.Quaternion()) < 1e-6, "stopClipData must reset RightUpLeg rotation");
  assert.equal(harness.getAnimationState().clip, "bind");

  // Returning to "bind" directly via playAnimation("bind") also resets root motion & rotations.
  assert.equal(harness.playClipData(makeClip("Walk take 3", 3.0)), true);
  harness.advance(1.0);
  assert.ok(hips.position.z > 2.5);
  assert.equal(harness.playAnimation("bind"), true);
  assert.ok(Math.abs(hips.position.z) < 1e-6 && Math.abs(hips.position.y - 0.92) < 1e-6,
    `playAnimation('bind') must reset Hips position, got ${hips.position.toArray()}`);
  assert.ok(leftArm.quaternion.angleTo(new THREE.Quaternion()) < 1e-6, "playAnimation('bind') must reset LeftArm rotation");
});
