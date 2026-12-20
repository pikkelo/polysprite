import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const PS_UI_PATH = path.join(REPO_ROOT, "app", "ui", "js", "ps_ui.js");

function createDomHarness() {
  class NodeStub {
    constructor(tag = "", nodeType = 1) {
      this.nodeType = nodeType;
      this.tagName = String(tag || "").toUpperCase();
      this.children = [];
      this.childNodes = this.children;
      this.parentNode = null;
      this.parentElement = null;
      this.style = {
        setProperty(k, v) { this[k] = v; },
      };
      this.dataset = {};
      this.attributes = new Map();
      this._listeners = new Map();
      this._classes = new Set();
      this._text = "";
      this.hidden = false;
      this.disabled = false;
      this.tabIndex = -1;
      this.clientWidth = 0;
      this.clientHeight = 0;
      this.offsetWidth = 0;
      this.offsetHeight = 0;
      this._rect = null;
      this.capturedPointers = new Set();

      const classes = this._classes;
      this.classList = {
        add: (...names) => names.filter(Boolean).forEach((n) => classes.add(n)),
        remove: (...names) => names.filter(Boolean).forEach((n) => classes.delete(n)),
        toggle: (n, force) => {
          if (force === undefined) {
            if (classes.has(n)) { classes.delete(n); return false; }
            classes.add(n);
            return true;
          }
          if (force) classes.add(n);
          else classes.delete(n);
          return !!force;
        },
        contains: (n) => classes.has(n),
      };
    }
    get className() { return Array.from(this._classes).join(" "); }
    set className(v) {
      this._classes.clear();
      String(v || "").split(/\s+/).filter(Boolean).forEach((c) => this._classes.add(c));
    }
    get textContent() {
      if (this.children.length) return this.children.map((c) => c.textContent).join("");
      return this._text;
    }
    set textContent(v) {
      this.children.length = 0;
      this._text = String(v ?? "");
    }
    get firstElementChild() { return this.children.find((c) => c.nodeType === 1) || null; }
    setAttribute(k, v) {
      const val = String(v);
      this.attributes.set(k, val);
      if (k === "class") this.className = val;
      if (k === "type") this.type = val;
      if (k === "autocomplete") this.autocomplete = val;
    }
    getAttribute(k) { return this.attributes.has(k) ? this.attributes.get(k) : null; }
    appendChild(child) {
      if (!child) return child;
      if (child.parentNode) child.parentNode.removeChild(child);
      child.parentNode = this;
      child.parentElement = this.nodeType === 1 ? this : null;
      this.children.push(child);
      return child;
    }
    removeChild(child) {
      const i = this.children.indexOf(child);
      if (i >= 0) {
        this.children.splice(i, 1);
        child.parentNode = null;
        child.parentElement = null;
      }
      return child;
    }
    append(...items) {
      for (const it of items) {
        if (it === null || it === undefined) continue;
        if (it instanceof NodeStub) this.appendChild(it);
        else this.appendChild(new TextStub(String(it)));
      }
    }
    replaceChildren(...items) {
      while (this.children.length) this.removeChild(this.children[0]);
      this.append(...items);
    }
    remove() {
      if (this.parentNode) this.parentNode.removeChild(this);
    }
    contains(target) {
      let cur = target;
      while (cur) {
        if (cur === this) return true;
        cur = cur.parentNode;
      }
      return false;
    }
    matches(sel) {
      return String(sel).split(",").some((part) => {
        const s = part.trim();
        if (!s) return false;
        if (s.startsWith(".")) return this._classes.has(s.slice(1));
        return this.tagName === s.toUpperCase();
      });
    }
    closest(sel) {
      let cur = this;
      while (cur && cur.nodeType === 1) {
        if (cur.matches(sel)) return cur;
        cur = cur.parentNode;
      }
      return null;
    }
    querySelectorAll(sel) {
      const out = [];
      const walk = (node) => {
        for (const ch of node.children) {
          if (ch.nodeType === 1) {
            if (ch.matches(sel)) out.push(ch);
            walk(ch);
          }
        }
      };
      walk(this);
      return out;
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
    getBoundingClientRect() {
      if (this._rect) return { ...this._rect };
      return { left: 0, top: 0, width: this.clientWidth || this.width || 0, height: this.clientHeight || this.height || 0 };
    }
    setPointerCapture(id) { this.capturedPointers.add(id); }
    releasePointerCapture(id) { this.capturedPointers.delete(id); }
    addEventListener(type, fn, opts) {
      const cap = typeof opts === "boolean" ? opts : !!(opts && opts.capture);
      const key = `${type}:${cap ? "c" : "b"}`;
      if (!this._listeners.has(key)) this._listeners.set(key, new Set());
      this._listeners.get(key).add(fn);
    }
    removeEventListener(type, fn, opts) {
      const cap = typeof opts === "boolean" ? opts : !!(opts && opts.capture);
      const key = `${type}:${cap ? "c" : "b"}`;
      this._listeners.get(key)?.delete(fn);
    }
    dispatch(type, ev = {}) {
      const e = {
        type,
        target: this,
        defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() { this._stopped = true; },
        stopImmediatePropagation() { this._stopped = true; },
        ...ev,
      };
      for (const phase of ["c", "b"]) {
        const set = this._listeners.get(`${type}:${phase}`);
        if (set) for (const fn of Array.from(set)) fn(e);
      }
      if (type === "click" && typeof this.onclick === "function") this.onclick(e);
      return e;
    }
  }

  class TextStub extends NodeStub {
    constructor(text) {
      super("", 3);
      this._text = String(text ?? "");
    }
  }

  class CanvasStub extends NodeStub {
    constructor() {
      super("canvas", 1);
      this.width = 0;
      this.height = 0;
      this._ops = [];
      this._ctx = {
        imageSmoothingEnabled: true,
        fillStyle: "",
        clearRect: (...a) => this._ops.push(["clearRect", ...a]),
        fillRect: (...a) => this._ops.push(["fillRect", ...a]),
      };
    }
    getContext(kind) { return kind === "2d" ? this._ctx : null; }
  }

  const documentElement = new NodeStub("html");
  const body = new NodeStub("body");
  documentElement.appendChild(body);

  const docListeners = new Map();
  const winListeners = new Map();
  const makeBus = (map) => ({
    addEventListener(type, fn) {
      if (!map.has(type)) map.set(type, new Set());
      map.get(type).add(fn);
    },
    removeEventListener(type, fn) { map.get(type)?.delete(fn); },
    dispatch(type, ev = {}) {
      const e = {
        type,
        target: body,
        defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() {},
        ...ev,
      };
      const set = map.get(type);
      if (set) for (const fn of Array.from(set)) fn(e);
      return e;
    },
    listenerCount(type) { return map.get(type)?.size || 0; },
  });

  const docBus = makeBus(docListeners);
  const winBus = makeBus(winListeners);

  const document = {
    readyState: "complete",
    documentElement,
    body,
    createElement: (tag) => String(tag).toLowerCase() === "canvas" ? new CanvasStub() : new NodeStub(tag),
    createElementNS: (_ns, tag) => new NodeStub(tag),
    createTextNode: (t) => new TextStub(t),
    querySelectorAll: (sel) => documentElement.querySelectorAll(sel),
    querySelector: (sel) => documentElement.querySelector(sel),
    ...docBus,
  };

  const windowObj = {
    devicePixelRatio: 1,
    innerWidth: 1366,
    innerHeight: 768,
    matchMedia: () => ({ addEventListener() {}, removeEventListener() {} }),
    ...winBus,
  };

  const sandbox = {
    window: windowObj,
    document,
    Node: NodeStub,
    HTMLElement: NodeStub,
    Element: NodeStub,
    Uint8Array,
    Uint32Array,
    DataView,
    Buffer,
    console,
    setTimeout,
    clearTimeout,
    requestAnimationFrame: (fn) => setTimeout(fn, 0),
  };
  windowObj.window = windowObj;
  windowObj.document = document;

  const src = fs.readFileSync(PS_UI_PATH, "utf8");
  vm.runInNewContext(src, sandbox, { filename: "ps_ui.js" });
  return { sandbox, PsUi: sandbox.window.PsUi, document, window: windowObj, NodeStub, CanvasStub };
}

test("selecting an inpaint copy keeps the next concept's draft", async () => {
  const { sandbox } = createDomHarness();
  const project = { path: "hero" };
  const uiState = { project, conceptSettingsId: "smooth" };
  const noop = () => {};
  let filled;
  sandbox.ps = { on: noop, state: { get: () => ({ project }) }, assets: { url: async url => url } };
  vm.runInNewContext(fs.readFileSync(path.join(REPO_ROOT, "plugins/shared-2d/ui/extra_screens.js"), "utf8"), sandbox);
  Object.assign(sandbox, {
    uiState, $: () => null, xsRestoreSeeds: noop,
    syncPadFromRow: noop, renderCharacterIdentity: noop, schedulePromptPreview: noop,
    ppalNoteSnapshot: noop, renderConceptView: noop,
    fillConceptCards: (row, force) => { filled = [row.id, force]; },
  });
  vm.runInNewContext(fs.readFileSync(path.join(REPO_ROOT, "plugins/concept/ui/concept_page.js"), "utf8"), sandbox);
  const concepts = [{ id: "smooth" }, { id: "copy" }];
  await sandbox.applySessionSnapshot({ project, concepts, concept_result_id: "copy" });
  assert.equal(uiState.selectedConceptId, "copy");
  assert.deepEqual(filled, ["smooth", false]);
});

test("a piece shows its description only when it differs from its name", () => {
  const { sandbox } = createDomHarness();
  sandbox.ps = { on() {} };
  for (const file of ["card_rows.js", "extra_screens.js"]) {
    vm.runInNewContext(fs.readFileSync(path.join(REPO_ROOT, "plugins/shared-2d/ui", file), "utf8"), sandbox);
  }
  const row = sandbox.xsOptionsRow({ tools: [] });
  const labels = caption => {
    row.sync({ name: "Scarf", caption, picked: true, els: [] });
    return row.el.children[0].children.slice(0, -1).map(el => el.textContent);
  };
  assert.deepEqual(labels("Scarf"), ["Scarf"]);
  assert.deepEqual(labels("Red wool"), ["Scarf", "Red wool"]);
});

test("ps.ui.zoomPan wraps content, supports integer wheel zoom around cursor, pan gestures, fit/reset, clientToPixel, and destroy", () => {
  const { PsUi, document, window } = createDomHarness();
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;

  const zp = PsUi.zoomPan(canvas, { checkerboard: true });
  assert.ok(zp.el.classList.contains("ps-zoompan"));
  assert.ok(zp.el.classList.contains("checkerboard"));
  zp.el.clientWidth = 400;
  zp.el.clientHeight = 300;
  zp.el._rect = { left: 100, top: 50, width: 400, height: 300 };

  // fit() centers the 64x64 canvas inside 400x300 (with 16px pad -> avail 368x268 -> floor(268/64) = 4x)
  const fitted = zp.fit(16);
  assert.equal(fitted.scale, 4);
  assert.equal(fitted.x, Math.round((400 - 64 * 4) * 0.5)); // 72
  assert.equal(fitted.y, Math.round((300 - 64 * 4) * 0.5)); // 22

  // clientToPixel maps center of canvas (pixel 32,32) accurately
  const centerClientX = 100 + fitted.x + 32.5 * fitted.scale;
  const centerClientY = 50 + fitted.y + 32.5 * fitted.scale;
  const pxCenter = zp.clientToPixel(centerClientX, centerClientY, 64, 64);
  assert.deepEqual({ ...pxCenter }, { x: 32, y: 32, inside: true });
  const pxOut = zp.clientToPixel(100, 50, 64, 64);
  assert.equal(pxOut.inside, false);

  // Wheel zoom up snaps to integer 5x and keeps the pixel under the pointer fixed!
  zp.el.dispatch("wheel", { deltaY: -100, clientX: centerClientX, clientY: centerClientY });
  assert.equal(zp.getTransform().scale, 5);
  const afterWheel = zp.clientToPixel(centerClientX, centerClientY, 64, 64);
  assert.deepEqual({ ...afterWheel }, { x: 32, y: 32, inside: true });

  // Middle-click drag pans cleanly
  const beforePan = zp.getTransform();
  zp.el.dispatch("pointerdown", { button: 1, pointerId: 7, clientX: 200, clientY: 150 });
  window.dispatch("pointermove", { pointerId: 7, clientX: 230, clientY: 170 });
  window.dispatch("pointerup", { pointerId: 7, clientX: 230, clientY: 170 });
  assert.equal(zp.getTransform().x, beforePan.x + 30);
  assert.equal(zp.getTransform().y, beforePan.y + 20);

  // Space + left drag pans cleanly
  const beforeSpace = zp.getTransform();
  window.dispatch("keydown", { code: "Space", key: " " });
  zp.el.dispatch("pointerdown", { button: 0, pointerId: 8, clientX: 200, clientY: 150 });
  window.dispatch("pointermove", { pointerId: 8, clientX: 180, clientY: 140 });
  window.dispatch("pointerup", { pointerId: 8, clientX: 180, clientY: 140 });
  window.dispatch("keyup", { code: "Space", key: " " });
  assert.equal(zp.getTransform().x, beforeSpace.x - 20);
  assert.equal(zp.getTransform().y, beforeSpace.y - 10);

  // reset() returns to 1x centered
  zp.reset();
  assert.equal(zp.getTransform().scale, 1);
  assert.equal(zp.getTransform().x, Math.round((400 - 64) * 0.5));

  // destroy() unhooks window listeners
  const moveBefore = window.listenerCount("pointermove");
  zp.destroy();
  assert.equal(window.listenerCount("pointermove"), moveBefore - 1);
});

test("ps.ui.pixelBrush rasterizes Bresenham strokes, erases, exposes mask copy, and exports valid PNG bytes & data URL", async () => {
  const { PsUi, window } = createDomHarness();
  const strokes = [];
  const brush = PsUi.pixelBrush({
    width: 16,
    height: 16,
    size: 1,
    mode: "paint",
    onStroke: (st) => strokes.push(st),
  });
  brush.canvas._rect = { left: 0, top: 0, width: 16, height: 16 };

  // Diagonal Bresenham line from (1, 1) to (5, 5)
  brush.canvas.dispatch("pointerdown", { button: 0, pointerId: 1, clientX: 1.5, clientY: 1.5 });
  window.dispatch("pointermove", { pointerId: 1, clientX: 5.5, clientY: 5.5 });
  window.dispatch("pointerup", { pointerId: 1, clientX: 5.5, clientY: 5.5 });

  assert.equal(strokes.length, 1);
  assert.equal(strokes[0].mode, "paint");
  assert.deepEqual({ ...strokes[0].bounds }, { minX: 1, minY: 1, maxX: 5, maxY: 5 });
  assert.equal(strokes[0].before.reduce((a, b) => a + b, 0), 0);
  assert.equal(strokes[0].after.reduce((a, b) => a + b, 0), 5);
  for (let i = 1; i <= 5; i++) {
    assert.equal(strokes[0].mask[i * 16 + i], 1, `pixel (${i},${i}) painted`);
  }

  // getMask() returns an independent copy
  const copy = brush.getMask();
  copy[0] = 1;
  assert.equal(brush.getMask()[0], 0);

  // Erase mode removes painted pixels cleanly
  brush.setMode("erase");
  brush.setSize(3);
  brush.canvas.dispatch("pointerdown", { button: 0, pointerId: 2, clientX: 3.5, clientY: 3.5 });
  window.dispatch("pointerup", { pointerId: 2, clientX: 3.5, clientY: 3.5 });
  assert.equal(strokes.length, 2);
  assert.equal(strokes[1].mode, "erase");
  assert.equal(brush.getMask()[3 * 16 + 3], 0);
  assert.equal(brush.getMask()[1 * 16 + 1], 1);

  // toPngBytes() & toPngDataUrl() return genuine PNG data with matching IHDR dimensions
  const pngBytes = await brush.toPngBytes();
  assert.ok(pngBytes instanceof Uint8Array);
  assert.deepEqual(Array.from(pngBytes.subarray(0, 8)), [137, 80, 78, 71, 13, 10, 26, 10]);
  const dv = new DataView(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength);
  assert.equal(dv.getUint32(16, false), 16, "PNG IHDR width");
  assert.equal(dv.getUint32(20, false), 16, "PNG IHDR height");
  assert.ok(brush.toPngDataUrl().startsWith("data:image/png;base64,"));

  // setMask() & clear()
  const custom = new Uint8Array(16 * 16);
  custom[7] = 1;
  brush.setMask(custom);
  assert.equal(brush.getMask()[7], 1);
  assert.equal(brush.getMask()[1 * 16 + 1], 0);
  brush.clear();
  assert.equal(brush.getMask().reduce((a, b) => a + b, 0), 0);

  brush.destroy();
});

test("disableNativeAutocomplete sets autocomplete='off' on text/search/number/textarea/form elements", () => {
  const { sandbox, document } = createDomHarness();
  const form = document.createElement("form");
  const txt = document.createElement("input");
  txt.setAttribute("type", "text");
  const num = document.createElement("input");
  num.setAttribute("type", "number");
  const chk = document.createElement("input");
  chk.setAttribute("type", "checkbox");
  const ta = document.createElement("textarea");
  form.append(txt, num, chk, ta);
  document.body.appendChild(form);

  sandbox.disableNativeAutocomplete(form);
  assert.equal(form.getAttribute("autocomplete"), "off");
  assert.equal(txt.getAttribute("autocomplete"), "off");
  assert.equal(num.getAttribute("autocomplete"), "off");
  assert.equal(ta.getAttribute("autocomplete"), "off");
  assert.equal(chk.getAttribute("autocomplete"), null);
});

test("ps.ui.button and hudButton honour the disabled option", () => {
  const { PsUi: ui } = createDomHarness();
  assert.equal(ui.button("Run", { disabled: true }).disabled, true);
  assert.equal(ui.button("Run").disabled, false);
  assert.equal(ui.hudButton("Reroll", { disabled: true }).disabled, true);
});
