// Unit & contract tests for `plugins/sprite` (unified 2D Sprites workflow plugin):
// - Manifest, idempotent projectKinds, Primary #15 screen, CSP/UX rules
// - All 4 group modes (sprites, portraits, layers, scenes) for both characters and props
// - 1x quantized diff-pixel layer extraction (`diff === 0` -> `alpha = 0`, mask dilation)
// - `sprite.inpaint`, `sprite.apply_edits`, `sprite.add` handoff, `sprite.post` hook, `export.files`
// - Graceful operation when `concept` plugin is disabled/absent (direct PNG upload + sprite derivation)

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

class MockActionError extends Error {
  constructor(message, opts = {}) {
    super(String(message));
    this.name = "ActionError";
    this.code = opts.code || "bad_request";
    this.status = opts.status || (this.code === "not_found" ? 404 : 400);
    this.field = opts.field || null;
  }
}
globalThis.ActionError = MockActionError;
globalThis.definePlugin = (decl) => decl;

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..", "..");

import animaPlugin from "../../plugins/anima/plugin.js";
import { autoPromptTags } from "../../plugins/shared-2d/generate2d.js";
import { buildMvPaintArgs } from "../../plugins/lowpoly/lib/texture.js";
import spritePlugin from "../../plugins/sprite/plugin.js";
import { readConcept } from "../../plugins/sprite/lib/items.js";
import { compositeStack1x, extractDiffLayer1x } from "../../plugins/sprite/lib/layers.js";

// Lightweight raw-RGBA fake PNG container for fast deterministic pixel tests.
function packImg(w, h, rgba) {
  const buf = new Uint8Array(8 + w * h * 4);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, w, false);
  dv.setUint32(4, h, false);
  buf.set(rgba, 8);
  return buf;
}

function unpackImg(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const w = dv.getUint32(0, false);
  const h = dv.getUint32(4, false);
  return { w, h, data: new Uint8Array(u8.subarray(8, 8 + w * h * 4)) };
}

function solidImg(w, h, [r, g, b, a]) {
  const data = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    data[i * 4] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = a;
  }
  return packImg(w, h, data);
}

// Minimal NumPy-compatible ctx.nd implementation covering the exact ops used in `lib/layers.js` and `lib/generate.js`.
function makeNd(blobs, createBlob) {
  function parseSlice(spec, len) {
    const s = spec.trim();
    if (s === ":") return { kind: "slice", start: 0, stop: len };
    if (s.includes(":")) {
      const [a, b] = s.split(":");
      const start = a === "" ? 0 : Number(a);
      const stop = b === "" ? len : Number(b);
      return { kind: "slice", start: Math.max(0, start), stop: Math.min(len, stop) };
    }
    return { kind: "index", index: Number(s) };
  }

  class Arr {
    constructor(dtype, shape, data) {
      this.dtype = dtype;
      this.shape = shape.slice();
      this.ndim = shape.length;
      this.size = shape.reduce((a, b) => a * b, 1);
      this.data = data;
    }
    copy() {
      const Ctor = this.data.constructor;
      return new Arr(this.dtype, this.shape, new Ctor(this.data));
    }
    astype(dtype) {
      const Ctor = dtype === "float32" ? Float32Array : Uint8Array;
      const out = new Ctor(this.size);
      for (let i = 0; i < this.size; i++) out[i] = this.data[i];
      return new Arr(dtype, this.shape, out);
    }
    get(sel) {
      if (sel instanceof Arr && sel.dtype === "bool") {
        // Return masked elements along leading spatial axes.
        const trail = this.shape.length === 3 ? this.shape[2] : 1;
        const vals = [];
        for (let i = 0; i < sel.size; i++) {
          if (sel.data[i]) {
            for (let c = 0; c < trail; c++) vals.push(this.data[i * trail + c]);
          }
        }
        return new Arr(this.dtype, [vals.length / trail, ...(trail > 1 ? [trail] : [])], new this.data.constructor(vals));
      }
      const parts = String(sel).split(",").map((p, i) => parseSlice(p, this.shape[i]));
      if (this.ndim === 2) {
        const [h, w] = this.shape;
        const [py, px] = parts;
        const y0 = py.kind === "slice" ? py.start : py.index;
        const y1 = py.kind === "slice" ? py.stop : py.index + 1;
        const x0 = px.kind === "slice" ? px.start : px.index;
        const x1 = px.kind === "slice" ? px.stop : px.index + 1;
        const nh = y1 - y0;
        const nw = x1 - x0;
        const out = new this.data.constructor(nh * nw);
        for (let y = 0; y < nh; y++) {
          for (let x = 0; x < nw; x++) {
            out[y * nw + x] = this.data[(y0 + y) * w + (x0 + x)];
          }
        }
        return new Arr(this.dtype, [nh, nw], out);
      }
      const [h, w, ch] = this.shape;
      const [py, px, pc] = parts;
      const y0 = py.kind === "slice" ? py.start : py.index;
      const y1 = py.kind === "slice" ? py.stop : py.index + 1;
      const x0 = px.kind === "slice" ? px.start : px.index;
      const x1 = px.kind === "slice" ? px.stop : px.index + 1;
      const nh = y1 - y0;
      const nw = x1 - x0;
      if (pc.kind === "index") {
        const out = new this.data.constructor(nh * nw);
        for (let y = 0; y < nh; y++) {
          for (let x = 0; x < nw; x++) out[y * nw + x] = this.data[((y0 + y) * w + (x0 + x)) * ch + pc.index];
        }
        return new Arr(this.dtype, [nh, nw], out);
      }
      const nc = pc.stop - pc.start;
      const out = new this.data.constructor(nh * nw * nc);
      for (let y = 0; y < nh; y++) {
        for (let x = 0; x < nw; x++) {
          for (let c = 0; c < nc; c++) {
            out[(y * nw + x) * nc + c] = this.data[((y0 + y) * w + (x0 + x)) * ch + (pc.start + c)];
          }
        }
      }
      return new Arr(this.dtype, [nh, nw, nc], out);
    }
    set(sel, val) {
      if (sel instanceof Arr && sel.dtype === "bool") {
        const trail = this.shape.length === 3 ? this.shape[2] : 1;
        let k = 0;
        for (let i = 0; i < sel.size; i++) {
          if (!sel.data[i]) continue;
          for (let c = 0; c < trail; c++) {
            this.data[i * trail + c] = val instanceof Arr ? val.data[k * trail + c] : val;
          }
          k++;
        }
        return;
      }
      if (this.ndim === 2) {
        const [h, w] = this.shape;
        const [py, px] = String(sel).split(",").map((p, i) => parseSlice(p, this.shape[i]));
        const nh = py.stop - py.start;
        const nw = px.stop - px.start;
        for (let y = 0; y < nh; y++) {
          for (let x = 0; x < nw; x++) {
            this.data[(py.start + y) * w + (px.start + x)] = val instanceof Arr ? val.data[y * nw + x] : val;
          }
        }
      }
    }
    _bin(other, fn, outDtype = this.dtype) {
      const Ctor = outDtype === "float32" ? Float32Array : Uint8Array;
      const out = new Ctor(this.size);
      const isArr = other instanceof Arr;
      if (isArr && other.ndim === 3 && this.ndim === 3 && other.shape[2] === 1 && this.shape[2] > 1) {
        const ch = this.shape[2];
        for (let i = 0; i < this.size; i++) out[i] = fn(this.data[i], other.data[Math.floor(i / ch)]);
      } else {
        for (let i = 0; i < this.size; i++) out[i] = fn(this.data[i], isArr ? other.data[i] : other);
      }
      return new Arr(outDtype, this.shape, out);
    }
    eq(b) { return this._bin(b, (x, y) => (x === y ? 1 : 0), "bool"); }
    ne(b) { return this._bin(b, (x, y) => (x !== y ? 1 : 0), "bool"); }
    gt(b) { return this._bin(b, (x, y) => (x > y ? 1 : 0), "bool"); }
    or(b) { return this._bin(b, (x, y) => ((x || y) ? 1 : 0), "bool"); }
    and(b) { return this._bin(b, (x, y) => ((x && y) ? 1 : 0), "bool"); }
    not() { return this._bin(0, (x) => (x ? 0 : 1), "bool"); }
    add(b) { return this._bin(b, (x, y) => x + y); }
    sub(b) { return this._bin(b, (x, y) => x - y); }
    mul(b) { return this._bin(b, (x, y) => x * y); }
    div(b) { return this._bin(b, (x, y) => x / y); }
    neg() { return this._bin(0, (x) => -x); }
    maximum(b) { return this._bin(b, (x, y) => Math.max(x, y)); }
    round() { return this._bin(0, (x) => Math.round(x)); }
    clip(lo, hi) { return this._bin(0, (x) => Math.max(lo, Math.min(hi, x))); }
    any({ axis = -1 } = {}) {
      if (axis === -1 && this.ndim === 3) {
        const [h, w, ch] = this.shape;
        const out = new Uint8Array(h * w);
        for (let i = 0; i < h * w; i++) {
          let hit = 0;
          for (let c = 0; c < ch; c++) if (this.data[i * ch + c]) hit = 1;
          out[i] = hit;
        }
        return new Arr("bool", [h, w], out);
      }
      return this.data.some((v) => v !== 0);
    }
    countNonzero() {
      let n = 0;
      for (let i = 0; i < this.size; i++) if (this.data[i]) n++;
      return n;
    }
    toImage() {
      const [h, w] = this.shape;
      return createBlob(packImg(w, h, this.data));
    }
  }

  return {
    fromImage(blob) {
      const { w, h, data } = unpackImg(blobs.get(blob.$blob));
      return new Arr("uint8", [h, w, 4], data);
    },
    where(cond, x, y) {
      const ref = x instanceof Arr ? x : y;
      const out = new ref.data.constructor(ref.size);
      const ch = ref.ndim === 3 && cond.ndim === 3 && cond.shape[2] === 1 ? ref.shape[2] : 1;
      for (let i = 0; i < ref.size; i++) {
        const c = cond.data[Math.floor(i / ch)];
        out[i] = c ? (x instanceof Arr ? x.data[i] : x) : (y instanceof Arr ? y.data[i] : y);
      }
      return new Arr(ref.dtype, ref.shape, out);
    },
    concatenate(arrs, { axis = -1 } = {}) {
      const ax = axis < 0 ? arrs[0].ndim + axis : axis;
      if (ax === 2) {
        const [h, w] = arrs[0].shape;
        const totalC = arrs.reduce((s, a) => s + a.shape[2], 0);
        const out = new arrs[0].data.constructor(h * w * totalC);
        for (let i = 0; i < h * w; i++) {
          let off = 0;
          for (const a of arrs) {
            const ch = a.shape[2];
            for (let c = 0; c < ch; c++) out[i * totalC + off + c] = a.data[i * ch + c];
            off += ch;
          }
        }
        return new Arr(arrs[0].dtype, [h, w, totalC], out);
      }
      if (ax === 1) {
        const h = arrs[0].shape[0];
        const ch = arrs[0].shape[2];
        const totalW = arrs.reduce((s, a) => s + a.shape[1], 0);
        const out = new arrs[0].data.constructor(h * totalW * ch);
        for (let y = 0; y < h; y++) {
          let xOff = 0;
          for (const a of arrs) {
            const aw = a.shape[1];
            out.set(a.data.subarray(y * aw * ch, (y + 1) * aw * ch), (y * totalW + xOff) * ch);
            xOff += aw;
          }
        }
        return new Arr(arrs[0].dtype, [h, totalW, ch], out);
      }
      throw new Error(`Unsupported concat axis ${axis}`);
    },
    withTemporaryArrays(fn) {
      return fn();
    },
  };
}

test("Pixel Art uses the chosen file once for generation, paint and sprites and keeps pixel tags", async () => {
  const ctx = makeCtx();
  const file = "loras/trial.safetensors";
  const alias = "loras/pixel_art.safetensors";
  const data = new Map();
  const calls = [];
  const image = ctx._createBlob(solidImg(8, 8, [220, 40, 60, 255]));
  ctx.me = {
    data: { exists: k => data.has(k), readJson: k => data.get(k), writeJson: (k, v) => data.set(k, v) },
    modelList: (_, sub) => sub === "loras" ? [{ rel: file }, { rel: alias }] : [],
    modelMetadata: () => ({}),
    modelHas: () => true,
    modelPath: () => ({ installed: true, token: "$model:anima" }),
  };
  ctx.gpu = {
    vram: () => ({}), lastRun: () => null,
    call(endpoint, body) {
      calls.push({ endpoint, body });
      return { $out_blobs: { out_path: image, view_0: image } };
    },
  };
  const call = ctx.call;
  ctx.call = (id, args) => animaPlugin.actions[id]?.run(ctx, args) ?? call(id, args);
  await ctx.call("anima.pixel_lora.set", { file });
  await ctx.call("anima.lora_triggers.set", { saved: { [file]: { strength: 0.75 } } });
  const info = await ctx.call("anima.info", {});
  assert.equal(info.default_lora, alias);
  assert.deepEqual(info.style_loras, []);
  assert.deepEqual((await ctx.call("anima.loras", {})).all_loras, [alias]);
  const loras = [[alias, 1], [file, 1]];
  const prompt = autoPromptTags(ctx, "sword", loras, false, {}, info.style_loras);
  const gen = await ctx.call("anima.generate", { prompt, loras });
  assert.equal(gen.pixel_lora_file, file);
  const paint = await buildMvPaintArgs(ctx, {
    layout: { pos_blobs: [image], nrm_blobs: [image] }, ref: image, cfg: {}, quality: {},
    res: 768, steps: 5, seed: 42, prompt: "sword", pixelLora: true,
  });
  await ctx.call("anima.mvpaint", paint);
  const sprite = await spritePlugin.actions["sprite.generate"].run(ctx, { group_id: "sprites", prompt: "sword" });
  assert.equal(sprite.generated[0].pixel_lora_file, file);
  assert.deepEqual(calls.map(c => c.endpoint), ["/anima/generate", "/anima/mvpaint", "/anima/generate"]);
  for (const { body } of calls) {
    assert.deepEqual(body.loras, [{ path: "$model:anima/" + file, strength: 0.75 }]);
    assert.match(body.prompt, /pixel art/);
  }
  const run = (name, args) => spritePlugin.actions[name].run(ctx, args);
  const group_id = "sprites";
  const redraw = item => run("sprite.restyle_preview", { group_id, item_id: item.id, use_img2img: false });
  await ctx.call("anima.pixel_lora.set", { file: alias });
  const preview = await redraw(sprite.generated[0]);
  assert.equal(preview.from_seed, true);
  const applied = await run("sprite.inpaint_apply", { group_id, item_id: preview.item_id, from_seed: preview.from_seed,
    image_b64: preview.image_b64, pixel_lora_file: preview.pixel_lora_file });
  assert.equal(applied.item.pixel_lora_file, alias);
  const { generated: [styled] } = await run("sprite.generate", { group_id, prompt: "sword", lora_name: file });
  await ctx.call("anima.pixel_lora.set", { file });
  assert.equal((await redraw(styled)).from_seed, true);
  assert.deepEqual(calls.at(-1).body.loras, calls[0].body.loras);
  ctx.me.modelHas = (_, rel) => rel !== file;
  assert.equal((await ctx.call("anima.models", { loras: [[alias, 1]] })).pixel_lora_file, alias);
});

function makeCtx({
  kind = "character",
  conceptEnabled = true,
  conceptImage = null,
  paletteRgb = [],
  animaHandler = null,
  hookHandler = null,
} = {}) {
  const blobs = new Map();
  let bSeq = 1;
  const createBlob = (bytes) => {
    const id = `b${bSeq++}`;
    blobs.set(id, new Uint8Array(bytes));
    return { $blob: id };
  };
  const projectFiles = new Map();
  const exportsWritten = new Map();
  const animaCalls = [];
  const hookCalls = [];
  let extState = {};
  const conceptBlob = conceptImage ? createBlob(conceptImage) : createBlob(solidImg(8, 8, [60, 120, 200, 255]));

  const ctx = {
    project: {
      info: () => ({ kind, path: "demo", name: "demo", title: "Demo Hero" }),
      data: () => ({ character: { character_name: "Demo Hero", gender_tag: "1girl", appearance_tags: "blue hair" } }),
      ext: () => JSON.parse(JSON.stringify(extState)),
      setExt: (patch) => {
        extState = { ...extState, ...JSON.parse(JSON.stringify(patch)) };
      },
      activeVariant: () => "default",
      listVariants: () => ["default"],
    },
    projectData: {
      exists: (k) => projectFiles.has(k),
      readBlob: (k) => createBlob(projectFiles.get(k)),
      writeBlob: (k, h) => projectFiles.set(k, new Uint8Array(blobs.get(h.$blob))),
      read: (k) => projectFiles.get(k),
    },
    exports: {
      writeNewBlob(name, h) {
        exportsWritten.set(name, new Uint8Array(blobs.get(h.$blob)));
        return { file: name, size: blobs.get(h.$blob).length };
      },
    },
    blobs: {
      create: createBlob,
      read: (h) => blobs.get(h.$blob),
    },
    // The app's ctx.nd both makes tensors and holds the array helpers.
    nd: Object.assign((dtype, shape, data) => ({ $nd: { dtype, shape }, data }), makeNd(blobs, createBlob)),
    gpu: {
      async withTurn(fn) { return fn(); },
    },
    kernels: {
      image_probe({ image }) {
        const { w, h, data } = unpackImg(blobs.get(image.$blob));
        let hasAlpha = false;
        for (let i = 3; i < data.length; i += 4) if (data[i] < 255) hasAlpha = true;
        return { width: w, height: h, has_alpha: hasAlpha };
      },
      image_info({ image }) {
        const { w, h, data } = unpackImg(blobs.get(image.$blob));
        let hasAlpha = false;
        for (let i = 3; i < data.length; i += 4) if (data[i] < 255) hasAlpha = true;
        return { width: w, height: h, has_alpha: hasAlpha, pixel_scale: 1 };
      },
      image_encode_rgba_nd({ tensor }) {
        const [h, w] = tensor.$nd.shape;
        return { blob: createBlob(packImg(w, h, new Uint8Array(tensor.data))) };
      },
      image_decode_rgba_nd({ image }) {
        const { w, h, data } = unpackImg(blobs.get(image.$blob));
        return { $nd: { shape: [h, w, 4] }, data };
      },
      image_resize({ image, width, height }) {
        const src = unpackImg(blobs.get(image.$blob));
        const out = new Uint8Array(width * height * 4);
        for (let y = 0; y < height; y++) {
          const sy = Math.min(src.h - 1, Math.floor((y * src.h) / height));
          for (let x = 0; x < width; x++) {
            const sx = Math.min(src.w - 1, Math.floor((x * src.w) / width));
            const si = (sy * src.w + sx) * 4;
            const di = (y * width + x) * 4;
            out[di] = src.data[si];
            out[di + 1] = src.data[si + 1];
            out[di + 2] = src.data[si + 2];
            out[di + 3] = src.data[si + 3];
          }
        }
        return { blob: createBlob(packImg(width, height, out)) };
      },
      image_to_white_rgb({ image }) {
        return { blob: image };
      },
      image_remove_bg({ image }) {
        return { blob: image };
      },
      image_decontaminate({ image }) {
        return { blob: image };
      },
      image_pixel_grid({ image, cutout, grid, palette }) {
        let src = unpackImg(blobs.get((cutout || image).$blob));
        const tw = grid?.width || src.w;
        const th = grid?.height || src.h;
        if (src.w !== tw || src.h !== th) {
          const resized = ctx.kernels.image_resize({ image: cutout || image, width: tw, height: th }).blob;
          src = unpackImg(blobs.get(resized.$blob));
        }
        if (Array.isArray(palette) && palette.length) {
          const out = new Uint8Array(src.data);
          for (let i = 0; i < out.length; i += 4) {
            if (out[i + 3] === 0) continue;
            let best = palette[0];
            let bestD = Infinity;
            for (const c of palette) {
              const d = (out[i] - c[0]) ** 2 + (out[i + 1] - c[1]) ** 2 + (out[i + 2] - c[2]) ** 2;
              if (d < bestD) { bestD = d; best = c; }
            }
            out[i] = best[0]; out[i + 1] = best[1]; out[i + 2] = best[2];
          }
          return { blob: createBlob(packImg(tw, th, out)) };
        }
        return { blob: createBlob(packImg(tw, th, src.data)) };
      },
      palette_extract({ colors }) {
        return { colors: Array.from({ length: colors }, (_, i) => [10 + i * 5, 20, 30]) };
      },
      zip_create({ entries }) {
        const names = Object.keys(entries).sort().join("\n");
        return { blob: createBlob(new TextEncoder().encode(`ZIP:${names}`)) };
      },
    },
    cancelled: () => false,
    progress() {},
    async call(actionId, args = {}) {
      if (actionId === "concept.list") {
        if (!conceptEnabled) throw new MockActionError("Unknown action 'concept.list'", { code: "not_found" });
        return {
          main_id: "c1",
          items: [{ id: "c1", label: "Main Look", is_main: true, width: 8, height: 8, has_cutout: true, palette: null,
            seed: 42, meta: { lora_file: "loras/pixel_art.safetensors" } }],
        };
      }
      if (actionId === "concept.read") {
        if (!conceptEnabled) throw new MockActionError("Unknown action 'concept.read'", { code: "not_found" });
        return {
          id: args.id || "c1",
          label: "Main Look",
          is_main: true,
          image: conceptBlob,
          cutout: conceptBlob,
          raw: conceptBlob,
          subject_prompt: "armored knight",
          character: { gender_tag: "1girl", appearance_tags: "blue hair" },
          style: {},
          post_cfg: {},
          palette: null,
          raw_is_1x: true,
        };
      }
      if (actionId === "anima.info") {
        return { default_unet: "anima.gguf", default_lora: "loras/pixel_art.safetensors", paths: {}, style_loras: [] };
      }
      if (actionId === "anima.loras") {
        return { loras: [{ file: "loras/gamecg.safetensors", name: "GameCG" }] };
      }
      if (actionId === "anima.generate") {
        animaCalls.push(args);
        if (animaHandler) return animaHandler(args, { createBlob });
        return { image: createBlob(solidImg(8, 8, [220, 40, 60, 255])), seed: args.seed ?? 42, interrupted: false, used_pixel_tae: true };
      }
      if (actionId === "palette.list") {
        return { classic: [{ id: "pico-8-1x", name: "Pico 8", colors: ["#ff004d"] }], mine: [] };
      }
      if (actionId === "palette.get") {
        return {
          source: paletteRgb.length ? "saved" : "none",
          rgb: paletteRgb,
          anchors: null,
          colors: paletteRgb.map(([r, g, b]) => "#" + [r, g, b].map((v) => v.toString(16).padStart(2, "0")).join("")),
          signature: paletteRgb.length ? "pal1" : "none",
          palette: paletteRgb.length ? { source: "saved", ramps: [{ name: "R", colors: ["#ff004d"] }] } : { source: "none" },
        };
      }
      throw new MockActionError(`Unknown action '${actionId}'`, { code: "not_found" });
    },
    async runHooks(stage, payload) {
      hookCalls.push({ stage, payload });
      if (hookHandler) return hookHandler(stage, payload);
      return payload;
    },
    _blobs: blobs,
    _createBlob: createBlob,
    _animaCalls: animaCalls,
    _hookCalls: hookCalls,
    _exports: exportsWritten,
    _projectFiles: projectFiles,
  };
  return ctx;
}

test("sprite manifest, primary #15 screen, idempotent projectKinds, and strict CSP/UX guards", () => {
  const toml = fs.readFileSync(path.join(ROOT, "plugins/sprite/plugin.toml"), "utf8");
  assert.match(toml, /^name\s*=\s*"sprite"/m);
  assert.match(toml, /^default\s*=\s*"on"/m);
  assert.match(toml, /^requires\s*=\s*\["anima",\s*"palette",\s*"shared-2d"\]/m);
  assert.doesNotMatch(toml, /^kinds\s*=/m);
  assert.doesNotMatch(toml, /game-ready/i);

  assert.equal(spritePlugin.screens.sprites.label, "Sprites");
  assert.equal(spritePlugin.screens.sprites.primary, true);
  assert.equal(spritePlugin.screens.sprites.order, 15);
  assert.deepEqual(spritePlugin.screens.sprites.kinds, ["character", "prop"]);
  assert.deepEqual(spritePlugin.projectKinds.character.primaryScreens, []);
  assert.deepEqual(spritePlugin.projectKinds.prop.primaryScreens, []);
  assert.equal(spritePlugin.projectKinds.character.usesVariants, true);
  assert.equal(spritePlugin.projectKinds.prop.usesVariants, true);
  assert.ok(spritePlugin.stages["sprite.post"]);

  const uiJs = fs.readFileSync(path.join(ROOT, "plugins/sprite/ui/workbench.js"), "utf8");
  const uiCss = fs.readFileSync(path.join(ROOT, "plugins/sprite/ui/workbench.css"), "utf8");
  assert.doesNotMatch(uiJs, /game-ready/i);
  assert.doesNotMatch(uiCss, /game-ready/i);
  assert.doesNotMatch(uiCss, /border-radius/i);
  assert.doesNotMatch(uiCss, /@import\b/i);
  assert.doesNotMatch(uiJs, /\bfetch\s*\(/);
  assert.doesNotMatch(uiJs, /\bXMLHttpRequest\b/);
  assert.doesNotMatch(uiJs, /<script\b/i);
  assert.doesNotMatch(uiJs, /\son[a-z]+\s*=\s*["']/i);
  assert.doesNotMatch(uiJs, /\?v=/);
  assert.doesNotMatch(uiJs, /\bps\.viewer\b/);
});

test("1x quantized diff-pixel layer extraction zeroes untouched pixels (diff === 0 -> alpha = 0) and respects dilated mask", () => {
  const palette = [[60, 120, 200], [240, 60, 40], [20, 20, 20]];
  const ctx = makeCtx({ paletteRgb: palette });

  // 8x8 base sprite: solid blue body (60, 120, 200, 255)
  const basePixels = new Uint8Array(8 * 8 * 4);
  for (let i = 0; i < 64; i++) {
    basePixels[i * 4] = 60; basePixels[i * 4 + 1] = 120; basePixels[i * 4 + 2] = 200; basePixels[i * 4 + 3] = 255;
  }
  const baseBlob = ctx._createBlob(packImg(8, 8, basePixels));

  // Simulated diffusion output:
  // - Untouched body pixels have tiny diffusion noise (+2/-2) that quantizes back to exact (60, 120, 200) -> diff === 0!
  // - Hat pixel at (3, 3) is red (238, 62, 41) -> quantizes to (240, 60, 40) inside mask -> KEPT!
  // - Outline pixel at (4, 3) is dark (22, 21, 19) -> quantizes to (20, 20, 20), 1px neighbor of mask -> KEPT by dilation!
  // - Stray noise artifact far away at (7, 7) is red (240, 60, 40) OUTSIDE dilated mask -> ZEROED!
  const genPixels = new Uint8Array(basePixels);
  for (let i = 0; i < 64; i++) {
    genPixels[i * 4] = 62; genPixels[i * 4 + 1] = 118; genPixels[i * 4 + 2] = 202; genPixels[i * 4 + 3] = 255;
  }
  const setPx = (arr, x, y, [r, g, b, a]) => {
    const o = (y * 8 + x) * 4;
    arr[o] = r; arr[o + 1] = g; arr[o + 2] = b; arr[o + 3] = a;
  };
  setPx(genPixels, 3, 3, [238, 62, 41, 255]);
  setPx(genPixels, 4, 3, [22, 21, 19, 255]);
  setPx(genPixels, 7, 7, [240, 60, 40, 255]);
  const genBlob = ctx._createBlob(packImg(8, 8, genPixels));

  // Mask covers only (3, 3) (white=255)
  const maskPixels = new Uint8Array(8 * 8 * 4);
  setPx(maskPixels, 3, 3, [255, 255, 255, 255]);
  const maskBlob = ctx._createBlob(packImg(8, 8, maskPixels));

  const diff = extractDiffLayer1x(ctx, {
    generatedBlob: genBlob,
    visibleStack1xBlob: baseBlob,
    maskBlob,
    gridW: 8,
    gridH: 8,
    paletteKw: { palette },
    dilateRadius: 1,
  });

  const out = unpackImg(ctx._blobs.get(diff.layerBlob.$blob));
  const pxAt = (x, y) => {
    const o = (y * 8 + x) * 4;
    return [out.data[o], out.data[o + 1], out.data[o + 2], out.data[o + 3]];
  };

  assert.equal(diff.changedPixels, 2, "Only the masked hat pixel and its 1px dilated outline neighbor should remain");
  assert.deepEqual(pxAt(3, 3), [240, 60, 40, 255], "Masked outfit pixel kept at quantized palette color");
  assert.deepEqual(pxAt(4, 3), [20, 20, 20, 255], "1px dilated outline pixel captured cleanly");
  assert.deepEqual(pxAt(0, 0), [0, 0, 0, 0], "Untouched body pixel with diffusion noise must be fully transparent (alpha=0)");
  assert.deepEqual(pxAt(2, 3), [0, 0, 0, 0], "Untouched body pixel inside dilated mask must still have diff===0 -> alpha=0");
  assert.deepEqual(pxAt(7, 7), [0, 0, 0, 0], "Stray change outside dilated mask must be excluded");

  // Composite check: stacking diff layer back over base reproduces the exact edited image.
  const comp = compositeStack1x(ctx, baseBlob, [diff.layerBlob], 8, 8);
  const compPx = unpackImg(ctx._blobs.get(comp.$blob));
  const cAt = (x, y) => {
    const o = (y * 8 + x) * 4;
    return [compPx.data[o], compPx.data[o + 1], compPx.data[o + 2], compPx.data[o + 3]];
  };
  assert.deepEqual(cAt(3, 3), [240, 60, 40, 255]);
  assert.deepEqual(cAt(0, 0), [60, 120, 200, 255]);
});

test("all 4 group modes (sprites, portraits, layers, scenes) + inpaint + cutout apply_edits + sprite.post hook", async () => {
  let postHookCount = 0;
  const ctx = makeCtx({
    kind: "character",
    paletteRgb: [[60, 120, 200], [240, 60, 40]],
    animaHandler(args, { createBlob }) {
      const px = new Uint8Array(8 * 8 * 4);
      for (let i = 0; i < 64; i++) {
        px[i * 4] = 60; px[i * 4 + 1] = 120; px[i * 4 + 2] = 200; px[i * 4 + 3] = 255;
      }
      // Put a red pixel at (2, 2) so layers diff has a clear non-zero delta
      px[(2 * 8 + 2) * 4] = 240; px[(2 * 8 + 2) * 4 + 1] = 60; px[(2 * 8 + 2) * 4 + 2] = 40;
      return { image: createBlob(packImg(8, 8, px)), seed: args.seed ?? 99, interrupted: false, used_pixel_tae: true };
    },
    hookHandler(stage, payload) {
      if (stage === "sprite.post") postHookCount++;
      return payload;
    },
  });

  // 1. Default groups for character: Sprites, Portraits, Outfits (layers), Scenes
  const st0 = await spritePlugin.actions["sprite.state"].run(ctx, {});
  assert.deepEqual(st0.groups.map((g) => [g.id, g.mode]), [
    ["sprites", "sprites"],
    ["portraits", "portraits"],
    ["outfits", "layers"],
    ["scenes", "scenes"],
  ]);

  // 2. Mode `sprites`: create custom group and generate free derivative with megapixels
  const created = spritePlugin.actions["sprite.group_create"].run(ctx, { name: "Icons", mode: "sprites" });
  const sprRes = await spritePlugin.actions["sprite.generate"].run(ctx, {
    group_id: created.group.id,
    prompt: "pixel sword icon",
    megapixels: 0.75,
    aspect: "1:1",
    remove_bg: true,
    seed: 123,
  });
  assert.equal(sprRes.generated.length, 1);
  assert.equal(sprRes.generated[0].crowned, true);
  assert.equal(sprRes.generated[0].seed, 123);
  assert.equal(sprRes.generated[0].made_with.prompt, "pixel sword icon");
  const added = await spritePlugin.actions["sprite.auto_tags"].run(ctx, { group_id: created.group.id });
  assert.match(added.auto_tags, /grey background.*pixel art/);
  assert.match(ctx._animaCalls.at(-1).prompt, new RegExp(`^${added.auto_tags}, `));
  assert.ok(ctx._animaCalls.at(-1).negative.endsWith(added.auto_negative));

  // 3. Mode `portraits`: batch expressions + crown 2nd try
  const prtRes = await spritePlugin.actions["sprite.generate"].run(ctx, {
    group_id: "portraits",
    framing: "headshot",
    transparent_mode: "anima_rgba",
    expressions: ["neutral", "happy"],
  });
  assert.equal(prtRes.generated.length, 2);
  const seed = ctx._animaCalls.at(-2).seed;
  assert.ok(Number.isInteger(seed) && seed >= 0);
  assert.equal(ctx._animaCalls.at(-1).seed, seed);
  assert.deepEqual(prtRes.generated.map(item => item.seed), [seed, seed]);
  const prtTry2 = await spritePlugin.actions["sprite.generate"].run(ctx, {
    group_id: "portraits",
    expressions: ["happy"],
  });
  assert.equal(prtTry2.generated[0].seed, prtRes.generated[0].seed);
  assert.equal(prtTry2.generated[0].crowned, false);
  const crowned = spritePlugin.actions["sprite.item_update"].run(ctx, { item_id: prtTry2.generated[0].id, crown: true });
  assert.equal(crowned.item.crowned, true);

  // 4. Mode `layers`: generate 1x diff outfit layer + inpaint active layer + apply Cutout edit strictly to active layer
  const layRes = await spritePlugin.actions["sprite.generate"].run(ctx, {
    group_id: "outfits",
    label: "Red Scarf",
    prompt: "red woolen scarf",
    denoise: 0.7,
  });
  assert.equal(layRes.generated.length, 1);
  assert.equal(layRes.generated[0].changed_pixels, 1);
  const call = ctx.call;
  const concepts = { main_id: "c2", items: [{ id: "c1" }, { id: "c2" }] };
  ctx.call = (id, args) => id === "concept.list" ? concepts : call(id, args);
  const outfitBase = async () => (await spritePlugin.actions["sprite.state"].run(ctx, {})).groups.find(g => g.id === "outfits").source_id;
  assert.equal(await outfitBase(), "c1");
  concepts.items.shift();
  assert.equal(await outfitBase(), "c2");
  ctx.call = call;

  const maskBytes = solidImg(8, 8, [255, 255, 255, 255]);
  const maskB64 = Buffer.from(maskBytes).toString("base64");
  const inpRes = await spritePlugin.actions["sprite.inpaint"].run(ctx, {
    group_id: "outfits",
    item_id: layRes.generated[0].id,
    mask_b64: maskB64,
    prompt: "golden clasp on scarf",
    denoise: 0.65,
  });
  assert.equal(inpRes.ok, true);
  assert.equal(inpRes.item.id, layRes.generated[0].id);

  // Cutout pending edit applied strictly to active layer
  const editedLayerB64 = Buffer.from(solidImg(8, 8, [0, 0, 0, 0])).toString("base64");
  const applied = await spritePlugin.actions["sprite.apply_edits"].run(ctx, {
    item_id: layRes.generated[0].id,
    cutout_b64: editedLayerB64,
  });
  assert.equal(applied.ok, true);
  assert.equal(applied.item.cutout_manual, true);

  // 5. Mode `scenes`: 16:9 solid bg + 2nd ref stitched + extra palette colors
  const extraRefB64 = Buffer.from(solidImg(8, 8, [10, 200, 10, 255])).toString("base64");
  const scnRes = await spritePlugin.actions["sprite.generate"].run(ctx, {
    group_id: "scenes",
    title: "Tavern",
    prompt: "cozy pixel tavern interior",
    aspect: "16:9",
    extra_colors: 8,
    extra_ref_b64: extraRefB64,
  });
  assert.equal(scnRes.generated.length, 1);
  const lastAnima = ctx._animaCalls.at(-1);
  assert.equal(lastAnima.alpha, false);
  assert.ok(lastAnima.ref_image.$blob);

  // `sprite.post` hook ran on every generated, inpainted, and edited sprite!
  assert.ok(postHookCount >= 7, `expected sprite.post hook on every run, got ${postHookCount}`);

  // 6. Export hook & direct sprite.export ZIP include portraits, scenes, sprites, and base+layers+composite
  const hookedExport = await spritePlugin.hooks[0].run(ctx, { "existing.glb": ctx._createBlob(new Uint8Array([1, 2])) });
  const exportKeys = Object.keys(hookedExport);
  assert.ok(exportKeys.includes("existing.glb"));
  assert.ok(exportKeys.some((k) => k.startsWith("sprites/portraits_1/") && k.endsWith(".png")));
  assert.ok(exportKeys.some((k) => k.startsWith("sprites/outfit_1/00_base.png")));
  assert.ok(exportKeys.some((k) => k.startsWith("sprites/outfit_1/01_red_scarf.png")));
  assert.ok(exportKeys.some((k) => k.startsWith("sprites/outfit_1/composite.png")));
  assert.ok(exportKeys.some((k) => k.startsWith("sprites/scenes_1/")));

  const zipOut = await spritePlugin.actions["sprite.export"].run(ctx, {});
  assert.equal(zipOut.ok, true);
  assert.ok(zipOut.files.length >= 5);
});

test("outfit export pairs each mask with its piece in drawing order", async () => {
  const ctx = makeCtx();
  const run = (id, args) => spritePlugin.actions[id].run(ctx, args);
  const add = async (label, alpha) => (await run("sprite.add", {
    mode: "layers", label, image_b64: Buffer.from(solidImg(8, 8, [60, 120, 200, alpha])).toString("base64"),
  })).item;
  const coat = await add("Coat", 255);
  const hood = await add("Hood", 0);
  const mask = solidImg(8, 8, [0, 0, 0, 255]);
  await run("sprite.apply_edits", { item_id: hood.id, erase_b64: Buffer.from(mask).toString("base64") });
  const exported = async () => {
    const files = await spritePlugin.hooks[0].run(ctx, {});
    return (name) => ctx.blobs.read(files[`sprites/outfit_1/${name}`]);
  };
  const read = await exported();
  const manifest = JSON.parse(new TextDecoder().decode(read("manifest.json")));
  assert.deepEqual(manifest, { pieces: [
    { file: "01_coat.png", visible: true, mask: null },
    { file: "02_hood.png", visible: true, mask: "masks/02_hood.png" },
  ], outline: null });
  assert.deepEqual(read(manifest.pieces[1].mask), mask);
  assert.equal(unpackImg(read("composite.png")).data[3], 0);
  assert.deepEqual(read("01_coat.png"), ctx.projectData.read(coat.path));
  await run("sprite.item_update", { item_id: hood.id, visible: false });
  const off = await exported();
  assert.equal(JSON.parse(new TextDecoder().decode(off("manifest.json"))).pieces[1].visible, false);
  assert.equal(unpackImg(off("composite.png")).data[3], 255);
  await run("sprite.item_update", { item_id: hood.id, visible: true });
  await run("sprite.group_update", { group_id: coat.group_id, item_order: [hood.id, coat.id] });
  const reordered = await exported();
  assert.deepEqual(reordered("masks/01_hood.png"), mask);
  assert.equal(unpackImg(reordered("composite.png")).data[3], 255, "the coat is above the mask");
  const empty = solidImg(8, 8, [0, 0, 0, 0]);
  await run("sprite.apply_edits", { item_id: hood.id, erase_b64: Buffer.from(empty).toString("base64") });
  const cleared = await run("sprite.export", { group_id: hood.group_id });
  assert.ok(!cleared.files.some((file) => file.includes("/masks/")));
});

test("palette, outline and restyle change one picture, and one piece of an outfit", async () => {
  const red = [240, 60, 40, 255];
  const b64 = (bytes) => Buffer.from(bytes).toString("base64");
  // a 4x4 square in the middle of an 8x8 picture
  const square = (rgba) => {
    const px = new Uint8Array(8 * 8 * 4);
    for (let y = 2; y < 6; y++) for (let x = 2; x < 6; x++) px.set(rgba, (y * 8 + x) * 4);
    return packImg(8, 8, px);
  };
  const at = (bytes, x, y) => Array.from(unpackImg(bytes).data.slice((y * 8 + x) * 4, (y * 8 + x) * 4 + 4));
  const ctx = makeCtx();
  const call = ctx.call;
  const restyles = [];
  ctx.call = (id, args) => {
    if (id === "palette.get" && args.palette) return { rgb: [], palette: args.palette };
    if (id !== "concept.restyle_picture") return call(id, args);
    restyles.push(args);
    const image_b64 = b64(solidImg(8, 8, [10, 200, 10, 255]));
    return { interrupted: false, seed: 3, width: 8, height: 8, image_b64, restore_b64: image_b64 };
  };
  const run = (id, args) => spritePlugin.actions[id].run(ctx, args);
  const add = async (mode, label, rgba) => (await run("sprite.add", { mode, label, image_b64: b64(square(rgba)), already_1x: true })).item;
  const saved = (item) => ctx._projectFiles.get(`items/${item.id}.png`);
  const palette = { source: "saved", origin: { kind: "classic", id: "pico-8-1x" }, ramps: [{ name: "R", colors: ["#f03c28"] }] };
  const outline = { outline: "outer", outline_color: "solid", outline_hex: "#000000" };

  const sprite = await add("sprites", "Sword", [200, 80, 60, 255]);
  await run("sprite.apply_edits", { item_id: sprite.id, paint_b64: b64(square(red)), outline });
  assert.deepEqual(at(saved(sprite), 3, 3), red);

  const coat = await add("layers", "Coat", [200, 80, 60, 255]);
  const hat = await add("layers", "Hat", [90, 90, 200, 255]);
  const hatBefore = Array.from(saved(hat));
  await assert.rejects(() => run("sprite.apply_edits", { item_id: coat.id, outline }), /outline/);

  const left = new Uint8Array(8 * 8 * 4);
  for (let y = 0; y < 8; y++) for (let x = 0; x < 4; x++) left.fill(255, (y * 8 + x) * 4, (y * 8 + x) * 4 + 4);
  const worn = b64(square(red));
  await run("sprite.inpaint_apply", { group_id: coat.group_id, item_id: coat.id, layer_b64: worn, erase_b64: worn, palette });
  const drawn = await run("sprite.restyle_preview", { group_id: coat.group_id, item_id: coat.id, denoise: 0.5, base_layer_b64: worn, mask_b64: b64(packImg(8, 8, left)) });
  const layer = Buffer.from(drawn.layer_b64, "base64");
  assert.deepEqual(at(layer, 3, 3), [10, 200, 10, 255], "the piece, in the painted area");
  assert.deepEqual(at(layer, 4, 3), red, "the piece outside the painted area");
  assert.equal(at(layer, 1, 1)[3], 0, "where the piece has no pixels");
  assert.equal(drawn.erase_b64, worn, "it still takes off what it covers");
  assert.match(restyles[0].prompt, /^armored knight/);
  assert.deepEqual(restyles[0].palette.ramps[0].colors, ["#f03c28"], "in the piece's own palette");
  await run("sprite.inpaint_apply", drawn);
  assert.deepEqual(at(saved(coat), 3, 3), [10, 200, 10, 255]);
  assert.deepEqual(Array.from(saved(hat)), hatBefore, "the other piece");

  // Duplicate an outfit, and copy a piece to one: copies of their own
  const twin = (await run("sprite.group_create", { name: "Outfit 2", mode: "layers", copy_from: coat.group_id })).group;
  assert.deepEqual(twin.items.map((it) => it.label), ["Coat", "Hat"]);
  assert.deepEqual(at(saved(twin.items[0]), 3, 3), [10, 200, 10, 255]);
  assert.equal(twin.items[0].has_erase, true);
  await run("sprite.apply_edits", { item_id: twin.items[0].id, paint_b64: worn });
  assert.deepEqual(at(saved(coat), 3, 3), [10, 200, 10, 255], "the first outfit's coat stays");
  const copied = (await run("sprite.item_copy", { item_id: hat.id, group_id: twin.id })).group;
  assert.deepEqual(copied.items.map((it) => it.label), ["Coat", "Hat", "Hat"]);
  assert.equal(new Set(copied.items.map((it) => it.path)).size, 3);
  await assert.rejects(async () => run("sprite.item_copy", { item_id: hat.id, group_id: "portraits" }), /group of portraits/);

  // An outfit is what portraits can be made from: the picture is the worn pieces, the words the group's or its base's
  const from = `outfit:${twin.id}`;
  const portrait = async (args) => {
    await run("sprite.generate", { group_id: "portraits", expressions: ["happy"], ...args });
    return ctx._animaCalls.at(-1).prompt;
  };
  assert.match(await portrait({ source_concept_id: from }), /1girl, blue hair/);
  assert.match(await portrait({ base_prompt: "1girl, winter coat" }), /1girl, winter coat/);
  await run("sprite.group_settings", { group_id: "portraits", settings: { base_prompt: "1girl, red scarf" } });
  assert.match(await portrait({}), /1girl, red scarf/);
  const state = await run("sprite.state", {});
  const portraits = state.groups.find((g) => g.id === "portraits");
  assert.equal(portraits.source_id, from);
  assert.deepEqual(portraits.items.map((it) => it.base_prompt), ["1girl, blue hair", "1girl, winter coat", "1girl, red scarf"]);
  const outfit = async () => unpackImg((await spritePlugin.routes["GET /group/{group_id}/worn"].run(ctx, { params: { group_id: twin.id } })).body);
  const dressed = await outfit();
  for (const it of copied.items) await run("sprite.item_update", { item_id: it.id, visible: false });
  assert.notDeepEqual(Array.from((await outfit()).data), Array.from(dressed.data), "only what is worn");
  assert.throws(() => run("sprite.group_create", { name: "Outfit 3", mode: "layers", source_concept_id: from }), /base of another/);
  await run("sprite.group_delete", { group_id: twin.id });
  assert.equal((await run("sprite.state", {})).groups.find((g) => g.id === "portraits").source_id, "c1", "gone: the main concept");
});

test("portrait batches draw only missing expressions with the same inputs", async () => {
  const ctx = makeCtx();
  const run = (name, args) => spritePlugin.actions[name].run(ctx, args);
  const expressions = ["neutral", "happy"];
  const draw = async (args = {}) => (await run("sprite.generate", { group_id: "portraits", expressions, ...args })).generated;
  const [neutral, happy] = await draw();
  expressions.push("angry", "sad");
  assert.deepEqual((await draw()).map(it => it.expr), ["angry", "sad"]);
  assert.equal(ctx._animaCalls.length, expressions.length);
  assert.deepEqual(await draw(), []);
  await run("sprite.apply_edits", { item_id: neutral.id, paint_b64: Buffer.from(solidImg(8, 8, [10, 200, 10, 255])).toString("base64") });
  assert.deepEqual((await draw()).map(it => it.expr), ["neutral"]);
  assert.equal((await draw({ base_prompt: "raincoat" })).length, expressions.length);
  ctx.projectData.writeBlob(happy.ref_path, ctx.blobs.create(solidImg(8, 8, [10, 200, 10, 255])));
  assert.deepEqual((await draw()).map(it => it.expr), ["happy"]);
});

test("an edited sprite redraws with its original seed, prompt and reference", async () => {
  const ctx = makeCtx();
  const run = (name, args) => spritePlugin.actions[name].run(ctx, args);
  const group_id = "sprites";
  const { generated: [item] } = await run("sprite.generate", { group_id, prompt: "jumping", seed: 123 });
  const original = ctx._animaCalls.at(-1);
  const item_id = item.id;
  const edited = await run("sprite.apply_edits", { item_id, paint_b64: Buffer.from(solidImg(8, 8, [10, 200, 10, 255])).toString("base64") });
  assert.equal(edited.item.edited_pixels, true);
  const preview = await run("sprite.restyle_preview", { group_id, item_id, use_img2img: false,
    style_sliders: [{ left: "flat", right: "shaded", value: 1 }] });
  const sent = ctx._animaCalls.at(-1);
  assert.equal(sent.seed, original.seed);
  assert.equal(sent.prompt, original.prompt);
  assert.ok(original.ref_image);
  assert.deepEqual(ctx.blobs.read(sent.ref_image), ctx.blobs.read(original.ref_image));
  assert.ok(sent.directions);
  assert.equal(sent.init_image, undefined);
  const applied = await run("sprite.inpaint_apply", { group_id, item_id, from_seed: preview.from_seed, image_b64: preview.image_b64 });
  assert.equal(applied.item.edited_pixels, false);
});

test("sprites shrink 4x only with Pixel Art on, and Cut Out edits never shrink them again", async () => {
  const ctx = makeCtx({
    animaHandler(args, { createBlob }) {
      return { image: createBlob(solidImg(64, 64, [60, 120, 200, 255])), seed: 1, interrupted: false, used_pixel_tae: false };
    },
  });
  const group = spritePlugin.actions["sprite.group_create"].run(ctx, { name: "Icons", mode: "sprites" }).group;
  const make = async (usePixel) => (await spritePlugin.actions["sprite.generate"].run(ctx, {
    group_id: group.id, prompt: "sword icon", remove_bg: true, seed: 1, use_pixel_lora: usePixel,
  })).generated[0];
  const cutOut = async (item) => (await spritePlugin.actions["sprite.apply_edits"].run(ctx, {
    item_id: item.id, cutout_b64: Buffer.from(solidImg(item.width, item.height, [60, 120, 200, 255])).toString("base64"),
  })).item;

  const plain = await make(false);
  assert.deepEqual([plain.width, plain.height], [64, 64]);
  const plainEdited = await cutOut(plain);
  assert.deepEqual([plainEdited.width, plainEdited.height], [64, 64]);

  const pixel = await make(true);
  assert.deepEqual([pixel.width, pixel.height], [16, 16]);
  const pixelEdited = await cutOut(pixel);
  assert.deepEqual([pixelEdited.width, pixelEdited.height], [16, 16]);
});

test("concept.read: a missing action falls back, a real error propagates", async () => {
  const ctx = makeCtx({ conceptEnabled: false });
  assert.equal(await readConcept(ctx, null), null);
  const failing = {
    ...ctx,
    call: async () => {
      throw new MockActionError("disk exploded", { code: "internal" });
    },
  };
  await assert.rejects(() => readConcept(failing, null), /disk exploded/);
});

test("graceful operation when concept plugin is disabled + prop default groups + sprite.add handoff", async () => {
  const ctx = makeCtx({ kind: "prop", conceptEnabled: false });

  const st = await spritePlugin.actions["sprite.state"].run(ctx, {});
  assert.equal(st.concepts.concept_enabled, false);
  assert.deepEqual(st.concepts.items, []);
  assert.deepEqual(st.groups.map((g) => [g.id, g.mode]), [
    ["sprites", "sprites"],
    ["states_layers", "layers"],
    ["scenes", "scenes"],
  ]);

  // Direct PNG upload links as base for `states_layers`
  const pngB64 = Buffer.from(solidImg(8, 8, [120, 80, 40, 255])).toString("base64");
  const up = spritePlugin.actions["sprite.upload_source"].run(ctx, {
    image_b64: pngB64,
    label: "Closed Chest",
    group_id: "states_layers",
  });
  assert.equal(up.ok, true);
  assert.equal(up.source.width, 8);

  // Generate open-lid layer directly on top of uploaded base without `concept` plugin!
  const lay = await spritePlugin.actions["sprite.generate"].run(ctx, {
    group_id: "states_layers",
    label: "Open Lid",
    prompt: "treasure chest open lid glowing gold",
  });
  assert.equal(lay.ok, true);
  assert.equal(lay.generated.length, 1);

  // Public `sprite.add` handoff: portrait + scene
  const addedPort = await spritePlugin.actions["sprite.add"].run(ctx, {
    mode: "portraits",
    image: ctx._createBlob(solidImg(8, 8, [200, 150, 100, 255])),
    expr_id: "smug",
    label: "Smug",
    framing: "bust",
    seed: 77,
  });
  assert.equal(addedPort.ok, true);
  assert.equal(addedPort.item.expr, "smug");
  assert.equal(addedPort.item.crowned, true);

  const addedScene = await spritePlugin.actions["sprite.add"].run(ctx, {
    mode: "scenes",
    image_b64: pngB64,
    title: "Courtyard",
    prompt: "3D stage capture",
  });
  assert.equal(addedScene.ok, true);
  assert.equal(addedScene.group_id, "scenes");
  assert.equal(addedScene.scene_id, addedScene.id);

  // Pixel Paint commit (`paint_b64`) on a layers item updates ONLY the active layer, preserving base image
  const layerId = lay.generated[0].id;
  const basePath = `sources/${up.source.id}.png`;
  const baseBefore = ctx.projectData.read(basePath);
  const paintedLayerB64 = Buffer.from(solidImg(8, 8, [250, 40, 90, 255])).toString("base64");
  const layPaintRes = await spritePlugin.actions["sprite.apply_edits"].run(ctx, {
    item_id: layerId,
    paint_b64: paintedLayerB64,
  });
  assert.equal(layPaintRes.ok, true);
  const layPixels = unpackImg(ctx.projectData.read(`items/${layerId}.png`));
  assert.deepEqual(Array.from(layPixels.data.slice(0, 4)), [250, 40, 90, 255]);
  assert.deepEqual(ctx.projectData.read(basePath), baseBefore, "base source untouched by layer paint");

  // Pixel Paint commit (`paint_b64`) on a portrait/sprite updates path with raw_is_1x = true (no *_raw.png created)
  const paintedPortB64 = Buffer.from(solidImg(8, 8, [20, 220, 160, 255])).toString("base64");
  const portPaintRes = await spritePlugin.actions["sprite.apply_edits"].run(ctx, {
    item_id: addedPort.id,
    paint_b64: paintedPortB64,
  });
  assert.equal(portPaintRes.ok, true);
  const portPixels = unpackImg(ctx.projectData.read(`items/${addedPort.id}.png`));
  assert.deepEqual(Array.from(portPixels.data.slice(0, 4)), [20, 220, 160, 255]);
  assert.equal(ctx.projectData.exists(`items/${addedPort.id}_raw.png`), false);
});

test("layers transparency (cutoutBlob), erase_path punch-out, empty prompt + negative tag stripping, and inpaint", async () => {
  const pixelGridCalls = [];
  // 8x8 base with transparent background and an opaque jacket region at (2..5, 2..5)
  const basePx = new Uint8Array(8 * 8 * 4);
  const setPx = (arr, x, y, [r, g, b, a]) => {
    const o = (y * 8 + x) * 4;
    arr[o] = r; arr[o + 1] = g; arr[o + 2] = b; arr[o + 3] = a;
  };
  for (let y = 2; y <= 5; y++) {
    for (let x = 2; x <= 5; x++) {
      setPx(basePx, x, y, [60, 120, 200, 255]);
    }
  }
  const baseImg = packImg(8, 8, basePx);

  let modeRun = "erase";
  const ctx = makeCtx({
    kind: "character",
    conceptImage: baseImg,
    paletteRgb: [[60, 120, 200], [240, 180, 140]],
    animaHandler(args, { createBlob }) {
      const out = new Uint8Array(8 * 8 * 4);
      if (modeRun === "erase") {
        // Slimmer bare arm: keep (3..4, 2..5) in skin tone, leave (2, 2..5) & (5, 2..5) transparent!
        for (let y = 2; y <= 5; y++) {
          for (let x = 3; x <= 4; x++) {
            setPx(out, x, y, [240, 180, 140, 255]);
          }
        }
      } else {
        // Second pass restores opaque pixel at (2, 2)
        for (let y = 2; y <= 5; y++) {
          for (let x = 2; x <= 4; x++) {
            setPx(out, x, y, [240, 180, 140, 255]);
          }
        }
      }
      return { image: createBlob(packImg(8, 8, out)), seed: 77, interrupted: false, used_alpha_tae: true };
    },
  });

  // Override concept.read to include jacket in appearance_tags & subject_prompt
  const origCall = ctx.call.bind(ctx);
  ctx.call = async (actionId, args = {}) => {
    if (actionId === "concept.read") {
      const res = await origCall(actionId, args);
      return {
        ...res,
        subject_prompt: "oversized leather jacket, bare shoulders",
        character: { gender_tag: "1girl", appearance_tags: "blue hair, oversized leather jacket, denim shorts" },
      };
    }
    return origCall(actionId, args);
  };

  // Spy on image_pixel_grid to confirm cutoutBlob is passed (preserving transparency instead of white-bg fallback)
  const origPixelGrid = ctx.kernels.image_pixel_grid.bind(ctx.kernels);
  ctx.kernels.image_pixel_grid = (opts) => {
    pixelGridCalls.push({ hasCutout: Boolean(opts.cutout), removeBg: opts.settings?.remove_bg });
    return origPixelGrid(opts);
  };

  // 1. Inpaint with EMPTY prompt and negative: "jacket" inside mask covering (2..5, 2..5)
  const maskPx = new Uint8Array(8 * 8 * 4);
  for (let y = 2; y <= 5; y++) {
    for (let x = 2; x <= 5; x++) {
      setPx(maskPx, x, y, [255, 255, 255, 255]);
    }
  }
  const maskB64 = Buffer.from(packImg(8, 8, maskPx)).toString("base64");

  const inp = await spritePlugin.actions["sprite.inpaint"].run(ctx, {
    group_id: "outfits",
    mask_b64: maskB64,
    prompt: "",
    negative: "jacket",
    denoise: 0.8,
  });
  assert.equal(inp.ok, true);
  assert.ok(pixelGridCalls.at(-1).hasCutout, "extractDiffLayer1x must receive cutoutBlob when base has transparency");

  // Verify inherited prompt stripped "jacket" while keeping non-jacket tags
  const callArgs = ctx._animaCalls.at(-1);
  assert.doesNotMatch(callArgs.prompt, /jacket/i, `inherited jacket tag must be stripped: ${callArgs.prompt}`);
  assert.match(callArgs.prompt, /blue hair/i, `non-removed appearance tags preserved: ${callArgs.prompt}`);
  assert.match(callArgs.prompt, /bare shoulders/i, `non-removed subject_prompt inherited when prompt empty: ${callArgs.prompt}`);
  assert.match(callArgs.negative, /\bjacket\b/i, "custom negative term must be appended");

  // Verify erase_path + erase_url created for punched-out jacket pixels (2,2) and (5,2), NOT outside mask
  assert.ok(inp.item.erase_path, "erase_path must be set when base pixels were punched out inside mask");
  assert.match(inp.item.erase_url, /which=erase/);
  const eraseImg = unpackImg(ctx.projectData.read(inp.item.erase_path));
  const eAt = (x, y) => eraseImg.data[(y * 8 + x) * 4 + 3];
  assert.equal(eAt(2, 2), 255, "punched-out jacket pixel inside mask has erase alpha=255");
  assert.equal(eAt(5, 2), 255, "punched-out jacket pixel inside mask has erase alpha=255");
  assert.equal(eAt(3, 2), 0, "replaced opaque arm pixel must NOT be in erase mask");
  assert.equal(eAt(0, 0), 0, "background pixel outside mask must NOT be in erase mask");

  // Verify compositeStack1x with { add, erase } punches out base jacket at (2, 2) and draws bare arm at (3, 2)
  const comp = compositeStack1x(
    ctx,
    ctx._createBlob(baseImg),
    [{ add: ctx.projectData.readBlob(inp.item.path), erase: ctx.projectData.readBlob(inp.item.erase_path) }],
    8,
    8,
  );
  const compImg = unpackImg(ctx._blobs.get(comp.$blob));
  const cAt = (x, y) => Array.from(compImg.data.slice((y * 8 + x) * 4, (y * 8 + x) * 4 + 4));
  assert.deepEqual(cAt(2, 2), [0, 0, 0, 0], "base jacket punched out cleanly");
  assert.deepEqual(cAt(3, 2), [240, 180, 140, 255], "new bare arm drawn cleanly");

  // Verify GET /item/{id}/image?which=erase route returns the erase mask PNG
  const routeRes = spritePlugin.routes["GET /item/{item_id}/image"].run(ctx, {
    params: { item_id: inp.item.id },
    queryParams: { which: ["erase"] },
  });
  assert.equal(routeRes.status, 200);
  assert.equal(unpackImg(routeRes.body).data[(2 * 8 + 2) * 4 + 3], 255);

  // 2. Re-inpaint onto SAME layer restoring pixel (2, 2) -> clears erase at (2, 2) while keeping erase at (5, 2)
  modeRun = "restore_left";
  const inp2 = await spritePlugin.actions["sprite.inpaint"].run(ctx, {
    group_id: "outfits",
    item_id: inp.item.id,
    mask_b64: maskB64,
    prompt: "wider sleeve on left",
  });
  assert.equal(inp2.ok, true);
  assert.ok(inp2.item.erase_path);
  const eraseImg2 = unpackImg(ctx.projectData.read(inp2.item.erase_path));
  assert.equal(eraseImg2.data[(2 * 8 + 2) * 4 + 3], 0, "restored opaque pixel clears previous erase mask");
  assert.equal(eraseImg2.data[(2 * 8 + 5) * 4 + 3], 255, "still-transparent right pixel remains erased");

  // 3. Layers generateSprites with empty prompt + negative also passes cutoutBlob and succeeds
  const genLay = await spritePlugin.actions["sprite.generate"].run(ctx, {
    group_id: "outfits",
    prompt: "",
    negative: "jacket",
  });
  assert.equal(genLay.ok, true);
  assert.ok(pixelGridCalls.at(-1).hasCutout, "generateSprites layers mode must pass cutoutBlob");

  const stAfter = await spritePlugin.actions["sprite.state"].run(ctx, {});
  const outfitsGroup = stAfter.groups.find((g) => g.id === "outfits");
  assert.match(stAfter.default_subject_prompt || "", /bare shoulders/i);

  // 4. sprite.inpaint_preview (read-only + custom base_prompt) + sprite.inpaint_apply (in-place vs copy)
  assert.equal(spritePlugin.actions["sprite.inpaint_preview"].effect, "read");
  assert.equal(spritePlugin.actions["sprite.inpaint_apply"].undo, "snapshot");
  const countBefore = outfitsGroup.items.length;
  const { item: scene } = await spritePlugin.actions["sprite.add"].run(ctx, { mode: "scenes", image_b64: maskB64, title: "Plaza" });
  const scnPrev = await spritePlugin.actions["sprite.inpaint_preview"].run(ctx, {
    group_id: "scenes", item_id: scene.id, mask_b64: maskB64, prompt: "lantern",
  });
  assert.ok(scnPrev.image_b64 && scnPrev.restore_b64, "a picture's preview has its colors under the cutout");
  const layPrev = await spritePlugin.actions["sprite.inpaint_preview"].run(ctx, {
    group_id: "outfits",
    item_id: inp.item.id,
    mask_b64: maskB64,
    prompt: "gold trim",
    base_prompt: "custom knight base",
    denoise: 0.75,
    seed: 404,
  });
  assert.equal(layPrev.ok, true);
  assert.equal(layPrev.mode, "layers");
  assert.ok(layPrev.layer_b64);
  const lastLayerCall = ctx._animaCalls.at(-1);
  assert.match(lastLayerCall.prompt, /custom knight base.*gold trim/);
  assert.doesNotMatch(lastLayerCall.prompt, /blue hair/i, "custom base_prompt must suppress old inherited character tags");
  assert.equal(
    (await spritePlugin.actions["sprite.state"].run(ctx, {})).groups.find((g) => g.id === "outfits").items.length,
    countBefore,
    "inpaint_preview must not mutate items",
  );

  // Apply in-place updates existing layer without growing item list
  const layInPlace = await spritePlugin.actions["sprite.inpaint_apply"].run(ctx, {
    group_id: "outfits",
    item_id: inp.item.id,
    layer_b64: layPrev.layer_b64,
    erase_b64: layPrev.erase_b64 || undefined,
    prompt: "gold trim",
    seed: 404,
    as_copy: false,
  });
  assert.equal(layInPlace.ok, true);
  assert.equal(layInPlace.item.id, inp.item.id);
  assert.equal(
    (await spritePlugin.actions["sprite.state"].run(ctx, {})).groups.find((g) => g.id === "outfits").items.length,
    countBefore,
  );

  // Apply as_copy: true creates a new layer copy
  const layCopy = await spritePlugin.actions["sprite.inpaint_apply"].run(ctx, {
    group_id: "outfits",
    item_id: inp.item.id,
    layer_b64: layPrev.layer_b64,
    erase_b64: layPrev.erase_b64 || undefined,
    prompt: "gold trim",
    seed: 404,
    as_copy: true,
  });
  assert.equal(layCopy.ok, true);
  assert.notEqual(layCopy.item.id, inp.item.id);
  assert.equal(
    (await spritePlugin.actions["sprite.state"].run(ctx, {})).groups.find((g) => g.id === "outfits").items.length,
    countBefore + 1,
  );

  // Hidden RGB under alpha=0 survives Cutout erase without any *_raw.png, and ?which=restore recovers it at alpha=255
  const pxData = new Uint8Array(4 * 4 * 4);
  for (let i = 0; i < 16; i++) {
    pxData[i * 4] = 90; pxData[i * 4 + 1] = 170; pxData[i * 4 + 2] = 240; pxData[i * 4 + 3] = 255;
  }
  const origSprite = packImg(4, 4, pxData);
  const added = await spritePlugin.actions["sprite.add"].run(ctx, {
    mode: "sprites",
    image_b64: Buffer.from(origSprite).toString("base64"),
    label: "RestoreCheck",
  });
  const erasedPx = new Uint8Array(pxData);
  erasedPx[0] = 0; erasedPx[1] = 0; erasedPx[2] = 0; erasedPx[3] = 0; // browser canvas premultiply
  await spritePlugin.actions["sprite.apply_edits"].run(ctx, {
    item_id: added.item.id,
    cutout_b64: Buffer.from(packImg(4, 4, erasedPx)).toString("base64"),
  });
  assert.equal(ctx.projectData.exists(`items/${added.item.id}_raw.png`), false, "no *_raw.png written");
  const savedAfterErase = unpackImg(ctx.projectData.read(`items/${added.item.id}.png`));
  assert.deepEqual(Array.from(savedAfterErase.data.slice(0, 4)), [90, 170, 240, 0], "hidden RGB preserved under alpha=0");
  const restoredResp = spritePlugin.routes["GET /item/{item_id}/image"].run(ctx, {
    params: { item_id: added.item.id },
    queryParams: { which: ["restore"] },
  });
  const restoredPx = unpackImg(restoredResp.body);
  assert.deepEqual(Array.from(restoredPx.data.slice(0, 4)), [90, 170, 240, 255], "?which=restore reveals hidden RGB at alpha=255");
});
