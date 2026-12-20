// Unit & contract tests for the 4 headless capability plugins (`anima`, `hunyuan3d`,
// `skintokens`, `palette`), `concept.post` hook wiring.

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
import hunyuan3dPlugin from "../../plugins/hunyuan3d/plugin.js";
import skintokensPlugin from "../../plugins/skintokens/plugin.js";
import palettePlugin from "../../plugins/palette/plugin.js";
import { drawConcept } from "../../plugins/concept/lib/concept_gallery.js";

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0]);
const GLB = new Uint8Array([0x67, 0x6c, 0x54, 0x46, 2, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0x4a, 0x53, 0x4f, 0x4e]);

function makeCtx({
  installedModels = new Set(["anima", "anima_adapters", "anima_ref", "anima_vace_depth", "anima_mvpaint", "hy3d_shape", "hy3d_paint", "skintokens"]),
  filesByModel = new Map(),
  metadataByFile = new Map(),
  projectData = {},
  gpuHandler = null,
  hookHandler = null,
} = {}) {
  const blobs = new Map();
  let seq = 1;
  const createBlob = (bytes) => {
    const id = `b${seq++}`;
    blobs.set(id, new Uint8Array(bytes));
    return { $blob: id };
  };
  const gpuCalls = [];
  const dataStore = new Map();
  return {
    me: {
      data: {
        exists: (k) => dataStore.has(k),
        readBlob: (k) => createBlob(dataStore.get(k)),
        list: () => [],
      },
      modelPath: (id) => ({
        installed: installedModels.has(id),
        token: installedModels.has(id) ? `$model:${id}` : null,
      }),
      modelHas: (id, rel) => {
        if (!installedModels.has(id)) return false;
        const list = filesByModel.get(id);
        return list ? list.includes(rel) : true;
      },
      modelList: (id, sub) => {
        const list = filesByModel.get(id) || [];
        const prefix = sub ? `${sub.replace(/\/+$/, "")}/` : "";
        return list
          .filter((rel) => !prefix || rel.startsWith(prefix))
          .map((rel) => ({ rel, size: 1024 * 1024 }));
      },
      modelMetadata: (_id, rel) => metadataByFile.get(rel) || null,
    },
    project: {
      info: () => ({ kind: "character", path: "proj-1", title: "Demo" }),
      data: () => ({ ...projectData }),
      activeVariant: () => "default",
      listVariants: () => ["default"],
    },
    blobs: {
      create: createBlob,
      read: (h) => blobs.get(h.$blob),
    },
    gpu: {
      vram: () => ({ steam_deck: false, policy: { tier: "24", te_on_cpu: false, low_vram: false } }),
      lastRun: async () => ({ elapsed_s: 0.42 }),
      async call(endpoint, body) {
        gpuCalls.push({ endpoint, body });
        if (gpuHandler) return gpuHandler(endpoint, body, { createBlob });
        return { ok: true, $out_blobs: { out_path: createBlob(PNG) } };
      },
    },
    kernels: {
      palette_ramps: ({ colors }) => ({
        authored: false,
        ramps: [{
          name: "Ramp 1",
          colors: colors.map(([r, g, b]) => "#" + [r, g, b].map((c) => c.toString(16).padStart(2, "0")).join("")),
          anchors: null,
        }],
      }),
      palette_remap: ({ image }) => ({ blob: image }),
      image_info: () => ({ width: 64, height: 64, has_alpha: true }),
      image_probe: () => ({ width: 64, height: 64 }),
      image_pixel_grid: ({ image }) => ({ blob: image }),
      image_process_concept: ({ image }) => ({ blob: image }),
      image_remove_bg: ({ image }) => ({ blob: image }),
    },
    cancelled: () => false,
    progress() {},
    async call(id) {
      if (id === "studio.quality") return { quality: "standard" };
      throw new MockActionError(`Unknown action '${id}'`, { code: "not_found" });
    },
    runHooks: hookHandler || (async (_stage, payload) => payload),
    _blobs: blobs,
    _createBlob: createBlob,
    _gpuCalls: gpuCalls,
  };
}

test("anima capability exposes models, loras, generate (inpaint mask + ref + papify), and mvpaint/alpha", async () => {
  const ctx = makeCtx({
    filesByModel: new Map([
      ["anima", [
        "anima-turbo-v1.1-q8_0.gguf",
        "qwen_3_06b_base.safetensors",
        "vae/qwen_image_vae.safetensors",
        "vae/pixel_tae.safetensors",
        "vae/pixel_alpha_tae.safetensors",
        "vae/alpha_tae.safetensors",
        "adapters/alpha.safetensors",
        "adapters/front_tpose.safetensors",
        "adapters/anima_ref_adapter_v2_r64.safetensors",
        "adapters/mvpaint.safetensors",
        "loras/pixel_art.safetensors",
        "loras/gamecg.safetensors",
        "loras/sketch.safetensors",
      ]],
    ]),
    metadataByFile: new Map([
      ["loras/sketch.safetensors", { text: "ink sketch, crosshatch" }],
    ]),
    gpuHandler(endpoint, body, { createBlob }) {
      if (endpoint === "/anima/mvpaint") {
        return { ok: true, $out_blobs: { view_0: createBlob(PNG), view_1: createBlob(PNG) } };
      }
      return { ok: true, width: 64, height: 64, $out_blobs: { out_path: createBlob(PNG) } };
    },
  });

  const models = await animaPlugin.actions["anima.models"].run(ctx, {
    unet_name: null,
    loras: [["loras/sketch.safetensors", 0.8]],
  });
  assert.equal(models.models.dit_path, "$model:anima/anima-turbo-v1.1-q8_0.gguf");
  assert.equal(models.models.lora_merge, "fp16");
  assert.equal(models.loras.length, 1);
  assert.equal(models.loras[0].path, "$model:anima/loras/sketch.safetensors");

  const loras = animaPlugin.actions["anima.loras"].run(ctx, {});
  assert.equal(loras.folder, "models/anima/loras/");
  assert.equal(loras.loras.find((l) => l.file === "loras/gamecg.safetensors").source, "builtin");
  assert.equal(loras.loras.find((l) => l.file === "loras/sketch.safetensors").triggers, "ink sketch, crosshatch");

  const init = ctx._createBlob(PNG);
  const mask = ctx._createBlob(PNG);
  const ref = ctx._createBlob(PNG);
  const gen = await animaPlugin.actions["anima.generate"].run(ctx, {
    prompt: "1girl, knight",
    seed: 7,
    init_image: init,
    denoise: 0.65,
    mask,
    ref_image: ref,
    ref_strength: 0.85,
    loras: [["loras/pixel_art.safetensors", 1.0]],
    alpha: true,
    pixel_decode: true,
    papify: { palette_rgb: [[255, 0, 0]], block_size: 4, project_steps: [3, 5, 6], blend_gamma: 1, use_potts: true },
  });
  assert.equal(gen.interrupted, false);
  assert.equal(gen.seed, 7);
  assert.equal(gen.used_pixel_tae, true);
  assert.ok(gen.image.$blob);
  assert.deepEqual(gen.last_run, { elapsed_s: 0.42 });
  const genCall = ctx._gpuCalls.at(-1);
  assert.equal(genCall.endpoint, "/anima/generate");
  assert.deepEqual(genCall.body.noise_mask_path, { $blob_file: mask, ext: ".png" });
  assert.deepEqual(genCall.body.init_image_path, { $blob_file: init, ext: ".png" });
  assert.deepEqual(genCall.body.ref_image_path, { $blob_file: ref, ext: ".png" });
  assert.equal(genCall.body.pixel_alpha_tae_path, "$model:anima/vae/pixel_alpha_tae.safetensors");

  const mv = await animaPlugin.actions["anima.mvpaint"].run(ctx, {
    ref_image: ref,
    pos_images: [init, init],
    nrm_images: [init, init],
    prompt: "knight",
    res: 768,
    steps: 5,
    seed: 42,
  });
  assert.equal(mv.views.length, 2);
  assert.equal(ctx._gpuCalls.at(-1).endpoint, "/anima/mvpaint");

  const alphaPass = await animaPlugin.actions["anima.mvpaint"].run(ctx, {
    mode: "alpha",
    image: init,
    steps: 2,
    seed: 9,
  });
  assert.ok(alphaPass.image.$blob);
  assert.equal(ctx._gpuCalls.at(-1).endpoint, "/anima/alpha");

  // SnapRef auto-discovery + multi-slot ref_slots forwarding on anima.generate
  const snapCtx = makeCtx({
    filesByModel: new Map([
      ["anima", [
        "anima-turbo-v1.1-q8_0.gguf",
        "qwen_3_06b_base.safetensors",
        "vae/qwen_image_vae.safetensors",
        "adapters/anima_ref_adapter_v2_r64.safetensors",
        "adapters/snapref_v3_fp8.safetensors",
        "loras/pixel_art.safetensors",
      ]],
    ]),
  });
  const info = animaPlugin.actions["anima.info"].run(snapCtx, {});
  assert.equal(info.default_snapref_adapter, "adapters/snapref_v3_fp8.safetensors");
  const refA = snapCtx._createBlob(PNG);
  const refB = snapCtx._createBlob(PNG);
  await animaPlugin.actions["anima.generate"].run(snapCtx, {
    prompt: "1girl, mage",
    seed: 11,
    ref_adapter: info.default_snapref_adapter,
    ref_slots: [
      { image: refA, mode: "char", mode_blend_to: "cs", mode_blend: 0.3, logit_bias: 0.5 },
      { image: refB, mode: "style", append_kv: true, skip_cross_attn: true, block_start: 0 },
    ],
  });
  const slotCall = snapCtx._gpuCalls.at(-1);
  assert.equal(slotCall.endpoint, "/anima/generate");
  assert.equal(slotCall.body.ref_adapter_path, "$model:anima/adapters/snapref_v3_fp8.safetensors");
  assert.equal(slotCall.body.ref_slots.length, 2);
  assert.deepEqual(slotCall.body.ref_slots[0].image_path, { $blob_file: refA, ext: ".png" });
  assert.equal(slotCall.body.ref_slots[0].mode, "char");
  assert.equal(slotCall.body.ref_slots[0].mode_blend_to, "cs");
  assert.ok(Math.abs(slotCall.body.ref_slots[0].mode_blend - 0.3) < 1e-6);
  assert.equal(slotCall.body.ref_slots[0].logit_bias, 0.5);
  assert.equal(slotCall.body.ref_slots[1].mode, "style");
  assert.equal(slotCall.body.ref_slots[1].append_kv, true);
});

test("hunyuan3d capability exposes models, shape (generate + remesh), and paint", async () => {
  const ctx = makeCtx({
    gpuHandler(endpoint, body, { createBlob }) {
      if (endpoint === "/hy3d/generate") {
        return { ok: true, $out_blobs: { out_glb: createBlob(GLB), out_latent_bin: createBlob(new Uint8Array([1, 2, 3])) } };
      }
      if (endpoint === "/hy3d/remesh") {
        return { ok: true, carved: 12, $out_blobs: { out_glb: createBlob(GLB) } };
      }
      if (endpoint === "/paint/hunyuan") {
        return { ok: true, $out_blobs: { view_0: createBlob(PNG), view_1: createBlob(PNG) } };
      }
      throw new Error(`unexpected ${endpoint}`);
    },
  });

  const info = hunyuan3dPlugin.actions["hunyuan3d.models"].run(ctx, {});
  assert.equal(info.hy3d_shape.installed, true);
  assert.equal(info.hy3d_paint.installed, true);

  const img = ctx._createBlob(PNG);
  const shaped = await hunyuan3dPlugin.actions["hunyuan3d.shape"].run(ctx, {
    image: img,
    octree: 256,
    steps: 5,
    seed: 13,
  });
  assert.equal(shaped.interrupted, false);
  assert.ok(shaped.mesh.$blob);
  assert.ok(shaped.latents.$blob);
  assert.equal(ctx._gpuCalls.at(-1).endpoint, "/hy3d/generate");

  const cut = await hunyuan3dPlugin.actions["hunyuan3d.shape"].run(ctx, {
    mode: "remesh",
    latents: shaped.latents,
    octree: 256,
    cuts_raw: [],
  });
  assert.equal(cut.carved, 12);
  assert.equal(ctx._gpuCalls.at(-1).endpoint, "/hy3d/remesh");

  const painted = await hunyuan3dPlugin.actions["hunyuan3d.paint"].run(ctx, {
    ref_image: img,
    normal_images: [img, img],
    position_images: [img, img],
    camera_info: [21, 12],
    res: 512,
    steps: 6,
    seed: 11,
  });
  assert.equal(painted.views.length, 2);
  assert.equal(ctx._gpuCalls.at(-1).endpoint, "/paint/hunyuan");
});

test("skintokens capability exposes models and rig (humanoid true/false + beam_width)", async () => {
  const ctx = makeCtx({
    gpuHandler(_endpoint, _body, { createBlob }) {
      return { ok: true, $out_blobs: { out_path: createBlob(GLB) } };
    },
  });
  const info = skintokensPlugin.actions["skintokens.models"].run(ctx, {});
  assert.equal(info.skintokens.installed, true);

  const mesh = ctx._createBlob(GLB);
  const rigged = await skintokensPlugin.actions["skintokens.rig"].run(ctx, {
    mesh,
    humanoid: false,
    beam_width: 3,
  });
  assert.ok(rigged.mesh.$blob);
  const call = ctx._gpuCalls.at(-1);
  assert.equal(call.endpoint, "/rig/generate");
  assert.equal(call.body.humanoid, false);
  assert.equal(call.body.beams, 3);
});

test("palette capability lists 57 classic strips with ramps, resolves, quantizes, and formats .gpl/.pal/.hex", () => {
  const ctx = makeCtx({
    projectData: {
      meta: {
        palette: {
          source: "saved",
          origin: { kind: "classic", id: "pico-8-1x" },
          name: "Pico 8",
          ramps: [{ name: "Reds", colors: ["#ff004d", "#7e2553"], anchors: ["#ff004d", "#800050"] }],
          edited: false,
        },
      },
      post_cfg: {},
    },
  });

  const listed = palettePlugin.actions["palette.list"].run(ctx, {});
  assert.equal(listed.classic.length, 57);
  const pico = listed.classic.find((p) => p.id === "pico-8-1x");
  assert.ok(pico && Array.isArray(pico.ramps) && pico.ramps.length > 0);
  assert.equal(pico.colors.length, 16);

  const mainPal = palettePlugin.actions["palette.get"].run(ctx, {});
  assert.deepEqual(mainPal.colors, ["#ff004d", "#7e2553"]);
  assert.equal(mainPal.ramps.length, 1);
  assert.deepEqual(mainPal.anchors, [[255, 0, 77], [128, 0, 80]]);
  assert.equal(mainPal.signature.length, 16);

  const byId = palettePlugin.actions["palette.get"].run(ctx, { id: "pico-8-1x" });
  assert.equal(byId.colors.length, 16);

  const img = ctx._createBlob(PNG);
  const q = palettePlugin.actions["palette.quantize"].run(ctx, { image: img, palette: byId.palette });
  assert.equal(q.image.$blob, img.$blob);
  assert.equal(q.colors.length, 16);

  const gpl = palettePlugin.actions["palette.export_gpl"].run(ctx, { format: "gpl", name: "Demo" });
  assert.match(gpl.text, /^GIMP Palette\nName: Demo\n/);
  const pal = palettePlugin.actions["palette.export_gpl"].run(ctx, { format: "pal" });
  assert.match(pal.text, /^JASC-PAL\n0100\n2\n/);
  const hex = palettePlugin.actions["palette.export_gpl"].run(ctx, { format: "hex" });
  assert.equal(hex.text, "ff004d\n7e2553\n");
});

test("concept.post hook runs during drawConcept and accepts returned image blob", async () => {
  let calledWith = null;
  const ctx = makeCtx({
    async hookHandler(stage, payload) {
      if (stage === "concept.post") {
        calledWith = payload;
        return { image: ctx._createBlob(new Uint8Array([1, 2, 3, 4])) };
      }
      return payload;
    },
  });
  const raw = ctx._createBlob(PNG);
  const cut = ctx._createBlob(PNG);
  const drawn = await drawConcept(ctx, { meta: {}, post_cfg: { remove_bg: true }, raw_is_1x: false }, raw, cut, false);
  assert.ok(calledWith);
  assert.equal(calledWith.image.$blob, raw.$blob);
  assert.equal(calledWith.cutout.$blob, cut.$blob);
  assert.notEqual(drawn.image.$blob, raw.$blob, "drawConcept must keep modified image returned by concept.post");
});
