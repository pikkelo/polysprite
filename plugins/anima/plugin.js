// Headless Anima capability plugin: owns Anima weights, LoRA discovery,
// 2D image generation (txt2img, img2img, masked inpainting), alpha pass, and MV-Paint.

import { f32 } from "./shared-2d/generate2d.js";
import {
  FOLDER_LABEL,
  STRENGTH_MAX,
  STRENGTH_MIN,
  clampStrength,
  installedLoras,
  displayNameFor,
  listStyleLoras,
  normalizeTriggers,
  resolveEntry,
  savedMap,
  validateStyleLoraRel,
} from "./lib/loras.js";
import {
  DEFAULT_3D_LORA,
  PIXEL_FILE,
  pixelLora,
  DEFAULT_CONTROLNET,
  DEFAULT_REF_ADAPTER,
  actionError,
  allAnimaPaths,
  alphaDecoders,
  alphaStepsFor,
  animaChoices,
  animaLoraSpecs,
  animaModels,
  animaPath,
  controlModel,
  defaultUnet,
  installedAnimaFile,
  installedControlnet,
  installedSnapRefFile,
  randomSeed,
  refAdapter,
  snapRefAdapter,
  unetFor,
} from "./lib/models.js";
import { PIXEL_ART_LORA } from "./shared-2d/presets.js";

const blobSchema = { type: "object", properties: { $blob: { type: "string" } }, required: ["$blob"] };
const nullableBlob = { anyOf: [blobSchema, { type: "null" }] };

function isBlobHandle(v) {
  return v !== null && typeof v === "object" && typeof v.$blob === "string" && v.$blob.length > 0;
}

function outBlob(resp, key) {
  const outs = resp && typeof resp === "object" ? resp.$out_blobs : null;
  const v = outs && typeof outs === "object" ? outs[key] : null;
  return isBlobHandle(v) ? v : null;
}

function pngFile(blob) {
  return { $blob_file: blob, ext: ".png" };
}

const TRIGGERS_FILE = "lora_triggers.json";

function animaSavedTriggers(ctx) {
  return savedMap(ctx.me?.data?.exists(TRIGGERS_FILE) ? ctx.me.data.readJson(TRIGGERS_FILE) : {});
}

function effectiveSavedTriggers(ctx, explicit) {
  const base = animaSavedTriggers(ctx);
  if (explicit == null) return base;
  const over = savedMap(explicit);
  return Object.keys(over).length ? { ...base, ...over } : base;
}

function resolveLorasArg(ctx, loras, savedTriggers) {
  if (!Array.isArray(loras) || !loras.length) return { loras: [], pixel_lora_file: "" };
  const effective = effectiveSavedTriggers(ctx, savedTriggers);
  const pairs = [];
  const resolved = [];
  for (const item of loras) {
    if (Array.isArray(item)) {
      const [file, strength] = item;
      if (typeof file !== "string" || !Number.isFinite(strength)) {
        throw actionError("Give each LoRA as [file, strength].", "bad_request", { field: "loras" });
      }
      pairs.push([file, strength]);
    } else if (item && typeof item === "object" && typeof item.path === "string" && Number.isFinite(item.strength)) {
      resolved.push({ path: item.path, strength: f32(item.strength) });
    } else {
      throw actionError("Give each LoRA as [file, strength].", "bad_request", { field: "loras" });
    }
  }
  const specs = animaLoraSpecs(ctx, pairs, effective);
  return { ...specs, loras: [...resolved, ...specs.loras] };
}

async function readLastRun(ctx) {
  const lr = await ctx.gpu.lastRun();
  if (!lr || typeof lr !== "object") return { last_run: lr ?? null, last_run_endpoint: null };
  return {
    last_run: lr,
    last_run_endpoint: typeof lr.endpoint === "string" ? lr.endpoint.replace(/^\/+/, "") : null,
  };
}

async function runGenerate(ctx, args) {
  const models = await animaModels(ctx, args.unet_name ?? null);
  const { loras, pixel_lora_file } = resolveLorasArg(ctx, args.loras, args.saved_triggers);
  const seed = Number.isInteger(args.seed) && args.seed >= 0 ? args.seed : randomSeed();
  const usePixel = args.pixel_decode === true && animaPath(ctx, "pixel_tae") !== null;
  const alphaAdapter = args.alpha === true ? animaPath(ctx, "alpha_adapter") : null;
  const wantRgba = args.alpha === true && alphaAdapter !== null;
  const [alphaTae, pixelAlphaTae] = alphaDecoders(ctx, wantRgba, usePixel);

  const body = {
    models,
    prompt: args.prompt,
    negative: args.negative ?? "",
    width: args.width ?? 704,
    height: args.height ?? 704,
    steps: Math.max(1, args.steps ?? 8),
    cfg: f32(args.cfg ?? 1.0),
    seed,
    loras,
  };
  if (args.sampler != null) body.sampler = args.sampler;
  if (args.scheduler != null) body.scheduler = args.scheduler;
  if (args.flow_shift != null) body.flow_shift = f32(args.flow_shift);
  if (args.include_alpha_fields !== false) {
    body.alpha_adapter_path = wantRgba ? alphaAdapter : null;
    body.alpha_steps = args.alpha_steps ?? alphaStepsFor(usePixel);
    body.alpha_tae_path = alphaTae;
    if (usePixel || args.include_pixel_fields === true) {
      body.pixel_tae_path = usePixel ? animaPath(ctx, "pixel_tae") : null;
      body.pixel_alpha_tae_path = pixelAlphaTae;
    }
  } else if (usePixel) {
    body.pixel_tae_path = animaPath(ctx, "pixel_tae");
  }
  if (Array.isArray(args.ref_slots) && args.ref_slots.length) {
    const adapter = args.ref_adapter?.trim()
      ? refAdapter(ctx, args.ref_adapter)
      : snapRefAdapter(ctx);
    if (!adapter) {
      throw actionError("Model not found: anima_snapref", "missing_model");
    }
    body.ref_adapter_path = adapter;
    body.ref_strength = f32(args.ref_strength ?? 1.0);
    body.ref_slots = args.ref_slots.map((slot) => {
      const out = { image_path: pngFile(slot.image) };
      if (slot.mode != null) out.mode = slot.mode;
      if (slot.mode_blend_to != null) out.mode_blend_to = slot.mode_blend_to;
      if (slot.mode_blend != null) out.mode_blend = f32(slot.mode_blend);
      if (slot.t_index != null) out.t_index = slot.t_index;
      if (slot.placement != null) out.placement = slot.placement;
      if (slot.offset_ratio != null) out.offset_ratio = f32(slot.offset_ratio);
      if (slot.skip_cross_attn != null) out.skip_cross_attn = slot.skip_cross_attn;
      if (slot.block_start != null) out.block_start = slot.block_start;
      if (slot.logit_bias != null) out.logit_bias = f32(slot.logit_bias);
      if (slot.append_kv != null) out.append_kv = slot.append_kv;
      return out;
    });
  } else if (isBlobHandle(args.ref_image)) {
    body.ref_image_path = pngFile(args.ref_image);
    const adapter = refAdapter(ctx, args.ref_adapter ?? null);
    if (!adapter) throw actionError("Model not found: anima_ref_adapter", "missing_model");
    body.ref_adapter_path = adapter;
    body.ref_strength = f32(args.ref_strength ?? 1.0);
  }
  if (isBlobHandle(args.init_image)) {
    body.init_image_path = pngFile(args.init_image);
    if (args.denoise != null) body.denoise = f32(args.denoise);
  }
  if (isBlobHandle(args.mask)) {
    body.noise_mask_path = pngFile(args.mask);
  }
  if (args.controlnet_name && isBlobHandle(args.control_image) && (args.control_strength ?? 0) > 0) {
    const cnPath = controlModel(ctx, args.controlnet_name);
    if (cnPath) {
      body.controlnet_path = cnPath;
      body.control_image_path = pngFile(args.control_image);
      body.control_strength = f32(args.control_strength);
    }
  }
  if (args.papify) body.papify = args.papify;
  if (args.directions?.items.length) {
    const d = args.directions;
    body.directions = {
      start_percent: f32(d.start_percent),
      blocks: d.blocks,
      items: d.items.map((i) => ({ words: i.words, strength: f32(i.strength) })),
    };
  }
  if (args.base_prompt != null) body.base_prompt = args.base_prompt;
  if (args.fork_steps != null) body.fork_steps = args.fork_steps;
  if (args.stage != null) body.stage = args.stage;
  if (args.preview_meta != null) body.preview_meta = args.preview_meta;
  body.out_path = { $out_file: ".png" };

  const resp = await ctx.gpu.call("/anima/generate", body);
  const runMeta = await readLastRun(ctx);
  if (resp.interrupted === true) {
    return {
      image: null,
      seed,
      interrupted: true,
      used_pixel_tae: usePixel,
      used_alpha_tae: alphaTae !== null,
      used_pixel_alpha_tae: pixelAlphaTae !== null,
      unet_name: unetFor(ctx, args.unet_name),
      ...runMeta,
    };
  }
  const image = outBlob(resp, "out_path");
  if (!image) throw actionError("The image generator returned no picture.", "internal", { status: 500 });
  return {
    image,
    seed,
    pixel_lora_file,
    interrupted: false,
    used_pixel_tae: usePixel,
    used_alpha_tae: alphaTae !== null,
    used_pixel_alpha_tae: pixelAlphaTae !== null,
    unet_name: unetFor(ctx, args.unet_name),
    ...runMeta,
  };
}

async function runMvPaint(ctx, args) {
  const seed = Number.isInteger(args.seed) && args.seed >= 0 ? args.seed : 42;
  if (args.mode === "alpha") {
    if (!isBlobHandle(args.image)) {
      throw actionError("anima.mvpaint mode='alpha' requires an image blob.", "bad_request", { field: "image" });
    }
    const adapter = animaPath(ctx, "alpha_adapter");
    if (!adapter) throw actionError("Anima Alpha adapter (`alpha.safetensors`) not found in models/anima/adapters/.");
    const [alphaTae, pixelAlphaTae] = alphaDecoders(ctx, true, args.pixel_decode === true);
    const resp = await ctx.gpu.call("/anima/alpha", {
      alpha_tae_path: alphaTae,
      pixel_alpha_tae_path: pixelAlphaTae,
      models: await animaModels(ctx, args.unet_name ?? null),
      adapter_path: adapter,
      image_path: pngFile(args.image),
      out_path: { $out_file: ".png" },
      steps: Math.max(1, args.steps ?? 2),
      seed,
    });
    if (resp.interrupted === true) return { image: null, interrupted: true, seed };
    const image = outBlob(resp, "out_path");
    if (!image) throw actionError("The alpha pass returned no picture.", "internal", { status: 500 });
    return {
      image, width: resp.width ?? null, height: resp.height ?? null, interrupted: false, seed,
      used_alpha_tae: alphaTae !== null,
    };
  }

  const adapter = animaPath(ctx, "mvpaint_adapter");
  if (!adapter) throw actionError("Anima MV-Paint adapter (`mvpaint.safetensors`) not found in models/anima/adapters/.");
  const ref = animaPath(ctx, "ref_adapter");
  if (!ref) {
    throw actionError("Anima Reference Adapter v2 (`anima_ref_adapter_v2_r64.safetensors`) not found in models/anima/adapters/.");
  }
  if (!isBlobHandle(args.ref_image)) {
    throw actionError("anima.mvpaint requires ref_image.", "bad_request", { field: "ref_image" });
  }
  const posBlobs = Array.isArray(args.pos_images) ? args.pos_images : [];
  const nrmBlobs = Array.isArray(args.nrm_images) ? args.nrm_images : [];
  const n = Math.min(6, posBlobs.length, nrmBlobs.length);
  if (!n) throw actionError("anima.mvpaint requires pos_images and nrm_images.", "bad_request");

  const { loras, pixel_lora_file } = resolveLorasArg(ctx, args.loras, args.saved_triggers);
  const res = args.res <= 512 ? 512 : args.res >= 1024 ? 1024 : 768;
  const body = {
    models: await animaModels(ctx, args.unet_name ?? null),
    adapter_path: adapter,
    ref_adapter_path: ref,
    prompt: args.prompt ?? "",
    res,
    steps: Math.max(1, args.steps ?? 5),
    seed,
    cfg: f32(args.cfg ?? 1.0),
    cfg_steps: args.cfg_steps ?? 0,
    scheduler: args.scheduler ?? "beta",
    bg_ring: args.bg_ring ?? 1,
    loras,
    out_res: args.out_res ?? 1024,
    guide_path: isBlobHandle(args.guide_image) ? pngFile(args.guide_image) : null,
    ref_image_path: pngFile(args.ref_image),
    pos_paths: posBlobs.slice(0, n).map(pngFile),
    nrm_paths: nrmBlobs.slice(0, n).map(pngFile),
    out_paths: Array.from({ length: n }, (_, i) => ({ $out_file: { ext: ".png", key: `view_${i}` } })),
    ...(args.papify ? { papify: args.papify } : {}),
  };

  const resp = await ctx.gpu.call("/anima/mvpaint", body);
  if (resp.interrupted === true) return { views: [], interrupted: true, seed, last_run: await ctx.gpu.lastRun() };
  const views = Array.from({ length: n }, (_, i) => outBlob(resp, `view_${i}`));
  if (views.some((v) => !v)) throw actionError("The painter didn't return every view.", "internal_error");
  return { views, interrupted: false, seed, pixel_lora_file, last_run: await ctx.gpu.lastRun() };
}

export const pluginDefinition = {
  actions: {
    "anima.info": {
      title: "Inspect installed Anima models and adapters",
      doc: "Return installed Anima checkpoints, adapters, LoRAs, controlnets, default UNet, and model installation flags.",
      effect: "read",
      agent: false,
      pluginPerm: "gpu",
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          saved_triggers: { type: ["object", "null"] },
        },
      },
      run(ctx, args = {}) {
        const cleanSaved = effectiveSavedTriggers(ctx, args.saved_triggers);
        const pixel = pixelLora(ctx);
        return {
          choices: animaChoices(ctx),
          default_unet: defaultUnet(ctx),
          default_lora: pixel ? PIXEL_ART_LORA : "",
          pixel_lora_file: pixel,
          default_3d_lora: installedAnimaFile(ctx, DEFAULT_3D_LORA),
          default_ref_adapter: installedAnimaFile(ctx, DEFAULT_REF_ADAPTER),
          default_snapref_adapter: installedSnapRefFile(ctx),
          default_controlnet: installedControlnet(ctx) || DEFAULT_CONTROLNET,
          paths: allAnimaPaths(ctx),
          installed: {
            anima: ctx.me.modelPath("anima").installed,
            anima_adapters: ctx.me.modelPath("anima_adapters").installed,
            anima_ref: ctx.me.modelPath("anima_ref").installed,
            anima_vace_depth: ctx.me.modelPath("anima_vace_depth").installed,
            anima_mvpaint: ctx.me.modelPath("anima_mvpaint").installed,
          },
          style_loras: listStyleLoras(ctx, cleanSaved, pixel),
        };
      },
    },

    "anima.models": {
      title: "Resolve Anima models",
      doc: "Resolve installed Anima DiT, text encoder, VAE, memory flags, and LoRA specs for the GPU worker.",
      effect: "read",
      agent: false,
      pluginPerm: "gpu",
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          unet_name: { type: ["string", "null"] },
          loras: { type: "array", items: { type: "array", minItems: 2, maxItems: 2 } },
          saved_triggers: { type: ["object", "null"] },
        },
      },
      async run(ctx, args = {}) {
        const loras = args.loras || [];
        if (loras.some(([file, strength]) => typeof file !== "string" || !Number.isFinite(strength))) {
          throw actionError("Give each LoRA as [file, strength].", "bad_request", { field: "loras" });
        }
        return {
          models: await animaModels(ctx, args.unet_name ?? null),
          ...animaLoraSpecs(ctx, loras, effectiveSavedTriggers(ctx, args.saved_triggers)),
        };
      },
    },

    "anima.lora_triggers.get": {
      title: "Read global LoRA trigger overrides",
      doc: "Read saved global trigger words and multiplicative strength overrides for Anima style LoRAs.",
      effect: "read",
      agent: false,
      args: { type: "object", additionalProperties: false, properties: {} },
      run(ctx) {
        return animaSavedTriggers(ctx);
      },
    },

    "anima.lora_triggers.set": {
      title: "Write global LoRA trigger overrides",
      doc: "Save global trigger words and multiplicative strength overrides for Anima style LoRAs.",
      effect: "global",
      agent: false,
      args: {
        type: "object",
        additionalProperties: false,
        required: ["saved"],
        properties: { saved: { type: "object" } },
      },
      run(ctx, args) {
        const clean = savedMap(args.saved);
        ctx.me?.data?.writeJson(TRIGGERS_FILE, clean);
        return clean;
      },
    },

    "settings.lora_triggers.list": {
      http: "GET /settings/lora-triggers",
      title: "List LoRA trigger words",
      doc: "List installed style LoRAs with their resolved trigger words, strength scale and source.",
      effect: "read",
      args: { type: "object", additionalProperties: false, properties: {} },
      run(ctx) {
        const pixel = pixelLora(ctx);
        const files = installedLoras(ctx);
        return {
          loras: listStyleLoras(ctx, animaSavedTriggers(ctx), pixel, files), folder: FOLDER_LABEL,
          all_loras: files.map(e => e.rel), pixel_lora_file: pixel,
          lora_names: Object.fromEntries(files.map(e => [e.rel, displayNameFor(e.rel)])),
        };
      },
    },

    "anima.pixel_lora.set": {
      http: "POST /settings/pixel-lora",
      title: "Choose Pixel Art LoRA",
      agent: true,
      doc: "Set the app-wide Pixel Art LoRA using a file from settings.lora_triggers.list (all_loras).",
      effect: "global",
      args: {
        type: "object", additionalProperties: false, required: ["file"],
        properties: { file: { type: "string" } },
      },
      run(ctx, { file }) {
        if (!installedLoras(ctx).some(e => e.rel === file)) {
          throw actionError("Choose an installed LoRA.", "bad_request", { field: "file" });
        }
        ctx.me.data.writeJson(PIXEL_FILE, { file });
        return { ok: true, pixel_lora_file: file };
      },
    },

    "settings.lora_triggers.set": {
      http: "POST /settings/lora-triggers",
      title: "Set LoRA trigger words",
      doc: "Set or reset trigger words and/or multiplicative strength scale for one style LoRA.",
      effect: "global",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["file"],
        properties: {
          file: { type: "string" },
          triggers: { type: ["string", "null"] },
          strength: { type: ["number", "null"], minimum: STRENGTH_MIN, maximum: STRENGTH_MAX },
          reset: { type: "boolean" },
        },
      },
      run(ctx, args) {
        const rel = validateStyleLoraRel(args.file);
        const saved = { ...animaSavedTriggers(ctx) };
        for (const k of Object.keys(saved)) {
          if (k.toLowerCase() === rel.toLowerCase() && k !== rel) delete saved[k];
        }
        if (args.reset === true) {
          delete saved[rel];
        } else {
          const entry = { ...(saved[rel] || {}) };
          if (typeof args.triggers === "string") entry.triggers = normalizeTriggers(args.triggers);
          if (typeof args.strength === "number") entry.strength = clampStrength(args.strength);
          if (Object.keys(entry).length) saved[rel] = entry;
          if (!resolveEntry(ctx, rel, saved).customized) delete saved[rel];
        }
        const clean = savedMap(saved);
        ctx.me?.data?.writeJson(TRIGGERS_FILE, clean);
        return {
          ok: true,
          item: resolveEntry(ctx, rel, clean),
          loras: listStyleLoras(ctx, clean, pixelLora(ctx)),
          folder: FOLDER_LABEL,
        };
      },
    },

    "anima.loras": {
      title: "List Anima style LoRAs and trigger metadata",
      doc: "Discover installed style LoRAs in models/anima/loras/ with resolved trigger words, strength scales, and metadata.",
      effect: "read",
      agent: false,
      pluginPerm: "gpu",
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          saved_triggers: { type: ["object", "null"] },
          file: { type: ["string", "null"] },
        },
      },
      run(ctx, args = {}) {
        const cleanSaved = args.saved_triggers !== undefined
          ? savedMap(args.saved_triggers)
          : animaSavedTriggers(ctx);
        const pixel = pixelLora(ctx);
        const files = installedLoras(ctx);
        const result = {
          loras: listStyleLoras(ctx, cleanSaved, pixel, files),
          all_loras: [...new Set(files.map(e => e.rel === pixel ? PIXEL_ART_LORA : e.rel))],
          folder: FOLDER_LABEL,
          default_lora: pixel ? PIXEL_ART_LORA : "",
          default_3d_lora: installedAnimaFile(ctx, DEFAULT_3D_LORA),
        };
        if (typeof args.file === "string" && args.file.trim()) {
          result.item = resolveEntry(ctx, args.file, cleanSaved);
        }
        return result;
      },
    },

    "anima.generate": {
      title: "Generate a 2D image with Anima",
      doc: "Run Anima 2D diffusion (txt2img, img2img, masked inpainting, reference adapter, ControlNet, PAPify, PixelTAE, alpha).",
      effect: "read",
      agent: false,
      gpu: true,
      long: true,
      pluginPerm: "gpu",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["prompt"],
        properties: {
          prompt: { type: "string" },
          negative: { type: "string" },
          unet_name: { type: ["string", "null"] },
          width: { type: "integer", minimum: 64, maximum: 2048 },
          height: { type: "integer", minimum: 64, maximum: 2048 },
          steps: { type: "integer", minimum: 1, maximum: 100 },
          cfg: { type: "number" },
          seed: { type: "integer" },
          sampler: { type: ["string", "null"] },
          scheduler: { type: ["string", "null"] },
          flow_shift: { type: ["number", "null"] },
          loras: { type: "array" },
          saved_triggers: { type: ["object", "null"] },
          init_image: nullableBlob,
          denoise: { type: ["number", "null"] },
          mask: nullableBlob,
          ref_image: nullableBlob,
          ref_adapter: { type: ["string", "null"] },
          ref_strength: { type: ["number", "null"] },
          ref_slots: {
            type: ["array", "null"],
            items: {
              type: "object",
              additionalProperties: false,
              required: ["image"],
              properties: {
                image: blobSchema,
                mode: { type: ["string", "null"] },
                mode_blend_to: { type: ["string", "null"] },
                mode_blend: { type: "number" },
                t_index: { type: ["integer", "null"] },
                placement: { type: ["string", "null"] },
                offset_ratio: { type: ["number", "null"] },
                skip_cross_attn: { type: ["boolean", "null"] },
                block_start: { type: "integer", minimum: 0 },
                logit_bias: { type: "number" },
                append_kv: { type: "boolean" },
              },
            },
          },
          controlnet_name: { type: ["string", "null"] },
          control_image: nullableBlob,
          control_strength: { type: ["number", "null"] },
          alpha: { type: "boolean" },
          alpha_steps: { type: "integer", minimum: 1 },
          pixel_decode: { type: "boolean" },
          include_alpha_fields: { type: "boolean" },
          include_pixel_fields: { type: "boolean" },
          papify: { type: ["object", "null"] },
          // Style directions: words steering toward (+) or away from (-) a look, from start_percent of the
          // schedule on, in DiT blocks [blocks[0], blocks[1]].
          directions: {
            type: ["object", "null"],
            additionalProperties: false,
            required: ["start_percent", "blocks", "items"],
            properties: {
              start_percent: { type: "number", minimum: 0, maximum: 1 },
              blocks: { type: "array", minItems: 2, maxItems: 2, items: { type: "integer", minimum: 0, maximum: 27 } },
              items: {
                type: "array",
                maxItems: 32,
                items: {
                  type: "object",
                  additionalProperties: false,
                  required: ["words", "strength"],
                  properties: {
                    words: { type: "string", minLength: 1, maxLength: 200 },
                    strength: { type: "number", minimum: -10, maximum: 10 },
                  },
                },
              },
            },
          },
          base_prompt: { type: ["string", "null"] },
          fork_steps: { type: ["integer", "null"] },
          stage: { type: ["string", "null"] },
          preview_meta: { type: ["object", "null"] },
        },
      },
      run: runGenerate,
    },

    "anima.mvpaint": {
      title: "Run Anima MV-Paint or Alpha pass",
      doc: "Paint multi-view textures via /anima/mvpaint or extract an alpha cutout via /anima/alpha.",
      effect: "read",
      agent: false,
      gpu: true,
      long: true,
      pluginPerm: "gpu",
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          mode: { enum: ["mvpaint", "alpha"] },
          pixel_decode: { type: "boolean" },
          unet_name: { type: ["string", "null"] },
          image: nullableBlob,
          ref_image: nullableBlob,
          guide_image: nullableBlob,
          pos_images: { type: "array", items: blobSchema },
          nrm_images: { type: "array", items: blobSchema },
          prompt: { type: "string" },
          res: { type: "integer" },
          out_res: { type: "integer" },
          steps: { type: "integer", minimum: 1 },
          seed: { type: "integer" },
          cfg: { type: "number" },
          cfg_steps: { type: "integer" },
          scheduler: { type: "string" },
          bg_ring: { type: "integer" },
          loras: { type: "array" },
          saved_triggers: { type: ["object", "null"] },
          papify: { type: ["object", "null"] },
        },
      },
      run: runMvPaint,
    },
  },
};

if (typeof definePlugin === "function") {
  definePlugin(pluginDefinition);
}

export default pluginDefinition;
