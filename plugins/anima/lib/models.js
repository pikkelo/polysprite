// Anima model path resolution, LoRA specs, and decoder helpers.

import { f32 } from "../shared-2d/generate2d.js";
import { applyStrengthScales, savedMap } from "./loras.js";
import { isInternalPixelLora } from "../shared-2d/prompts.js";
import { PIXEL_ART_LORA } from "../shared-2d/presets.js";

export const ANIMA = "anima";
// Each downloaded model is its pinned file, or else the first file whose name starts with its
// prefix ("-" and "_" alike): the same rule as the `discover` patterns in plugin.toml, so the
// file the Models screen counts as installed is the file the worker loads.
export const TEXT_ENCODER = "qwen_3_06b_base.safetensors";
const TEXT_ENCODER_PREFIX = /^qwen[-_]3[-_]06b[-_]base[^/]*$/i;
const VAE_NAME = "qwen_image_vae.safetensors";
export const DEFAULT_UNET = "anima-turbo-v1.1-q8_0.gguf";
const UNET_PREFIX = /^anima[^/]*$/i;
export const PIXEL_FILE = "pixel_lora.json";
export const DEFAULT_3D_LORA = "adapters/front_tpose.safetensors";
export const DEFAULT_ALPHA_ADAPTER = "adapters/alpha.safetensors";
export const DEFAULT_REF_ADAPTER = "adapters/anima_ref_adapter_v2_r64.safetensors";
const DEFAULT_SNAPREF_ADAPTER = "adapters/snapref_v3_fp8.safetensors";
const SNAPREF_PREFIX = /^adapters\/snapref[-_]v3[^/]*$/i;
export const DEFAULT_MVPAINT_ADAPTER = "adapters/mvpaint.safetensors";
export const DEFAULT_PIXEL_TAE = "pixel_tae.safetensors";
export const DEFAULT_PIXEL_ALPHA_TAE = "pixel_alpha_tae.safetensors";
export const DEFAULT_ALPHA_TAE = "alpha_tae.safetensors";
export const DEFAULT_CONTROLNET = "adapters/anima-vace-depth-q8_0.gguf";
const CONTROLNET_PREFIX = /^adapters\/anima[-_]vace[-_]depth[^/]*$/i;
export const PIXEL_ALPHA_STEPS = 2;
export const SOFT_ALPHA_STEPS = 2;

const MODEL_EXTS = [".safetensors", ".gguf"];

export function actionError(message, code = "bad_request", extra = null) {
  const opts = typeof code === "object" && code !== null ? code : { code, ...(extra || {}) };
  return new ActionError(message, opts);
}

export function randomSeed() {
  return Math.floor(Math.random() * 0x80000000);
}

export function modelName(name, field) {
  const n = String(name || "").trim();
  if (n.includes(":") || n.startsWith("/") || n.startsWith("\\") || n.replace(/\\/g, "/").split("/").includes("..")) {
    if (field) throw actionError(`${field} takes a model name instead of a file path.`, "bad_request", { field });
    throw actionError("Choose a model inside the models folder.", "bad_request");
  }
  return n;
}

function checkExt(name) {
  const low = name.toLowerCase();
  if (!MODEL_EXTS.some((e) => low.endsWith(e))) {
    const base = name.split("/").pop();
    throw actionError(`${base} isn't a kind of model file the app can use.`, "bad_request", {
      fix: "Use a .safetensors or .gguf file.",
    });
  }
}

export function animaToken(ctx, rel) {
  const name = modelName(rel);
  if (!name) throw actionError("Choose a model inside the models folder.", "bad_request");
  checkExt(name);
  return `${ctx.me.modelPath(ANIMA).token}/${name.replace(/\\/g, "/")}`;
}

export function animaOptional(ctx, rel) {
  return ctx.me.modelHas(ANIMA, rel) ? animaToken(ctx, rel) : null;
}

export function pixelLora(ctx) {
  const data = ctx.me.data;
  const file = data?.exists(PIXEL_FILE) && data.readJson(PIXEL_FILE)?.file;
  return (file && installedAnimaFile(ctx, file)) || installedAnimaFile(ctx, PIXEL_ART_LORA);
}

export function installedAnimaFile(ctx, rel) {
  return ctx.me.modelHas(ANIMA, rel) ? rel : "";
}

function installedByPrefix(ctx, pinned, prefix) {
  if (ctx.me.modelHas(ANIMA, pinned)) return pinned;
  const sub = pinned.includes("/") ? pinned.split("/")[0] : "";
  return ctx.me.modelList(ANIMA, sub).map((e) => e.rel).find((rel) => prefix.test(rel)) ?? "";
}

export function installedSnapRefFile(ctx) {
  return installedByPrefix(ctx, DEFAULT_SNAPREF_ADAPTER, SNAPREF_PREFIX);
}

export function installedControlnet(ctx) {
  return installedByPrefix(ctx, DEFAULT_CONTROLNET, CONTROLNET_PREFIX);
}

export function snapRefAdapter(ctx, override = null) {
  if (override?.trim()) {
    const rel = modelName(override);
    return rel ? animaOptional(ctx, rel) : null;
  }
  const hit = installedSnapRefFile(ctx);
  return hit ? animaOptional(ctx, hit) : null;
}

const PATHS = {
  pixel_tae: `vae/${DEFAULT_PIXEL_TAE}`,
  pixel_alpha_tae: `vae/${DEFAULT_PIXEL_ALPHA_TAE}`,
  alpha_tae: `vae/${DEFAULT_ALPHA_TAE}`,
  alpha_adapter: DEFAULT_ALPHA_ADAPTER,
  ref_adapter: DEFAULT_REF_ADAPTER,
  mvpaint_adapter: DEFAULT_MVPAINT_ADAPTER,
};

export function animaPath(ctx, name) {
  if (name === "snapref_adapter") return snapRefAdapter(ctx);
  const rel = PATHS[name];
  if (!rel) throw actionError(`Unknown Anima model '${name}'.`, "internal");
  return animaOptional(ctx, rel);
}

export function allAnimaPaths(ctx) {
  const out = {};
  for (const key of Object.keys(PATHS)) out[key] = animaPath(ctx, key);
  out.snapref_adapter = snapRefAdapter(ctx);
  return out;
}

export function refAdapter(ctx, override = null) {
  const name = override?.trim() || DEFAULT_REF_ADAPTER;
  const rel = modelName(name);
  return rel ? animaOptional(ctx, rel) : null;
}

export function controlModel(ctx, name) {
  return name && ctx.me.modelHas(ANIMA, name) ? animaToken(ctx, name) : null;
}

export function animaChoices(ctx) {
  const files = (sub) => ctx.me.modelList(ANIMA, sub).map(({ rel }) => rel);
  const safetensors = (sub) => files(sub).filter((rel) => rel.toLowerCase().endsWith(".safetensors"));
  return {
    models: files("").filter((rel) => UNET_PREFIX.test(rel)),
    loras: safetensors("loras"),
    ref_adapters: safetensors("adapters").filter((rel) => rel.toLowerCase().includes("ref")),
    controlnets: files("adapters").filter((rel) => CONTROLNET_PREFIX.test(rel)),
  };
}

// Missing models fall back to the pinned name, so the error names the file to download.
export function defaultUnet(ctx) {
  return installedByPrefix(ctx, DEFAULT_UNET, UNET_PREFIX) || DEFAULT_UNET;
}

export function textEncoder(ctx) {
  return installedByPrefix(ctx, TEXT_ENCODER, TEXT_ENCODER_PREFIX) || TEXT_ENCODER;
}

export async function currentQuality(ctx) {
  try {
    return (await ctx.call("studio.quality", {})).quality;
  } catch (err) {
    if (err instanceof ActionError && err.code === "not_found") return "standard";
    throw err;
  }
}

export function resolveLoraMergeMode(policy, quality, ditPath = "") {
  const pol = policy && typeof policy === "object" ? policy : {};
  if (pol.stepped_down) return "runtime";
  if (!String(ditPath || "").trim().toLowerCase().endsWith(".gguf")) return "runtime";
  const tier = String(pol.tier ?? "").trim();
  if ((tier === "16" || tier === "24") && !pol.low_vram) return "fp16";
  return quality === "fast" ? "q8" : "runtime";
}

// The diffusion model a run uses: the one asked for, else the installed default.
export function unetFor(ctx, unetName = null) {
  return (unetName && String(unetName).trim()) || defaultUnet(ctx);
}

export async function animaModels(ctx, unetName = null) {
  const name = unetFor(ctx, unetName);
  const selected = [
    ["dit_path", "Diffusion", name],
    ["text_path", "Text encoder", textEncoder(ctx)],
    ["vae_path", "VAE", `vae/${VAE_NAME}`],
  ];
  const out = {};
  for (const [key, label, rel] of selected) {
    if (!ctx.me.modelHas(ANIMA, modelName(rel))) {
      throw actionError(`${label} model not found: models/anima/${rel}`, "unavailable", { status: 400 });
    }
    out[key] = animaToken(ctx, rel);
  }
  const policy = ctx.gpu.vram().policy || {};
  const quality = await currentQuality(ctx);
  return {
    ...out,
    te_on_cpu: Boolean(policy.te_on_cpu),
    low_vram: Boolean(policy.low_vram),
    lora_merge: resolveLoraMergeMode(policy, quality, name),
    preview_tae_path: animaPath(ctx, "pixel_tae"),
  };
}

export function animaLoraSpecs(ctx, pairs, savedTriggers = {}) {
  const pixel = pairs.some(([file, weight]) => weight && isInternalPixelLora(file)) && pixelLora(ctx);
  if (pixel) {
    pairs = pairs.filter(([file]) => isInternalPixelLora(file) || file.toLowerCase() !== pixel.toLowerCase())
      .map(([file, weight]) => [isInternalPixelLora(file) ? pixel : file, weight]);
  }
  const cleanSaved = savedMap(savedTriggers);
  const out = [];
  let pixelFile = "";
  for (const [rawName, strength] of applyStrengthScales(pairs, cleanSaved)) {
    const value = Number(strength);
    if (!Number.isFinite(value)) throw actionError("LoRA strength must be a finite number.", "bad_request");
    const name = modelName(rawName);
    if (!name || f32(value) === 0) continue;
    if (!name.toLowerCase().endsWith(".safetensors")) throw actionError("Choose a .safetensors LoRA.", "bad_request");
    if (!ctx.me.modelHas(ANIMA, name)) continue;
    if (name === pixel) {
      if (pixelFile) continue;
      pixelFile = name;
    }
    out.push({ path: animaToken(ctx, name), strength: f32(value) });
  }
  return { loras: out, pixel_lora_file: pixelFile };
}

export function alphaStepsFor(usePixelTae) {
  return usePixelTae ? PIXEL_ALPHA_STEPS : SOFT_ALPHA_STEPS;
}

export function alphaDecoders(ctx, wantRgba, usePixelTae) {
  if (!wantRgba) return [null, null];
  if (!usePixelTae) return [animaPath(ctx, "alpha_tae"), null];
  const pat = animaPath(ctx, "pixel_alpha_tae");
  if (pat === null) {
    throw actionError(
      "Pixel Alpha decoder (`pixel_alpha_tae.safetensors`) not found in models/anima/vae/.",
      "bad_request",
    );
  }
  return [null, pat];
}
