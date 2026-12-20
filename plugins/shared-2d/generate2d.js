// Shared 2D generation helpers for Character Studio: delegates Anima model discovery and
// GPU generation to the `anima` capability plugin while keeping pure image/pixel helpers.

import { actionError } from "./common.js";
import { renderPixelGrid } from "./pixel_grid.js";
import { QUALITY_PRESETS } from "./presets.js";
import { applyAutoPromptTags, computeAutoTags, isInternalPixelLora } from "./prompts.js";
import { rows } from "./palette.js";

export const STAGE = "generate_anima";
export const ENDPOINT = "/anima/generate";
export const DECONTAMINATE_CUTOFF = 24;
export const PIXEL_ALPHA_STEPS = 2;
export const SOFT_ALPHA_STEPS = 2;
export const ANIMA = "anima";

const F32 = new Float32Array(1);

export function f32(x) {
  F32[0] = Number(x);
  return F32[0];
}

export function randomSeed() {
  return Math.floor(Math.random() * 0x80000000);
}

export function randHex() {
  let s = "";
  for (let i = 0; i < 8; i++) s += Math.floor(Math.random() * 16).toString(16);
  return s;
}

export function flag(d, key, dflt) {
  const v = d && typeof d === "object" ? d[key] : undefined;
  return typeof v === "boolean" ? v : dflt;
}

export function modelName(name, field) {
  const n = String(name || "").trim();
  if (n.includes(":") || n.startsWith("/") || n.startsWith("\\") || n.replace(/\\/g, "/").split("/").includes("..")) {
    if (field) throw actionError(`${field} takes a model name instead of a file path.`, "bad_request", { field });
    throw actionError("Choose a model inside the models folder.", "bad_request");
  }
  return n;
}

// ---------------------------------------------------------------------------------------------
// Anima capability delegation

export async function animaInfo(ctx) {
  return ctx.call("anima.info", {});
}

export async function animaLoras(ctx, file = null) {
  return ctx.call("anima.loras", file ? { file } : {});
}

export async function animaGenerate(ctx, args) {
  return ctx.call("anima.generate", args);
}

export function animaLastRun(res) {
  const lr = res?.last_run;
  if (!lr || typeof lr !== "object") return lr ?? null;
  if (!lr.endpoint && typeof res.last_run_endpoint === "string" && res.last_run_endpoint) {
    return { ...lr, endpoint: `/${res.last_run_endpoint}` };
  }
  return lr;
}

export async function animaMvPaint(ctx, args) {
  return ctx.call("anima.mvpaint", args);
}

// ---------------------------------------------------------------------------------------------
// quality

export async function currentQuality(ctx) {
  return (await ctx.call("studio.quality", {})).quality;
}

export function presetFor(quality) {
  return JSON.parse(JSON.stringify(QUALITY_PRESETS[quality] || QUALITY_PRESETS.standard));
}

/** Kept pure here for unit/acceptance tests checking LoRA merge strategy directly. */
export function resolveLoraMergeMode(policy, quality, ditPath = "") {
  const pol = policy && typeof policy === "object" ? policy : {};
  if (pol.stepped_down) return "runtime";
  if (!String(ditPath || "").trim().toLowerCase().endsWith(".gguf")) return "runtime";
  const tier = String(pol.tier ?? "").trim();
  if ((tier === "16" || tier === "24") && !pol.low_vram) return "fp16";
  return quality === "fast" ? "q8" : "runtime";
}

function splitTriggerTags(text) {
  const raw = String(text || "");
  const out = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if ("([{".includes(ch)) depth++;
    else if (")]}".includes(ch)) depth = Math.max(0, depth - 1);
    else if ((ch === "," || ch === "\n") && depth === 0) {
      const part = raw.slice(start, i).trim();
      if (part) out.push(part);
      start = i + 1;
    }
  }
  const tail = raw.slice(start).trim();
  if (tail) out.push(tail);
  return out;
}

function triggersFromStyleLoras(loras, styleLoras = []) {
  const byFile = new Map();
  for (const row of Array.isArray(styleLoras) ? styleLoras : []) {
    if (row && typeof row.file === "string") byFile.set(row.file.replace(/\\/g, "/").trim().toLowerCase(), row);
  }
  const out = [];
  for (const [rel, weight] of loras || []) {
    const norm = String(rel || "").replace(/\\/g, "/").trim().toLowerCase();
    if (!norm || Number(weight) === 0.0) continue;
    const found = byFile.get(norm);
    if (!found || found.strength === 0.0 || !found.triggers) continue;
    out.push(...splitTriggerTags(found.triggers));
  }
  return out;
}

/** Automatic prompt tags with the active style LoRAs' triggers. */
export function autoPromptTags(ctx, prompt, loras, wantRgba, opts = {}, styleLoras = []) {
  return applyAutoPromptTags(prompt, loras, wantRgba, triggersFromStyleLoras(loras, styleLoras), opts);
}

/** The default Auto tags string. */
export function defaultAutoTags(ctx, prompt, loras, wantRgba, opts = {}, styleLoras = []) {
  return computeAutoTags(prompt, loras, wantRgba, triggersFromStyleLoras(loras, styleLoras), opts).join(", ");
}

/** Whether PixelTAE-2x decodes straight to 1x: pixel art on the div4 grid with the pixel LoRA. */
export function pixelDecode(info, postCfg, loras) {
  const grid = postCfg && typeof postCfg === "object" ? postCfg.grid_mode : undefined;
  return flag(postCfg, "enabled", true) && (typeof grid === "string" ? grid : "div4") === "div4"
    && loras.some(([r, w]) => w !== 0.0 && isInternalPixelLora(r))
    && Boolean(info?.paths?.pixel_tae);
}

export function alphaStepsFor(usePixelTae) {
  return usePixelTae ? PIXEL_ALPHA_STEPS : SOFT_ALPHA_STEPS;
}

// ---------------------------------------------------------------------------------------------
// images

export function decodeRgba(ctx, blob) {
  const nd = ctx.kernels.image_decode_rgba_nd({ image: blob });
  const [h, w] = nd.$nd.shape;
  return { width: w, height: h, data: nd.data instanceof Uint8Array ? nd.data : new Uint8Array(nd.data) };
}

export function encodeRgba(ctx, img) {
  return ctx.kernels.image_encode_rgba_nd({ tensor: ctx.nd("uint8", [img.height, img.width, 4], img.data) }).blob;
}

export function imageSize(ctx, blob) {
  const info = ctx.kernels.image_info({ image: blob });
  return [info.width, info.height];
}

export function hasTransparency(ctx, blob) {
  if (!ctx.kernels.image_info({ image: blob }).has_alpha) return false;
  const { data } = decodeRgba(ctx, blob);
  for (let i = 3; i < data.length; i += 4) if (data[i] < 250) return true;
  return false;
}

export function removeBgIfOpaque(ctx, blob) {
  if (ctx.kernels.image_info({ image: blob }).has_alpha) {
    const { data } = decodeRgba(ctx, blob);
    let trans = 0;
    for (let i = 3; i < data.length; i += 4) if (data[i] < 16) trans++;
    if (trans / (data.length / 4) > 0.02) return blob;
  }
  return ctx.kernels.image_remove_bg({ image: blob, punch_pockets: true, decontaminate_edges: true }).blob;
}

export function toWhiteRgb(ctx, blob) {
  return ctx.kernels.image_to_white_rgb({ image: blob }).blob;
}

/** Recover opaque RGB for Cutout's Restore brush: preserves hidden RGB under alpha=0 pixels (e.g. PixelAlphaTAE) instead of flattening them to white. */
export function revealRawRgb(ctx, blob, preserveAlpha = false) {
  if (!ctx.kernels.image_info({ image: blob }).has_alpha) return blob;
  const img = decodeRgba(ctx, blob);
  const { data } = img;
  let hasHiddenRgb = false;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] === 0 && (data[i] || data[i + 1] || data[i + 2])) {
      hasHiddenRgb = true;
      if (!preserveAlpha) break;
      data[i + 3] = 255;
    }
  }
  if (preserveAlpha) return hasHiddenRgb ? encodeRgba(ctx, img) : blob;
  if (!hasHiddenRgb) return toWhiteRgb(ctx, blob);
  const out = new Uint8Array(img.data);
  for (let i = 3; i < out.length; i += 4) out[i] = 255;
  return toWhiteRgb(ctx, encodeRgba(ctx, { width: img.width, height: img.height, data: out }));
}

/** Keep hidden RGB under alpha=0 pixels from `rgbSource` when saving `result` (so Cutout's Restore works without a separate raw.png). */
export function preserveHiddenRgb(ctx, rgbSource, result) {
  if (!rgbSource || !result || rgbSource === result) return result;
  if (typeof ctx.kernels?.image_decode_rgba_nd !== "function" || typeof ctx.kernels?.image_encode_rgba_nd !== "function") return result;
  if (!ctx.kernels.image_info({ image: result }).has_alpha) return result;
  const dst = decodeRgba(ctx, result);
  const { width, height } = dst;
  const [w, h] = imageSize(ctx, rgbSource);
  // The pixel grid can resize the picture and replace transparent pixels with a matte.
  const src = decodeRgba(ctx, w === width && h === height ? rgbSource
    : ctx.kernels.image_resize({ image: rgbSource, width, height, filter: "nearest" }).blob);
  let changed = false;
  for (let i = 0; i < dst.data.length; i += 4) {
    if (dst.data[i + 3] !== 0) continue;
    for (let j = i; j < i + 3; j++) {
      if (dst.data[j] === src.data[j]) continue;
      dst.data[j] = src.data[j];
      changed = true;
    }
  }
  return changed ? encodeRgba(ctx, dst) : result;
}

export function ownAlpha(ctx, blob, usedAlphaTae) {
  if (usedAlphaTae) return blob;
  return ctx.kernels.image_decontaminate({ image: blob, alpha_cutoff: DECONTAMINATE_CUTOFF }).blob;
}

export function cutoutOf(ctx, blob, usedAlphaTae) {
  return hasTransparency(ctx, blob) ? ownAlpha(ctx, blob, usedAlphaTae) : removeBgIfOpaque(ctx, blob);
}

// ---------------------------------------------------------------------------------------------
// the pixel pass

export function paletteKw(pal) {
  if (!pal || (pal.source || "none") === "none") return {};
  const r = rows(pal);
  return r.anchors === null ? { palette: r.colors } : { palette: r.colors, anchors: r.anchors };
}

export function kernelCfg(cfg) {
  return { ...(cfg && typeof cfg === "object" ? cfg : {}), palette_mode: "none" };
}

export function processConcept(ctx, raw, cut, cfg, { manualCutout = false, already1x = false, kw = {} } = {}) {
  return renderPixelGrid(ctx, raw, cut || null, kernelCfg(cfg), { manualCutout, already1x: already1x === true, kw });
}

export function withExtraColors(ctx, draw, pal, extra) {
  const kw = paletteKw(pal);
  if (!Object.keys(kw).length || !extra) return draw(kw);
  const base = draw({});
  const opaque = ctx.kernels.image_info({ image: base }).has_alpha;
  const more = ctx.kernels.palette_extract({ image: base, colors: Number(extra), opaque_only: opaque }).colors;
  const out = {};
  for (const [key, list] of Object.entries(kw)) out[key] = [...list, ...more];
  return draw(out);
}

export function stopped(ctx, err) {
  if (err && err.code === "cancelled") return true;
  return ctx.cancelled() === true;
}

export function blobFile(blob) {
  return { $blob_file: blob, ext: ".png" };
}

// Word sliders run to +-2.5; past a strength of about 1.5 a direction stops restyling
// and starts redrawing the character, so the whole slider maps onto +-1.5.
const DIRECTION_STRENGTH = 1.5 / 2.5;
// The first step of eight lays out the picture; directions act from the second on, so they restyle it.
const DIRECTION_START = 0.125;
const DIRECTION_BLOCKS = [0, 27];

// A word slider pushes toward its right end's words and away from its left end's (a one-way slider has
// only a right end).
function styleDirections(sliders) {
  const items = [];
  for (const s of sliders) {
    const strength = (Number(s.value) || 0) * DIRECTION_STRENGTH;
    if (!strength) continue;
    const [left, right] = s.words ?? [s.left, s.right];
    items.push({ words: right.trim().toLowerCase(), strength });
    if (left?.trim()) items.push({ words: left.trim().toLowerCase(), strength: -strength });
  }
  return items.length ? { start_percent: DIRECTION_START, blocks: DIRECTION_BLOCKS, items } : null;
}

export function applyStyle(args, sliders, redraw) {
  const directions = styleDirections(sliders || []);
  if (directions) args.directions = directions;
  if (!redraw) return;
  const { basePrompt, styleChanged, swap } = redraw;
  if ((styleChanged || args.prompt !== basePrompt) && args.steps > 1) {
    args.base_prompt = basePrompt;
    args.fork_steps = 1;
  }
  if (args.papify && swap) {
    const late = args.papify.project_steps.filter(s => s >= Math.floor(args.steps * 0.6));
    if (late.length) args.papify.project_steps = late;
  }
}
