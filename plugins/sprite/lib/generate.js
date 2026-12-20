// Generation, inpainting, pixel post-processing, handoff, and export engine for `plugins/sprite`.

import { applyStyle, f32, preserveHiddenRgb, revealRawRgb } from "../shared-2d/generate2d.js";
import { GENERATION_FIT, isLimited, withPaletteFit, normalizeFit, paletteFlowShift, resolveRef } from "../shared-2d/palette.js";
import { outlinePicture } from "../shared-2d/pictures.js";
import { autoNegativeTags, isInternalPixelLora, joinNegatives, pixelStyleTags, stripNegativeTags, withAutoNegatives } from "../shared-2d/prompts.js";
import {
  EXPRESSION_PRESETS,
  FRAMING_PRESETS,
  GREY_BG_TAGS,
  ITEM_ID_RE,
  WHITE_BG_TAGS,
  actionError,
  bytesToBase64,
  clamp,
  decodeImageBase64,
  defaultPostCfg,
  describe,
  findGroup,
  findItem,
  firstGroup,
  imageSize,
  isActionMissingError,
  isObj,
  itemFiles,
  listConcepts,
  listSources,
  loadSpriteState,
  nowStamp,
  publicItem,
  randHex,
  randomSeed,
  readBlob,
  readConcept,
  saveSpriteState,
  sizeForAspectAndMp,
  slugify,
  sourceIdOf,
  wornItems,
} from "./items.js";
import {
  applyLayerCutout,
  compositeStack1x,
  extractDiffLayer1x,
  fitNearest,
} from "./layers.js";

function isBlobHandle(v) {
  return v !== null && typeof v === "object" && typeof v.$blob === "string" && v.$blob.length > 0;
}

function saveErase(ctx, item, blob) {
  item.erased_pixels = blob ? Number(ctx.nd.fromImage(blob).get(":, :, 3").gt(0).countNonzero()) : 0;
  item.erase_path = item.erased_pixels ? `items/${item.id}/erase.png` : null;
  if (item.erase_path) ctx.projectData.writeBlob(item.erase_path, blob);
}

function layerEntryFor(ctx, it) {
  const add = it.add || readBlob(ctx.projectData, it.path);
  const erase = "erase" in it ? it.erase : it.erase_path ? readBlob(ctx.projectData, it.erase_path) : null;
  if (!add && !erase) return null;
  return erase ? { add, erase } : add;
}

const layerEntries = (ctx, items) => items.map((it) => layerEntryFor(ctx, it)).filter(Boolean);

// The character or prop wearing an outfit, as it is worn now.
export function outfitPicture(ctx, group, base, edits = [], outline = group.settings.outline) {
  const pieces = wornItems(group).map((it) => ({ ...it }));
  for (const { item_id, layer_b64, erase_b64 } of edits) {
    const piece = item_id ? pieces.find((it) => it.id === item_id) : {};
    if (!piece) continue;
    if (!item_id) pieces.push(piece);
    if (layer_b64) piece.add = decodeImageBase64(ctx, layer_b64, "layer_b64").blob;
    if (erase_b64 !== undefined) piece.erase = erase_b64 ? decodeImageBase64(ctx, erase_b64, "erase_b64").blob : null;
  }
  const worn = compositeStack1x(ctx, base.blob, layerEntries(ctx, pieces), base.width, base.height);
  return outline && outline.outline !== "none" ? outlinePicture(ctx, worn, outline) : worn;
}

export async function previewOutfit(ctx, { group_id, edits, outline }) {
  const state = loadSpriteState(ctx);
  const group = findGroup(state, group_id);
  const base = await resolveGroupBase(ctx, state, group);
  if (!base) throw actionError("No base image set for this layer group.", "not_found");
  return { image_b64: blobToBase64(ctx, outfitPicture(ctx, group, base, edits, outline)) };
}

function hasTransparency(ctx, blob) {
  const info = ctx.kernels.image_info({ image: blob });
  if (!info.has_alpha) return false;
  const nd = ctx.kernels.image_decode_rgba_nd({ image: blob });
  const data = nd.data instanceof Uint8Array ? nd.data : new Uint8Array(nd.data);
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] < 250) return true;
  }
  return false;
}

function removeBgIfOpaque(ctx, blob) {
  if (hasTransparency(ctx, blob)) return blob;
  return ctx.kernels.image_remove_bg({ image: blob, punch_pockets: true, decontaminate_edges: true }).blob;
}

function toWhiteRgb(ctx, blob) {
  return ctx.kernels.image_to_white_rgb({ image: blob }).blob;
}

function cutoutOf(ctx, blob, usedAlphaTae) {
  if (hasTransparency(ctx, blob)) {
    if (usedAlphaTae) return blob;
    return ctx.kernels.image_decontaminate({ image: blob, alpha_cutoff: 24 }).blob;
  }
  return removeBgIfOpaque(ctx, blob);
}

function resizeLanczos(ctx, blob, width, height) {
  return ctx.kernels.image_resize({ image: blob, width, height, filter: "lanczos" }).blob;
}

function resizeRef(ctx, blob, megapixels = 0.5, nearest = false) {
  const rgb = toWhiteRgb(ctx, blob);
  const [w, h] = imageSize(ctx, rgb);
  if (!w || !h) return rgb;
  const scale = Math.sqrt((clamp(megapixels, 0.1, 2.0) * 1024 * 1024) / (w * h));
  const side = (v) => Math.max(Math.round((v * scale) / 16) * 16, 64);
  const nw = side(w);
  const nh = side(h);
  if (nw === w && nh === h) return rgb;
  return nearest
    ? fitNearest(ctx, rgb, nw, nh)
    : resizeLanczos(ctx, rgb, nw, nh);
}

// Stitch primary and extra reference side-by-side for Scenes mode.
export function stitchRef(ctx, primaryBlob, extraBlob) {
  const left = toWhiteRgb(ctx, primaryBlob);
  let right = toWhiteRgb(ctx, extraBlob);
  const [lw, lh] = imageSize(ctx, left);
  let [rw, rh] = imageSize(ctx, right);
  if (rh !== lh && rh > 0) {
    rw = Math.max(1, Math.round(rw * (lh / rh)));
    right = resizeLanczos(ctx, right, rw, lh);
  }
  const { nd } = ctx;
  const run = () => {
    const l = nd.fromImage(left);
    const r = nd.fromImage(right);
    const joined = nd.concatenate([l, r], { axis: 1 });
    return toWhiteRgb(ctx, joined.toImage({ format: "png" }));
  };
  return typeof nd.withTemporaryArrays === "function" ? nd.withTemporaryArrays(run) : run();
}

export async function resolvePaletteInfo(ctx, paletteRef = null) {
  try {
    const args = paletteRef && isObj(paletteRef) && paletteRef.source
      ? { palette: paletteRef }
      : {};
    const res = await ctx.call("palette.get", args);
    if (isObj(res)) {
      const rgb = Array.isArray(res.rgb) ? res.rgb : [];
      const anchors = Array.isArray(res.anchors) && res.anchors.length === rgb.length ? res.anchors : null;
      const kw = rgb.length ? (anchors ? { palette: rgb, anchors } : { palette: rgb }) : {};
      return {
        palette: res.palette || { source: "none" },
        rgb,
        anchors,
        colors: Array.isArray(res.colors) ? res.colors : [],
        signature: res.signature || "none",
        kw,
      };
    }
  } catch (err) {
    if (!isActionMissingError(err)) throw err;
  }
  return { palette: { source: "none" }, rgb: [], anchors: null, colors: [], signature: "none", kw: {} };
}

// The palette a saved picture is drawn in: its own, else the one its group makes new pictures in.
const picturePalette = (group, item) => (isLimited(item?.palette) ? item.palette : group.settings.palette);

function paletteArgs(palInfo, pixel, steps) {
  const { rgb } = palInfo;
  if (!rgb.length) return {};
  const proj = steps <= 6 ? [2, 4] : [3, 5, Math.max(6, steps - 2)];
  const papify = {
    palette_rgb: rgb,
    block_size: pixel ? 4 : 2,
    project_steps: proj.filter((s) => s < steps),
    blend_gamma: 1.0,
    use_potts: true,
  };
  const flowShift = paletteFlowShift(palInfo.palette);
  return { papify, ...(flowShift != null && { flow_shift: flowShift }) };
}

export async function resolveAnimaInfo(ctx) {
  try {
    return await ctx.call("anima.info", {});
  } catch (err) {
    if (isActionMissingError(err)) {
      return { default_unet: null, default_lora: null, paths: {}, style_loras: [] };
    }
    throw err;
  }
}

export async function runSpritePostHook(ctx, payload) {
  if (typeof ctx.runHooks !== "function") return payload.image;
  const out = await ctx.runHooks("sprite.post", payload);
  if (isObj(out) && isBlobHandle(out.image)) return out.image;
  return payload.image;
}

function gridFor(ctx, image, cutout, cfg, already1x) {
  if (cfg.enabled === false) return null;
  const useCut = cutout && cfg.remove_bg !== false;
  const [width, height] = imageSize(ctx, useCut ? cutout : image);
  const mode = typeof cfg.grid_mode === "string" ? cfg.grid_mode : "div4";
  if (mode === "div4" && !already1x) {
    return { width: Math.max(1, Math.floor(width / 4)), height: Math.max(1, Math.floor(height / 4)), divide_by_four: true };
  }
  if (mode === "auto") {
    const info = ctx.kernels.image_info({ image, white_scale: true });
    const scale = Math.max(1, Number(info.pixel_scale) || 1);
    return { width: Math.max(1, Math.floor(width / scale)), height: Math.max(1, Math.floor(height / scale)), divide_by_four: false };
  }
  if (mode === "fixed") {
    const target = Number.isInteger(cfg.target_px) && cfg.target_px > 0 ? cfg.target_px : 256;
    const ratio = clamp(target, 16, 512) / Math.max(width, height, 1);
    return {
      width: Math.max(1, Math.round(width * ratio)),
      height: Math.max(1, Math.round(height * ratio)),
      divide_by_four: false,
    };
  }
  return { width, height, divide_by_four: false };
}

export async function renderSpritePixels(ctx, rawBlob, cutoutBlob, postCfg, palInfo, opts = {}) {
  const isScene = opts.mode === "scenes";
  const solid = isScene || opts.transparentMode === "solid_white" || postCfg.remove_bg === false;
  const cfg = {
    ...defaultPostCfg(opts.mode || "sprites"),
    ...(isObj(postCfg) ? postCfg : {}),
    remove_bg: !solid,
    palette_mode: "none",
  };
  if (isScene) cfg.outline = "none";

  let cut = null;
  if (!solid) {
    cut = cutoutBlob || cutoutOf(ctx, rawBlob, false);
  }
  const src = !isScene && solid ? toWhiteRgb(ctx, rawBlob) : rawBlob;

  let kw = { ...(palInfo?.kw || {}) };
  const extraColors = isScene ? Number(cfg.extra_colors || 0) : 0;
  if (extraColors > 0 && kw.palette?.length && typeof ctx.kernels.palette_extract === "function") {
    const grid = gridFor(ctx, src, cut, cfg, !!opts.already1x);
    const baseImg = ctx.kernels.image_pixel_grid({
      image: src,
      cutout: cut,
      settings: cfg,
      grid,
      manual_cutout: !!opts.manualCutout,
      strip_cast_shadows: false,
    }).blob;
    const more = ctx.kernels.palette_extract({
      image: baseImg,
      colors: extraColors,
      opaque_only: false,
    }).colors || [];
    kw = {
      palette: [...kw.palette, ...more],
      ...(kw.anchors ? { anchors: [...kw.anchors, ...more] } : {}),
    };
  }

  let processed = rawBlob;
  if (cfg.enabled !== false) {
    const grid = gridFor(ctx, src, cut, cfg, !!opts.already1x);
    processed = preserveHiddenRgb(ctx, rawBlob, ctx.kernels.image_pixel_grid({
      image: src,
      cutout: cut,
      settings: cfg,
      grid,
      ...kw,
      manual_cutout: !!opts.manualCutout,
      strip_cast_shadows: false,
    }).blob);
  } else if (cut && !solid) {
    processed = preserveHiddenRgb(ctx, rawBlob, cut);
  }

  const finalImage = preserveHiddenRgb(ctx, rawBlob, await runSpritePostHook(ctx, {
    image: processed,
    raw: rawBlob,
    cutout: cut,
    mode: opts.mode || "sprites",
    group_id: opts.groupId || null,
    item_id: opts.itemId || null,
    post_cfg: cfg,
  }));
  return { image: finalImage, cutout: cut };
}

// What a group or item is made from, by its id as sourceIdOf gives it: the main concept when that is gone, the first
// upload without concepts, null without either. base_prompt says what is drawn; concept_id is the concept it was drawn
// like.
export async function resolveSource(ctx, state, sourceId = null) {
  const sid = typeof sourceId === "string" && sourceId.trim() ? sourceId.trim() : null;
  if (sid && sid.startsWith("upload:")) {
    const upId = sid.slice("upload:".length);
    const rec = state.sources.find((s) => s.id === upId);
    const blob = rec ? readBlob(ctx.projectData, rec.path) : null;
    if (blob) return { kind: "upload", id: sid, label: rec.label, blob, base_prompt: "", raw_is_1x: false, palette: null };
  }
  if (sid && sid.startsWith("outfit:")) {
    const group = state.groups.find((g) => `outfit:${g.id}` === sid);
    const base = group && await resolveGroupBase(ctx, state, group);
    if (base) return { ...base, kind: "outfit", id: sid, label: group.name, blob: outfitPicture(ctx, group, base), cutout: null };
  }
  if (sid && sid.startsWith("sprite:")) {
    const itemId = sid.slice("sprite:".length);
    for (const g of state.groups) {
      const it = g.items.find((row) => row.id === itemId);
      if (it) {
        const blob = readBlob(ctx.projectData, it.path);
        if (blob) {
          return {
            kind: "sprite",
            id: sid,
            label: it.label || it.id,
            blob,
            base_prompt: it.base_prompt || "",
            raw_is_1x: !!it.raw_is_1x,
            palette: it.palette || null,
          };
        }
      }
    }
  }

  // Try Concept plugin (or library fallback).
  const concept = (sid && !sid.includes(":") && await readConcept(ctx, sid)) || await readConcept(ctx, null);
  if (concept) {
    const blob = concept.image || concept.cutout;
    if (blob) {
      return {
        kind: "concept",
        id: concept.id || "main",
        label: concept.label || "Concept",
        blob,
        cutout: concept.cutout || null,
        concept_id: concept.id || null,
        base_prompt: describe(concept.character, state.kind),
        subject_prompt: concept.subject_prompt || "",
        raw_is_1x: !!concept.raw_is_1x,
        palette: concept.palette || null,
      };
    }
  }

  // Fallback to first uploaded source if concept is absent/disabled.
  if (state.sources.length) {
    const rec = state.sources[0];
    const blob = readBlob(ctx.projectData, rec.path);
    if (blob) return { kind: "upload", id: `upload:${rec.id}`, label: rec.label, blob, base_prompt: "", raw_is_1x: false, palette: null };
  }
  return null;
}

export async function resolveGroupBase(ctx, state, group) {
  const src = await resolveSource(ctx, state, sourceIdOf(group));
  if (!src || !src.blob) return null;
  const [width, height] = imageSize(ctx, src.blob);
  return { ...src, width, height };
}

// What is behind a picture: it is a cutout (drawn on grey), it is on white, or neither. `item` is a saved picture that is
// drawn again, else it is a new one of the group's with the settings in `args`. A piece is cut out when its base is.
function backgroundOf(ctx, group, { item = null, base = null, args = {} } = {}) {
  if (group.mode === "scenes") return { cutout: false, white: false };
  if (group.mode === "layers") return { cutout: hasTransparency(ctx, base.blob), white: false };
  if (!item && group.mode === "sprites") return { cutout: args.remove_bg ?? group.settings.remove_bg !== false, white: false };
  const white = (item || { transparent_mode: args.transparent_mode || group.settings.transparent_mode }).transparent_mode === "solid_white";
  return { cutout: !white, white };
}

// The tags a run adds by itself: the default of the Auto tags field.
const autoTags = ({ cutout, white }, kind, pixel) => [
  cutout && GREY_BG_TAGS, white && WHITE_BG_TAGS, pixel && "pixel art", kind === "prop" && "no humans",
].filter(Boolean).join(", ");

const buildPrompt = ({ auto, framingTags, basePrompt, exprTags, userPrompt }) => [auto, framingTags, basePrompt, exprTags, userPrompt]
  .map((part) => String(part || "").trim()).filter(Boolean).join(", ");

// The tags sprite.generate (or with an item, sprite.inpaint_preview) adds for these settings.
export async function previewAutoTags(ctx, args) {
  const state = loadSpriteState(ctx);
  const group = findGroup(state, args.group_id);
  const item = args.item_id ? findItem(state, args.item_id).item : null;
  const base = group.mode === "layers" ? await resolveGroupBase(ctx, state, group) : null;
  if (group.mode === "layers" && !base) return { auto_tags: "", auto_negative: "" };
  const back = backgroundOf(ctx, group, { item, base, args });
  const { loras } = await resolveLoras(ctx, state, group, args, await resolveAnimaInfo(ctx));
  return {
    auto_tags: autoTags(back, state.kind, drawsPixelArt(loras)),
    auto_negative: autoNegativeTags(args.negative ?? group.settings.negative, back.cutout),
  };
}

async function resolveLoras(ctx, state, group, args, info) {
  const groupSettings = group.settings;
  const usePix = args.use_pixel_lora ?? listSources(state, await listConcepts(ctx)).pixelOf(group);
  const loras = [];
  if (usePix && info.default_lora) loras.push([info.default_lora, 1.0]);
  const extra = typeof args.lora_name === "string" ? args.lora_name.trim() : String(groupSettings.lora_name || "").trim();
  const str = f32(args.lora_strength ?? groupSettings.lora_strength ?? 1.0);
  if (extra && str !== 0 && !loras.some(([f]) => f === extra)) {
    loras.push([extra, str]);
  }
  return { loras, usePix };
}

const drawsPixelArt = (loras) => loras.some(([f, w]) => w !== 0 && isInternalPixelLora(f));

function portraitTargets(group, args) {
  const saved = Array.isArray(group.custom_expressions) ? group.custom_expressions : [];
  const rawList = Array.isArray(args.expressions) && args.expressions.length
    ? args.expressions
    : [args.expr_id || "neutral"];
  return rawList
    .map((id) => String(id || "").trim())
    .filter(Boolean)
    .map((id) => {
      const custom = saved.find((c) => c.id === id);
      if (custom) return custom;
      const preset = EXPRESSION_PRESETS.find((p) => p.id === id);
      if (preset) return preset;
      return { id: slugify(id, "expr", 40), label: id, tags: args.expression_tags || id };
    });
}

function refArgsFor(ctx, snaprefAdapter, primaryImg, { extraImg = null, portrait = false, fallbackStrength = 0.95 } = {}) {
  if (!primaryImg && !extraImg) return {};
  if (snaprefAdapter) {
    const mode = portrait ? { mode: "cs" } : { mode: "char", mode_blend_to: "cs", mode_blend: f32(0.30) };
    const slots = [{ image: primaryImg || extraImg, ...mode, logit_bias: f32(0) }];
    if (primaryImg && extraImg) slots.push({ image: extraImg, mode: "style", logit_bias: f32(0) });
    return { ref_adapter: snaprefAdapter, ref_slots: slots, ref_strength: f32(1) };
  }
  const merged = primaryImg && extraImg ? resizeRef(ctx, stitchRef(ctx, primaryImg, extraImg), 0.5, false) : (primaryImg || extraImg);
  return { ref_image: merged, ref_strength: f32(fallbackStrength) };
}

export function canRedraw(ctx, item, info, hasSource) {
  const made = item.made_with;
  return Number.isInteger(item.seed) && item.seed >= 0 && !!made?.loras && (!item.source_concept_id || hasSource)
    && (!item.ref_path || ctx.projectData.exists(item.ref_path))
    && (!item.extra_ref_path || ctx.projectData.exists(item.extra_ref_path))
    && (!made.adapter || made.adapter === info.default_snapref_adapter)
    && (!made.pixel_decode || !!info.paths?.pixel_tae)
    && made.loras.every(([file]) => file === info.default_lora || file === info.pixel_lora_file
      || info.style_loras.some((l) => l.file === file));
}

async function drawSprite(ctx, group, item, palInfo, primary, extra, style = {}) {
  const { mode } = group;
  const { made_with: made, post_cfg: postCfg, seed, transparent_mode: transparentMode } = item;
  const { width, height, steps, cfg, loras, pixel_decode, adapter, full_prompt: basePrompt } = made;
  const alpha = transparentMode === "anima_rgba";
  const tags = postCfg.enabled ? pixelStyleTags(style.style_x, style.style_y) : [];
  if (postCfg.enabled && style.outline_tag && style.outline_tag !== "auto") tags.push(style.outline_tag);
  const args = {
    prompt: [...tags, basePrompt].join(", "),
    negative: withAutoNegatives(made.negative, alpha, made.auto_negative),
    width, height, steps, cfg, seed, loras, alpha, pixel_decode,
    ...refArgsFor(ctx, adapter, primary, { extraImg: extra, portrait: mode === "portraits", fallbackStrength: mode === "sprites" ? 0.9 : 0.95 }),
    ...paletteArgs(palInfo, postCfg.enabled, steps),
    stage: mode === "scenes" ? "sprite_scene" : mode === "portraits" ? "sprite_portrait" : "sprite_generate",
  };
  applyStyle(args, style.style_sliders, { basePrompt, swap: style.palette_swap && isLimited(palInfo.palette) });
  const result = await ctx.call("anima.generate", args);
  if (result.interrupted || !result.image) return null;
  const cut = alpha ? cutoutOf(ctx, result.image, result.used_alpha_tae === true) : null;
  const { image } = await renderSpritePixels(ctx, result.image, cut, postCfg, palInfo, {
    mode, transparentMode, already1x: result.used_pixel_tae === true, groupId: group.id, itemId: item.id,
  });
  return { image, cut, seed: result.seed ?? seed, pixel_lora_file: result.pixel_lora_file || "" };
}

// Project JSON may come back with its object keys in a different order.
function sameInputs(a, b) {
  if (a === b) return true;
  if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(a) !== Array.isArray(b)) return false;
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every(key => sameInputs(a[key], b[key]));
}

function samePortrait(ctx, item, recipe, reference) {
  if (item.edited_pixels !== false || item.cutout_manual || item.extra_ref_path
    || !item.created_at || item.updated_at !== item.created_at
    || !Object.keys(recipe).every(key => sameInputs(item[key], recipe[key]))
    || !ctx.projectData.exists(item.path)) return false;
  if (!reference) return !item.ref_path;
  const saved = readBlob(ctx.projectData, item.ref_path);
  if (!saved) return false;
  const bytes = new Uint8Array(ctx.blobs.read(saved));
  return bytes.length === reference.length && bytes.every((byte, i) => byte === reference[i]);
}

export async function generateSprites(ctx, args, checkOnly = false) {
  const state = loadSpriteState(ctx);
  const group = findGroup(state, args.group_id);
  const mode = group.mode;
  const settings = group.settings;
  if (checkOnly && mode !== "portraits") return { ready: false };

  if (args.source_concept_id !== undefined) group.source_concept_id = args.source_concept_id || null;
  const source = mode === "layers"
    ? await resolveGroupBase(ctx, state, group)
    : await resolveSource(ctx, state, sourceIdOf(group));
  const ownBasePrompt = args.base_prompt ?? settings.base_prompt;
  const basePrompt = ownBasePrompt ?? source?.base_prompt ?? "";

  if (mode === "layers" && !source) {
    throw actionError("Pick a base concept or upload a base PNG first.", "bad_request", { field: "base_source" });
  }

  const info = await resolveAnimaInfo(ctx);
  const palInfo = await resolvePaletteInfo(ctx, args.palette ?? settings.palette ?? source?.palette ?? null);
  palInfo.palette = withPaletteFit(palInfo.palette, GENERATION_FIT);
  const { loras, usePix } = await resolveLoras(ctx, state, group, args, info);
  const hasPixel = drawsPixelArt(loras);
  const postCfg = {
    ...defaultPostCfg(mode),
    ...settings.post_cfg,
    ...(isObj(args.post_cfg) ? args.post_cfg : {}),
    // Only pixel art goes through the pixel grid; other styles keep their full-size picture.
    enabled: hasPixel,
  };

  const aspect = args.aspect || settings.aspect || (mode === "scenes" ? "16:9" : "1:1");
  const megapixels = clamp(args.megapixels ?? settings.megapixels ?? (mode === "scenes" ? 1.0 : 0.5), 0.25, 2.0);
  const [defaultW, defaultH] = sizeForAspectAndMp(aspect, megapixels);
  const width = args.width > 0 ? args.width : defaultW;
  const height = args.height > 0 ? args.height : defaultH;
  const steps = Math.max(1, Math.round(Number(args.steps ?? settings.steps ?? (mode === "scenes" ? 10 : 8))));
  const cfgVal = args.cfg ?? settings.cfg ?? 1.0;
  const seed = args.seed ?? settings.seed;
  const baseSeed = Number.isInteger(seed) && seed >= 0 ? seed : randomSeed();

  // Persist user's chosen main controls onto the group.
  group.settings = {
    ...settings,
    seed: baseSeed,
    aspect,
    megapixels,
    steps,
    cfg: cfgVal,
    lora_name: args.lora_name !== undefined ? String(args.lora_name || "") : settings.lora_name,
    lora_strength: args.lora_strength !== undefined ? Number(args.lora_strength) : settings.lora_strength,
    ...(args.framing ? { framing: args.framing } : {}),
    ...(args.transparent_mode ? { transparent_mode: args.transparent_mode } : {}),
    ...(args.remove_bg !== undefined ? { remove_bg: !!args.remove_bg } : {}),
    ...(args.extra_colors !== undefined ? { extra_colors: Number(args.extra_colors) } : {}),
    ...(args.denoise !== undefined ? { denoise: Number(args.denoise) } : {}),
    ...(args.use_pixel_lora !== undefined ? { use_pixel_lora: !!args.use_pixel_lora } : {}),
    post_cfg: postCfg,
  };
  const { post_cfg: _post, outline: _outline, ...own } = group.settings;
  // What each picture keeps to be made again with.
  const madeWith = {
    ...own, palette: palInfo.palette, use_pixel_lora: usePix,
    prompt: String(args.prompt || "").trim(), negative: args.negative ?? settings.negative, base_prompt: basePrompt,
    auto_tags: args.auto_tags ?? null, auto_negative: args.auto_negative ?? null,
  };
  const back = mode === "layers" ? null : backgroundOf(ctx, group, { args });
  const auto = (behind) => args.auto_tags ?? autoTags(behind, state.kind, hasPixel);

  const snaprefAdapter = info.default_snapref_adapter;

  // --- Mode: Outfits / Layers (1x Quantized Diff over Base + visible layers) ---
  if (mode === "layers") {
    const promptText = String(args.prompt || "").trim();
    const userNeg = String(args.negative || "").trim();
    if (!promptText && !args.mask_b64 && !userNeg) {
      throw actionError("Describe the outfit or state layer to generate.", "bad_request", { field: "prompt" });
    }
    const gridW = source.width;
    const gridH = source.height;
    const visibleStack1x = compositeStack1x(ctx, source.blob, layerEntries(ctx, wornItems(group)), gridW, gridH);
    const diffScale = Math.max(1, Math.min(4, Math.floor(1024 / Math.max(gridW, gridH, 1))));
    const genW = Math.max(64, Math.min(1024, Math.round((gridW * diffScale) / 64) * 64 || 512));
    const genH = Math.max(64, Math.min(1024, Math.round((gridH * diffScale) / 64) * 64 || 512));
    const initImg = fitNearest(ctx, visibleStack1x, genW, genH);
    const maskBlob = args.mask_b64 ? decodeImageBase64(ctx, args.mask_b64, "mask").blob : null;
    const maskForGen = maskBlob ? fitNearest(ctx, maskBlob, genW, genH) : null;
    const behind = backgroundOf(ctx, group, { base: source });
    const wantRgba = behind.cutout;
    const effectivePrompt = promptText || (ownBasePrompt == null ? stripNegativeTags(source.subject_prompt || "", userNeg) : "");
    const fullPrompt = buildPrompt({
      userPrompt: effectivePrompt,
      basePrompt: stripNegativeTags(basePrompt, userNeg),
      auto: auto(behind),
    });
    const combinedNeg = joinNegatives(settings.negative, userNeg);
    const genRes = await ctx.call("anima.generate", {
      prompt: fullPrompt,
      negative: withAutoNegatives(combinedNeg, wantRgba, args.auto_negative),
      width: genW,
      height: genH,
      steps,
      cfg: f32(cfgVal),
      seed: baseSeed,
      loras,
      init_image: toWhiteRgb(ctx, initImg),
      denoise: f32(clamp(args.denoise ?? settings.denoise ?? 0.72, 0.15, 1.0)),
      mask: maskForGen,
      ...refArgsFor(ctx, snaprefAdapter, resizeRef(ctx, source.blob, 0.5, true), { fallbackStrength: 0.85 }),
      alpha: wantRgba,
      pixel_decode: false,
      ...paletteArgs(palInfo, hasPixel, steps),
      stage: "sprite_layer",
    });
    if (genRes.interrupted || !genRes.image) {
      return { ok: true, interrupted: true, generated: [], group_id: group.id };
    }
    const genCut = wantRgba ? cutoutOf(ctx, genRes.image, genRes.used_alpha_tae === true) : null;
    const diff = extractDiffLayer1x(ctx, {
      generatedBlob: genRes.image,
      visibleStack1xBlob: visibleStack1x,
      maskBlob,
      gridW,
      gridH,
      paletteKw: palInfo.kw,
      postCfg: { ...postCfg, remove_bg: wantRgba },
      dilateRadius: 1,
      cutoutBlob: genCut,
    });
    const id = `lay_${state.next_seq++}_${randHex(4)}`;
    const hooked = await runSpritePostHook(ctx, {
      image: diff.layerBlob,
      raw: genRes.image,
      cutout: diff.layerBlob,
      mode: "layers",
      group_id: group.id,
      item_id: id,
      post_cfg: postCfg,
    });
    const files = itemFiles(id, false);
    ctx.projectData.writeBlob(files.cutout_path, hooked);
    ctx.projectData.writeBlob(files.path, hooked);
    const label = String(args.label || promptText || (userNeg ? `Remove ${userNeg}` : "")).trim().slice(0, 48)
      || `Piece ${group.items.length + 1}`;
    const item = {
      id,
      group_id: group.id,
      label,
      prompt: promptText,
      negative: combinedNeg,
      made_with: madeWith, pixel_lora_file: genRes.pixel_lora_file || "",
      seed: genRes.seed ?? baseSeed,
      width: gridW,
      height: gridH,
      ...files,
      cutout_manual: false,
      source_concept_id: source.id,
      visible: true,
      order: group.items.length,
      changed_pixels: diff.changedPixels,
      raw_is_1x: true,
      post_cfg: postCfg,
      palette: palInfo.palette,
      created_at: nowStamp(),
      updated_at: nowStamp(),
    };
    saveErase(ctx, item, diff.eraseBlob);
    group.items.push(item);
    saveSpriteState(ctx, state);
    return { ok: true, interrupted: false, generated: [publicItem(group, item)], group_id: group.id };
  }

  const portrait = mode === "portraits";
  const scene = mode === "scenes";
  if (!portrait && !madeWith.prompt) {
    throw actionError(scene ? "Describe the scene to generate." : "Enter a prompt for the sprite.", "bad_request", { field: "prompt" });
  }
  const framing = FRAMING_PRESETS[group.settings.framing] ? group.settings.framing : "bust";
  const primary = source ? resizeRef(ctx, source.blob, 0.5, !!source.raw_is_1x) : null;
  const extra = scene && args.extra_ref_b64?.trim()
    ? resizeRef(ctx, decodeImageBase64(ctx, args.extra_ref_b64, "extra reference").blob) : null;
  const post = scene ? {
    ...postCfg, remove_bg: false, outline: "none",
    extra_colors: Number(args.extra_colors ?? settings.extra_colors ?? postCfg.extra_colors ?? 0),
  } : portrait ? postCfg : { ...postCfg, remove_bg: back.cutout };
  const created = [];
  let interrupted = false;
  const targets = portrait ? portraitTargets(group, args) : [null];
  const check = checkOnly || targets.length > 1;
  const reference = check && primary ? new Uint8Array(ctx.blobs.read(primary)) : null;
  const missing = [];
  for (const expr of targets) {
    const fullPrompt = buildPrompt({
      userPrompt: madeWith.prompt, basePrompt, auto: auto(back),
      framingTags: expr && FRAMING_PRESETS[framing].tags, exprTags: expr?.tags,
    });
    const recipe = {
      ...(expr && { expr: expr.id, tags: expr.tags, framing }),
      prompt: expr ? fullPrompt : madeWith.prompt, base_prompt: basePrompt, negative: madeWith.negative,
      made_with: {
        ...madeWith, width, height, loras, full_prompt: fullPrompt,
        adapter: (primary || extra) ? snaprefAdapter ?? null : null,
        pixel_decode: hasPixel && post.grid_mode === "div4" && Boolean(info.paths?.pixel_tae),
      },
      seed: baseSeed, source_concept_id: source?.id || null,
      transparent_mode: back.cutout ? "anima_rgba" : "solid_white",
      post_cfg: post, palette: palInfo.palette,
    };
    if (!check || !group.items.some(item => samePortrait(ctx, item, recipe, reference))) missing.push({ expr, recipe });
  }
  if (checkOnly) return { ready: !missing.length };
  if (!missing.length) return { ok: true, interrupted, generated: created, group_id: group.id };

  async function runLoop() {
    for (const [i, { expr, recipe }] of missing.entries()) {
      if (expr) ctx.progress(i / missing.length, expr.label);
      if (ctx.cancelled()) {
        interrupted = true;
        break;
      }
      const prefix = expr ? `prt_${slugify(expr.id, "expr", 24)}` : scene ? "scn" : "spr";
      const id = `${prefix}_${state.next_seq++}_${randHex(expr ? 3 : 4)}`;
      const stamp = nowStamp();
      const item = {
        id, group_id: group.id, ...recipe,
        ...(expr ? { label: expr.label } : {
          aspect, label: String(args.label || (scene && args.title) || "").trim().slice(0, 60)
            || `${scene ? "Scene" : "Sprite"} ${group.items.length + 1}`,
        }),
        ...itemFiles(id, !back.cutout),
        cutout_manual: false, edited_pixels: false, raw_is_1x: hasPixel,
        created_at: stamp, updated_at: stamp,
      };
      const drawn = await drawSprite(ctx, group, item, palInfo, primary, extra);
      if (!drawn) {
        interrupted = true;
        break;
      }
      // A source can itself be painted or have its outfit changed after this draw.
      for (const [key, ref] of Object.entries({ ref_path: primary, extra_ref_path: extra })) {
        if (!ref) continue;
        item[key] = `items/${id}_${key}.png`;
        ctx.projectData.writeBlob(item[key], ref);
      }
      ctx.projectData.writeBlob(item.path, drawn.image);
      if (drawn.cut) ctx.projectData.writeBlob(item.cutout_path, drawn.cut);
      [item.width, item.height] = imageSize(ctx, drawn.image);
      item.seed = drawn.seed;
      item.pixel_lora_file = drawn.pixel_lora_file;
      group.items.push(item);
      group.crowned[expr?.id || "_main"] ||= id;
      created.push(publicItem(group, item));
    }
  }

  if (portrait && ctx.gpu?.withTurn) await ctx.gpu.withTurn(runLoop);
  else await runLoop();
  saveSpriteState(ctx, state);
  return { ok: true, interrupted, generated: created, group_id: group.id };
}

function blobToBase64(ctx, blob) {
  if (!blob) return null;
  return bytesToBase64(ctx.blobs.read(blob));
}

function compositeSpriteByMask(ctx, baseBlob, genBlob, maskBlob) {
  const [gw, gh] = imageSize(ctx, genBlob);
  const { nd } = ctx;
  const run = () => {
    const base = nd.fromImage(fitNearest(ctx, baseBlob, gw, gh));
    const gen = nd.fromImage(genBlob);
    const m = nd.fromImage(fitNearest(ctx, maskBlob, gw, gh));
    const inMask = m.get(":, :, 0").gt(127)
      .or(m.get(":, :, 1").gt(127))
      .or(m.get(":, :, 2").gt(127))
      .and(m.get(":, :, 3").gt(127));
    const out = base.copy();
    out.set(inMask, gen.get(inMask));
    return out.toImage({ format: "png" });
  };
  return typeof nd.withTemporaryArrays === "function" ? nd.withTemporaryArrays(run) : run();
}

function mergeLayerPass(ctx, prevLayer, prevErase, diff, maskBlob, gridW, gridH) {
  let merged = diff.layerBlob;
  if (prevLayer) {
    const { nd } = ctx;
    const mergeFn = () => {
      const prev = nd.fromImage(fitNearest(ctx, prevLayer, gridW, gridH));
      const fresh = nd.fromImage(diff.layerBlob);
      const m = nd.fromImage(fitNearest(ctx, maskBlob, gridW, gridH));
      const inMask = m.get(":, :, 0").gt(127).or(m.get(":, :, 1").gt(127)).or(m.get(":, :, 2").gt(127));
      const out = prev.copy();
      out.set(inMask, fresh.get(inMask));
      return out.toImage({ format: "png" });
    };
    merged = typeof nd.withTemporaryArrays === "function" ? nd.withTemporaryArrays(mergeFn) : mergeFn();
  }
  let mergedErase = null;
  if (prevErase || diff.eraseBlob) {
    const { nd } = ctx;
    const mergeEraseFn = () => {
      const m = nd.fromImage(fitNearest(ctx, maskBlob, gridW, gridH));
      const inMask = m.get(":, :, 0").gt(127).or(m.get(":, :, 1").gt(127)).or(m.get(":, :, 2").gt(127));
      const freshAdd = nd.fromImage(diff.layerBlob);
      const freshOpaque = freshAdd.get(":, :, 3").gt(0);
      const outE = prevErase
        ? nd.fromImage(fitNearest(ctx, prevErase, gridW, gridH))
        : freshAdd.mul(0);
      if (diff.eraseBlob) {
        const freshE = nd.fromImage(fitNearest(ctx, diff.eraseBlob, gridW, gridH));
        outE.set(inMask, freshE.get(inMask));
      } else {
        outE.set(inMask, 0);
      }
      outE.set(freshOpaque, 0);
      const count = Number(outE.get(":, :, 3").gt(0).countNonzero());
      return count > 0 ? outE.toImage({ format: "png" }) : null;
    };
    mergedErase = typeof nd.withTemporaryArrays === "function" ? nd.withTemporaryArrays(mergeEraseFn) : mergeEraseFn();
  }
  return { merged, mergedErase };
}

async function runSpriteInpaintPass(ctx, args) {
  const state = loadSpriteState(ctx);
  const group = findGroup(state, args.group_id);
  const promptText = String(args.prompt || "").trim();
  // An outfit's pieces are all drawn on what its group says is there.
  const ownBasePrompt = args.base_prompt ?? (group.mode === "layers" ? group.settings.base_prompt : null);
  const hasCustomBase = ownBasePrompt != null;
  const userNeg = String(args.negative || "").trim();
  const maskDecoded = decodeImageBase64(ctx, args.mask_b64, "inpaint mask");
  const info = await resolveAnimaInfo(ctx);
  const { loras } = await resolveLoras(ctx, state, group, args, info);
  const hasPixel = drawsPixelArt(loras);
  const steps = Math.max(1, Math.round(Number(args.steps ?? group.settings.steps ?? 8)));
  const denoise = f32(clamp(args.denoise ?? 0.72, 0.1, 1.0));
  const seed = Number.isInteger(args.seed) && args.seed >= 0 ? args.seed : randomSeed();

  // --- Layers mode inpaint ---
  if (group.mode === "layers") {
    const base = await resolveGroupBase(ctx, state, group);
    if (!base) throw actionError("Pick a base concept or upload a base PNG first.", "bad_request");
    const gridW = base.width;
    const gridH = base.height;
    const targetItem = args.item_id ? group.items.find((it) => it.id === args.item_id) || null : null;
    const palInfo = await resolvePaletteInfo(ctx, args.palette ?? picturePalette(group, targetItem) ?? base.palette ?? null);

    const prevLayer = args.base_layer_b64?.trim()
      ? decodeImageBase64(ctx, args.base_layer_b64, "base_layer_b64").blob
      : (targetItem ? readBlob(ctx.projectData, targetItem.path) : null);
    const prevErase = args.base_erase_b64?.trim()
      ? decodeImageBase64(ctx, args.base_erase_b64, "base_erase_b64").blob
      : (args.base_erase_b64 === undefined && targetItem?.erase_path ? readBlob(ctx.projectData, targetItem.erase_path) : null);

    const visibleUnder = layerEntries(ctx, wornItems(group).filter((it) => it.id !== targetItem?.id));
    const activeEntry = prevLayer || prevErase
      ? (prevErase ? { add: prevLayer, erase: prevErase } : prevLayer)
      : null;
    const visibleWithActive = activeEntry ? [...visibleUnder, activeEntry] : visibleUnder;

    const stackUnder1x = compositeStack1x(ctx, base.blob, visibleUnder, gridW, gridH);
    const stackVisible1x = activeEntry ? compositeStack1x(ctx, base.blob, visibleWithActive, gridW, gridH) : stackUnder1x;

    const scale = Math.max(1, Math.min(4, Math.floor(1024 / Math.max(gridW, gridH, 1))));
    const genW = Math.max(64, Math.min(1024, Math.round((gridW * scale) / 64) * 64 || 512));
    const genH = Math.max(64, Math.min(1024, Math.round((gridH * scale) / 64) * 64 || 512));
    const initImg = fitNearest(ctx, stackVisible1x, genW, genH);
    const maskForGen = fitNearest(ctx, maskDecoded.blob, genW, genH);
    const back = backgroundOf(ctx, group, { base });
    const wantRgba = back.cutout;
    const fullPrompt = buildPrompt({
      userPrompt: promptText || (hasCustomBase ? "" : stripNegativeTags(base.subject_prompt || "", userNeg)),
      basePrompt: stripNegativeTags(ownBasePrompt ?? base.base_prompt, userNeg),
      auto: args.auto_tags ?? autoTags(back, state.kind, hasPixel),
    });
    const combinedNeg = joinNegatives(group.settings.negative, userNeg);
    const genRes = await ctx.call("anima.generate", {
      prompt: fullPrompt,
      negative: withAutoNegatives(combinedNeg, wantRgba, args.auto_negative),
      width: genW,
      height: genH,
      steps,
      cfg: f32(args.cfg ?? 1.0),
      seed,
      loras,
      init_image: toWhiteRgb(ctx, initImg),
      denoise,
      mask: maskForGen,
      alpha: wantRgba,
      pixel_decode: false,
      ...paletteArgs(palInfo, hasPixel, steps),
      stage: "sprite_inpaint",
    });
    if (genRes.interrupted || !genRes.image) return { interrupted: true, group };

    const genCut = wantRgba ? cutoutOf(ctx, genRes.image, genRes.used_alpha_tae === true) : null;
    const diff = extractDiffLayer1x(ctx, {
      generatedBlob: genRes.image,
      visibleStack1xBlob: stackUnder1x,
      maskBlob: maskDecoded.blob,
      gridW,
      gridH,
      paletteKw: palInfo.kw,
      postCfg: { ...group.settings.post_cfg, remove_bg: wantRgba },
      dilateRadius: 1,
      cutoutBlob: genCut,
    });
    const { merged, mergedErase } = (prevLayer || prevErase)
      ? mergeLayerPass(ctx, prevLayer, prevErase, diff, maskDecoded.blob, gridW, gridH)
      : { merged: diff.layerBlob, mergedErase: diff.eraseBlob || null };
    const hooked = await runSpritePostHook(ctx, {
      image: merged,
      raw: genRes.image,
      cutout: merged,
      mode: "layers",
      group_id: group.id,
      item_id: targetItem?.id || null,
      post_cfg: targetItem?.post_cfg || group.settings.post_cfg,
    });
    return {
      interrupted: false,
      mode: "layers",
      state,
      group,
      base,
      targetItem,
      palInfo,
      promptText,
      userNeg,
      combinedNeg,
      seed: genRes.seed ?? seed, pixel_lora_file: genRes.pixel_lora_file,
      gridW,
      gridH,
      rawBlob: genRes.image,
      layerBlob: hooked,
      eraseBlob: mergedErase,
      changedPixels: diff.changedPixels,
      erasedPixels: diff.erasedPixels || 0,
    };
  }

  // --- Non-layer mode inpaint (sprites / portraits / scenes) ---
  if (!args.item_id) throw actionError("Pick a sprite to inpaint first.", "bad_request", { field: "item_id" });
  const { item } = findItem(state, args.item_id);
  const currentBlob = args.base_image_b64?.trim()
    ? decodeImageBase64(ctx, args.base_image_b64, "base_image_b64").blob
    : readBlob(ctx.projectData, item.path);
  if (!currentBlob) throw actionError("The sprite image file is missing.", "not_found");
  const baseCutBlob = args.base_cutout_b64?.trim()
    ? decodeImageBase64(ctx, args.base_cutout_b64, "base_cutout_b64").blob
    : (item.cutout_path ? readBlob(ctx.projectData, item.cutout_path) : null);

  const [curW, curH] = imageSize(ctx, currentBlob);
  const scale = (item.post_cfg || group.settings.post_cfg)?.enabled !== false ? 4 : 1;
  const genW = Math.max(64, Math.min(1024, Math.round((curW * scale) / 64) * 64 || 512));
  const genH = Math.max(64, Math.min(1024, Math.round((curH * scale) / 64) * 64 || 512));
  const palInfo = await resolvePaletteInfo(ctx, args.palette ?? picturePalette(group, item) ?? null);
  const back = backgroundOf(ctx, group, { item });
  const wantRgba = back.cutout;
  let inheritedPrompt = stripNegativeTags(ownBasePrompt ?? item.prompt ?? "", userNeg);
  let inheritedBase = "";
  if (!hasCustomBase && !promptText && !inheritedPrompt) {
    const src = await resolveSource(ctx, state, item.source_concept_id || group.source_concept_id || null);
    if (src) {
      inheritedPrompt = stripNegativeTags(src.subject_prompt || "", userNeg);
      inheritedBase = stripNegativeTags(src.base_prompt, userNeg);
    }
  }
  const combinedNeg = joinNegatives(item.negative || group.settings.negative, userNeg);
  const effectiveUserPrompt = hasCustomBase
    ? [inheritedPrompt, promptText].filter(Boolean).join(", ")
    : (promptText || inheritedPrompt);
  const genRes = await ctx.call("anima.generate", {
    prompt: buildPrompt({
      userPrompt: effectiveUserPrompt,
      basePrompt: inheritedBase,
      auto: args.auto_tags ?? autoTags(back, state.kind, hasPixel),
    }),
    negative: withAutoNegatives(combinedNeg, wantRgba, args.auto_negative),
    width: genW,
    height: genH,
    steps,
    cfg: f32(args.cfg ?? 1.0),
    seed,
    loras,
    init_image: toWhiteRgb(ctx, fitNearest(ctx, currentBlob, genW, genH)),
    denoise,
    mask: fitNearest(ctx, maskDecoded.blob, genW, genH),
    alpha: wantRgba,
    pixel_decode: false,
    ...paletteArgs(palInfo, hasPixel, steps),
    stage: "sprite_inpaint",
  });
  if (genRes.interrupted || !genRes.image) return { interrupted: true, group };

  const compRaw = compositeSpriteByMask(ctx, currentBlob, genRes.image, maskDecoded.blob);
  const genCut = wantRgba ? cutoutOf(ctx, genRes.image, genRes.used_alpha_tae === true) : null;
  const cut = wantRgba && genCut
    ? preserveHiddenRgb(ctx, compRaw, compositeSpriteByMask(ctx, baseCutBlob || currentBlob, genCut, maskDecoded.blob))
    : genCut;
  const rendered = await renderSpritePixels(ctx, compRaw, cut, item.post_cfg || group.settings.post_cfg, palInfo, {
    mode: group.mode,
    transparentMode: item.transparent_mode,
    already1x: false,
    groupId: group.id,
    itemId: item.id,
  });
  // An inpaint pass keeps the sprite's size, even when the generation size was capped, and every pixel outside the mask.
  rendered.image = compositeSpriteByMask(ctx, currentBlob, fitNearest(ctx, rendered.image, curW, curH), maskDecoded.blob);
  const [nw, nh] = imageSize(ctx, rendered.image);
  return {
    interrupted: false,
    mode: group.mode,
    state,
    group,
    item,
    promptText,
    combinedNeg,
    seed: genRes.seed ?? seed, pixel_lora_file: genRes.pixel_lora_file,
    cutBlob: cut,
    imageBlob: rendered.image,
    width: nw,
    height: nh,
  };
}

// An outfit piece is drawn where it is worn, and only its own pixels change.
export async function restyleSpritePreview(ctx, args) {
  const { group_id, item_id, base_image_b64, base_layer_b64, base_erase_b64, mask_b64, palette: ownPalette, use_img2img, outline_tag, ...style } = args;
  const state = loadSpriteState(ctx);
  const { group, item } = findItem(state, item_id);
  const worn = group.mode === "layers";
  const source = worn ? await resolveGroupBase(ctx, state, group) : await resolveSource(ctx, state, item.source_concept_id || group.source_concept_id);
  if (mask_b64 != null && !mask_b64.trim()) throw actionError("Paint an area or choose Whole.", "bad_request", { field: "mask_b64" });
  if (!worn && !mask_b64 && !(use_img2img ?? (item.edited_pixels || base_image_b64))
      && canRedraw(ctx, item, await resolveAnimaInfo(ctx), source?.id === item.source_concept_id)) {
    const pal = await resolvePaletteInfo(ctx, style.palette_swap ?? ownPalette ?? item.palette);
    pal.palette = withPaletteFit(pal.palette, normalizeFit((item.made_with.palette ?? item.palette)?.fit));
    const drawn = await drawSprite(ctx, group, item, pal,
      readBlob(ctx.projectData, item.ref_path), readBlob(ctx.projectData, item.extra_ref_path), { ...style, outline_tag });
    if (!drawn) return { ok: true, interrupted: true, group_id };
    const [width, height] = imageSize(ctx, drawn.image);
    return {
      ok: true, interrupted: false, group_id, item_id, width, height, seed: drawn.seed, pixel_lora_file: drawn.pixel_lora_file, from_seed: true,
      image_b64: blobToBase64(ctx, drawn.image), cutout_b64: blobToBase64(ctx, drawn.cut),
      restore_b64: blobToBase64(ctx, revealRawRgb(ctx, drawn.image)),
    };
  }
  const drawnFrom = base_layer_b64 || base_image_b64;
  const own = drawnFrom ? decodeImageBase64(ctx, drawnFrom, "picture").blob : readBlob(ctx.projectData, item.path);
  if (!own) throw actionError("The sprite image file is missing.", "not_found");
  if (worn && !source) throw actionError("Pick a base concept or upload a base PNG first.", "bad_request");
  const [width, height] = imageSize(ctx, own);
  const { palette } = await resolvePaletteInfo(ctx, ownPalette ?? picturePalette(group, item) ?? source?.palette);
  const under = worn ? layerEntries(ctx, wornItems(group).filter((it) => it.id !== item.id)) : [];
  const erase = base_erase_b64 ? decodeImageBase64(ctx, base_erase_b64, "base_erase_b64").blob
    : base_erase_b64 === undefined && item.erase_path ? readBlob(ctx.projectData, item.erase_path) : null;
  const picture = worn ? compositeStack1x(ctx, source.blob, [...under, { add: own, erase }], width, height) : own;
  const area = mask_b64 ? decodeImageBase64(ctx, mask_b64, "mask").blob : null;
  const mask = worn ? drawnPixels(ctx, own, area) : area;
  const out = await ctx.call("concept.restyle_picture", {
    ...style,
    concept_id: source?.concept_id ?? null,
    image_b64: blobToBase64(ctx, picture),
    prompt: (worn ? [group.settings.base_prompt ?? source.subject_prompt, item.prompt] : [item.prompt || source?.subject_prompt]).filter(Boolean).join(", "),
    ...(isLimited(palette) && { palette }),
    ...(mask && { mask_b64: blobToBase64(ctx, mask) }),
  });
  if (out.interrupted) return { ok: true, interrupted: true, group_id };
  const result = { ok: true, interrupted: false, group_id, item_id, seed: out.seed, pixel_lora_file: out.pixel_lora_file, width, height };
  const drawn = decodeImageBase64(ctx, out.image_b64, "restyled picture").blob;
  if (worn) {
    return { ...result, layer_b64: blobToBase64(ctx, compositeSpriteByMask(ctx, own, drawn, mask)), erase_b64: blobToBase64(ctx, erase) };
  }
  return { ...result, image_b64: out.image_b64, restore_b64: out.restore_b64, cutout_b64: hasTransparency(ctx, drawn) ? out.image_b64 : null };
}

// A mask of the pixels a piece has, within `area` when there is one.
function drawnPixels(ctx, piece, area) {
  const [w, h] = imageSize(ctx, piece);
  const { nd } = ctx;
  const run = () => {
    let on = nd.fromImage(piece).get(":, :, 3").gt(0);
    if (area) on = on.and(nd.fromImage(fitNearest(ctx, area, w, h)).get(":, :, 0").gt(127));
    const mask = nd.fromImage(piece).mul(0);
    mask.set(on, 255);
    return mask.toImage({ format: "png" });
  };
  return typeof nd.withTemporaryArrays === "function" ? nd.withTemporaryArrays(run) : run();
}

// Read-only preview pass for Sprite / Layer inpainting (returns base64 PNGs without modifying project state).
export async function inpaintSpritePreview(ctx, args) {
  const pass = await runSpriteInpaintPass(ctx, args);
  if (pass.interrupted) return { ok: true, interrupted: true, group_id: pass.group?.id || args.group_id };
  if (pass.mode === "layers") {
    return {
      ok: true,
      interrupted: false,
      mode: "layers",
      group_id: pass.group.id,
      item_id: pass.targetItem?.id || null,
      ...(!pass.targetItem && { draft_id: `lay_${pass.group.id}_${randHex()}` }),
      seed: pass.seed, pixel_lora_file: pass.pixel_lora_file,
      width: pass.gridW,
      height: pass.gridH,
      layer_b64: blobToBase64(ctx, pass.layerBlob),
      erase_b64: pass.eraseBlob ? blobToBase64(ctx, pass.eraseBlob) : null,
      changed_pixels: pass.changedPixels,
      erased_pixels: pass.erasedPixels,
      negative: pass.combinedNeg,
    };
  }
  return {
    ok: true,
    interrupted: false,
    mode: pass.mode,
    group_id: pass.group.id,
    item_id: pass.item.id,
    seed: pass.seed, pixel_lora_file: pass.pixel_lora_file,
    width: pass.width,
    height: pass.height,
    restore_b64: blobToBase64(ctx, revealRawRgb(ctx, pass.imageBlob)),
    cutout_b64: pass.cutBlob ? blobToBase64(ctx, pass.cutBlob) : null,
    image_b64: blobToBase64(ctx, pass.imageBlob),
    negative: pass.combinedNeg,
  };
}

// Commit a previewed inpaint pass onto a sprite/layer in place (undoable) or save as a copy.
export async function inpaintSpriteApply(ctx, args) {
  const state = loadSpriteState(ctx);
  const group = findGroup(state, args.group_id);
  const promptText = String(args.prompt || "").trim();
  const combinedNeg = String(args.negative || "").trim();
  const asCopy = args.as_copy === true;

  if (group.mode === "layers") {
    const base = await resolveGroupBase(ctx, state, group);
    if (!base) throw actionError("Pick a base concept or upload a base PNG first.", "bad_request");
    if (!args.layer_b64?.trim()) throw actionError("Missing layer_b64 payload.", "bad_request", { field: "layer_b64" });
    const layerBlob = decodeImageBase64(ctx, args.layer_b64, "layer_b64").blob;
    const eraseBlob = args.erase_b64?.trim() ? decodeImageBase64(ctx, args.erase_b64, "erase_b64").blob : null;
    const targetItem = !asCopy && args.item_id ? group.items.find((it) => it.id === args.item_id) || null : null;

    if (targetItem) {
      ctx.projectData.writeBlob(targetItem.path, layerBlob);
      if (targetItem.cutout_path) ctx.projectData.writeBlob(targetItem.cutout_path, layerBlob);
      saveErase(ctx, targetItem, eraseBlob);
      if (args.palette) targetItem.palette = await resolveRef(ctx, args.palette);
      if (promptText) targetItem.prompt = promptText;
      if (combinedNeg) targetItem.negative = combinedNeg;
      if (Number.isInteger(args.seed)) targetItem.seed = args.seed;
      if (args.pixel_lora_file != null) targetItem.pixel_lora_file = args.pixel_lora_file;
      targetItem.updated_at = nowStamp();
      saveSpriteState(ctx, state);
      return { ok: true, interrupted: false, item: publicItem(group, targetItem), group_id: group.id };
    }

    const palInfo = await resolvePaletteInfo(ctx, args.palette ?? group.settings.palette ?? base.palette ?? null);
    // Paint and Cut Out in the same Apply address the piece created here.
    const seq = state.next_seq++;
    const id = args.draft_id || `lay_${seq}_${randHex(4)}`;
    if (!ITEM_ID_RE.test(id) || state.groups.some((g) => g.items.some((it) => it.id === id))) {
      throw actionError("Invalid outfit piece ID.", "bad_request");
    }
    const files = itemFiles(id, false);
    ctx.projectData.writeBlob(files.cutout_path, layerBlob);
    ctx.projectData.writeBlob(files.path, layerBlob);
    const item = {
      id,
      group_id: group.id,
      label: String(args.label || promptText || "").trim().slice(0, 48) || `Piece ${group.items.length + 1}`,
      prompt: promptText,
      negative: combinedNeg || group.settings.negative,
      seed: Number.isInteger(args.seed) ? args.seed : randomSeed(),
      pixel_lora_file: args.pixel_lora_file,
      width: base.width,
      height: base.height,
      ...files,
      cutout_manual: false,
      source_concept_id: base.id,
      visible: true,
      order: group.items.length,
      changed_pixels: Number(args.changed_pixels) || 0,
      raw_is_1x: true,
      post_cfg: group.settings.post_cfg,
      palette: palInfo.palette,
      created_at: nowStamp(),
      updated_at: nowStamp(),
    };
    saveErase(ctx, item, eraseBlob);
    group.items.push(item);
    saveSpriteState(ctx, state);
    return { ok: true, interrupted: false, item: publicItem(group, item), group_id: group.id };
  }

  // Non-layer apply (in place or as copy)
  if (!args.item_id) throw actionError("Pick a sprite to apply inpaint to.", "bad_request", { field: "item_id" });
  const { item: srcItem } = findItem(state, args.item_id);
  if (!args.image_b64?.trim()) throw actionError("Missing image_b64 payload.", "bad_request", { field: "image_b64" });
  const imageBlob = decodeImageBase64(ctx, args.image_b64, "image_b64").blob;
  const cutBlob = args.cutout_b64?.trim() ? decodeImageBase64(ctx, args.cutout_b64, "cutout_b64").blob : null;
  const [nw, nh] = imageSize(ctx, imageBlob);
  const edits = args.from_seed
    ? { edited_pixels: false, cutout_manual: false, raw_is_1x: srcItem.post_cfg.enabled }
    : { edited_pixels: true };
  if (args.pixel_lora_file != null) edits.pixel_lora_file = args.pixel_lora_file;

  if (asCopy) {
    const id = `spr_${state.next_seq++}_${randHex(4)}`;
    const files = itemFiles(id, false);
    ctx.projectData.writeBlob(files.path, imageBlob);
    if (cutBlob) {
      ctx.projectData.writeBlob(files.cutout_path, cutBlob);
    }
    const copy = {
      ...srcItem,
      ...(args.palette && { palette: await resolveRef(ctx, args.palette) }),
      id,
      label: String(args.label || `${srcItem.label || "Sprite"} (copy)`).trim().slice(0, 48),
      ...files,
      width: nw,
      height: nh,
      ...edits,
      ...(promptText ? { prompt: promptText } : {}),
      ...(combinedNeg ? { negative: combinedNeg } : {}),
      created_at: nowStamp(),
      updated_at: nowStamp(),
    };
    group.items.push(copy);
    saveSpriteState(ctx, state);
    return { ok: true, interrupted: false, item: publicItem(group, copy), group_id: group.id };
  }

  if (cutBlob && srcItem.cutout_path) {
    ctx.projectData.writeBlob(srcItem.cutout_path, cutBlob);
  }
  ctx.projectData.writeBlob(srcItem.path, imageBlob);
  if (args.palette) srcItem.palette = await resolveRef(ctx, args.palette);
  srcItem.width = nw;
  srcItem.height = nh;
  Object.assign(srcItem, edits);
  if (promptText) srcItem.prompt = promptText;
  if (combinedNeg) srcItem.negative = combinedNeg;
  srcItem.updated_at = nowStamp();
  saveSpriteState(ctx, state);
  return { ok: true, interrupted: false, item: publicItem(group, srcItem), group_id: group.id };
}

// Masked inpainting on any sprite item, OR on a `layers` stack (writing crisp 1x diff back to active layer).
export async function inpaintSprite(ctx, args) {
  const pass = await runSpriteInpaintPass(ctx, args);
  if (pass.interrupted) return { ok: true, interrupted: true, group_id: pass.group?.id || args.group_id };
  if (pass.mode === "layers") {
    const { state, group, base, targetItem, palInfo, promptText, userNeg, combinedNeg, seed, gridW, gridH, layerBlob, eraseBlob, changedPixels } = pass;
    if (targetItem) {
      ctx.projectData.writeBlob(targetItem.path, layerBlob);
      if (targetItem.cutout_path) ctx.projectData.writeBlob(targetItem.cutout_path, layerBlob);
      saveErase(ctx, targetItem, eraseBlob);
      if (promptText) targetItem.prompt = promptText;
      targetItem.negative = combinedNeg;
      targetItem.seed = seed;
      targetItem.pixel_lora_file = pass.pixel_lora_file;
      targetItem.updated_at = nowStamp();
      saveSpriteState(ctx, state);
      return { ok: true, interrupted: false, item: publicItem(group, targetItem), group_id: group.id };
    }
    const id = `lay_${state.next_seq++}_${randHex(4)}`;
    const files = itemFiles(id, false);
    ctx.projectData.writeBlob(files.cutout_path, layerBlob);
    ctx.projectData.writeBlob(files.path, layerBlob);
    const item = {
      id,
      group_id: group.id,
      label: String(args.label || promptText || (userNeg ? `Remove ${userNeg}` : "")).trim().slice(0, 48)
        || `Piece ${group.items.length + 1}`,
      prompt: promptText,
      negative: combinedNeg,
      seed,
      pixel_lora_file: pass.pixel_lora_file,
      width: gridW,
      height: gridH,
      ...files,
      cutout_manual: false,
      source_concept_id: base.id,
      visible: true,
      order: group.items.length,
      changed_pixels: changedPixels,
      raw_is_1x: true,
      post_cfg: group.settings.post_cfg,
      palette: palInfo.palette,
      created_at: nowStamp(),
      updated_at: nowStamp(),
    };
    saveErase(ctx, item, eraseBlob);
    group.items.push(item);
    saveSpriteState(ctx, state);
    return { ok: true, interrupted: false, item: publicItem(group, item), group_id: group.id };
  }

  const { state, group, item, cutBlob, imageBlob, width, height } = pass;
  if (cutBlob && item.cutout_path) {
    ctx.projectData.writeBlob(item.cutout_path, cutBlob);
  }
  ctx.projectData.writeBlob(item.path, imageBlob);
  item.width = width;
  item.height = height;
  item.edited_pixels = true;
  item.pixel_lora_file = pass.pixel_lora_file;
  item.updated_at = nowStamp();
  saveSpriteState(ctx, state);
  return { ok: true, interrupted: false, item: publicItem(group, item), group_id: group.id };
}

// Pending edits coordinator target (`ps.pending.add`): applies Paint, Cutout erase/restore, an outline and/or
// pixel post-cfg.
export async function applySpriteEdits(ctx, args) {
  const state = loadSpriteState(ctx);
  const { group, item } = findItem(state, args.item_id);

  // In layers mode, Paint and Cutout edits modify ONLY the active layer (never touching the base underneath).
  if (group.mode === "layers") {
    if (args.outline) throw actionError("An outfit piece can't have an outline of its own.", "bad_request", { field: "outline" });
    const cur = readBlob(ctx.projectData, item.path);
    if (!cur) throw actionError("Layer image is missing.", "not_found");
    const [lw, lh] = imageSize(ctx, cur);
    if ("erase_b64" in args) {
      const mask = args.erase_b64 ? decodeImageBase64(ctx, args.erase_b64, "erase_b64").blob : null;
      saveErase(ctx, item, mask);
    }
    let nextBlob = cur;
    if (args.paint_b64) {
      const painted = decodeImageBase64(ctx, args.paint_b64, "painted layer").blob;
      nextBlob = lw > 0 && lh > 0 ? fitNearest(ctx, painted, lw, lh) : painted;
      item.raw_is_1x = true;
    }
    if (args.cutout_b64) {
      const edited = decodeImageBase64(ctx, args.cutout_b64, "cutout").blob;
      nextBlob = applyLayerCutout(ctx, nextBlob, edited);
      item.cutout_manual = true;
    }
    if (nextBlob !== cur) {
      const hooked = preserveHiddenRgb(ctx, cur, await runSpritePostHook(ctx, {
        image: nextBlob,
        raw: nextBlob,
        cutout: nextBlob,
        mode: "layers",
        group_id: group.id,
        item_id: item.id,
        post_cfg: item.post_cfg,
      }));
      ctx.projectData.writeBlob(item.path, hooked);
      if (item.cutout_path) ctx.projectData.writeBlob(item.cutout_path, hooked);
      const [nw, nh] = imageSize(ctx, hooked);
      item.width = nw;
      item.height = nh;
    }
    item.updated_at = nowStamp();
    saveSpriteState(ctx, state);
    return { ok: true, item: publicItem(group, item), group_id: group.id };
  }

  if (args.paint_b64 || args.cutout_b64 || args.outline) item.edited_pixels = true;
  // Edits of the picture's own pixels: the painted ones, with the outline around them. The colors under
  // transparent pixels stay.
  const prevImg = readBlob(ctx.projectData, item.path);
  if (!prevImg) throw actionError("Sprite image is missing.", "not_found");
  if (!isObj(args.post_cfg) && !args.cutout_b64) {
    let painted = args.paint_b64 ? preserveHiddenRgb(ctx, prevImg, decodeImageBase64(ctx, args.paint_b64, "painted sprite").blob) : prevImg;
    if (args.outline) painted = outlinePicture(ctx, painted, args.outline);
    const solid = group.mode === "scenes";
    const cut = !solid && hasTransparency(ctx, painted) ? painted : null;
    const hooked = preserveHiddenRgb(ctx, painted, await runSpritePostHook(ctx, {
      image: painted,
      raw: painted,
      cutout: cut,
      mode: group.mode,
      group_id: group.id,
      item_id: item.id,
      post_cfg: item.post_cfg,
    }));
    if (cut) {
      if (!item.cutout_path) item.cutout_path = `items/${item.id}_cutout.png`;
      ctx.projectData.writeBlob(item.cutout_path, cut);
      item.cutout_manual = true;
    }
    ctx.projectData.writeBlob(item.path, hooked);
    const [nw, nh] = imageSize(ctx, hooked);
    item.width = nw;
    item.height = nh;
    item.raw_is_1x = true;
    item.updated_at = nowStamp();
    saveSpriteState(ctx, state);
    return { ok: true, item: publicItem(group, item), group_id: group.id };
  }

  let baseImg = prevImg;
  if (args.paint_b64) {
    baseImg = preserveHiddenRgb(ctx, prevImg, decodeImageBase64(ctx, args.paint_b64, "painted sprite").blob);
    item.raw_is_1x = true;
  }
  // An outline it was drawn with is in its pixels already.
  const nextPost = { ...item.post_cfg, outline: "none", ...args.post_cfg };
  const palInfo = await resolvePaletteInfo(ctx, item.palette ?? group.settings.palette ?? null);
  let cut = null;
  if (args.cutout_b64) {
    const edited = decodeImageBase64(ctx, args.cutout_b64, "cutout").blob;
    const [rw, rh] = imageSize(ctx, baseImg);
    cut = preserveHiddenRgb(ctx, baseImg, fitNearest(ctx, edited, rw, rh));
    item.cutout_manual = true;
    if (!item.cutout_path) item.cutout_path = `items/${item.id}_cutout.png`;
    ctx.projectData.writeBlob(item.cutout_path, cut);
  } else if (args.paint_b64 && group.mode !== "scenes" && hasTransparency(ctx, baseImg)) {
    cut = baseImg;
    item.cutout_manual = true;
    if (!item.cutout_path) item.cutout_path = `items/${item.id}_cutout.png`;
    ctx.projectData.writeBlob(item.cutout_path, cut);
  } else if (item.cutout_path) {
    cut = readBlob(ctx.projectData, item.cutout_path);
  }

  const rendered = await renderSpritePixels(ctx, baseImg, cut, nextPost, palInfo, {
    mode: group.mode,
    transparentMode: item.transparent_mode,
    already1x: true,
    manualCutout: !!item.cutout_manual,
    groupId: group.id,
    itemId: item.id,
  });
  ctx.projectData.writeBlob(item.path, preserveHiddenRgb(ctx, baseImg, rendered.image));
  const [nw, nh] = imageSize(ctx, rendered.image);
  item.width = nw;
  item.height = nh;
  item.post_cfg = nextPost;
  item.palette = palInfo.palette;
  item.updated_at = nowStamp();
  saveSpriteState(ctx, state);
  return { ok: true, item: publicItem(group, item), group_id: group.id };
}

// Public cross-plugin handoff (`sprite.add`): portraits and scenes.
export async function addExternalSprite(ctx, args) {
  const state = loadSpriteState(ctx);
  const mode = ["sprites", "portraits", "layers", "scenes"].includes(args.mode) ? args.mode : "sprites";
  let group = args.group_id
    ? state.groups.find((g) => g.id === args.group_id) || null
    : state.groups.find((g) => g.mode === mode) || null;

  if (!group) {
    group = firstGroup(mode);
    state.groups.push(group);
  }

  let imageBlob = isBlobHandle(args.image) ? args.image : null;
  if (!imageBlob && typeof args.image_b64 === "string" && args.image_b64.trim()) {
    imageBlob = decodeImageBase64(ctx, args.image_b64, "image").blob;
  }
  if (!imageBlob) {
    throw actionError("Give an image blob handle or image_b64 PNG.", "bad_request", { field: "image" });
  }

  const cutoutBlob = isBlobHandle(args.cutout_image) ? args.cutout_image : null;
  const solid = mode === "scenes";
  const prefix = mode === "portraits" ? "prt" : mode === "scenes" ? "scn" : mode === "layers" ? "lay" : "spr";
  const id = `${prefix}_${state.next_seq++}_${randHex(4)}`;
  const files = itemFiles(id, solid);
  ctx.projectData.writeBlob(files.path, imageBlob);
  if (!solid && cutoutBlob) {
    ctx.projectData.writeBlob(files.cutout_path, cutoutBlob);
  }
  const [width, height] = imageSize(ctx, imageBlob);
  const expr = mode === "portraits" ? slugify(args.expr_id || args.label || "neutral", "neutral", 40) : null;
  const label = String(args.label || args.title || (expr ? expr[0].toUpperCase() + expr.slice(1) : `Sprite ${group.items.length + 1}`))
    .trim()
    .slice(0, 80);

  const item = {
    id,
    group_id: group.id,
    label,
    prompt: String(args.prompt || "").trim().slice(0, 400),
    negative: "",
    seed: args.seed ?? -1,
    edited_pixels: false,
    width,
    height,
    ...(expr ? { expr, tags: String(args.tags || ""), framing: String(args.framing || "bust") } : {}),
    ...files,
    cutout_manual: false,
    source_concept_id: args.source_concept_id || null,
    transparent_mode: solid ? "solid_white" : "anima_rgba",
    ...(mode === "layers" ? { visible: true, order: group.items.length } : {}),
    raw_is_1x: args.already_1x === true, pixel_lora_file: args.pixel_lora_file,
    post_cfg: defaultPostCfg(mode),
    palette: { source: "none" },
    created_at: nowStamp(),
    updated_at: nowStamp(),
  };

  group.items.push(item);
  const crownKey = mode === "portraits" ? expr : "_main";
  if (crownKey && !group.crowned[crownKey]) group.crowned[crownKey] = id;
  saveSpriteState(ctx, state);

  return {
    ok: true,
    id,
    scene_id: id,
    group_id: group.id,
    item: publicItem(group, item),
  };
}

// Collect crowned sprites, portraits, scenes, and paper-doll layers for ZIP / `export.files` hook.
export async function collectExportFiles(ctx, groupId = null) {
  const state = loadSpriteState(ctx);
  const groups = groupId ? state.groups.filter((g) => g.id === groupId) : state.groups;
  const entries = {};
  const folders = new Set();
  for (const g of groups) {
    const slug = slugify(g.name || g.id, g.mode, 32);
    let gSlug = slug;
    for (let n = 2; folders.has(gSlug); n++) gSlug = `${slug}_${n}`;
    folders.add(gSlug);
    if (g.mode === "portraits") {
      const byExpr = new Map();
      for (const it of g.items) {
        const key = it.expr || it.id;
        if (!byExpr.has(key) || g.crowned?.[key] === it.id) byExpr.set(key, it);
      }
      for (const [expr, it] of byExpr) {
        const blob = readBlob(ctx.projectData, it.path);
        if (blob) entries[`sprites/${gSlug}/${slugify(expr, "portrait", 32)}.png`] = blob;
      }
    } else if (g.mode === "layers") {
      const base = await resolveGroupBase(ctx, state, g);
      const pieces = [];
      if (base?.blob) entries[`sprites/${gSlug}/00_base.png`] = base.blob;
      g.items.forEach((it, idx) => {
        const blob = readBlob(ctx.projectData, it.path);
        if (!blob) return;
        const num = String(idx + 1).padStart(2, "0");
        const file = `${num}_${slugify(it.label || it.id, "layer", 32)}.png`;
        const erase = it.erase_path && readBlob(ctx.projectData, it.erase_path);
        const mask = erase ? `masks/${file}` : null;
        entries[`sprites/${gSlug}/${file}`] = blob;
        if (mask) entries[`sprites/${gSlug}/${mask}`] = erase;
        pieces.push({ file, visible: it.visible !== false, mask });
      });
      if (pieces.length) {
        const manifest = { pieces, outline: g.settings.outline || null };
        entries[`sprites/${gSlug}/manifest.json`] = ctx.blobs.create(new TextEncoder().encode(JSON.stringify(manifest)));
      }
      if (base?.blob && (wornItems(g).length || g.settings.outline)) entries[`sprites/${gSlug}/composite.png`] = outfitPicture(ctx, g, base);
    } else {
      const used = new Set();
      for (const it of g.items) {
        const blob = readBlob(ctx.projectData, it.path);
        if (!blob) continue;
        let name = slugify(it.label || it.id, "sprite", 36);
        while (used.has(name)) name += `_${it.id.slice(-3)}`;
        used.add(name);
        entries[`sprites/${gSlug}/${name}.png`] = blob;
      }
    }
  }
  return entries;
}
