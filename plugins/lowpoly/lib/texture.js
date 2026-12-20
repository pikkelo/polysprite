// Multi-view paint, bake, atlas processing and UV layout.

import { guardSideViews } from "./view_colors.js";
import { applyPaintLayer } from "./paint_layers.js";
import { readTextureAtlas, patchTextureAtlas } from "./texture_atlas.js";
import { transferBakeMask } from "./bake_mask.js";
import { carryRemoved } from "./removed_layer.js";
import { preparePaintSilhouette, renderPixelGrid } from "../shared-2d/pixel_grid.js";
import { prepareRefineView, compositeRefineView } from "./refine_views.js";
import { prepare3dReference } from "./reference.js";
import { carryWiggle, carryWiggleFrom } from "./wiggle.js";
import { bestVariantMeshFile, blobFromInput, clamp, getVariantMeta, hasMvLayouts, heuristic, invalidateArtifacts, meshAssetUrl, nonmetallicAtlas, patchVariantMeta, projectKind, qualityPreset, randomSeed, readBestMeshBlob, readProjectData, resolveVariant, workerPolicy, writeArtifact } from "./common.js";
import { actionError, isBlobHandle } from "../shared-2d/common.js";
import { paintSourceArg, resolvePaintSource } from "./pipeline.js";
import { NO_CONCEPT_MSG, readConceptSafe } from "../shared-2d/concept_bridge.js";
import { PIXEL_ART_LORA, normalizeTexCfg, validateBakeCfg } from "../shared-2d/presets.js";
import { isInternalPixelLora, promptForView } from "../shared-2d/prompts.js";
import { base64, decodeBase64, fit as fitImage } from "../shared-2d/images_2d.js";
import * as anima from "../shared-2d/generate2d.js";
import * as palette from "../shared-2d/palette.js";
import { chartKernelArgs, collectCharts, laidOut, lpOptions, paintLayerTexels, rebuildRig, saveMeshEdits } from "./mesh.js";
import { rebakeProp } from "./prop_parts.js";
import { prepareRigRebuild, meshUrl, rigVariant } from "./rig_files.js";
import { buildStampActions, loadStamps, markTexelApplied } from "./stamps.js";

const NO_MESH = "No low-poly mesh loaded.";
const NO_VIEWS = "No painted views yet — run 3 Texture › Generate first.";
const NO_BAKE = "No baked model yet — run 3 Texture › Generate first.";
const NO_LP = "Build the low-poly mesh first (2 Mesh).";
const WOULD_LOSE = "This outfit's texture has no cached bake views or raw bake to carry onto the new layout, " +
  "so Apply texture density would lose it. Re-texture the outfit first (3 Texture); nothing was changed.";
const MV_CHARACTER_PROMPT = "solo, full body, single character, clean flat studio lighting, plain grey background";
const MV_PROP_PROMPT = "single 3d object";
const MV_LIGHTING = "clean flat studio lighting, plain grey background";
const MV_LAYOUT_RES = 1024;
export const PAINT_RESOLUTIONS = [512, 768, 1024];
const CANONICAL_WEIGHTS = [1.0, 0.20, 0.70, 0.20, 0.08, 0.08];
const SNAP_CFG = { enabled: true, remove_bg: false, grid_mode: "none", outline: "none",
  dither: "none", palette_mode: "none" };
const VARIANT_ARG = { type: "string" };
const REFINE_DEFAULTS = { denoise: 0.22, control_strength: 0.22, cn_type: "depth", use_depth: true, steps: 8, cfg: 1.0,
  seed: -1, front_only: false, edge_hold: true };

function hiddenAreaMask(ctx, variant, options) {
  const hit = readBestMeshBlob(ctx, variant, ["textured", "rigged"]);
  if (!hit) throw actionError("Texture the model first (3 Texture) to find its hidden areas.", "not_found");
  const files = ctx.variantData(variant);
  const seen = files.exists("bake_seen.png") ? files.readBlob("bake_seen.png") : null;
  const result = ctx.kernels.mesh_hidden_mask({ ...options, mesh: hit.blob, seen });
  if (result.estimate) files.writeBlob("bake_seen.png", result.estimate);
  return result;
}

export const TEXTURE_ROUTES = {
  "GET /mesh/bake-seen": {
    effect: "project", undo: "keep", asset: "project",
    run(ctx, req) {
      const query = req.queryParams;
      const args = { w: 0, h: 0, estimate: true, mirrored: false };
      for (const [key, values] of Object.entries(query)) {
        const value = values.at(-1);
        if (key === "variant" || key === "t") continue;
        if (key === "w" || key === "h") {
          if (!/^[0-9]+$/.test(value) || Number(value) >= 2 ** 32) {
            throw actionError(`${key} is a whole number of pixels.`, "bad_request", { field: key });
          }
          args[key] = Number(value);
        } else if (key === "estimate" || key === "mirrored") {
          if (value !== "true" && value !== "false") {
            throw actionError(`${key} is true or false.`, "bad_request", { field: key });
          }
          args[key] = value === "true";
        } else {
          throw actionError(`Unknown field: ${key}. This takes: variant, w, h, estimate, mirrored.`, "bad_request", { unknown: [key] });
        }
      }
      const vid = resolveVariant(ctx, query.variant?.at(-1));
      const result = hiddenAreaMask(ctx, vid, args);
      return { status: 200, content_type: "image/png", body: ctx.blobs.read(result.mask), headers: {
        "cache-control": "no-store, no-cache, must-revalidate, max-age=0", pragma: "no-cache", expires: "0",
        "x-bake-seen-source": result.source, "x-bake-unseen-texels": String(result.count),
        "access-control-expose-headers": "X-Bake-Seen-Source, X-Bake-Unseen-Texels",
      } };
    },
  },
};

export function defaultBakeCfg() {
  return {
    symfill: true,
    paint_lowpoly: true,
    paint_pixel_lora: false,
    paint_lora_file: "",
    paint_lora_strength: 1.0,
    strict_palette: false,
  };
}

export function defaultRefineCfg(info) {
  return {
    enabled: false, prompt: "", negative: "", lora_file: info?.default_lora || "",
    lora_strength: 1,
    ...REFINE_DEFAULTS,
  };
}

function bakeSettings(ctx, patch) {
  return { ...defaultBakeCfg(), ...readProjectData(ctx).bake_cfg, ...validateBakeCfg(patch) };
}

export function mvPropSubject(text) {
  const first = text.trim().toLowerCase().split(/[.;:\n!?]/, 1)[0];
  const parts = [];
  let left = 8;
  for (const part of first.split(",", 3)) {
    let words = part.trim().split(/\s+/).filter(Boolean);
    if (!parts.length && ["a", "an", "the"].includes(words[0])) words.shift();
    words = words.slice(0, left);
    left -= words.length;
    if (words.length) parts.push(words.join(" "));
    if (!left) break;
  }
  return parts.join(", ") || null;
}

function mvPrompt(ctx, custom, meta = null) {
  const isGarment = Boolean(meta && meta.outfit_kind === "garment");
  let prompt = MV_CHARACTER_PROMPT;
  if (isGarment) {
    const desc = typeof meta.outfit_prompt === "string" ? meta.outfit_prompt.trim() : "";
    prompt = [MV_PROP_PROMPT, desc, MV_LIGHTING].filter(Boolean).join(", ");
  } else if (projectKind(ctx) === "prop") {
    const tags = readProjectData(ctx).character?.appearance_tags;
    const subject = typeof tags === "string" ? mvPropSubject(tags) : null;
    prompt = [MV_PROP_PROMPT, subject, MV_LIGHTING].filter(Boolean).join(", ");
  }
  return custom?.trim() ? `${prompt}, ${custom.trim()}` : prompt;
}

const png = (blob) => ({ $blob_file: blob, ext: ".png" });
const outViews = (n) => Array.from({ length: n }, (_, i) => ({ $out_file: { ext: ".png", key: `view_${i}` } }));

// The views are painted from the picture the mesh was made from, so the two line up.
async function paintSourceImage(ctx, choice, vid) {
  const files = ctx.variantData(vid);
  const tpose = files.exists("tpose.png");
  let concept;
  if (!tpose || choice === "concept") {
    const id = getVariantMeta(ctx, vid).source_concept_id;
    concept = await readConceptSafe(ctx, id);
    if (!concept && id) concept = await readConceptSafe(ctx);
  }
  const upload = ctx.projectData.exists("custom_ref.png");
  const mode = resolvePaintSource(choice, tpose, concept?.image || upload);
  if (mode === "tpose") return { mode, ref: files.readBlob("tpose.png"), usingConcept: false };
  if (!mode) throw actionError(NO_CONCEPT_MSG);
  const ref = concept?.image ?? ctx.projectData.readBlob("custom_ref.png");
  return { mode, ref, cutout: concept?.cutout, usingConcept: true };
}

function prescaleReference(ctx, { cutout: ref, onWhite }, { isGarment = false } = {}) {
  if (isGarment) {
    try {
      return onWhite({ min_side: 768, border_ratio: 0.15 });
    } catch (_) {
      // fall back to prescale if ref cannot be cropped
    }
  }
  const { width, height } = ctx.kernels.image_info({ image: ref });
  if (width * height >= 512 * 512) return ref;
  const scale = Math.sqrt((512 * 512) / (width * height));
  const w = Math.max(Math.round(width * scale / 16) * 16, 64);
  const h = Math.max(Math.round(height * scale / 16) * 16, 64);
  return ctx.kernels.image_resize({ image: ref, width: w, height: h, filter: "nearest" }).blob;
}

export async function buildMvPaintArgs(ctx, { layout, ref, cfg, quality, res, steps, seed, prompt, paintPalette, pixelLora }) {
  const info = await anima.animaInfo(ctx);
  const pairs = pixelLora ? [[PIXEL_ART_LORA, 1.0]] : [];
  const file = typeof cfg.paint_lora_file === "string" ? cfg.paint_lora_file.trim() : "";
  const strength = Math.fround(typeof cfg.paint_lora_strength === "number" ? cfg.paint_lora_strength : 1.0);
  if (file && strength !== 0) {
    const at = pairs.findIndex(([name]) => name.toLowerCase() === file.toLowerCase());
    if (at < 0) pairs.push([file, strength]);
    else pairs[at] = [file, strength];
  }
  const papify = palette.papifyPayload(paintPalette, { blockSize: 1, blendGamma: 0.85, steps, usePotts: true });
  if (papify && steps >= 4) {
    papify.project_steps = [steps - 3, steps - 2];
  }
  const n = Math.min(6, layout.pos_blobs.length);
  const hasInstalledLora = pairs.some(([name]) => {
    const low = name.toLowerCase();
    return low === PIXEL_ART_LORA ? Boolean(info.default_lora)
      : (info.choices?.loras || []).some((rel) => rel.toLowerCase() === low);
  });
  return {
    prompt: hasInstalledLora ? anima.autoPromptTags(ctx, prompt, pairs, false, {}, info.style_loras) : prompt,
    res: res <= 512 ? 512 : res >= 1024 ? 1024 : 768, steps, seed,
    cfg: papify || res >= 1024 ? 1.0 : quality.mv_cfg, cfg_steps: papify ? 0 : quality.mv_cfg_steps,
    scheduler: quality.mv_scheduler, bg_ring: quality.mv_bg_ring,
    loras: pairs, out_res: MV_LAYOUT_RES, ref_image: ref,
    pos_images: layout.pos_blobs.slice(0, n), nrm_images: layout.nrm_blobs.slice(0, n),
    ...(papify && { papify }),
  };
}

export async function buildHunyuanPaintPayload(ctx, { layout, ref, res, steps, seed, cameras }) {
  const model = (await ctx.call("hunyuan3d.models", {})).hy3d_paint;
  if (!model.installed) {
    throw actionError("Model not found: hy3d_paint");
  }
  const prepared = prepare3dReference(ctx, ref).onWhite({ min_side: 1024, border_ratio: 0.15 });
  const reference = preparePaintSilhouette(ctx, prepared);
  const camera = ctx.kernels.mesh_camera_info({ cameras });
  return {
    model_dir: model.token, res, steps, guidance_scale: 1.0, seed, low_vram: Boolean(workerPolicy(ctx).low_vram),
    preview_tae_path: model.preview_tae_path || "",
    ref_image_path: png(reference), normal_paths: layout.nrm_blobs.map(png), position_paths: layout.pos_blobs.map(png),
    camera_info_gen: camera.camera_info, out_paths: outViews(cameras.length),
  };
}

export function textureCfg(ctx, raw, strict = false) {
  return normalizeTexCfg(raw, { strict, normalizePaletteFn: palette.normalize,
    normalizeShadingFn(recipe) {
      const { ramps, global } = ctx.kernels.palette_normalize_recipe({ recipe });
      return { ramps: ramps.map(({ key, levels, target }) => ({
        key, levels, target: target && target.id !== "model" ? { id: target.id || "", key: target.key } : null,
      })), global: { brightness: global.brightness, contrast: global.contrast } };
    },
  });
}

function snapPalette(ctx, image, pal) {
  const { colors, anchors } = palette.rows(pal);
  if (!colors.length) return image;
  return renderPixelGrid(ctx, image, null, SNAP_CFG, { already1x: true, kw: { palette: colors, anchors } });
}

let _swapPreviewCache = null;

function clearSwapPreviewCache() {
  _swapPreviewCache = null;
}

function swapSeedForMeta(meta) {
  return Number.isInteger(meta.paint_seed) && meta.paint_seed >= 0 ? meta.paint_seed : 42;
}

function swapPreviewCacheKey(ctx, vid, data, palSig, seed) {
  const projectPath = ctx.project.info()?.path ?? "";
  const st = typeof data.stat === "function" && data.exists("baked_raw.glb") ? data.stat("baked_raw.glb") : null;
  const rawMod = st?.modified ?? st?.mtime_ms ?? "";
  const rawSize = st?.size ?? "";
  return `${projectPath}|${vid}|${palSig}|${seed}|${rawMod}|${rawSize}`;
}

function clearSwappedFiles(data) {
  if (data.exists("baked_swap.glb")) data.remove("baked_swap.glb");
  for (const file of data.list("views/swapped")) {
    if (data.exists(file)) data.remove(file);
  }
}

function clearRefinedFiles(data) {
  for (const file of data.list("views/refined")) {
    if (data.exists(file)) data.remove(file);
  }
  const entries = data.exists("mv_views.json") ? data.readJson("mv_views.json") : [];
  if (Array.isArray(entries)) {
    let changed = false;
    for (const row of entries) {
      if (row && typeof row === "object" && "refined" in row) {
        delete row.refined;
        changed = true;
      }
    }
    if (changed) data.writeJson("mv_views.json", entries);
  }
}

function savedSwappedViews(data, count = 6) {
  const views = [];
  for (let i = 0; i < count; i++) {
    const file = `views/swapped/view_${i}.png`;
    if (!data.exists(file)) return [];
    views.push(data.readBlob(file));
  }
  return views;
}

function readMvLayouts(data) {
  const pos_blobs = [];
  const nrm_blobs = [];
  const depth_blobs = [];
  for (let i = 0; i < 6; i++) {
    pos_blobs.push(data.readBlob(`views/layouts/positions/view_${i}.png`));
    nrm_blobs.push(data.readBlob(`views/layouts/normals/view_${i}.png`));
    depth_blobs.push(data.readBlob(`views/layouts/depth/view_${i}.png`));
  }
  return { pos_blobs, nrm_blobs, depth_blobs };
}

function hasRefinedViews(data) {
  return savedViews(data, "refined").some(Boolean);
}

function useSwappedBake(data, meta, pal) {
  return !hasRefinedViews(data)
    && palette.isLimited(pal)
    && Boolean(meta.swap_palette_sig)
    && meta.swap_palette_sig === palette.sig(pal)
    && data.exists("baked_swap.glb");
}

function atlasPass(ctx, atlas, cfg, meta, { plan = atlas, wantLabels = false } = {}) {
  const pal = cfg.palette_swap;
  if (pal.source === "none") {
    return { blob: palette.isLimited(meta.paint_palette) ? snapPalette(ctx, atlas, meta.paint_palette) : atlas };
  }
  const { ramps, global } = cfg.shading;
  const palSig = palette.sig(pal);
  const isRefined = Boolean(meta.refined_palette_sig && palSig === meta.refined_palette_sig);
  const isSwapped = Boolean(meta.swap_palette_sig && palSig === meta.swap_palette_sig);
  if ((isRefined || isSwapped) && cfg.dither === "none"
      && !ramps.length && Math.abs(global.brightness) <= 1e-6 && Math.abs(global.contrast) <= 1e-6) {
    const snapped = snapPalette(ctx, atlas, pal);
    if (!wantLabels || !isSwapped) return { blob: snapped };
    const rows = palette.rows(pal);
    const seeds = ctx.kernels.palette_extract({ image: plan, colors: 24, opaque_only: true });
    const labeled = ctx.kernels.texture_atlas_tune({
      atlas: snapped, seeds: seeds.colors, recipe: { enabled: true, ramps, global },
      preset: rows.colors, preset_ramps: rows.ramps, preset_anchors: rows.anchors,
      preset_name: pal.name || "", dither: "none", dither_amount: cfg.dither_amount,
      dither_band: 1, want_labels: true, labels_png: true,
    });
    return { ...labeled, blob: snapped };
  }
  const rows = palette.rows(pal);
  const seeds = ctx.kernels.palette_extract({ image: plan, colors: 24, opaque_only: true });
  return ctx.kernels.texture_atlas_tune({
    atlas, seeds: seeds.colors, recipe: { enabled: true, ramps, global },
    preset: rows.colors, preset_ramps: rows.ramps, preset_anchors: rows.anchors,
    preset_name: pal.name || "", dither: cfg.dither, dither_amount: cfg.dither_amount,
    dither_band: 1, want_labels: wantLabels, labels_png: wantLabels,
  });
}

function buildPreviewPayload(ctx, vid, data, source, texCfg, pal, meta) {
  const result = {
    outfit_id: vid, tex_cfg: texCfg, limited: pal.source !== "none", materials: [],
    choices: [], labels: null, atlas: null, size: null,
  };
  const read = readTextureAtlas(ctx, source, texCfg.tex_size);
  if (!read.atlas) return result;
  const tuned = atlasPass(ctx, read.atlas, { ...texCfg, palette_swap: pal }, meta, { wantLabels: true });
  let preview = tuned.blob;
  if (data.exists("paint_layer.npz")) {
    const mesh = patchTextureAtlas(ctx, source, preview);
    const painted = applyPaintLayer(ctx, mesh, preview, data.readBlob("paint_layer.npz"));
    preview = ctx.kernels.mesh_base_texture({ mesh: painted }).blob ?? preview;
  }
  const size = ctx.kernels.image_info({ image: tuned.blob });
  result.size = [size.width, size.height];
  result.atlas = `data:image/png;base64,${base64(ctx, preview)}`;
  if (!tuned.info) return result;
  if (tuned.labels_png) result.labels = `data:image/png;base64,${base64(ctx, tuned.labels_png)}`;
  result.ramps = tuned.info.ramps ?? [];
  result.materials = (tuned.info.ramps || []).map(({ id, name, key, colors, levels, max_levels, coverage, target, target_auto }) =>
    ({ id, name, key, colors, levels, max_levels, coverage, target: target ?? null, target_auto }));
  const preset = tuned.info.preset?.ramps || [];
  result.choices = pal.ramps.map((ramp, i) => ({ id: `p${i}`, name: ramp.name || preset[i]?.name || "", colors: ramp.colors }));
  return result;
}

async function previewTexture(ctx, args) {
  const vid = resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`);
  const data = ctx.variantData(vid);
  if (!data.exists("baked_raw.glb")) {
    throw actionError(NO_BAKE, "bad_request", { fix: { tool: "texture_paint", args: {}, needs_user_ok: true } });
  }
  const meta = getVariantMeta(ctx, vid);
  const texCfg = textureCfg(ctx, args.tex_cfg ?? meta.tex_cfg, args.tex_cfg != null);
  const pal = args.palette == null ? texCfg.palette_swap : await palette.resolveRef(ctx, args.palette);
  const palSig = palette.isLimited(pal) ? palette.sig(pal) : null;
  const useDiskSwap = useSwappedBake(data, meta, pal);
  const cacheKey = palSig ? swapPreviewCacheKey(ctx, vid, data, palSig, swapSeedForMeta(meta)) : null;
  const useCachedSwap = !useDiskSwap && Boolean(cacheKey && _swapPreviewCache && _swapPreviewCache.key === cacheKey);
  const source = useDiskSwap
    ? data.readBlob("baked_swap.glb")
    : useCachedSwap
      ? ctx.blobs.create(_swapPreviewCache.swappedGlbBytes)
      : data.readBlob("baked_raw.glb");
  const effectiveMeta = useCachedSwap ? { ...meta, swap_palette_sig: palSig } : meta;
  return buildPreviewPayload(ctx, vid, data, source, texCfg, pal, effectiveMeta);
}

export async function applyTexturePost(ctx, vid, rawCfg, { rerig = true } = {}) {
  const vdata = ctx.variantData(vid);
  const meta = getVariantMeta(ctx, vid);
  const texCfg = textureCfg(ctx, rawCfg ?? meta.tex_cfg);
  let raw = vdata.exists("baked_raw.glb") ? vdata.readBlob("baked_raw.glb") : null;
  const views = savedViews(vdata);
  if (raw && bakePx(texCfg.tex_size) === FULL_BAKE_PX && views.length && validViews(views, views.length)
      && ctx.kernels.mesh_info({ mesh: raw }).atlas?.width === SMALL_BAKE_PX) {
    await rebakeFromViews(ctx, vid, texCfg.tex_size);
    raw = vdata.readBlob("baked_raw.glb");
  }
  const swapped = useSwappedBake(vdata, meta, texCfg.palette_swap) ? vdata.readBlob("baked_swap.glb") : null;
  const existing = vdata.exists("textured_mesh.glb") ? vdata.readBlob("textured_mesh.glb") : null;
  const source = swapped ?? raw ?? existing;
  if (!source) throw actionError(NO_BAKE);
  const hadRig = prepareRigRebuild(meta, vdata);
  const read = readTextureAtlas(ctx, source, texCfg.tex_size);
  let final = source;
  if (read.atlas) {
    const atlas = atlasPass(ctx, read.atlas, texCfg, meta).blob;
    final = patchTextureAtlas(ctx, source, atlas, read.mask);
  }
  final = ctx.blobs.create(nonmetallicAtlas(ctx.blobs.read(final)));
  if (existing) final = carryWiggleFrom(ctx, final, [existing]);
  if (meta.double_sided) final = ctx.kernels.mesh_double_sided({ mesh: final, enabled: true }).blob;
  const base = ctx.kernels.mesh_base_texture({ mesh: final });
  let warning = null;
  if (base.blob) {
    vdata.writeBlob("paint_base.png", base.blob);
    if (vdata.exists("paint_layer.npz")) {
      try {
        const layer = vdata.readBlob("paint_layer.npz");
        const applied = applyPaintLayer(ctx, final, base.blob, layer);
        if (applied) {
          final = applied;
        } else {
          const { pos, nrm, rgb, size } = ctx.kernels.npz_read({ data: layer });
          if (!pos || !nrm || !rgb || !size) throw new Error("Invalid saved paint layer.");
        }
      } catch (error) {
        ctx.log(`[TEXTURE] touch-ups not put back for ${vid}: ${error.message}`);
        warning = "The touch-ups couldn't be put back on the new texture. They're kept: Generate again to retry.";
      }
    }
  }
  const hooked = await ctx.runHooks("texture.post", { mesh: final, variant: vid, tex_cfg: texCfg });
  if (isBlobHandle(hooked?.mesh)) final = hooked.mesh;
  if (read.atlas) final = ctx.kernels.mesh_sort_json_keys({ mesh: final }).blob;
  if (!raw) await writeArtifact(ctx, "baked_texture", { files: { "baked_raw.glb": source } }, vid);
  await writeArtifact(ctx, "textured_mesh", { files: { "textured_mesh.glb": final } }, vid);
  patchVariantMeta(ctx, vid, {
    tex_cfg: texCfg, texture_warning: warning,
    atlas_info: ctx.kernels.mesh_info({ mesh: final }).atlas,
  });
  const rig = rerig && hadRig ? await rebuildRig(ctx, vid) : null;
  return { ok: true, variant: vid, file: "textured_mesh.glb", mesh_url: meshAssetUrl(vid, "textured_mesh.glb"),
    tex_cfg: texCfg, rerig: rig };
}

async function setTextureCfg(ctx, args) {
  const vid = resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`);
  const vdata = ctx.variantData(vid);
  const paletteSwap = args.tex_cfg?.palette_swap;
  const raw = paletteSwap && typeof paletteSwap === "object" && !Array.isArray(paletteSwap)
    ? { ...args.tex_cfg, palette_swap: await palette.resolveRef(ctx, paletteSwap) } : args.tex_cfg;
  const texCfg = textureCfg(ctx, raw, true);
  const { outline, outline_width, outline_color, ...atlas } = texCfg;
  const { outline: oldOutline, outline_width: oldWidth, outline_color: oldColor, ...oldAtlas } =
    textureCfg(ctx, getVariantMeta(ctx, vid).tex_cfg);
  const outlineOnly = JSON.stringify(atlas) === JSON.stringify(oldAtlas) &&
    (outline !== oldOutline || outline_width !== oldWidth || outline_color !== oldColor);
  const hasBake = vdata.exists("baked_raw.glb") || vdata.exists("textured_mesh.glb");
  if (args.redraw !== false && hasBake && !outlineOnly) return applyTexturePost(ctx, vid, texCfg);

  patchVariantMeta(ctx, vid, { tex_cfg: texCfg });
  return { ok: true, variant: vid, tex_cfg: texCfg, mesh_url: meshAssetUrl(vid, "textured_mesh.glb") };
}

function savedViews(data, key = "file") {
  if (!data.exists("mv_views.json")) return [];
  const list = data.readJson("mv_views.json");
  return Array.isArray(list) ? list.map((entry) =>
    entry[key] && data.exists(entry[key]) ? data.readBlob(entry[key]) : null) : [];
}

const validViews = (views, count) => views.length === count && views.every(isBlobHandle);
const jsonBlob = (ctx, data) => ctx.blobs.create(new TextEncoder().encode(JSON.stringify(data)));

function refreshEditedViews(ctx, vid) {
  const data = ctx.variantData(vid);
  const painted = savedViews(data);
  if (!data.exists("baked_raw.glb") || !painted.length || !validViews(painted, painted.length)) return;
  const mesh = data.readBlob("baked_raw.glb");
  const active = ctx.kernels.mesh_active_views({}).cameras;
  const saved = data.exists("views/cameras.json") ? data.readJson("views/cameras.json") : {};
  const cameras = saved.views?.length === painted.length ? saved.views : active.slice(0, painted.length);
  if (cameras.length !== painted.length) throw actionError("The painted views don't match the saved cameras.");
  const res = clamp(ctx.kernels.image_probe({ image: painted[0] }).height, 256, 1024);
  const layout = ctx.kernels.mesh_render_textured_views({ mesh, cameras, res });
  const entries = data.readJson("mv_views.json");
  for (const [i, row] of entries.entries()) {
    if (row.refined && data.exists(row.refined)) data.remove(row.refined);
    delete row.refined;
    row.depth ??= `views/layouts/depth/view_${i}.png`;
    row.normal ??= `views/layouts/normals/view_${i}.png`;
    row.position ??= `views/layouts/positions/view_${i}.png`;
    data.writeBlob(row.file, layout.textured_blobs[i]);
    data.writeBlob(row.depth, layout.depth_blobs[i]);
    data.writeBlob(row.normal, layout.nrm_blobs[i]);
    data.writeBlob(row.position, layout.pos_blobs[i]);
  }
  data.writeJson("mv_views.json", entries);
  data.writeJson("views/cameras.json", { ...saved, views: cameras, frame: layout.frame,
    active_elevs: cameras.map(([e]) => Math.round(e)), active_azims: cameras.map(([, a]) => (Math.round(a) % 360 + 360) % 360) });
  patchVariantMeta(ctx, vid, { refined_palette_sig: null, has_refined: false });
}

export function refinePrompt(ctx, meta, prompt) {
  if (prompt?.trim()) return prompt.trim();
  const project = ctx.project.info();
  const character = project ? readProjectData(ctx).character ?? {} : {};
  const isProp = project?.kind === "prop";
  const isGarment = Boolean(meta && meta.outfit_kind === "garment");
  if (isGarment) {
    const tags = ["no humans", "single object", "solo", "centered", "full view", "simple background",
      "flat background", "no shadow", meta.outfit_prompt?.trim()];
    return tags.filter(Boolean).join(", ");
  }
  const tags = isProp ? ["no humans", "single object", "solo", "centered", "full view", "simple background",
    "flat background", "no shadow"] : ["simple background", "flat background", "no shadow", "solo"];
  const gender = character.gender_tag?.trim();
  if (!isProp && gender && gender.toLowerCase() !== "none") tags.push(gender);
  tags.push(character.appearance_tags?.trim(), meta.outfit_prompt?.trim());
  if (!isProp) tags.push("full body", "standing a-pose", "front view");
  return tags.filter(Boolean).join(", ");
}

function paintResolutionKey(backend) {
  return backend === "hunyuan" ? "paint_resolution_hunyuan" : "paint_resolution";
}

// The size when none is chosen. Anima at 1024 px needs more memory than a 16 GB card has.
export function defaultPaintResolution(backend, fast, tier) {
  if (fast || tier === "8") return 512;
  return backend === "hunyuan" || tier === "24" ? 1024 : 768;
}

export function savedPaintResolution(settings, backend, fast, tier) {
  const saved = settings[paintResolutionKey(backend)];
  return PAINT_RESOLUTIONS.includes(saved) ? saved : defaultPaintResolution(backend, fast, tier);
}

// The depth guide is the installed VACE depth model; refine skips it when none is installed.
export function installedControlnet(info) {
  return info?.choices?.controlnets?.[0] ?? null;
}

function hasControlnet(name, kind, strength) {
  return Boolean(name) && kind !== "none" && strength > 0;
}

async function refineViews(ctx, vid, args, progress, saveSettings = false) {
  const data = ctx.variantData(vid);
  if (!bestVariantMeshFile(data, ["base", "uv", "hp"])) {
    throw actionError("Generate or import a low-poly mesh first.");
  }
  const painted = savedViews(data);
  if (!painted.length || !validViews(painted, painted.length)) throw actionError(NO_VIEWS);
  ctx.progress(progress, "Refine");
  const meta = getVariantMeta(ctx, vid);
  const cfg = textureCfg(ctx, meta.tex_cfg);
  const opts = { ...REFINE_DEFAULTS, ...args };
  const depths = savedViews(data, "depth");
  const normals = savedViews(data, "normal");
  const positions = savedViews(data, "position");
  const saved = data.exists("views/cameras.json") ? data.readJson("views/cameras.json") : null;
  const cameras = saved?.views?.length === painted.length ? saved.views : ctx.kernels.mesh_active_views({}).cameras;
  const target = 1024;
  const res = opts.resolution == null ? target : clamp(Math.floor(opts.resolution / 16) * 16, 256, 1024);
  const steps = clamp(opts.steps, 1, 50);
  const seed = opts.seed < 0 ? randomSeed() : opts.seed;
  const storedPalette = cfg.palette_swap.source === "none" ? meta.paint_palette : cfg.palette_swap;
  const pal = opts.use_palette === false ? palette.NONE
    : opts.palette == null ? storedPalette : await palette.resolveRef(ctx, opts.palette);
  const swap = opts.use_palette !== false && (opts.palette != null || cfg.palette_swap.source !== "none");
  const loras = opts.lora_file ? [[opts.lora_file, opts.lora_strength ?? 1.0]] : [];
  const hasPixelLora = loras.some(([name, s]) => s !== 0 && isInternalPixelLora(name));
  const papify = palette.papifyPayload(pal, { blockSize: hasPixelLora ? 4 : 2, blendGamma: 0.85, steps, usePotts: true });
  if (papify && steps >= 6) {
    const late = papify.project_steps.filter((s) => s >= Math.floor(steps * 0.5));
    if (late.length) papify.project_steps = late;
  }
  const swappedViews = swap && palette.isLimited(pal) && meta.swap_palette_sig === palette.sig(pal)
    ? savedSwappedViews(data, painted.length)
    : [];
  const baseViews = validViews(swappedViews, painted.length) ? swappedViews : painted;
  const prompt = refinePrompt(ctx, meta, opts.prompt);
  const negative = opts.negative?.trim() || readProjectData(ctx).negative || "";
  const info = await anima.animaInfo(ctx);
  const snapRef = info.default_snapref_adapter;
  let refineRef = null;
  if (opts.use_ref !== false) {
    const isGarment = meta.outfit_kind === "garment";
    if (isGarment && data.exists("tpose.png")) {
      refineRef = prescaleReference(ctx, prepare3dReference(ctx, data.readBlob("tpose.png")), { isGarment: true });
    } else {
      const conceptRes = await readConceptSafe(ctx, meta.source_concept_id || null);
      if (conceptRes?.image) refineRef = prepare3dReference(ctx, conceptRes.image).cutout;
    }
    if (refineRef && papify && palette.sig(pal) !== palette.sig(palette.mainConceptPalette(ctx))) {
      refineRef = snapPalette(ctx, refineRef, pal);
    }
  }
  const effectiveDenoise = (args.denoise == null && refineRef) ? 0.40 : opts.denoise;
  const strength = Math.fround(opts.control_strength);
  const kind = opts.cn_type.trim().toLowerCase();
  const controlnetName = installedControlnet(info);
  const useControlnet = opts.use_depth !== false && hasControlnet(controlnetName, kind, strength);
  const refined = [];
  let pixelLoraFile = "";
  for (const [i, view] of baseViews.entries()) {
    if (ctx.cancelled()) return { interrupted: true };
    if (i > 0 && opts.front_only && opts.bake === false) break;
    const prep = prepareRefineView(ctx, { image: view, target, res,
      depth: depths[i], normal: normals[i], position: positions[i], paletteSnap: Boolean(papify),
      edgeHold: opts.edge_hold, controlKind: useControlnet ? kind : "none" });
    if (ctx.cancelled()) return { interrupted: true };
    if (i > 0 && opts.front_only) {
      refined.push(prep.base);
      continue;
    }
    const response = await anima.animaGenerate(ctx, {
      prompt: promptForView(prompt, cameras[i] ?? [0, 0]),
      negative,
      width: res,
      height: res,
      steps,
      cfg: Math.fround(opts.cfg),
      seed,
      init_image: prep.init,
      denoise: clamp(Math.fround(effectiveDenoise), Math.fround(0.05), 1.0),
      stage: "texture_refine",
      preview_meta: { view: i, frame: prep.crop?.map((v) => Math.fround(v / target)) ?? null },
      include_alpha_fields: false,
      ...(refineRef && {
        ref_adapter: snapRef,
        ref_slots: [{ image: refineRef, mode: "cs", logit_bias: 0.5 }],
      }),
      ...(papify && { papify }),
      ...(loras.length && { loras }),
      ...(prep.noise && { mask: prep.noise }),
      ...(useControlnet && { controlnet_name: controlnetName, control_image: prep.control, control_strength: strength }),
    });
    if (response.interrupted || ctx.cancelled()) return { interrupted: true };
    pixelLoraFile = response.pixel_lora_file || "";
    const generated = response.image;
    if (!generated) throw actionError("The refinement didn't return a picture.", "internal_error");
    refined.push(compositeRefineView(ctx, prep, generated, Boolean(papify)));
  }
  const entries = data.readJson("mv_views.json");
  for (const file of data.list("views/refined")) if (file.endsWith(".png")) data.remove(file);
  const files = {};
  for (let i = 0; i < entries.length; i++) {
    if (i < refined.length) {
      const file = `views/refined/view_${i}.png`;
      entries[i].refined = file;
      files[file] = refined[i];
    } else delete entries[i].refined;
  }
  clearSwapPreviewCache();
  files["mv_views.json"] = jsonBlob(ctx, entries);
  if (opts.bake === false) {
    for (const [name, blob] of Object.entries(files)) data.writeBlob(name, blob);
  } else {
    prepareRigRebuild(meta, data);
    await writeArtifact(ctx, "paint_views", { files }, vid);
  }
  patchVariantMeta(ctx, vid, {
    view_palettes: { painted: meta.view_palettes?.painted },
    refined_palette_sig: palette.isLimited(pal) ? palette.sig(pal) : null,
    ...(swap && opts.palette != null && { tex_cfg: { ...cfg, palette_swap: pal } }) });
  if (saveSettings) {
    const prevRefine = readProjectData(ctx).refine_cfg ?? {};
    ctx.project.setData({ refine_cfg: {
      ...prevRefine, pixel_lora_file: pixelLoraFile,
      prompt: opts.prompt ?? "", negative: opts.negative ?? "", lora_file: opts.lora_file ?? "",
      lora_strength: opts.lora_strength ?? 1, denoise: opts.denoise,
      control_strength: opts.control_strength, cn_type: opts.cn_type, use_depth: opts.use_depth !== false,
      steps: opts.steps, cfg: opts.cfg, seed: opts.seed, front_only: opts.front_only,
      scope: opts.front_only ? "front" : "all", edge_hold: opts.edge_hold, use_palette: opts.use_palette !== false,
    } });
  }
  return { interrupted: false, seed };
}

// Unseen knife-cut caps get a clean shaded interior tone instead of the bake's smeared fill.
function knifeCuts(ctx, data) {
  if (!data.exists("hp_knife.npz")) return [];
  try {
    const cuts = ctx.nd.withTemporaryArrays(() => JSON.parse(
      ctx.nd.load(data.readBlob("hp_knife.npz"), { only: ["cuts"], convert: { cuts: "string" } }).cuts));
    return Array.isArray(cuts) ? cuts : [];
  } catch (error) {
    if (error.code === "cancelled" || error.code === "timeout") throw error;
    ctx.log("[BAKE] knife cuts could not be read: " + error.message);
    return [];
  }
}

function fillKnifeCaps(ctx, data, mesh, seen) {
  const cuts = seen && knifeCuts(ctx, data);
  if (!cuts?.length) return mesh;
  try {
    return ctx.kernels.mesh_fill_knife_caps({ mesh, seen, cuts }).blob ?? mesh;
  } catch (error) {
    if (error.code === "cancelled" || error.code === "timeout") throw error;
    ctx.log("[BAKE] knife-cut interior fill skipped: " + error.message);
    return mesh;
  }
}

// The atlas a bake renders: twice the texture's side, at most 2048 (a 512 texture from a 1024 bake renders the
// same as from 2048, and the bake takes about a quarter of the time). A texture made larger after a small
// bake bakes again (applyTexturePost).
const SMALL_BAKE_PX = 1024;
const FULL_BAKE_PX = 2048;

export function bakePx(texSize) {
  return texSize > 512 ? FULL_BAKE_PX : SMALL_BAKE_PX;
}

// How much each view counts in the bake: its weight (the front boosted by the heuristic) and the falloff
// exponent on how squarely it faces a surface.
function bakeViewWeights(ctx, cameras, useSaved, active) {
  const weights = useSaved ? cameras.map((_, i) => CANONICAL_WEIGHTS[i] ?? 0.08) : active.weights.slice(0, cameras.length);
  if (weights.length) weights[0] *= heuristic(ctx, "bake_front_weight");
  return { weights, cos_exp: heuristic(ctx, "bake_view_falloff") };
}

function bakeViewSet(ctx, vid, cfg, views, { depths = null, paintedOrig = null, useSavedCameras = true, texSize = null } = {}) {
  const px = bakePx(texSize ?? textureCfg(ctx, getVariantMeta(ctx, vid).tex_cfg).tex_size);
  const data = ctx.variantData(vid);
  const hit = readBestMeshBlob(ctx, vid, ["uv", "base"]);
  const mesh = hit?.blob ?? (data.exists("hp_mesh.glb") ? data.readBlob("hp_mesh.glb") : null);
  if (!mesh) throw actionError(NO_MESH);
  const active = ctx.kernels.mesh_active_views({});
  const saved = useSavedCameras && data.exists("views/cameras.json") ? data.readJson("views/cameras.json") : null;
  const useSaved = saved?.views?.length === views.length;
  const cameras = (useSaved ? saved.views : active.cameras).slice(0, views.length);
  const { weights, cos_exp } = bakeViewWeights(ctx, cameras, useSaved, active);
  ctx.progress(0.85, "Bake");
  const baked = ctx.kernels.mesh_bake_views({
    mesh, views, cameras, weights, object_kind: projectKind(ctx) === "prop",
    cfg: { fill_mode: heuristic(ctx, "bake_fill"), leak_fix: heuristic(ctx, "bake_leak_fix") === "on",
      feather_deg: heuristic(ctx, "bake_seam_blend"), cos_exp,
      symfill: typeof cfg.symfill === "boolean" ? cfg.symfill : true, tex_res: px, bake_size: px,
      ...(saved?.frame && { layout_frame: saved.frame }) },
    painted_orig: paintedOrig,
    depths: depths && validViews(depths, views.length) ? depths : null,
  });
  let glb = ctx.blobs.create(nonmetallicAtlas(ctx.blobs.read(baked.blob)));
  glb = fillKnifeCaps(ctx, data, glb, baked.bake_seen);
  glb = carryWiggle(ctx, data, glb);
  if (getVariantMeta(ctx, vid).double_sided) glb = ctx.kernels.mesh_double_sided({ mesh: glb, enabled: true }).blob;
  return { glb, bake_seen: baked.bake_seen };
}

/** Bake the saved views again (and the palette-swapped ones, when the variant has them). */
async function rebakeFromViews(ctx, vid, texSize = null) {
  const data = ctx.variantData(vid);
  const cfg = bakeSettings(ctx);
  const views = savedViews(data);
  await bakeViews(ctx, vid, cfg, null, texSize);
  const swappedViews = getVariantMeta(ctx, vid).swap_palette_sig ? savedSwappedViews(data, views.length) : [];
  if (validViews(swappedViews, views.length)) {
    const depths = savedViews(data, "depth");
    const { glb } = bakeViewSet(ctx, vid, cfg, swappedViews, { depths, useSavedCameras: true, texSize });
    await saveSwappedBake(ctx, vid, glb);
  }
}

async function saveSwappedBake(ctx, vid, glb) {
  prepareRigRebuild(getVariantMeta(ctx, vid), ctx.variantData(vid));
  await writeArtifact(ctx, "baked_texture", { files: { "baked_swap.glb": glb } }, vid);
}

async function bakeViews(ctx, vid, cfg, inputs = null, texSize = null) {
  const data = ctx.variantData(vid);
  const painted = inputs ?? savedViews(data);
  if (!painted.length || !validViews(painted, painted.length)) throw actionError(NO_VIEWS);
  const refined = inputs ? [] : savedViews(data, "refined");
  const depths = inputs ? [] : savedViews(data, "depth");
  const useRefined = validViews(refined, painted.length);
  let paintedOrig = null;
  if (useRefined) {
    const meta = getVariantMeta(ctx, vid);
    const texCfg = textureCfg(ctx, meta.tex_cfg);
    const swapped = palette.isLimited(texCfg.palette_swap) && meta.swap_palette_sig === palette.sig(texCfg.palette_swap)
      ? savedSwappedViews(data, painted.length) : [];
    paintedOrig = validViews(swapped, painted.length) ? swapped : painted;
  }
  const { glb: raw, bake_seen } = bakeViewSet(ctx, vid, cfg, useRefined ? refined : painted, {
    depths, paintedOrig, useSavedCameras: !inputs, texSize,
  });
  for (const name of ["baked_raw_src.glb", "bake_seen_src.png"]) if (data.exists(name)) data.remove(name);
  prepareRigRebuild(getVariantMeta(ctx, vid), data);
  await writeArtifact(ctx, "baked_texture", { files: { "baked_raw.glb": raw, "bake_seen.png": bake_seen } }, vid);
  ctx.project.setData({ bake_cfg: cfg });
  return painted.length;
}

async function paint(ctx, args) {
  if (ctx.cancelled()) return { interrupted: true };
  const vid = resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`);
  const cfg = bakeSettings(ctx, args.bake_cfg);
  const session = readProjectData(ctx);
  const data = ctx.variantData(vid);
  const meta = getVariantMeta(ctx, vid);
  const lp = readBestMeshBlob(ctx, vid, ["base", "uv"]);
  const hp = data.exists("hp_mesh.glb") ? data.readBlob("hp_mesh.glb") : null;
  const useLp = Boolean(lp) && (cfg.paint_lowpoly !== false || !hp);
  const renderMesh = useLp ? lp.blob : hp;
  if (!renderMesh) throw actionError("Generate or import a low-poly mesh first.");
  const { mode, ref: reference, cutout, usingConcept } = await paintSourceImage(ctx, args.paint_source, vid);
  if (ctx.cancelled()) return { interrupted: true };
  const isProp = projectKind(ctx) === "prop";
  const qualityName = args.paint_quality?.trim().toLowerCase();
  if (qualityName && qualityName !== "fast" && qualityName !== "standard") {
    throw actionError("paint_quality must be 'fast' or 'standard'.", "bad_request", { field: "paint_quality" });
  }
  const fast = (qualityName || await anima.currentQuality(ctx)) === "fast";
  const { texture: quality } = await qualityPreset(ctx, qualityName);
  if (ctx.cancelled()) return { interrupted: true };
  const settings = ctx.me.settings();
  const asked = String(args.paint_backend ?? cfg.paint_backend ?? "").trim().toLowerCase();
  const paintBackend = asked || settings.paint_backend;
  const backend = paintBackend === "hunyuan" || paintBackend === "hy3d_paint" ? "hunyuan" : "anima_mvpaint";
  const isHunyuan = backend === "hunyuan";
  const resolutionKey = paintResolutionKey(backend);
  const askedRes = args.paint_resolution ?? cfg.paint_resolution;
  const res = PAINT_RESOLUTIONS.includes(askedRes) ? askedRes
    : savedPaintResolution(qualityName ? {} : settings, backend, fast, workerPolicy(ctx).tier);
  const changes = {};
  if (args.paint_backend != null) changes.paint_backend = backend;
  if (!qualityName && PAINT_RESOLUTIONS.includes(args.paint_resolution)) changes[resolutionKey] = args.paint_resolution;
  if (Object.keys(changes).length) ctx.me.setSettings(changes);
  const { cameras } = ctx.kernels.mesh_active_views({});
  if (ctx.cancelled()) return { interrupted: true };
  ctx.progress(0.02, "Views");
  const layout = ctx.kernels.mesh_render_mv_layouts({ mesh: renderMesh, cameras, res: isHunyuan ? res : MV_LAYOUT_RES });
  if (ctx.cancelled()) return { interrupted: true };
  const steps = clamp(args.paint_steps ?? (isHunyuan ? quality.paint_steps : quality.mv_steps), 1, 50);
  const seed = args.seed == null ? 42 : (Number.isInteger(args.seed) && args.seed >= 0 ? args.seed : randomSeed());
  const rawConcept = palette.mainConceptPalette(ctx);
  const concept = palette.isLimited(rawConcept) ? await palette.resolveRef(ctx, rawConcept) : rawConcept;
  const hasTexture = data.exists("baked_raw.glb") || data.exists("textured_mesh.glb");
  const strictPalette = cfg.strict_palette === true;
  const requestedPalette = args.palette != null ? await palette.resolveRef(ctx, args.palette)
    : (!hasTexture && !palette.isLimited(meta.paint_palette) ? concept : palette.normalize(meta.paint_palette));
  const isExplicitSwap = args.palette != null && palette.isLimited(requestedPalette)
    && palette.sig(requestedPalette) !== palette.sig(concept);
  const paintPalette = (strictPalette || isExplicitSwap) ? requestedPalette : palette.NONE;
  if (ctx.cancelled()) return { interrupted: true };
  let response, referenceForTone, mvArgs;
  let pixelLora = false;
  if (isHunyuan) {
    const prepared = prepare3dReference(ctx, reference).onWhite({ min_side: 1024, border_ratio: 0.15 });
    const paintRef = preparePaintSilhouette(ctx, prepared);
    const camera = ctx.kernels.mesh_camera_info({ cameras });
    if (ctx.cancelled()) return { interrupted: true };
    ctx.progress(0.1, "Paint");
    response = await ctx.call("hunyuan3d.paint", {
      ref_image: paintRef,
      normal_images: layout.nrm_blobs,
      position_images: layout.pos_blobs,
      camera_info: camera.camera_info,
      res,
      steps,
      guidance_scale: 1.0,
      seed,
      low_vram: Boolean(workerPolicy(ctx).low_vram),
    });
  } else {
    let ref = isProp && cutout ? cutout : reference;
    if (palette.isLimited(paintPalette) && (!usingConcept || palette.sig(paintPalette) !== palette.sig(concept))) {
      ref = snapPalette(ctx, ref, paintPalette);
    }
    const isGarment = meta.outfit_kind === "garment";
    const prepared = prepare3dReference(ctx, ref);
    const mvRef = prescaleReference(ctx, prepared, { isGarment });
    // Keep RGBA alpha intact for tone matching (prepareFor3d renders onto opaque white RGB for MV-Paint).
    referenceForTone = isGarment ? prepared.cutout : mvRef;
    pixelLora = cfg.paint_pixel_lora === true;
    mvArgs = await buildMvPaintArgs(ctx, { layout, ref: mvRef, cfg, quality, res, steps, seed,
      prompt: mvPrompt(ctx, args.prompt, meta), paintPalette, pixelLora });
    if (ctx.cancelled()) return { interrupted: true };
    ctx.progress(0.1, "Paint");
    response = await anima.animaMvPaint(ctx, mvArgs);
  }
  if (response.interrupted || ctx.cancelled()) return { interrupted: true };
  let views = response.views || [];
  if (!validViews(views, cameras.length)) throw actionError("The painter didn't return every view.", "internal_error");
  if (isHunyuan) {
    views = guardSideViews(ctx, views, cameras, layout.pos_blobs, layout.depth_blobs);
  } else if (!mvArgs.papify && mvArgs.cfg <= 1.0 && heuristic(ctx, "mv_tone_match") === "on") {
    views = ctx.kernels.image_tone_match({ views, reference: referenceForTone, strength: 0.80, depths: layout.depth_blobs }).blobs;
  }
  if (ctx.cancelled()) return { interrupted: true };
  const files = {};
  const manifest = views.map((view, i) => {
    const file = `views/painted/view_${i}.png`;
    const depth = `views/layouts/depth/view_${i}.png`;
    const normal = `views/layouts/normals/view_${i}.png`;
    const position = `views/layouts/positions/view_${i}.png`;
    Object.assign(files, { [file]: view, [depth]: layout.depth_blobs[i], [normal]: layout.nrm_blobs[i],
      [position]: layout.pos_blobs[i] });
    return { file, depth, normal, position };
  });
  const round = (value) => Math.sign(value) * Math.round(Math.abs(value));
  files["mv_views.json"] = jsonBlob(ctx, manifest);
  files["views/cameras.json"] = jsonBlob(ctx, {
    views: cameras, frame: layout.frame, active_elevs: cameras.map(([e]) => round(e)),
    active_azims: cameras.map(([, a]) => (round(a) % 360 + 360) % 360),
  });
  prepareRigRebuild(meta, data);
  invalidateArtifacts(ctx, ["paint_views"], vid);
  clearSwappedFiles(data);
  clearSwapPreviewCache();
  await writeArtifact(ctx, "paint_views", { files }, vid);
  const rawCfg = { ...textureCfg(ctx, meta.tex_cfg), palette_swap: { ...palette.NONE } };
  patchVariantMeta(ctx, vid, {
    view_palettes: {},
    paint_palette: paintPalette,
    paint_seed: seed,
    paint_pixel_lora_file: response.pixel_lora_file || "",
    paint_backend: backend,
    paint_resolution: res,
    paint_steps: steps,
    paint_source: mode,
    paint_pixel_lora: pixelLora,
    paint_prompt: args.prompt ?? "",
    refined_palette_sig: null,
    swap_palette_sig: null,
    views_mesh: useLp ? "lp" : "hp",
    tex_cfg: rawCfg,
  });
  if (args.paint_source != null) cfg.paint_source = args.paint_source;
  const refineCfg = { ...session.refine_cfg, ...args.refine_cfg };
  if (args.refine !== false && (args.refine === true || refineCfg.enabled === true)) {
    const result = await refineViews(ctx, vid, { ...refineCfg, bake: true }, 0.7);
    if (result.interrupted) throw actionError("Stopped.", "cancelled", { status: 409 });
  }
  if (args.refine_cfg && args.persist_refine_cfg !== false && args.refine !== false) {
    ctx.project.setData({ refine_cfg: refineCfg });
  }
  const viewCount = await bakeViews(ctx, vid, cfg);
  const post = await applyTexturePost(ctx, vid, rawCfg);
  return { ok: true, interrupted: false, variant: vid, backend, seed, view_count: viewCount, bake_cfg: cfg, post };
}

async function resolvePaletteSwapArgs(ctx, vid, args = {}) {
  const meta = getVariantMeta(ctx, vid);
  const baseRawCfg = args.tex_cfg ?? meta.tex_cfg;
  const cfgSwap = baseRawCfg?.palette_swap;
  const resolvedBaseCfg = cfgSwap && typeof cfgSwap === "object" && !Array.isArray(cfgSwap)
    ? { ...baseRawCfg, palette_swap: await palette.resolveRef(ctx, cfgSwap) }
    : baseRawCfg;
  const baseTexCfg = textureCfg(ctx, resolvedBaseCfg, args.tex_cfg != null);
  const pal = args.palette !== undefined
    ? (args.palette == null ? { ...palette.NONE } : await palette.resolveRef(ctx, args.palette))
    : baseTexCfg.palette_swap;
  const nextTexCfg = { ...baseTexCfg, palette_swap: palette.isLimited(pal) ? pal : { ...palette.NONE } };
  return { meta, pal, nextTexCfg };
}

// Paint the outfit's views again from another reference, with the seed and settings its own views were
// painted with. Nothing is saved.
async function repaintViews(ctx, vid, { ref, pal, cfg, label, loras = [] }) {
  const data = ctx.variantData(vid);
  const meta = getVariantMeta(ctx, vid);
  const { texture: quality } = await qualityPreset(ctx);
  if (ctx.cancelled()) return { interrupted: true };
  const seed = swapSeedForMeta(meta);
  const layout = readMvLayouts(data);
  const res = PAINT_RESOLUTIONS.includes(meta.paint_resolution)
    ? meta.paint_resolution
    : savedPaintResolution(ctx.me.settings(), "anima_mvpaint", await anima.currentQuality(ctx) === "fast", workerPolicy(ctx).tier);
  const steps = clamp(Number.isInteger(meta.paint_steps) && meta.paint_steps > 0 ? meta.paint_steps : quality.mv_steps, 1, 50);
  const mvArgs = await buildMvPaintArgs(ctx, {
    layout, ref: prescaleReference(ctx, prepare3dReference(ctx, ref), { isGarment: meta.outfit_kind === "garment" }), cfg, quality, res, steps, seed,
    prompt: mvPrompt(ctx, meta.paint_prompt ?? "", meta), paintPalette: pal, pixelLora: meta.paint_pixel_lora === true,
  });
  mvArgs.loras.push(...loras);
  if (ctx.cancelled()) return { interrupted: true };
  ctx.progress(0.1, label);
  const response = await anima.animaMvPaint(ctx, mvArgs);
  if (response.interrupted || ctx.cancelled()) return { interrupted: true };
  const views = response.views || [];
  if (!validViews(views, layout.pos_blobs.length)) {
    throw actionError("The painter didn't return every view.", "internal_error");
  }
  return { interrupted: false, views, seed, depths: layout.depth_blobs };
}

async function runDiffusionPaletteSwap(ctx, vid, pal, cfg) {
  const data = ctx.variantData(vid);
  const meta = getVariantMeta(ctx, vid);
  const isProp = projectKind(ctx) === "prop";
  const mode = meta.paint_source ?? cfg.paint_source;
  const rawConcept = palette.mainConceptPalette(ctx);
  const concept = palette.isLimited(rawConcept) ? await palette.resolveRef(ctx, rawConcept) : rawConcept;
  let ref, cutout, usingConcept = false;
  try {
    ({ ref, cutout, usingConcept } = await paintSourceImage(ctx, mode, vid));
  } catch (err) {
    if (data.exists("views/painted/view_0.png")) ref = data.readBlob("views/painted/view_0.png");
    else throw err;
  }
  if (ctx.cancelled()) return { interrupted: true };
  if (isProp && cutout) ref = cutout;
  if (!usingConcept || palette.sig(pal) !== palette.sig(concept)) {
    ref = snapPalette(ctx, ref, pal);
  }
  const run = await repaintViews(ctx, vid, { ref, pal, cfg, label: "Palette Swap" });
  if (run.interrupted) return run;
  const { views, seed, depths } = run;
  const { glb: swappedGlb } = bakeViewSet(ctx, vid, cfg, views, {
    depths, useSavedCameras: true,
  });
  return { interrupted: false, views, swappedGlb, seed };
}

// -- extra texture layers: another set of views through the outfit's own recipes, nothing saved --------------

const layerPalette = (ctx, given, own) => given == null ? own : palette.resolveRef(ctx, given);

async function paintGivenViews(ctx, args) {
  const vid = resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`);
  if (!hasMvLayouts(ctx.variantData(vid))) throw actionError(NO_VIEWS);
  const pal = await layerPalette(ctx, args.palette, palette.normalize(getVariantMeta(ctx, vid).paint_palette));
  const run = await repaintViews(ctx, vid, {
    ref: blobFromInput(ctx, args.reference, "reference"), pal, cfg: bakeSettings(ctx), label: "Paint", loras: args.loras,
  });
  return run.interrupted ? run : { interrupted: false, views: run.views, seed: run.seed };
}

async function bakeGivenViews(ctx, args) {
  const vid = resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`);
  const meta = getVariantMeta(ctx, vid);
  const texCfg = textureCfg(ctx, args.tex_cfg ?? meta.tex_cfg);
  texCfg.palette_swap = await layerPalette(ctx, args.palette, texCfg.palette_swap);
  const views = args.views.map((value) => blobFromInput(ctx, value, "views"));
  const { glb } = bakeViewSet(ctx, vid, bakeSettings(ctx), views, {
    depths: savedViews(ctx.variantData(vid), "depth"), texSize: texCfg.tex_size,
  });
  const { atlas } = readTextureAtlas(ctx, glb, texCfg.tex_size);
  if (!atlas) throw actionError("The bake made no texture.", "internal_error");
  // A given palette stands in for the one the outfit was painted with, too.
  const own = args.palette == null ? meta : { ...meta, paint_palette: texCfg.palette_swap };
  return { texture: atlasPass(ctx, atlas, texCfg, own).blob };
}

// White where the atlas still shows a painted view: black where no view saw the surface, and where an edit
// made after the bake covers it.
function paintedMask(ctx, vid) {
  const data = ctx.variantData(vid);
  const hit = readBestMeshBlob(ctx, vid, ["textured"]);
  const atlas = hit && ctx.kernels.mesh_base_texture({ mesh: hit.blob }).blob;
  if (!atlas) throw actionError(NO_BAKE);
  const { width, height } = ctx.kernels.image_info({ image: atlas });
  let hidden = ctx.nd.zeros([height, width], "bool");
  if (data.exists("bake_seen.png")) {
    const { mask } = ctx.kernels.mesh_hidden_mask({
      mesh: hit.blob, w: width, h: height, seen: data.readBlob("bake_seen.png"), estimate: false, mirrored: false });
    hidden = ctx.nd.fromImage(mask).get("..., 0").gt(0);
  }
  if (data.exists("paint_base.png")) {
    const base = ctx.nd.fromImage(data.readBlob("paint_base.png"));
    const now = ctx.nd.fromImage(atlas);
    if (base.shape.join() === now.shape.join()) hidden = hidden.or(base.get("..., :3").ne(now.get("..., :3")).any({ axis: 2 }));
  }
  return ctx.nd.where(hidden, 0, 255).astype("uint8").toImage({ format: "png" });
}

async function paletteSwapPreview(ctx, args = {}) {
  if (ctx.cancelled()) return { ok: true, interrupted: true };
  const vid = resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`);
  const data = ctx.variantData(vid);
  if (!data.exists("baked_raw.glb")) {
    throw actionError(NO_BAKE, "bad_request", { fix: { tool: "texture_paint", args: {}, needs_user_ok: true } });
  }
  const { meta, pal, nextTexCfg } = await resolvePaletteSwapArgs(ctx, vid, args);

  if (!palette.isLimited(pal)) {
    const prev = await previewTexture(ctx, { variant: vid, tex_cfg: nextTexCfg, palette: pal });
    return { ok: true, interrupted: false, method: "cpu", ...prev, swap_palette_sig: null };
  }

  const info = await anima.animaInfo(ctx);
  if (ctx.cancelled()) return { ok: true, interrupted: true };
  const canDiffuse = Boolean(info?.installed?.anima_mvpaint) && hasMvLayouts(data);
  if (!canDiffuse) {
    const prev = await previewTexture(ctx, { variant: vid, tex_cfg: nextTexCfg, palette: pal });
    return { ok: true, interrupted: false, method: "cpu", ...prev, swap_palette_sig: null };
  }

  const palSig = palette.sig(pal);
  const seed = swapSeedForMeta(meta);
  const cacheKey = swapPreviewCacheKey(ctx, vid, data, palSig, seed);
  let swappedGlb;
  if (_swapPreviewCache && _swapPreviewCache.key === cacheKey) {
    swappedGlb = ctx.blobs.create(_swapPreviewCache.swappedGlbBytes);
  } else {
    const cfg = bakeSettings(ctx, args.bake_cfg);
    const run = await runDiffusionPaletteSwap(ctx, vid, pal, cfg);
    if (run.interrupted || ctx.cancelled()) return { ok: true, interrupted: true };
    swappedGlb = run.swappedGlb;
    _swapPreviewCache = {
      key: cacheKey,
      swappedGlbBytes: new Uint8Array(ctx.blobs.read(swappedGlb)),
      viewBytes: run.views.map((view) => new Uint8Array(ctx.blobs.read(view))),
      seed: run.seed,
      palSig,
    };
  }
  const preview = buildPreviewPayload(ctx, vid, data, swappedGlb, nextTexCfg, pal, {
    ...meta,
    swap_palette_sig: palSig,
  });
  return {
    ok: true,
    interrupted: false,
    method: "diffusion",
    ...preview,
    seed,
    swap_palette_sig: palSig,
  };
}

async function paletteSwap(ctx, args = {}) {
  if (ctx.cancelled()) return { interrupted: true };
  const vid = resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`);
  const data = ctx.variantData(vid);
  const { meta, pal, nextTexCfg } = await resolvePaletteSwapArgs(ctx, vid, args);

  if (!palette.isLimited(pal)) {
    clearSwapPreviewCache();
    clearSwappedFiles(data);
    patchVariantMeta(ctx, vid, { swap_palette_sig: null });
    const post = await applyTexturePost(ctx, vid, nextTexCfg);
    return { ok: true, interrupted: false, variant: vid, method: "revert", tex_cfg: nextTexCfg, post };
  }

  const info = await anima.animaInfo(ctx);
  if (ctx.cancelled()) return { interrupted: true };
  const canDiffuse = Boolean(info?.installed?.anima_mvpaint) && hasMvLayouts(data);
  if (!canDiffuse) {
    clearSwapPreviewCache();
    const post = await applyTexturePost(ctx, vid, nextTexCfg);
    return { ok: true, interrupted: false, variant: vid, method: "cpu", tex_cfg: nextTexCfg, post };
  }

  const palSig = palette.sig(pal);
  const seed = swapSeedForMeta(meta);
  const cacheKey = swapPreviewCacheKey(ctx, vid, data, palSig, seed);
  let views;
  let swappedGlb;
  let cached = false;
  if (_swapPreviewCache && _swapPreviewCache.key === cacheKey) {
    views = _swapPreviewCache.viewBytes.map((bytes) => ctx.blobs.create(bytes));
    swappedGlb = ctx.blobs.create(_swapPreviewCache.swappedGlbBytes);
    cached = true;
  } else {
    const cfg = bakeSettings(ctx, args.bake_cfg);
    const run = await runDiffusionPaletteSwap(ctx, vid, pal, cfg);
    if (run.interrupted || ctx.cancelled()) return { interrupted: true };
    views = run.views;
    swappedGlb = run.swappedGlb;
  }

  for (const file of data.list("views/swapped")) {
    if (data.exists(file)) data.remove(file);
  }
  for (let i = 0; i < views.length; i++) {
    data.writeBlob(`views/swapped/view_${i}.png`, views[i]);
  }
  clearRefinedFiles(data);
  await saveSwappedBake(ctx, vid, swappedGlb);
  patchVariantMeta(ctx, vid, {
    swap_palette_sig: palSig,
    refined_palette_sig: null,
    has_refined: false,
    tex_cfg: nextTexCfg,
  });
  clearSwapPreviewCache();
  const post = await applyTexturePost(ctx, vid, nextTexCfg);
  return { ok: true, interrupted: false, variant: vid, method: "diffusion", seed, tex_cfg: nextTexCfg, post, cached };
}

function unwrapAsk(ctx, args = {}) {
  const vid = resolveVariant(ctx, args.variant);
  const files = ctx.variantData(vid);
  const lost = [];
  if (files.exists("textured_mesh.glb")) lost.push("the finished texture");
  else if (files.exists("baked_raw.glb") || files.exists("baked_swap.glb")) lost.push("the baked texture");
  if (files.exists("rigged_mesh.glb") && !files.exists("parts.json")) lost.push("the rigged mesh and its baked clips");
  if (!lost.length) return null;
  return `unwrap the UVs of ${getVariantMeta(ctx, vid).name || vid}, deleting ${lost.join(" and ")}. Use uv.repack to keep the paint`;
}

async function unwrap(ctx, vid, mode) {
  const hit = readBestMeshBlob(ctx, vid, ["base", "uv"]);
  if (!hit) throw actionError("Generate or import a low-poly mesh first.");
  const charts = await collectCharts(ctx, vid);
  const result = ctx.kernels.mesh_unwrap_uv({ mesh: hit.blob, mode: mode ?? lpOptions(ctx).layout,
    charts: chartKernelArgs(charts) });
  const map = laidOut(charts, result.charts);
  await writeArtifact(ctx, "uv_mesh", { files: { "uv_mesh.glb": result.blob }, data: { uv_charts: map } }, vid);
  // Rebuild the parts preview in this Undo step, before the editor sees an unbaked prop.
  if (ctx.variantData(vid).exists("parts.json")) rebakeProp(ctx, rigVariant(ctx, vid), result.blob);
  return { ok: true, variant: vid, file: "uv_mesh.glb", uv_charts: map };
}

function hasFinalTexture(ctx, data) {
  const file = "textured_mesh.glb";
  if (!data.exists(file)) return false;
  try {
    return Boolean(ctx.kernels.mesh_base_texture({ mesh: data.readBlob(file) }).blob);
  } catch (error) {
    ctx.log("[TEXTURE] Ignoring a stale final mesh during density layout: " + error.message);
    return false;
  }
}

// A failed or stopped step puts these files back exactly as they were.
function snapshotFiles(data, names) {
  const saved = names.map(name => [name, data.exists(name) ? data.readBlob(name) : null]);
  return () => {
    for (const [name, blob] of saved) {
      if (blob) data.writeBlob(name, blob);
      else if (data.exists(name)) data.remove(name);
    }
  };
}

async function applyDensity(ctx, vid, { forceRelayout = false, afterPartRemoval = false } = {}) {
  const started = Date.now();
  const elapsed = since => (Date.now() - since) / 1000;
  const data = ctx.variantData(vid);
  const hit = readBestMeshBlob(ctx, vid, afterPartRemoval ? ["uv", "base", "textured"] : ["uv", "base"]);
  if (!hit) throw actionError(NO_LP);
  const raw = data.exists("baked_raw.glb") ? data.readBlob("baked_raw.glb") : null;
  const seen = data.exists("bake_seen.png") ? data.readBlob("bake_seen.png") : null;
  let source = null;
  if (raw && data.exists("baked_raw_src.glb")) {
    const saved = data.readBlob("baked_raw_src.glb");
    try {
      if (ctx.kernels.mesh_surface_matches({ source: saved, target: raw, fraction: 0.98 }).matches
          && ctx.kernels.mesh_base_texture({ mesh: saved }).blob) source = saved;
    } catch (error) {
      ctx.log("[TEXTURE] Saved bake source could not be reused: " + error.message);
    }
    if (!source) {
      data.remove("baked_raw_src.glb");
      if (data.exists("bake_seen_src.png")) data.remove("bake_seen_src.png");
    }
  }
  const carry = source || raw;
  const carrySeen = source
    ? (data.exists("bake_seen_src.png") ? data.readBlob("bake_seen_src.png") : null)
    : seen;
  const textured = Boolean(raw) || hasFinalTexture(ctx, data);
  const views = savedViews(data);
  // A layout change creates no new cut faces. Carry their finished colors instead of filling them again.
  const preserveCaps = carry && knifeCuts(ctx, data).some(cut => cut.enabled !== false)
    && ctx.kernels.mesh_surface_matches({ source: carry, target: hit.blob, fraction: 1 }).matches;
  const reproject = textured && !preserveCaps && !(afterPartRemoval && raw) && views.length > 0 && validViews(views, views.length);
  const swap = !reproject && carry && data.exists("baked_swap.glb") ? data.readBlob("baked_swap.glb") : null;
  if (afterPartRemoval && !raw && !reproject) return null;
  if (textured && !raw && !reproject) {
    throw actionError(WOULD_LOSE, "busy", { status: 409 });
  }
  const stamps = loadStamps(data, "texel_stamps.json");
  const charts = await collectCharts(ctx, vid);
  const meta = getVariantMeta(ctx, vid);
  const cfg = textureCfg(ctx, meta.tex_cfg);
  const hadRig = prepareRigRebuild(meta, data);
  const restoring = !forceRelayout && !reproject && carry && !stamps.length && !charts.length;
  const result = restoring ? { blob: ctx.kernels.mesh_plain({ mesh: carry }).blob, stats: {} }
    : ctx.kernels.mesh_relayout_uv({ mesh: hit.blob, uv_layout: lpOptions(ctx).layout, atlas_px: cfg.tex_size,
      texel_stamps: stamps, charts: chartKernelArgs(charts), old_bake: raw });
  let layout = result.blob;
  if (!textured && data.exists("removed_parts.npz")) {
    const layer = data.readBlob("removed_parts.npz");
    layout = carryRemoved(ctx, layout, layer).blob;
  }
  layout = carryWiggle(ctx, data, layout);
  const map = laidOut(charts, result.stats.charts);
  const restore = snapshotFiles(data, ["uv_mesh.glb", "baked_raw.glb", "baked_swap.glb", "textured_mesh.glb", "bake_seen.png",
    "baked_raw_src.glb", "bake_seen_src.png"]);
  let mode = "layout";
  const timings = { layout_s: elapsed(started) };
  try {
    clearSwapPreviewCache();
    await writeArtifact(ctx, "uv_mesh", { files: { "uv_mesh.glb": layout }, data: { uv_charts: map } }, vid);
    const carryStarted = Date.now();
    if (reproject) {
      await rebakeFromViews(ctx, vid);
      mode = "reproject";
    } else if (restoring) {
      const files = { "baked_raw.glb": carry };
      if (carrySeen) files["bake_seen.png"] = carrySeen;
      if (swap) files["baked_swap.glb"] = ctx.kernels.mesh_remap_bake({ old_bake: swap, new_mesh: layout }).blob;
      await writeArtifact(ctx, "baked_texture", { files }, vid);
      mode = "restore";
    } else if (carry) {
      const remap = ctx.kernels.mesh_remap_bake({ old_bake: carry, new_mesh: layout });
      const files = { "baked_raw.glb": remap.blob, "baked_raw_src.glb": carry };
      if (carrySeen) {
        files["bake_seen_src.png"] = carrySeen;
        files["bake_seen.png"] = transferBakeMask(ctx, carrySeen, carry, remap.blob);
        if (!preserveCaps) files["baked_raw.glb"] = fillKnifeCaps(ctx, data, remap.blob, files["bake_seen.png"]);
      }
      if (swap) {
        const swapRemap = ctx.kernels.mesh_remap_bake({ old_bake: swap, new_mesh: layout });
        files["baked_swap.glb"] = !preserveCaps && files["bake_seen.png"]
          ? fillKnifeCaps(ctx, data, swapRemap.blob, files["bake_seen.png"])
          : swapRemap.blob;
      }
      await writeArtifact(ctx, "baked_texture", { files }, vid);
      mode = "remap";
    }
    if (mode === "layout") {
      patchVariantMeta(ctx, vid, { mesh_metrics: ctx.kernels.mesh_info({ mesh: layout }), sculpted: false });
    } else {
      timings[mode === "reproject" ? "reproject_s" : "remap_s"] = elapsed(carryStarted);
      const postStarted = Date.now();
      await applyTexturePost(ctx, vid, undefined, { rerig: false });
      timings.post_s = elapsed(postStarted);
    }
  } catch (error) {
    restore();
    throw error;
  }
  if (hadRig) await rebuildRig(ctx, vid);
  markTexelApplied(ctx, data);
  const present = readBestMeshBlob(ctx, vid, ["rigged", "textured", "uv"]);
  const { charts: _charts, ...stats } = result.stats;
  const paint_layer_texels = paintLayerTexels(ctx, data);
  timings.total_s = elapsed(started);
  return { ok: true, variant: vid, mesh_url: meshAssetUrl(vid, present.file),
    density: { texels: stats, mode, stamps: stamps.length, timings, paint_layer_texels } };
}

export function buildTextureActions() {
  return {
    "texture.painters": {
      http: "GET /texture/painters",
      title: "Read texture painters", group: "texture", effect: "read", agent: false,
      doc: "Report installed painters and each painter’s selected view size.",
      async run(ctx) {
        const settings = ctx.me.settings();
        const tier = Number(workerPolicy(ctx).tier) || 8;
        const [info, hy, quality] = await Promise.all([
          anima.animaInfo(ctx),
          ctx.call("hunyuan3d.models", {}),
          anima.currentQuality(ctx),
        ]);
        const fast = quality === "fast";
        return {
          shape_model: "hy3d",
          shape_backends: [{ id: "hy3d", label: "Hunyuan3D-2mini Turbo",
            installed: hy.hy3d_shape.installed }],
          paint_backend: settings.paint_backend,
          // The app's default quality, for a project that saved none.
          paint_quality: fast ? "fast" : "standard",
          paint_backends: [
            { id: "anima_mvpaint", label: "Anima MV-Paint",
              current_res: savedPaintResolution(settings, "anima_mvpaint", fast, String(tier)), installed: info.installed.anima_mvpaint },
            { id: "hunyuan", label: "Hunyuan3D-2 Paint Turbo",
              current_res: savedPaintResolution(settings, "hunyuan", fast, String(tier)), installed: hy.hy3d_paint.installed },
          ].map(row => ({ ...row, default_res: defaultPaintResolution(row.id, false, String(tier)),
            resolutions: PAINT_RESOLUTIONS, min_vram_gb: 8, vram_ok: tier >= 8 })),
        };
      },
    },
    "texture.select_painter": {
      http: "POST /texture/painters",
      title: "Set the texture painter", group: "texture", effect: "global",
      agent: "user-only: this changes a setting the user owns.",
      doc: "Persist the painter selection and its view size.",
      args: { type: "object", additionalProperties: false, required: ["paint_backend"], properties: {
        paint_backend: { type: "string", enum: ["anima_mvpaint", "hunyuan"] },
        paint_resolution: { type: "integer", enum: [0, ...PAINT_RESOLUTIONS] },
      } },
      run(ctx, { paint_backend, paint_resolution }) {
        const settings = { paint_backend };
        if (paint_resolution != null) {
          const key = paint_backend === "hunyuan" ? "paint_resolution_hunyuan" : "paint_resolution";
          settings[key] = paint_resolution;
        }
        ctx.me.setSettings(settings);
        return settings;
      },
    },
    ...buildStampActions(),
    "uv.unwrap": {
      http: "POST /uv/unwrap",
      title: "Unwrap UVs",
      doc: "Lay out UVs and reserve plugin charts. This removes the finished texture and invalidates the rigged mesh. Use uv.repack to keep the paint.",
      asksFirst: unwrapAsk,
      effect: "project", undo: "snapshot", writes: ["uv_mesh"], pluginPerm: "projects",
      args: { type: "object", properties: { variant: VARIANT_ARG, mode: { type: "string", enum: ["xatlas", "axis", "panels"] } } },
      run(ctx, args = {}) { return unwrap(ctx, resolveVariant(ctx, args.variant), args.mode); },
    },
    "uv.repack": {
      http: "POST /uv/repack",
      title: "Repack mesh UVs",
      doc: "Lay out UVs again and carry the existing texture to the new layout.",
      effect: "project", undo: "snapshot", writes: ["uv_mesh"], pluginPerm: "projects", long: true,
      args: { type: "object", properties: {
        variant: VARIANT_ARG, force_relayout: { type: "boolean" }, after_part_removal: { type: "boolean" },
      } },
      run(ctx, args = {}) {
        // A standalone repack remaps the raw bake onto the new layout (never restores the old one).
        return applyDensity(ctx, resolveVariant(ctx, args.variant), {
          forceRelayout: args.force_relayout !== false, afterPartRemoval: args.after_part_removal === true,
        });
      },
    },
    "texture.apply_density": {
      http: "POST /texture/apply-density",
      title: "Apply texture density",
      doc: "Apply the variant's texel-density stamps and carry its texture to the new layout.",
      effect: "project", undo: "keep", writes: ["uv_mesh"], pluginPerm: "projects", long: true,
      args: { type: "object", properties: { variant: VARIANT_ARG } },
      run(ctx, args = {}) { return applyDensity(ctx, resolveVariant(ctx, args.variant, () => "Outfit not found.")); },
    },
    "texture.refresh_views": {
      title: "Refresh the baked mesh's paint views", doc: "Render the saved views from the edited bake.",
      effect: "project", undo: "snapshot", agent: false, pluginPerm: "projects", writes: ["paint_views"],
      args: { type: "object", properties: { variant: VARIANT_ARG } },
      run(ctx, args) { refreshEditedViews(ctx, resolveVariant(ctx, args.variant)); return { ok: true }; },
    },
    "recolor_hidden_areas": {
      http: "POST /texture/recolor-hidden", title: "Recolour hidden areas",
      doc: "Fill the atlas texels that no bake view saw while preserving the visible texture.",
      effect: "project", undo: "snapshot", long: true, pluginPerm: "projects",
      writes: ["mesh_edits", "baked_texture", "textured_mesh", "rigged_mesh"],
      args: { type: "object", required: ["color"], additionalProperties: false, properties: {
        variant: VARIANT_ARG, color: { type: "string" }, include_mirrored: { type: "boolean" },
      } },
      async run(ctx, args) {
        const vid = resolveVariant(ctx, args.variant), color = args.color.trim();
        if (!/^#?[0-9a-f]{6}$/i.test(color)) throw actionError("color must be a hex colour like #3a2f2a.", "bad_request", { field: "color" });
        const data = ctx.variantData(vid);
        const hit = readBestMeshBlob(ctx, vid, ["textured"]);
        if (!hit) throw actionError("Texture the model first.");
        const seen = data.exists("bake_seen.png") ? data.readBlob("bake_seen.png") : null;
        const fill = ctx.kernels.mesh_hidden_texture({ mesh: hit.blob, color, seen, mirrored: Boolean(args.include_mirrored) });
        const result = await saveMeshEdits(ctx, vid, { texture: fill.texture });
        if (fill.estimate) data.writeBlob("bake_seen.png", fill.estimate);
        return { ...result, texels_recoloured: fill.count, texels_changed: fill.count, source: fill.source };
      },
    },
    "texture.bake": {
      http: "POST /texture/bake",
      versionLabel: "Re-bake",
      title: "Baking texture…",
      doc: "Project the painted or refined views into the mesh atlas.",
      effect: "project", undo: "snapshot", writes: ["baked_texture"], pluginPerm: "projects", long: true,
      args: { type: "object", properties: { variant: VARIANT_ARG, bake_cfg: {}, views: { type: "array" } } },
      async run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`);
        const cfg = bakeSettings(ctx, args.bake_cfg);
        const views = args.views?.map((value) => blobFromInput(ctx, value, "views"));
        clearSwapPreviewCache();
        const viewCount = await bakeViews(ctx, vid, cfg, views);
        const post = await applyTexturePost(ctx, vid);
        return { ok: true, variant: vid, view_count: viewCount, bake_cfg: cfg, post };
      },
    },
    "texture.paint_views": {
      title: "Paint views from a given reference",
      doc: "Paint the outfit's views again from the caller's reference picture, with the outfit's own seed and paint "
        + "settings, and return the pictures. Nothing is saved. `loras` adds the caller's LoRAs; `palette` replaces "
        + "the outfit's ({source: \"none\"} for no limit).",
      effect: "read", agent: false, pluginPerm: "gpu", gpu: true, long: true,
      args: { type: "object", required: ["reference"], additionalProperties: false, properties: {
        variant: VARIANT_ARG, reference: {}, loras: { type: "array" }, palette: { type: ["object", "null"] },
      } },
      run: paintGivenViews,
    },
    "texture.bake_views": {
      title: "Bake given views",
      doc: "Bake the caller's views (in the saved views' order) with the outfit's bake recipe and return the texture "
        + "at the outfit's size. Nothing is saved. `palette` replaces the outfit's ({source: \"none\"} for no limit); "
        + "`tex_cfg` gives texture settings that aren't saved yet, as the texture.post hook receives them.",
      effect: "read", agent: false, pluginPerm: "projects", long: true,
      args: { type: "object", required: ["views"], additionalProperties: false, properties: {
        variant: VARIANT_ARG, views: { type: "array", minItems: 6, maxItems: 6 }, palette: { type: ["object", "null"] },
        tex_cfg: {},
      } },
      run: bakeGivenViews,
    },
    "texture.painted_mask": {
      title: "Read which texels show a painted view",
      doc: "A PNG the size of the outfit's atlas: white where it shows a painted view, black where no view saw the "
        + "surface or an edit made after the bake covers it.",
      effect: "read", agent: false, pluginPerm: "projects",
      args: { type: "object", additionalProperties: false, properties: { variant: VARIANT_ARG } },
      run: (ctx, args) => paintedMask(ctx, resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`)),
    },
    "texture.layers": {
      title: "Read an outfit's extra textures",
      doc: "The extra textures plugins keep for an outfit (the texture.layers hook): `layers` is a list of "
        + "{id, texture}, each texture a PNG laid out like the outfit's atlas.",
      effect: "read", agent: false, pluginPerm: "projects",
      args: { type: "object", additionalProperties: false, properties: { variant: VARIANT_ARG } },
      async run(ctx, args) {
        const variant = resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`);
        const { layers } = await ctx.runHooks("texture.layers", { variant, layers: [] });
        return { variant, layers };
      },
    },
    "texture.view_weights": {
      http: "POST /texture/view-weights",
      title: "Read how much each view counts in the bake",
      doc: "The per-view weights and facing falloff the bake uses, in the saved views' order.",
      effect: "read", agent: false,
      args: { type: "object", additionalProperties: false, properties: { variant: VARIANT_ARG } },
      run(ctx, args = {}) {
        const data = ctx.variantData(resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`));
        const saved = data.exists("views/cameras.json") ? data.readJson("views/cameras.json") : null;
        const active = ctx.kernels.mesh_active_views({});
        const cameras = saved?.views?.length ? saved.views : active.cameras;
        return bakeViewWeights(ctx, cameras, !!saved?.views?.length, active);
      },
    },
    "texture.view_save": {
      http: "POST /texture/view-save",
      versionLabel: "Edit view",
      title: "Save an edited view",
      doc: "Replace one painted or refined view with an edited picture and bake the texture again. With bake false "
        + "the bake is left to the next view saved in the same Apply.",
      effect: "project", undo: "snapshot", writes: ["paint_views", "baked_texture"], pluginPerm: "projects", long: true,
      agent: false,
      args: { type: "object", required: ["index", "image_b64"], additionalProperties: false, properties: {
        variant: VARIANT_ARG, index: { type: "integer", minimum: 0, maximum: 5 },
        set: { enum: ["painted", "refined"] }, palette: { type: "object" }, image_b64: { type: "string" }, bake: { type: "boolean" },
      } },
      async run(ctx, args) {
        const vid = resolveVariant(ctx, args.variant, id => `Outfit '${id}' not found.`);
        const data = ctx.variantData(vid);
        const file = `views/${args.set === "refined" ? "refined" : "painted"}/view_${args.index}.png`;
        if (!data.exists(file)) throw actionError(NO_VIEWS, "not_found");
        // One view's file, not the paint_views artifact: that would drop the bake and the rig as stale.
        data.writeBlob(file, fitImage(ctx, decodeBase64(ctx, args.image_b64, "view"), data.readBlob(file)));
        if (args.palette) {
          const palettes = getVariantMeta(ctx, vid).view_palettes || {};
          const set = args.set || "painted";
          patchVariantMeta(ctx, vid, { view_palettes: { ...palettes, [set]: { ...palettes[set], [args.index]: args.palette } } });
        }
        clearSwapPreviewCache();
        if (args.bake === false) return { ok: true, variant: vid };
        const viewCount = await bakeViews(ctx, vid, bakeSettings(ctx));
        const post = await applyTexturePost(ctx, vid);
        return { ok: true, variant: vid, view_count: viewCount, post };
      },
    },
    "texture.paint": {
      http: "POST /texture/paint-and-bake",
      versionLabel: "Texture",
      title: "Painting texture…",
      doc: "Paint the mesh from multiple views and bake those views into its texture atlas.",
      effect: "project", undo: "snapshot", writes: ["paint_views", "baked_texture"], pluginPerm: "gpu", gpu: true, long: true,
      args: { type: "object", properties: {
        variant: VARIANT_ARG, paint_steps: { type: "integer", minimum: 0 }, paint_backend: { type: "string" },
        paint_quality: { type: "string" },
        paint_resolution: { type: "integer", minimum: 0, maximum: 4294967295,
          description: "View size in pixels. Use 0 for the configured size, or choose 512, 768 or 1024." },
        bake_cfg: {},
        paint_source: paintSourceArg,
        seed: { type: "integer" }, prompt: { type: "string" }, palette: { type: ["object", "null"] },
        refine: { type: "boolean" }, refine_cfg: { type: "object" }, persist_refine_cfg: { type: "boolean" },
      } },
      run: paint,
    },
    "texture.palette_swap_preview": {
      http: "POST /texture/palette-swap-preview",
      title: "Previewing palette…",
      doc: "Preview a 6-view diffusion palette swap in memory without modifying the project.",
      effect: "read",
      gpu: true,
      long: true,
      pluginPerm: "gpu",
      agent: false,
      args: {
        type: "object",
        properties: {
          variant: VARIANT_ARG,
          palette: { type: ["object", "null"] },
          tex_cfg: {},
          bake_cfg: {},
        },
      },
      run: paletteSwapPreview,
    },
    "texture.palette_swap": {
      http: "POST /texture/palette-swap",
      versionLabel: "Palette Swap",
      title: "Swapping palette…",
      doc: "Swap the texture's palette via multi-view diffusion when available, or fall back to atlas remapping.",
      effect: "project",
      undo: "snapshot",
      writes: ["baked_texture", "textured_mesh"],
      pluginPerm: "gpu",
      gpu: true,
      long: true,
      args: {
        type: "object",
        properties: {
          variant: VARIANT_ARG,
          palette: { type: ["object", "null"] },
          tex_cfg: {},
          bake_cfg: {},
        },
      },
      run: paletteSwap,
    },
    "texture.refine": {
      http: "POST /texture/refine",
      title: "Refining texture…",
      doc: "Redraw the painted views and bake the texture again.",
      effect: "project", undo: "snapshot", writes: ["paint_views", "baked_texture"],
      pluginPerm: "gpu", gpu: true, long: true, versionLabel: "Refine",
      args: { type: "object", properties: {
        variant: VARIANT_ARG, prompt: { type: ["string", "null"] }, negative: { type: "string" },
        lora_file: { type: "string" }, lora_strength: { type: "number" }, denoise: { type: "number" },
        control_strength: { type: "number" }, cn_type: { type: "string" }, use_depth: { type: "boolean" },
        steps: { type: "integer", minimum: 0 }, resolution: { type: "integer" }, cfg: { type: "number" },
        seed: { type: "integer" }, front_only: { type: "boolean" }, edge_hold: { type: "boolean" },
        bake: { type: "boolean" }, bake_cfg: {}, palette: { type: ["object", "null"] }, use_palette: { type: "boolean" },
      } },
      async run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant, () => "Outfit not found.");
        const data = ctx.variantData(vid);
        const prevSwap = data.exists("baked_swap.glb") ? data.readBlob("baked_swap.glb") : null;
        const cfg = bakeSettings(ctx, args.bake_cfg);
        const result = await refineViews(ctx, vid, args, 0.1, true);
        if (result.interrupted) return result;
        const baked = args.bake !== false;
        if (baked) {
          await bakeViews(ctx, vid, cfg);
          if (prevSwap && !data.exists("baked_swap.glb")) data.writeBlob("baked_swap.glb", prevSwap);
          await applyTexturePost(ctx, vid);
        } else if (prevSwap && !data.exists("baked_swap.glb")) {
          data.writeBlob("baked_swap.glb", prevSwap);
        }
        return { ...result, ok: true, variant: vid, baked };
      },
    },
    "texture.clear_refine": {
      http: "POST /texture/clear-refine",
      title: "Clearing refinements…",
      doc: "Remove refined views and rebake the texture from the original painted views.",
      effect: "project",
      undo: "snapshot",
      writes: ["paint_views", "baked_texture", "textured_mesh"],
      versionLabel: "Clear Refine",
      pluginPerm: "projects",
      long: true,
      args: { type: "object", additionalProperties: false, properties: { variant: VARIANT_ARG, bake_cfg: {} } },
      async run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant, () => "Outfit not found.");
        const data = ctx.variantData(vid);
        const painted = savedViews(data);
        if (!painted.length || !validViews(painted, painted.length)) throw actionError(NO_VIEWS);
        clearSwapPreviewCache();
        clearRefinedFiles(data);
        patchVariantMeta(ctx, vid, { refined_palette_sig: null, has_refined: false });
        const cfg = bakeSettings(ctx, args.bake_cfg);
        const viewCount = await bakeViews(ctx, vid, cfg);
        const meta = getVariantMeta(ctx, vid);
        if (meta.swap_palette_sig && !data.exists("baked_swap.glb")) {
          const swappedViews = savedSwappedViews(data, painted.length);
          if (validViews(swappedViews, painted.length)) {
            const depths = savedViews(data, "depth");
            const { glb: swappedGlb } = bakeViewSet(ctx, vid, cfg, swappedViews, { depths, useSavedCameras: true });
            await saveSwappedBake(ctx, vid, swappedGlb);
          }
        }
        const post = await applyTexturePost(ctx, vid);
        return { ok: true, variant: vid, cleared: true, view_count: viewCount, post };
      },
    },
    "texture.hidden_areas": {
      http: "GET /texture/hidden-areas", title: "Read the hidden texture areas",
      doc: "Read the atlas mask of texels the bake views could not see.",
      effect: "project", undo: "keep", agent: false, pluginPerm: "projects",
      args: { type: "object", required: ["width", "height"], additionalProperties: false, properties: {
        variant: VARIANT_ARG, width: { type: "integer", minimum: 1, maximum: 8192 },
        height: { type: "integer", minimum: 1, maximum: 8192 },
        estimate: { type: "boolean", default: true }, mirrored: { type: "boolean", default: false },
      } },
      run(ctx, args) {
        const variant = resolveVariant(ctx, args.variant);
        const result = hiddenAreaMask(ctx, variant, {
          w: args.width, h: args.height, estimate: args.estimate ?? true, mirrored: args.mirrored ?? false,
        });
        return { image: "data:image/png;base64," + base64(ctx, result.mask),
          source: result.source, unseen_texels: result.count };
      },
    },
    "texture.set_cfg": {
      http: "POST /texture/cfg",
      title: "Set the texture's tune settings",
      doc: "Save size, palette, dither and shading, and redraw an existing atlas when requested.",
      effect: "project", undo: "snapshot", writes: ["textured_mesh"], pluginPerm: "projects",
      args: { type: "object", required: ["tex_cfg"], properties: {
        variant: VARIANT_ARG, tex_cfg: {}, redraw: { type: "boolean" },
      } },
      run: setTextureCfg,
    },
    "texture.preview": {
      http: "POST /texture/preview",
      title: "Preview the texture's colors",
      doc: "Preview the baked atlas, material labels and shading choices with pending texture settings.",
      effect: "read", pluginPerm: "projects", agent: false,
      args: { type: "object", properties: { variant: VARIANT_ARG, tex_cfg: {}, palette: { type: ["object", "null"] } } },
      run: previewTexture,
    },
    "texture.read_atlas": {
      title: "Read the open project's texture atlas",
      doc: "Read a variant's baked texture atlas as a PNG blob from the open project.",
      effect: "read", agent: false,
      args: { type: "object", properties: { variant: VARIANT_ARG } },
      run(ctx, args) {
        const vid = resolveVariant(ctx, args.variant);
        for (const stage of ["rigged", "textured"]) {
          const hit = readBestMeshBlob(ctx, vid, [stage]);
          if (!hit) continue;
          const { blob } = ctx.kernels.mesh_base_texture({ mesh: hit.blob });
          if (blob) return blob;
        }
        throw actionError("This outfit has no texture yet. Paint the texture first.", "not_found");
      },
    },
    "texture.post_raw": {
      title: "Post-process raw texture colors",
      doc: "Draw another raw atlas using the same color settings as the variant's texture.",
      effect: "read", pluginPerm: "projects",
      args: { type: "object", required: ["raw"], properties: { variant: VARIANT_ARG, raw: {} } },
      run(ctx, args) {
        const vid = resolveVariant(ctx, args.variant);
        const data = ctx.variantData(vid);
        if (!data.exists("baked_raw.glb")) throw actionError(NO_BAKE);
        const meta = getVariantMeta(ctx, vid);
        const cfg = textureCfg(ctx, meta.tex_cfg);
        const original = useSwappedBake(data, meta, cfg.palette_swap)
          ? data.readBlob("baked_swap.glb")
          : data.readBlob("baked_raw.glb");
        const plan = readTextureAtlas(ctx, original, cfg.tex_size);
        const raw = blobFromInput(ctx, args.raw, "raw");
        const patched = patchTextureAtlas(ctx, original, raw);
        const read = readTextureAtlas(ctx, patched, cfg.tex_size);
        return { image: atlasPass(ctx, read.atlas ?? raw, cfg, meta, { plan: plan.atlas ?? raw }).blob };
      },
    },
    "texture.patch": {
      http: "POST /texture/patch",
      title: "Apply Texture Paint Layer",
      doc: "Composite non-destructive pixel paint edits (paint_layer.npz) onto the variant's textured mesh.",
      effect: "project",
      undo: "snapshot",
      writes: ["textured_mesh"],
      versionLabel: "Patch texture",
      pluginPerm: "projects",
      args: {
        type: "object",
        properties: {
          variant: { type: "string" },
          layer_npz: { type: "string" },
          reset: { type: "boolean" },
          rerig: { type: "boolean" },
        },
      },
      async run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant);
        const vdata = ctx.variantData(vid);
        if (args.reset) {
          if (vdata.exists("paint_layer.npz")) vdata.remove("paint_layer.npz");
          const result = vdata.exists("baked_raw.glb") || vdata.exists("textured_mesh.glb")
            ? await applyTexturePost(ctx, vid, null, { rerig: args.rerig !== false })
            : { ok: true, variant: vid, reset: true };
          const mesh = bestVariantMeshFile(vdata);
          return { ...result, mesh_url: mesh ? meshUrl(vid, mesh.file) : null };
        }
        const hit = readBestMeshBlob(ctx, vid, ["textured", "baked"]);
        if (!hit) throw actionError("No textured mesh found to patch.", "not_found");
        const layerBlob = args.layer_npz
          ? blobFromInput(ctx, args.layer_npz, "layer_npz")
          : (vdata.exists("paint_layer.npz") ? vdata.readBlob("paint_layer.npz") : null);
        if (!layerBlob) throw actionError("Missing paint_layer.npz data.", "bad_request", { field: "layer_npz" });

        const base = vdata.exists("paint_base.png") ? vdata.readBlob("paint_base.png")
          : ctx.kernels.mesh_base_texture({ mesh: hit.blob }).blob;
        if (!base) {
          throw actionError("Mesh does not contain a base texture to patch.", "not_found");
        }
        const patched = applyPaintLayer(ctx, hit.blob, base, layerBlob);
        if (!isBlobHandle(patched)) {
          throw actionError("Texture patch kernel failed.", "internal_error");
        }
        const hadRig = prepareRigRebuild(getVariantMeta(ctx, vid), vdata);
        vdata.writeBlob("paint_layer.npz", layerBlob);
        await writeArtifact(ctx, "textured_mesh", { files: { "textured_mesh.glb": patched } }, vid);
        let rerig = { rerigged: false, rerig_pending: false };
        if (args.rerig !== false && hadRig) {
          rerig = await rebuildRig(ctx, vid);
        }
        return { ok: true, variant: vid, file: "textured_mesh.glb", rerig };
      },
    },

  };
}
