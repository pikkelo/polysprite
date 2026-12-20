// 3D mesh: the shape from the variant's picture (Hunyuan3D on the worker), its clean-up and
// fit, the low-poly game mesh with its UVs, import, rebuild (re-decimate), fit to height, cuts, sculpt and
// inspection. Both kinds: characters and props (per-kind decimation, retopo and UV heuristics).

import { applySculptLayer, captureSculptLayer } from "./sculpt_layers.js";
import { recordPaintLayer } from "./paint_layers.js";
import { meshPositionCopies } from "./mesh_positions.js";
import { prepare3dReference } from "./reference.js";
import { carryWiggle } from "./wiggle.js";
import { createLatentSource, createSolidSource, finishKnifeCut, knifeArchiveState, moveKnifeArchive, planKnifeCut } from "./knife_archive.js";
import { carryRemoved, pruneVertices } from "./removed_layer.js";
import { transformLayer } from "./layer_transform.js";
import { NO_CONCEPT_MSG, readConceptSafe } from "../shared-2d/concept_bridge.js";
import { blobFromInput, clamp, clampFaces, getVariantMeta, heuristic, invalidateArtifacts, isFiniteNum, meshAssetUrl, nowIso, outfitWarnings, patchVariantMeta, projectKind, qualityPreset, randomSeed, readBestMeshBlob, readProjectData, resolveVariant, workerPolicy, writeArtifact } from "./common.js";
import { actionError, bytesToBase64, isBlobHandle } from "../shared-2d/common.js";
import { rebake } from "./rig.js";
import { prepareRigRebuild, meshUrl, rigVariant } from "./rig_files.js";
import { loadStamps, markMeshStampsApplied, resetTexelApplied, transformSavedStamps } from "./stamps.js";

export const DEFAULT_TARGET_HEIGHT = 1.80; // config.rs DEFAULT_TARGET_HEIGHT
export const DEFAULT_FACES = 3000;
const PREP_SIDE = 1024; // the picture the shape model sees: at least 1024 px,
const PREP_BORDER = 0.15; // 15 % margin
const FACES_FOR_FINE_OCTREE = 12000; // above this budget the shape is sampled on the finer grid
// The long axis and whether the tip faces forward, by prop category.
const PROP_AXES = { weapon: ["z", true], vehicle: ["z", false] };
// Retopo settings per kind.
const RETOPO = {
  prop: { rgf_sigma_frac: 0.015, visibility_min_weight: 0.08, visibility_gamma: 1.5 },
  character: { rgf_sigma_frac: 0.008, visibility_min_weight: 0.12, visibility_gamma: 1.3 },
};
const CHART_ID_RE = /^[a-z0-9_.-]{1,60}$/;
export const NO_BASE = "No base mesh to rebuild from: generate or import one first.";
// The rig binding a new or refitted shape can't keep.
const RIG_BINDING_FILES = ["rig_base.glb", "rig_skin.glb", "rig_preview.glb", "rig_next.glb", "rig.json"];

// -- shared steps -----------------------------------------------------------------------------------

/** (UV layout, planar weight) for the project's kind: flat panels in the bake
 * settings always lay out panels. */
export function lpOptions(ctx) {
  const kind = projectKind(ctx);
  const cfg = readProjectData(ctx).bake_cfg;
  const flat = cfg && typeof cfg === "object" && cfg.flat_panels === true;
  return {
    layout: flat ? "panels" : heuristic(ctx, `uv_layout_${kind}`),
    planar: Number(heuristic(ctx, `decimate_planar_${kind}`)),
  };
}

/** The project's prop settings with the character's category when they have none. */
export function propCfg(ctx) {
  const data = readProjectData(ctx);
  const cfg = data.prop && typeof data.prop === "object" ? { ...data.prop } : {};
  if (!("category" in cfg)) {
    const cat = data.character && typeof data.character === "object" ? data.character.category : null;
    cfg.category = typeof cat === "string" ? cat : "other";
  }
  return cfg;
}

function readPositionsF32(ctx, mesh) {
  if (!mesh || typeof ctx.kernels.mesh_positions !== "function") return null;
  try {
    const res = ctx.kernels.mesh_positions({ mesh });
    const raw = res?.data;
    if (!raw) return null;
    if (raw instanceof Float32Array) return raw.length >= 9 ? raw : null;
    const buf = raw.buffer ?? raw;
    const off = raw.byteOffset ?? 0;
    const len = Math.floor((raw.byteLength ?? raw.length ?? 0) / 4);
    if (len < 9) return null;
    return new Float32Array(buf, off, len);
  } catch (_) {
    return null;
  }
}

function medianNum(values) {
  if (!values.length) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5;
}

function quantileNum(sorted, q) {
  if (!sorted.length) return 0;
  const idx = Math.max(0, Math.min(sorted.length - 1, q * (sorted.length - 1)));
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  return sorted[lo] * (1 - (idx - lo)) + sorted[hi] * (idx - lo);
}

function torsoCenterPxX(ctx, imageBlob, width, height, bx, by, bw, bh) {
  const fallback = bx + bw * 0.5;
  if (typeof ctx.kernels.image_decode_rgba_nd !== "function") return fallback;
  try {
    const dec = ctx.kernels.image_decode_rgba_nd({ image: imageBlob });
    const data = dec?.data;
    const shape = dec?.$nd?.shape;
    if (!data || !Array.isArray(shape) || shape.length < 3) return fallback;
    const h = shape[0] | 0;
    const w = shape[1] | 0;
    if (w !== width || h !== height || data.length < w * h * 4) return fallback;
    const y0 = Math.max(0, Math.floor(by + bh * 0.25));
    const y1 = Math.min(h - 1, Math.ceil(by + bh * 0.65));
    const colCounts = new Uint32Array(w);
    let total = 0;
    for (let y = y0; y <= y1; y++) {
      const rowOff = y * w * 4;
      for (let x = 0; x < w; x++) {
        if (data[rowOff + x * 4 + 3] >= 24) {
          colCounts[x] += 1;
          total += 1;
        }
      }
    }
    if (total < 4) return fallback;
    const half = total * 0.5;
    let acc = 0;
    for (let x = 0; x < w; x++) {
      acc += colCounts[x];
      if (acc >= half) return x + 0.5;
    }
    return fallback;
  } catch (_) {
    return fallback;
  }
}

/** Spatial 2D->3D alignment for modular garments whose stripped T-pose PNG shares the
 * exact orthographic pixel frame of the Default Outfit's T-pose PNG. Returns {matrix, metrics}
 * or null if required spatial inputs are unavailable (caller falls back to mesh_align_to_base). */
export function fitGarmentSpatialMatrix(ctx, mesh, { base, baseImage, garmentImage }) {
  if (!mesh || !base || !baseImage || !garmentImage) return null;
  if (typeof ctx.kernels.image_rgba_pixels !== "function") return null;

  let bInfo, gInfo;
  try {
    bInfo = ctx.kernels.image_rgba_pixels({ image: baseImage, decontaminate_alpha: 24, bounds_alpha: 24 });
    gInfo = ctx.kernels.image_rgba_pixels({ image: garmentImage, decontaminate_alpha: 24, bounds_alpha: 24 });
  } catch (_) {
    return null;
  }
  if (!bInfo?.width || !bInfo?.height || !gInfo?.width || !gInfo?.height) return null;
  // Garment image must be a transparent cutout so its bounding box reflects the garment's real size/position.
  if (!gInfo.transparent || !Array.isArray(gInfo.bounds) || gInfo.bounds.length !== 4) return null;

  const bBounds = (bInfo.transparent && Array.isArray(bInfo.bounds) && bInfo.bounds.length === 4)
    ? bInfo.bounds
    : [0, 0, bInfo.width, bInfo.height];
  const [bx, by, bw, bh] = bBounds;
  const [gx, gy, gw, gh] = gInfo.bounds;
  if (bw <= 0 || bh <= 0 || gw <= 0 || gh <= 0) return null;

  const basePos = readPositionsF32(ctx, base);
  const garmPos = readPositionsF32(ctx, mesh);
  if (!basePos || !garmPos) return null;

  let bMinX = Infinity, bMinY = Infinity, bMinZ = Infinity;
  let bMaxX = -Infinity, bMaxY = -Infinity, bMaxZ = -Infinity;
  for (let i = 0; i < basePos.length; i += 3) {
    const x = basePos[i], y = basePos[i + 1], z = basePos[i + 2];
    if (x < bMinX) bMinX = x; if (x > bMaxX) bMaxX = x;
    if (y < bMinY) bMinY = y; if (y > bMaxY) bMaxY = y;
    if (z < bMinZ) bMinZ = z; if (z > bMaxZ) bMaxZ = z;
  }
  const baseWorldH = bMaxY - bMinY;
  if (!Number.isFinite(baseWorldH) || baseWorldH <= 1e-4) return null;

  const torsoLoY = bMinY + 0.35 * baseWorldH;
  const torsoHiY = bMinY + 0.75 * baseWorldH;
  const torsoXs = [];
  const torsoZs = [];
  for (let i = 0; i < basePos.length; i += 3) {
    const y = basePos[i + 1];
    if (y >= torsoLoY && y <= torsoHiY) {
      torsoXs.push(basePos[i]);
      torsoZs.push(basePos[i + 2]);
    }
  }
  const baseTorsoWorldX = torsoXs.length >= 4 ? medianNum(torsoXs) : (bMinX + bMaxX) * 0.5;
  const baseTorsoWorldZ = torsoZs.length >= 4 ? medianNum(torsoZs) : (bMinZ + bMaxZ) * 0.5;

  let gMinX = Infinity, gMinY = Infinity, gMinZ = Infinity;
  let gMaxX = -Infinity, gMaxY = -Infinity, gMaxZ = -Infinity;
  for (let i = 0; i < garmPos.length; i += 3) {
    const x = garmPos[i], y = garmPos[i + 1], z = garmPos[i + 2];
    if (x < gMinX) gMinX = x; if (x > gMaxX) gMaxX = x;
    if (y < gMinY) gMinY = y; if (y > gMaxY) gMaxY = y;
    if (z < gMinZ) gMinZ = z; if (z > gMaxZ) gMaxZ = z;
  }
  const gW = gMaxX - gMinX;
  const gH = gMaxY - gMinY;
  const gD = gMaxZ - gMinZ;
  const denom = gW * gW + gH * gH;
  if (!Number.isFinite(denom) || denom <= 1e-9) return null;

  // Map garment 2D bbox into base image pixel frame (supports mixed resolutions like 176px vs 704px).
  const sxImg = bInfo.width / gInfo.width;
  const syImg = bInfo.height / gInfo.height;
  const gxB = gx * sxImg;
  const gyB = gy * syImg;
  const gwB = gw * sxImg;
  const ghB = gh * syImg;

  const baseTorsoPxX = torsoCenterPxX(ctx, baseImage, bInfo.width, bInfo.height, bx, by, bw, bh);
  const metersPerPx = baseWorldH / bh;
  const targetW = gwB * metersPerPx;
  const targetH = ghB * metersPerPx;
  const garmCenterPxX = gxB + gwB * 0.5;
  const garmCenterPxY = gyB + ghB * 0.5;
  const byBottom = by + bh;

  const targetCenterX = baseTorsoWorldX + (garmCenterPxX - baseTorsoPxX) * metersPerPx;
  const targetCenterY = bMinY + (byBottom - garmCenterPxY) * metersPerPx;
  const scale = clamp((targetW * gW + targetH * gH) / denom, 1e-4, 1e4);
  const scaledW = scale * gW;
  const scaledH = scale * gH;
  const scaledD = scale * gD;

  // Find local Z extent of the base character body inside the garment's XY region.
  const collectSliceZ = (padX, padY, ignoreX = false) => {
    const x0 = targetCenterX - scaledW * 0.5 - padX;
    const x1 = targetCenterX + scaledW * 0.5 + padX;
    const y0 = targetCenterY - scaledH * 0.5 - padY;
    const y1 = targetCenterY + scaledH * 0.5 + padY;
    const zs = [];
    for (let i = 0; i < basePos.length; i += 3) {
      const x = basePos[i], y = basePos[i + 1];
      if (y >= y0 && y <= y1 && (ignoreX || (x >= x0 && x <= x1))) {
        zs.push(basePos[i + 2]);
      }
    }
    return zs;
  };
  let sliceZs = collectSliceZ(0.01, 0.01, false);
  if (sliceZs.length < 6) sliceZs = collectSliceZ(0.05, 0.05, false);
  if (sliceZs.length < 6) sliceZs = collectSliceZ(0, 0.05, true);

  let targetCenterZ = baseTorsoWorldZ;
  let zMode = "torso_fallback";
  let localZMin = baseTorsoWorldZ;
  let localZMax = baseTorsoWorldZ;
  if (sliceZs.length >= 2) {
    sliceZs.sort((a, b) => a - b);
    localZMin = sliceZs.length >= 20 ? quantileNum(sliceZs, 0.05) : sliceZs[0];
    localZMax = sliceZs.length >= 20 ? quantileNum(sliceZs, 0.95) : sliceZs[sliceZs.length - 1];
    const localZCenter = (localZMin + localZMax) * 0.5;
    const localZDepth = Math.max(localZMax - localZMin, 0.01);
    if (scaledD >= 0.55 * localZDepth) {
      zMode = "wrap";
      targetCenterZ = localZCenter;
    } else {
      zMode = "front";
      targetCenterZ = localZMax + scaledD * 0.35;
    }
  }

  const gcx = (gMinX + gMaxX) * 0.5;
  const gcy = (gMinY + gMaxY) * 0.5;
  const gcz = (gMinZ + gMaxZ) * 0.5;
  const tx = targetCenterX - scale * gcx;
  const ty = targetCenterY - scale * gcy;
  const tz = targetCenterZ - scale * gcz;
  const matrix = [
    scale, 0, 0, tx,
    0, scale, 0, ty,
    0, 0, scale, tz,
    0, 0, 0, 1,
  ];
  const metrics = {
    garment_spatial_align: true,
    scale_factor: scale,
    translation: [tx, ty, tz],
    z_mode: zMode,
    target_w: targetW,
    target_h: targetH,
    target_center: [targetCenterX, targetCenterY, targetCenterZ],
    local_z_range: [localZMin, localZMax],
    aligned_min_y: targetCenterY - scaledH * 0.5,
    aligned_max_y: targetCenterY + scaledH * 0.5,
  };
  return { matrix, metrics };
}

/** {matrix, metrics} that fit one mesh: a prop to its size, a spatially-aligned
 * garment onto the Default's base mesh (`garment`), another outfit onto the Default's base mesh (`base`),
 * else a character to `targetHeight`. */
export function fitMatrix(ctx, mesh, { isProp, prop = {}, base = null, garment = null, targetHeight = DEFAULT_TARGET_HEIGHT }) {
  if (!isProp && base && garment) {
    const spatial = fitGarmentSpatialMatrix(ctx, mesh, { base, ...garment });
    if (spatial) return spatial;
  }
  let out;
  if (isProp) {
    const size = prop.size_m;
    const [longAxis, tipForward] = PROP_AXES[prop.category || "other"] || ["x", false];
    out = ctx.kernels.mesh_align_object({
      mesh,
      size_dim: typeof prop.size_dim === "string" ? prop.size_dim : "height",
      target_size: typeof size === "number" && Number.isFinite(size) ? size : 1.0,
      quarter_turns: 0,
      flip: false,
      auto_forward: true,
      long_axis: longAxis,
      tip_forward: tipForward,
    });
  } else if (base) {
    // the base's own height, not the request's: an outfit on a 1.5 m character stays 1.5 m
    out = ctx.kernels.mesh_align_to_base({ mesh, base });
  } else {
    out = ctx.kernels.mesh_align_canonical({ mesh, target_height: targetHeight });
  }
  return { matrix: out.matrix.flat(), metrics: out.info };
}

/** The Default Outfit's spatially-aligned T-pose image & the garment's T-pose image for garment 2D->3D alignment. */
function garmentSpatialContext(ctx, vid, isProp, garmentImage = null) {
  if (isProp || vid === "default") return null;
  const meta = getVariantMeta(ctx, vid);
  if (meta.outfit_kind !== "garment") return null;
  if (!(ctx.project.listVariants() || []).includes("default")) return null;
  const def = ctx.variantData("default");
  const baseImage = def.exists("tpose.png") ? def.readBlob("tpose.png") : null;
  const vdata = ctx.variantData(vid);
  const gImg = garmentImage || (vdata.exists("tpose.png") ? vdata.readBlob("tpose.png") : null);
  if (!baseImage || !gImg) return null;
  return { baseImage, garmentImage: gImg };
}

/** The Default Outfit's base (high-poly) mesh for another character variant, or null. */
function defaultBase(ctx, vid, isProp) {
  if (isProp || vid === "default") return null;
  if (!(ctx.project.listVariants() || []).includes("default")) return null;
  const d = ctx.variantData("default");
  if (!d.exists("hp_mesh.glb")) return null;
  const base = d.readBlob("hp_mesh.glb");
  try {
    ctx.kernels.mesh_info({ mesh: base });
    return base;
  } catch (_) {
    return null;
  }
}

/** The charts the `uv.charts` hooks reserve on a variant, checked. */
export async function collectCharts(ctx, vid) {
  const value = await ctx.runHooks("uv.charts", { variant: vid, charts: [] });
  const charts = value && typeof value === "object" && Array.isArray(value.charts) ? value.charts : [];
  const out = [];
  const seen = new Set();
  for (const c of charts) {
    if (!c || typeof c !== "object" || typeof c.id !== "string" || !CHART_ID_RE.test(c.id)) continue;
    const stamps = [];
    for (const r of Array.isArray(c.stamps) ? c.stamps : []) {
      if (!Array.isArray(r) || r.length < 4) continue;
      const v = r.slice(0, 4).map(Number);
      if (v.every(Number.isFinite) && v[3] > 0) stamps.push(v);
    }
    const axis = (Array.isArray(c.axis) ? c.axis : [0.0, 0.0, 1.0]).slice(0, 3).map(Number);
    const angle = c.max_angle === undefined ? 90.0 : Number(c.max_angle);
    if (seen.has(c.id) || stamps.length === 0 || axis.length !== 3 || !axis.every(Number.isFinite)
        || Math.hypot(...axis) < 1e-6 || !(angle > 0.0 && angle <= 180.0)) continue;
    seen.add(c.id);
    out.push({ id: c.id, stamps, axis, max_angle: angle });
  }
  return out;
}

export function chartKernelArgs(charts) {
  return charts.map((c) => ({ stamps: c.stamps, axis: c.axis, max_angle: c.max_angle }));
}

/** The variant's `uv_charts` from the kernel's chart rects, or null. */
export function laidOut(charts, rects) {
  const out = {};
  const got = Array.isArray(rects) ? rects : [];
  charts.forEach((c, i) => {
    const r = got[i];
    const rect = r && typeof r === "object" ? r.rect : null;
    const faces = r && typeof r === "object" ? Math.trunc(Number(r.faces) || 0) : 0;
    if (faces > 0 && Array.isArray(rect) && rect.length === 4) out[c.id] = { rect: rect.map(Number), faces };
  });
  return Object.keys(out).length ? out : null;
}

/** The low-poly game mesh from a high-poly one: weld, detail stamps, the per-kind
 * decimator, texel stamps, the UV layout with the reserved charts. */
export async function buildLowPoly(ctx, vid, hp, maxFaces, hasCuts = false) {
  const isProp = projectKind(ctx) === "prop";
  const { layout, planar } = lpOptions(ctx);
  const vdata = ctx.variantData(vid);
  const detail = loadStamps(vdata, "detail_stamps.json");
  const texel = loadStamps(vdata, "texel_stamps.json");
  const charts = await collectCharts(ctx, vid);
  const lp = ctx.kernels.mesh_build_low_poly({
    mesh: hp,
    target_faces: clampFaces(maxFaces),
    planar_weight: planar,
    ...RETOPO[isProp ? "prop" : "character"],
    // Mirroring one half can erase or duplicate a one-sided cut.
    auto_symmetry: !hasCuts,
    flip_slivers: true,
    layout,
    detail_stamps: detail,
    texel_stamps: texel,
    charts: chartKernelArgs(charts),
  });
  return { blob: lp.blob, uvCharts: laidOut(charts, lp.charts), detail, texel };
}

/** The picture a 3D step builds from: the variant's T-pose, the concept (via concept.read), or
 * (auto) the T-pose, else the concept, else an uploaded reference PNG. */
export async function sourceImage(ctx, mode, vid) {
  const isProp = projectKind(ctx) === "prop";
  const vdata = ctx.variantData(vid);
  const tpose = vdata.exists("tpose.png") ? vdata.readBlob("tpose.png") : null;
  const m = String(mode || "").trim().toLowerCase();
  if (m === "tpose") {
    if (!tpose) throw actionError(isProp ? "Generate or upload a Clean View first." : "Generate or upload a T-pose first.");
    return tpose;
  }
  const conceptRes = await readConceptSafe(ctx, getVariantMeta(ctx, vid).source_concept_id || null);
  const concept = conceptRes?.image ?? null;
  if (m === "concept") {
    if (!concept) throw actionError(NO_CONCEPT_MSG);
    return concept;
  }
  if (!isProp && vid !== "default" && !tpose) {
    const name = String(getVariantMeta(ctx, vid).name || "").trim() || vid;
    throw actionError(`Generate the T-pose of '${name}' first.`);
  }
  if (tpose) return tpose;
  if (concept) return concept;
  if (ctx.projectData.exists("custom_ref.png")) return ctx.projectData.readBlob("custom_ref.png");
  throw actionError(NO_CONCEPT_MSG);
}

// -- what replacing the mesh loses -------------

const ND_BYTES = { u8: 1, i8: 1, u16: 2, i16: 2, f16: 2, u32: 4, i32: 4, f32: 4, f64: 8, i64: 8, u64: 8 };

export function paintLayerTexels(ctx, vdata) {
  if (!vdata.exists("paint_layer.npz")) return 0;
  try {
    const z = ctx.kernels.npz_read({ data: vdata.readBlob("paint_layer.npz") });
    const arr = z && z.paint;
    if (!arr || !arr.$nd) return 0;
    const u8 = new Uint8Array(arr.data);
    const step = ND_BYTES[arr.$nd.dtype] || 1;
    let n = 0;
    for (let i = 0; i < u8.length; i += step) {
      for (let j = 0; j < step; j++) {
        if (u8[i + j] !== 0) { n += 1; break; }
      }
    }
    return n;
  } catch (_) {
    return 0;
  }
}

export async function meshReplaceAsk(ctx, vid) {
  const vdata = ctx.variantData(vid);
  const meta = getVariantMeta(ctx, vid);
  const lost = [];
  const painted = paintLayerTexels(ctx, vdata);
  if (painted > 0) lost.push(`the paint layer (${painted} painted texels)`);
  const cutsDoc = vdata.exists("cuts.json") ? vdata.readJson("cuts.json") : null;
  const cuts = cutsDoc && Array.isArray(cutsDoc.cuts) ? cutsDoc.cuts.length : 0;
  if (cuts > 0) lost.push(`${cuts} knife cut${cuts !== 1 ? "s" : ""}`);
  const jo = meta.joint_overrides;
  const hasJoints = jo && typeof jo === "object" ? Object.keys(jo).length > 0 : jo !== undefined && jo !== null;
  if (hasJoints) lost.push("the custom joint positions");
  if (meta.sculpted || vdata.exists("sculpt_layer.npz")) lost.push("the saved sculpt edits");
  if (meta.rig_info?.has_wiggle) lost.push("the wiggle / jiggle weights");
  if (vdata.exists("textured_mesh.glb") || vdata.exists("baked_raw.glb")) lost.push("the texture (baked atlas and touch-ups)");
  if (vdata.exists("rigged_mesh.glb")) lost.push("the rig and its baked clips");
  lost.push(...(await outfitWarnings(ctx, vid, "mesh")).lost);
  if (!lost.length) return null;
  const name = String(meta.name || "").trim() || vid;
  return `replace the mesh of ${name}, deleting ${lost.join(", ")}`;
}


export const CUT_SHAPES = ["plane", "box", "cylinder"];

export function sanitizeCut(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw actionError("Cut specification must be an object.", "bad_request", { field: "cut" });
  }
  const shape = String(raw.shape || "box").trim().toLowerCase();
  if (!CUT_SHAPES.includes(shape)) {
    throw actionError(`Invalid cut shape '${shape}'. Expected one of: ${CUT_SHAPES.join(", ")}.`, "bad_request", { field: "cut.shape" });
  }
  const center = Array.isArray(raw.center) && raw.center.length === 3 ? raw.center.map(Number) : null;
  if (!center || !center.every(isFiniteNum)) {
    throw actionError("cut.center must be [x, y, z] finite numbers.", "bad_request", { field: "cut.center" });
  }
  const mode = raw.mode === "intersect" ? "intersect" : "subtract";
  const mirrorX = Boolean(raw.mirror_x);
  const out = { shape, center, mode, mirror_x: mirrorX };

  if (shape === "plane") {
    const normal = Array.isArray(raw.normal) && raw.normal.length === 3 ? raw.normal.map(Number) : [0, 1, 0];
    if (!normal.every(isFiniteNum)) {
      throw actionError("cut.normal must be [nx, ny, nz] finite numbers.", "bad_request", { field: "cut.normal" });
    }
    const len = Math.hypot(normal[0], normal[1], normal[2]);
    if (len < 1e-6) {
      throw actionError("cut.normal cannot be a zero vector.", "bad_request", { field: "cut.normal" });
    }
    out.normal = [normal[0] / len, normal[1] / len, normal[2] / len];
  } else if (shape === "box") {
    const size = Array.isArray(raw.size) && raw.size.length === 3 ? raw.size.map(Number) : null;
    if (!size || !size.every((v) => isFiniteNum(v) && v > 0)) {
      throw actionError("box cut requires positive size [sx, sy, sz].", "bad_request", { field: "cut.size" });
    }
    out.size = size;
    if (Array.isArray(raw.rotation) && raw.rotation.length === 3 && raw.rotation.every(isFiniteNum)) {
      out.rotation = raw.rotation.map(Number);
    }
  } else if (shape === "cylinder") {
    const radius = Number(raw.radius);
    const height = Number(raw.height);
    if (!isFiniteNum(radius) || radius <= 0 || !isFiniteNum(height) || height <= 0) {
      throw actionError("cylinder cut requires positive radius and height.", "bad_request", { field: "cut.radius" });
    }
    const axis = Array.isArray(raw.axis) && raw.axis.length === 3 ? raw.axis.map(Number) : [0, 1, 0];
    const len = Math.hypot(axis[0], axis[1], axis[2]);
    if (!axis.every(isFiniteNum) || len < 1e-6) {
      throw actionError("cylinder cut axis must be a non-zero [x, y, z] vector.", "bad_request", { field: "cut.axis" });
    }
    out.radius = radius;
    out.height = height;
    out.axis = [axis[0] / len, axis[1] / len, axis[2] / len];
  }
  return out;
}


const VARIANT_ARG = { type: "string" };
const FACES_ARG = { type: "integer" };
const HEIGHT_ARG = { type: "number" };
const FIT_FILES = ["hp_mesh.glb", "base_mesh.glb", "uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb"];

function meshMetrics(ctx, mesh) {
  return ctx.kernels.mesh_info({ mesh });
}

function transform(ctx, mesh, matrix) {
  return ctx.kernels.mesh_transform({ mesh, matrix }).blob;
}

export function transformMeshLayers(ctx, vid, matrix, knifeMatrix = matrix) {
  const data = ctx.variantData(vid);
  if (knifeMatrix && data.exists("hp_knife.npz")) {
    const source = data.readBlob("hp_knife.npz");
    data.writeBlob("hp_knife.npz", moveKnifeArchive(ctx, source, knifeMatrix));
  }
  for (const [file, kind] of [["paint_layer.npz", "paint"], ["sculpt_layer.npz", "sculpt"]]) {
    if (!data.exists(file)) continue;
    data.writeBlob(file, transformLayer(ctx, data.readBlob(file), matrix, kind));
  }
  transformSavedStamps(ctx, data, matrix);
  if (data.exists("baked_raw_src.glb")) {
    const mesh = data.readBlob("baked_raw_src.glb");
    let transformed = null;
    try {
      transformed = transform(ctx, mesh, matrix);
    } catch (_) {
      data.remove("baked_raw_src.glb");
      if (data.exists("bake_seen_src.png")) data.remove("bake_seen_src.png");
    }
    if (transformed) data.writeBlob("baked_raw_src.glb", transformed);
  }
  if (!data.exists("removed_parts.npz")) return;
  let points;
  try {
    points = ctx.kernels.npz_read({ data: data.readBlob("removed_parts.npz") }).points;
  } catch (_) {
    return;
  }
  const dtype = points?.$nd?.dtype;
  if (dtype !== "float32" && dtype !== "float64") return;
  const bytes = new Uint8Array(points.data);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const width = dtype === "float32" ? 4 : 8;
  if (!bytes.length || bytes.length % (3 * width)) return;
  const read = (i) => width === 4 ? view.getFloat32(i * width, true) : view.getFloat64(i * width, true);
  const moved = new Float32Array(bytes.length / width);
  for (let i = 0; i < moved.length; i += 3) {
    const x = read(i), y = read(i + 1), z = read(i + 2);
    moved[i] = matrix[0] * x + matrix[1] * y + matrix[2] * z + matrix[3];
    moved[i + 1] = matrix[4] * x + matrix[5] * y + matrix[6] * z + matrix[7];
    moved[i + 2] = matrix[8] * x + matrix[9] * y + matrix[10] * z + matrix[11];
  }
  const arrays = { points: ctx.nd("float32", [moved.length / 3, 3], moved.buffer) };
  data.writeBlob("removed_parts.npz", ctx.kernels.npz_write({ arrays, compressed: true }).blob);
}

function discardRigBinding(vdata) {
  for (const name of RIG_BINDING_FILES) if (vdata.exists(name)) vdata.remove(name);
  return { rig_candidate: null };
}

function doubleSided(ctx, vid, mesh) {
  return getVariantMeta(ctx, vid).double_sided
    ? ctx.kernels.mesh_double_sided({ mesh, enabled: true }).blob : mesh;
}

export async function rebuildRig(ctx, vid) {
  const variant = rigVariant(ctx, vid);
  const spec = { preset: variant.preset, animations: variant.bakesAnims };
  try {
    if (!variant.meta.rig_info && !variant.files.exists("rig_skin.glb")) {
      const pending = Boolean(variant.meta.rerig_pending) || variant.files.exists("rig.json");
      if (pending) patchVariantMeta(ctx, vid, { rerig_pending: spec });
      return { rerigged: false, rerig_pending: pending };
    }
    const result = await rebake(ctx, vid, { includeAnims: variant.bakesAnims, allowGpu: false });
    return { rerigged: true, rerig_pending: false, ...result };
  } catch (error) {
    const message = String(error.message || error);
    ctx.log(`[RIG] Rebuild failed for ${vid}: ${message}`);
    invalidateArtifacts(ctx, ["rigged_mesh"], vid);
    patchVariantMeta(ctx, vid, { rig_info: null, rerig_pending: spec, rerig_error: message });
    return { rerigged: false, rerig_pending: true, error: message };
  }
}

async function replaceShape(ctx, vid, { hp, lp, metrics, uvCharts, meta }) {
  const invalidated = invalidateArtifacts(ctx, ["base_mesh", "paint_views"], vid);
  const vdata = ctx.variantData(vid);
  const clearedRig = discardRigBinding(vdata);
  const stats = meshMetrics(ctx, lp);
  await writeArtifact(ctx, "base_mesh", {
    files: { "hp_mesh.glb": hp, "base_mesh.glb": lp },
  }, vid);
  await writeArtifact(ctx, "uv_mesh", { files: { "uv_mesh.glb": lp }, data: { uv_charts: uvCharts } }, vid);
  patchVariantMeta(ctx, vid, {
    align_metrics: metrics, mesh_metrics: stats, hp_vertices: meshMetrics(ctx, hp).vertices,
    atlas_info: null, joint_overrides: null, rig_info: null, rerig_pending: null, sculpted: false,
    ...clearedRig, ...meta,
  });
  return { ok: true, variant: vid, file: "base_mesh.glb", mesh_url: meshUrl(vid, "base_mesh.glb"),
    metrics: stats, align_metrics: metrics, invalidated };
}

async function rebuildShape(ctx, vid, hp, requested, source = null, hasCuts = false) {
  const data = ctx.variantData(vid);
  const meta = getVariantMeta(ctx, vid);
  const maxFaces = clampFaces(requested ?? (meta.max_faces || DEFAULT_FACES));
  const hadRig = prepareRigRebuild(meta, data);
  const removed = data.exists("removed_parts.npz") ? data.readBlob("removed_parts.npz") : null;
  let low;
  try {
    const rebuildFrom = removed ? carryRemoved(ctx, hp, removed).blob : hp;
    low = await buildLowPoly(ctx, vid, rebuildFrom, maxFaces, hasCuts);
  } catch (error) {
    if (error.code !== "bad_request") throw error;
    ctx.log(`[MESH] rebuild of ${vid} failed: ${error.message}`);
    throw actionError("The base mesh couldn't be rebuilt. Import or generate it again.");
  }
  let lp = doubleSided(ctx, vid, low.blob);
  let sculpted = false;
  if (data.exists("sculpt_layer.npz")) {
    try {
      const result = applySculptLayer(ctx, lp, data.readBlob("sculpt_layer.npz"));
      lp = result.mesh_blob;
      if (result.layer_blob) data.writeBlob("sculpt_layer.npz", result.layer_blob);
      sculpted = true;
    } catch (error) {
      ctx.log(`[MESH] sculpt carry for ${vid} failed: ${error.message}`);
    }
  }
  if (removed) lp = carryRemoved(ctx, lp, removed).blob;
  lp = carryWiggle(ctx, data, lp);
  if (source) {
    data.writeBlob("hp_mesh.glb", hp);
    data.writeBlob("hp_knife.npz", source);
  }
  data.writeBlob("base_mesh.glb", lp);
  const report = await writeArtifact(ctx, "uv_mesh", { files: { "uv_mesh.glb": lp }, data: { uv_charts: low.uvCharts } }, vid);
  markMeshStampsApplied(ctx, data);
  patchVariantMeta(ctx, vid, { max_faces: maxFaces, mesh_metrics: meshMetrics(ctx, lp), sculpted });
  const result = { ok: true, variant: vid, max_faces: maxFaces, mesh_url: meshAssetUrl(vid, "base_mesh.glb"),
    invalidated: report.invalidated };
  if (data.exists("mv_views.json")) {
    try {
      const baked = await ctx.call("texture.bake", { variant: vid });
      return { ...result, mesh_url: meshAssetUrl(vid, "textured_mesh.glb"), rerig: baked.post };
    } catch (error) {
      return { ...result, partial: true, failed_step: "re-bake", error: { detail: error.message } };
    }
  }
  const rig = hadRig ? await rebuildRig(ctx, vid) : null;
  return { ...result, rerig: rig };
}

function followSurfaceLayers(ctx, data, before, after) {
  const layers = { paint: "paint_layer.npz", parts: "parts.json", fixes: "weight_fixes.npz" };
  const present = Object.fromEntries(Object.entries(layers).filter(([, file]) => data.exists(file))
    .map(([key, file]) => [key, data.readBlob(file)]));
  if (!Object.keys(present).length) return;
  const moved = ctx.kernels.mesh_layers_follow({ before, after, ...present });
  for (const [key, blob] of Object.entries(moved)) data.writeBlob(layers[key], blob);
}

function clearSavedBakeSource(data) {
  for (const name of ["baked_raw_src.glb", "bake_seen_src.png"]) if (data.exists(name)) data.remove(name);
}

function recordSculptLayer(ctx, data, before, after) {
  const file = "sculpt_layer.npz";
  const previous = data.exists(file) ? data.readBlob(file) : null;
  const blob = captureSculptLayer(ctx, before, after, previous);
  if (blob) data.writeBlob(file, blob);
  else if (previous) data.remove(file);
  return Boolean(blob);
}

function preserveSculptPositions(ctx, data, source, mesh) {
  followSurfaceLayers(ctx, data, source.blob, mesh);
  data.writeBlob(source.file, mesh);
  let copyPositions;
  for (const file of ["base_mesh.glb", "uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb"]) {
    if (file === source.file || !data.exists(file)) continue;
    copyPositions ??= meshPositionCopies(ctx, mesh);
    const updated = copyPositions(data.readBlob(file));
    if (updated) data.writeBlob(file, updated);
  }
  clearSavedBakeSource(data);
}

export async function saveMeshEdits(ctx, vid, { texture, positions, wiggle, removed, repack = true }) {
  const data = ctx.variantData(vid);
  const hit = readBestMeshBlob(ctx, vid, ["textured", "uv", "base"]);
  if (!hit) throw actionError("Generate or import a low-poly mesh first.");
  const hadRig = prepareRigRebuild(getVariantMeta(ctx, vid), data);
  const existing = file => data.exists(file) ? data.readBlob(file) : null;
  let mesh = hit.blob;
  let sculpted;
  if (positions || wiggle) {
    mesh = ctx.kernels.mesh_edit({ mesh, positions, wiggle }).blob;
    if (positions) {
      followSurfaceLayers(ctx, data, hit.blob, mesh);
      sculpted = recordSculptLayer(ctx, data, hit.blob, mesh);
    }
  }
  const prune = removed ? pruneVertices(ctx, mesh, removed, existing("removed_parts.npz")) : {};
  if (prune.blob) {
    mesh = prune.blob;
    data.writeBlob("removed_parts.npz", prune.layer);
  }
  let paint;
  if (texture) {
    paint = recordPaintLayer(ctx, mesh, texture, existing("paint_base.png"), existing("paint_layer.npz"));
    mesh = ctx.kernels.mesh_edit({ mesh, texture: paint.texture }).blob;
    if (paint.layer) data.writeBlob("paint_layer.npz", paint.layer);
  }
  mesh = doubleSided(ctx, vid, mesh);
  const dest = texture || hit.stage === "textured" ? "textured_mesh.glb" : hit.file;
  let refresh = false;
  for (const file of ["base_mesh.glb", "uv_mesh.glb", "baked_raw.glb"]) {
    if (!data.exists(file) || file === dest) continue;
    let other = file === hit.file ? hit.blob : data.readBlob(file);
    const baked = file === "baked_raw.glb";
    const raster = baked && !paint?.layer ? paint?.texture : null;
    if (positions || wiggle) {
      const edit = ctx.kernels.mesh_edit({ mesh: other, match_surface: hit.blob, positions, wiggle }).blob;
      if (edit) other = edit;
    }
    if (prune.carry) other = carryRemoved(ctx, other, prune.carry).blob;
    if (raster) other = ctx.kernels.mesh_edit({ mesh: other, texture: raster }).blob;
    if (positions || wiggle || prune.carry || raster) data.writeBlob(file, other);
    refresh ||= baked && Boolean(positions || prune.carry);
  }
  data.writeBlob(dest, mesh);
  if (positions || prune.carry || paint?.texture) clearSavedBakeSource(data);
  const metrics = meshMetrics(ctx, mesh);
  const atlas = texture ? ctx.kernels.image_probe({ image: paint.texture }) : null;
  patchVariantMeta(ctx, vid, { mesh_metrics: metrics, sculpted,
    ...(atlas && { atlas_info: { width: atlas.width, height: atlas.height } }) });
  if (prune.carry && repack) {
    const result = await ctx.call("uv.repack", { variant: vid, force_relayout: true, after_part_removal: true });
    if (result) {
      return { ...result, active_kind: data.exists("rigged_mesh.glb") ? "rigged" : "textured",
        re_rigged: data.exists("rigged_mesh.glb") };
    }
  } else if (refresh) {
    await ctx.call("texture.refresh_views", { variant: vid });
  }
  if (hadRig) invalidateArtifacts(ctx, ["rigged_mesh"], vid);
  const rig = hadRig ? await rebuildRig(ctx, vid) : null;
  const file = rig?.rerigged ? "rigged_mesh.glb" : dest;
  return { ok: true, variant: vid, file, metrics, re_rigged: Boolean(rig?.rerigged),
    active_kind: rig?.rerigged ? "rigged" : dest === "textured_mesh.glb" ? "textured" : "uv",
    mesh_url: meshAssetUrl(vid, file) };
}

export function knifeState(ctx, data) {
  return data.exists("hp_knife.npz")
    ? knifeArchiveState(ctx, data.readBlob("hp_knife.npz"))
    : { knife_applied: -1, cuts: [] };
}

function knifeCut(value, defaultGap) {
  const number = (v) => typeof v === "number" && Number.isFinite(v);
  if (!value || typeof value !== "object" || Array.isArray(value)) throw actionError("Invalid knife cut: missing dmin");
  const vec = (key, fallback) => {
    const v = value[key] ?? fallback;
    if (!Array.isArray(v)) throw actionError(`Invalid knife cut: missing ${key}`);
    if (v.length < 3) throw actionError("Invalid knife cut vectors.");
    const xyz = v.slice(0, 3);
    if (!xyz.every(number)) throw actionError("Invalid knife cut vector value");
    return xyz;
  };
  const unit = (key, fallback) => {
    const axis = vec(key, fallback);
    const len = Math.hypot(...axis);
    if (len < 1e-8) throw actionError(`Invalid knife cut: ${key} is a zero vector`);
    return axis.map((v) => v / len);
  };
  const gap = clamp(number(value.gap) ? value.gap : defaultGap, 0.003, 0.06);
  const enabled = value.enabled !== false;
  if (value.kind == null || value.kind === "plane") {
    for (const key of ["dmin", "dmax"]) {
      if (!number(value[key])) throw actionError(`Invalid knife cut: missing ${key}`);
    }
    return { eye: vec("eye"), r0: vec("r0"), r1: vec("r1"), dmin: value.dmin, dmax: value.dmax, gap, enabled };
  }
  const mode = value.mode ?? "separate";
  if (mode !== "separate" && mode !== "carve") {
    throw actionError(`Invalid knife cut mode: '${mode}' (expected 'separate' or 'carve')`);
  }
  const common = { kind: value.kind, mode, gap, mirror_x: value.mirror_x === true, enabled };
  if (value.kind === "box") {
    const center = vec("center");
    const half = vec("half");
    if (half.some((length) => length <= 0)) throw actionError("Invalid knife cut: box half extents must be positive");
    return { ...common, center, half: half.map((length) => Math.max(0.005, length)),
      axis_u: unit("axis_u", [1, 0, 0]), axis_v: unit("axis_v", [0, 1, 0]), axis_w: unit("axis_w", [0, 0, 1]) };
  }
  if (value.kind === "cylinder") {
    const center = vec("center");
    const axis = unit("axis", [0, 0, 1]);
    if (!number(value.radius) || value.radius <= 0) throw actionError("Invalid knife cut: cylinder radius must be positive");
    if (!number(value.half_height) || value.half_height <= 0) throw actionError("Invalid knife cut: cylinder half_height must be positive");
    return { ...common, center, axis, radius: Math.max(0.005, value.radius), half_height: Math.max(0.005, value.half_height) };
  }
  throw actionError(`Invalid knife cut: unknown kind '${value.kind}'`);
}

async function remeshCuts(ctx, args, op) {
  const vid = resolveVariant(ctx, args.variant, () => "Outfit not found.");
  const data = ctx.variantData(vid);
  const previous = knifeState(ctx, data);
  let cuts = args.cuts?.map((cut) => knifeCut(cut, args.gap ?? 0.012)) ?? [];
  if (op === "cut") {
    if (!cuts.length) throw actionError("Draw at least one knife line first.");
    cuts = [...previous.cuts, ...cuts];
  } else if (op === "undo") {
    if (previous.knife_applied <= 0) throw actionError("No applied knife cuts on this outfit.");
    cuts = previous.cuts.slice(0, -1);
  }
  if (previous.knife_applied < 0) {
    throw actionError("Knife cuts require a mesh this app can cut. Re-generate the mesh, or use Make Solid.");
  }
  const plan = planKnifeCut(ctx, data.readBlob("hp_knife.npz"), cuts);
  let raw = plan.mesh;
  let carved = plan.carved;
  if (!raw) {
    ctx.progress(0, "Cutting");
    const result = await ctx.call("hunyuan3d.shape", {
      mode: "remesh",
      latents: plan.latents,
      octree: plan.octree,
      cuts_raw: plan.cuts_raw,
      keep_loaded: !workerPolicy(ctx).low_vram,
    });
    if (result.interrupted) throw actionError("Stopped.", "cancelled", { status: 409 });
    if (!result.mesh) throw actionError("The cut didn't return a mesh.", "gpu_error");
    raw = ctx.kernels.mesh_clean({ mesh: result.mesh }).blob;
    carved = result.carved;
  }
  if (plan.active.length && carved === 0) {
    throw actionError("The cut missed the model. Draw the line across the surface.");
  }
  ctx.progress(0.8, "Cutting");
  const hp = transform(ctx, raw, plan.matrix);
  const summarize = op === "cut" || op === "set";
  const state = summarize ? finishKnifeCut(ctx, hp, plan.active) : null;
  const rebuilt = await rebuildShape(ctx, vid, hp, args.max_faces, plan.source, plan.active.length > 0);
  const result = { ...rebuilt, knife_applied: cuts.length };
  if (!state) return result;
  return { ...result,
    knife_info: { carved_voxels: carved ?? 0, applied_cuts: cuts.length, active_cuts: state.separated.length, separated: state.separated,
      all_separated: state.separated.length > 0 && state.separated.every(Boolean) } };
}

export async function buildHy3dPayload(ctx, image, opts = {}) {
  const model = String(opts.shape_model || "hy3d").trim().toLowerCase() || "hy3d";
  if (model !== "hy3d") throw actionError(`Unsupported shape model '${model}'.`);
  const info = (await ctx.call("hunyuan3d.models", {})).hy3d_shape;
  if (!info.installed) {
    throw actionError("Model not found: hy3d_shape", "unavailable", { status: 400 });
  }
  const { mesh: quality } = await qualityPreset(ctx);
  const { low_vram: lowVram } = workerPolicy(ctx);
  const prepared = prepare3dReference(ctx, image);
  const maxFaces = clampFaces(opts.max_faces ?? DEFAULT_FACES);
  return {
    model_dir: info.token,
    image_path: { $blob_file: prepared.onWhite({ min_side: PREP_SIDE, border_ratio: PREP_BORDER }), ext: ".png" },
    out_glb: { $out_file: ".glb" },
    out_latent_bin: { $out_file: ".bin" },
    octree: maxFaces <= FACES_FOR_FINE_OCTREE ? quality.octree : quality.octree_fine,
    steps: quality.steps,
    seed: Number.isInteger(opts.seed) && opts.seed >= 0 ? opts.seed : randomSeed(),
    keep_loaded: !lowVram,
  };
}

export function buildMeshActions() {
  return {
    "mesh.save_edits": {
      http: "POST /mesh/save-edits", title: "Save mesh touch-ups",
      doc: "Save paint, sculpt positions, wiggle weights and removed triangles. Carry these edits to the bake and rebuild the rig.",
      effect: "project", undo: "snapshot", long: true, pluginPerm: "projects",
      writes: ["mesh_edits", "base_mesh", "uv_mesh", "baked_texture", "textured_mesh", "rigged_mesh", "paint_views"],
      args: { type: "object", additionalProperties: false, properties: {
        variant: VARIANT_ARG, texture_png_b64: { type: "string" }, positions_b64: { type: "string" },
        wiggle_b64: { type: "string" }, removed_b64: { type: "string" }, repack_uvs: { type: "boolean" },
      } },
      run(ctx, args) {
        const decode = field => {
          const encoded = args[field]?.trim();
          if (!encoded) return null;
          try { return blobFromInput(ctx, encoded, field); }
          catch (_) { throw actionError(`Invalid ${field}: send base64 encoded data.`, "bad_request", { field }); }
        };
        const texture = decode("texture_png_b64"), positions = decode("positions_b64");
        const wiggle = decode("wiggle_b64"), removed = decode("removed_b64");
        if (!(texture || positions || wiggle || removed)) {
          throw actionError("Provide texture_png_b64, positions_b64, wiggle_b64 and/or removed_b64.");
        }
        return saveMeshEdits(ctx, resolveVariant(ctx, args.variant), { texture, positions, wiggle, removed,
          repack: args.repack_uvs });
      },
    },
    "mesh.generate": {
      http: "POST /mesh/generate",
      title: "Building mesh…",
      doc: "Build the high-poly shape and a UV-mapped game mesh from this variant's picture.",
      effect: "project",
      agent: "Use the generate_mesh tool instead",
      undo: "clear",
      writes: ["base_mesh", "paint_views"],
      versionLabel: "3D Mesh",
      pluginPerm: "gpu",
      gpu: true,
      long: true,
      args: { type: "object", properties: {
        variant: VARIANT_ARG, mesh_source: { type: "string" }, max_faces: { ...FACES_ARG, minimum: 0 },
        target_height: HEIGHT_ARG, shape_model: { type: "string" }, seed: { type: "integer" },
      } },
      asksFirst(ctx, args) { return meshReplaceAsk(ctx, resolveVariant(ctx, args.variant)); },
      async run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant);
        const shapeModel = String(args.shape_model || "hy3d").trim().toLowerCase() || "hy3d";
        if (shapeModel !== "hy3d") throw actionError(`Unsupported shape model '${shapeModel}'.`);
        const savedMode = readProjectData(ctx).mesh_source;
        const mode = args.mesh_source?.trim() || savedMode || "auto";
        const isProp = projectKind(ctx) === "prop";
        const prop = isProp ? propCfg(ctx) : {};
        const maxFaces = clampFaces(args.max_faces ?? DEFAULT_FACES);
        const image = await sourceImage(ctx, mode, vid);
        if (mode !== savedMode) ctx.project.setData({ mesh_source: mode });
        const { mesh: quality } = await qualityPreset(ctx);
        const { low_vram: lowVram } = workerPolicy(ctx);
        const prepared = prepare3dReference(ctx, image);
        const octree = maxFaces <= FACES_FOR_FINE_OCTREE ? quality.octree : quality.octree_fine;
        const seed = Number.isInteger(args.seed) && args.seed >= 0 ? args.seed : randomSeed();
        ctx.progress(0, "Shape");
        const response = await ctx.call("hunyuan3d.shape", {
          mode: "generate",
          image: prepared.onWhite({ min_side: PREP_SIDE, border_ratio: PREP_BORDER }),
          octree,
          steps: quality.steps,
          seed,
          keep_loaded: !lowVram,
        });
        if (response.interrupted === true || ctx.cancelled()) return { interrupted: true };
        const raw = response.mesh;
        if (!raw) throw actionError("The 3D shape model didn't return a mesh.", "gpu_error", { status: 502 });
        const base = defaultBase(ctx, vid, isProp);
        const garment = garmentSpatialContext(ctx, vid, isProp, prepared.cutout);
        ctx.progress(0.9, "Building game mesh");
        const clean = ctx.kernels.mesh_clean({ mesh: raw }).blob;
        const fit = fitMatrix(ctx, clean, { isProp, base, garment, prop, targetHeight: args.target_height });
        const hp = transform(ctx, clean, fit.matrix);
        const low = await buildLowPoly(ctx, vid, hp, maxFaces);
        if (ctx.cancelled()) return { interrupted: true };
        const hooked = await ctx.runHooks("mesh.post", { mesh: low.blob, variant: vid, kind: projectKind(ctx) });
        const lp = isBlobHandle(hooked?.mesh) ? hooked.mesh : low.blob;
        const latents = response.latents;
        let knifeSource = null;
        if (latents) {
          try {
            knifeSource = createLatentSource(ctx, latents, fit.matrix, octree, "hy3d");
          } catch (error) {
            ctx.log(`[KNIFE] knife source not kept for this mesh: ${error.message}`);
          }
        }
        const result = await replaceShape(ctx, vid, {
          hp, lp, metrics: fit.metrics, uvCharts: low.uvCharts,
          meta: { max_faces: maxFaces, mesh_seed: seed },
        });
        const data = ctx.variantData(vid);
        if (knifeSource) data.writeBlob("hp_knife.npz", knifeSource);
        markMeshStampsApplied(ctx, data);
        return { ...result, interrupted: false, max_faces: maxFaces, mesh_seed: seed,
          hp_vertices: meshMetrics(ctx, hp).vertices };
      },
    },

    "mesh.import": {
      http: "POST /mesh/import",
      title: "Importing mesh…",
      doc: "Import a mesh and rebuild its game mesh unless decimation is disabled.",
      effect: "project",
      long: true,
      undo: "clear",
      writes: ["base_mesh", "paint_views"],
      versionLabel: "Import mesh",
      pluginPerm: "projects",
      args: { type: "object", properties: {
        variant: VARIANT_ARG, data: { type: ["string", "null"] }, filename: { type: "string" },
        keep_size: { type: "boolean" }, decimate: { type: "boolean" }, max_faces: FACES_ARG,
      } },
      asksFirst(ctx, args) { return args.data ? meshReplaceAsk(ctx, resolveVariant(ctx, args.variant)) : null; },
      async run(ctx, args) {
        if (!args.data) throw actionError("A .glb file upload is required.", "bad_request", { field: "data" });
        const vid = resolveVariant(ctx, args.variant);
        const meta = getVariantMeta(ctx, vid);
        const raw = blobFromInput(ctx, args.data, "data");
        const isProp = projectKind(ctx) === "prop";
        const keep = args.keep_size ?? Boolean(meta.keep_size || meta.outfit_kind === "garment");
        let hp, metrics;
        try {
          if (!isProp && keep) {
            meshMetrics(ctx, raw);
            hp = raw;
            metrics = { kept_size: true };
          } else {
            const fit = fitMatrix(ctx, raw, { isProp, prop: propCfg(ctx), base: defaultBase(ctx, vid, isProp) });
            hp = transform(ctx, raw, fit.matrix);
            metrics = fit.metrics;
          }
        } catch (err) {
          throw actionError(`That file isn't a mesh that can be imported (${err.message}). Use a .glb file.`,
            "bad_request", { field: "data" });
        }
        const maxFaces = clampFaces(args.max_faces ?? DEFAULT_FACES);
        const low = args.decimate === false ? { blob: hp, uvCharts: null } : await buildLowPoly(ctx, vid, hp, maxFaces);
        const result = await replaceShape(ctx, vid, {
          hp, lp: doubleSided(ctx, vid, low.blob), metrics, uvCharts: low.uvCharts,
          meta: { max_faces: maxFaces, keep_size: args.keep_size },
        });
        const data = ctx.variantData(vid);
        if (args.decimate === false) resetTexelApplied(data);
        else markMeshStampsApplied(ctx, data);
        return result;
      },
    },

    "mesh.redecimate": {
      http: "POST /mesh/redecimate",
      versionLabel: "Rebuild",
      title: "Simplifying mesh…",
      doc: "Rebuild the game mesh at the requested triangle budget, using its detail and density stamps.",
      effect: "project",
      long: true,
      undo: "snapshot",
      writes: ["base_mesh", "uv_mesh"],
      pluginPerm: "projects",
      args: { type: "object", properties: { variant: VARIANT_ARG, max_faces: FACES_ARG } },
      async run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant);
        const vdata = ctx.variantData(vid);
        if (!vdata.exists("hp_mesh.glb")) throw actionError(NO_BASE);
        const hasCuts = knifeState(ctx, vdata).cuts.some(cut => cut.enabled);
        return rebuildShape(ctx, vid, vdata.readBlob("hp_mesh.glb"), args.max_faces, null, hasCuts);
      },
    },

    "mesh.double_sided": {
      http: "POST /mesh/double-sided",
      title: "Set double-sided material",
      doc: "Render both sides of the variant's mesh surfaces.",
      effect: "project",
      undo: "snapshot",
      writes: ["base_mesh"],
      pluginPerm: "projects",
      args: { type: "object", required: ["enabled"], properties: { variant: VARIANT_ARG, enabled: { type: "boolean" } } },
      run(ctx, args) {
        const vid = resolveVariant(ctx, args.variant);
        const vdata = ctx.variantData(vid);
        for (const name of ["base_mesh.glb", "uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb", "rigged_mesh.glb"]) {
          if (!vdata.exists(name)) continue;
          const { blob } = ctx.kernels.mesh_double_sided({ mesh: vdata.readBlob(name), enabled: args.enabled });
          vdata.writeBlob(name, blob);
        }
        patchVariantMeta(ctx, vid, { double_sided: args.enabled });
        return { ok: true, variant: vid, double_sided: args.enabled };
      },
    },

    "mesh.align": {
      http: "POST /mesh/align",
      title: "Fit to Height",
      doc: "Fit this variant's mesh to the requested height, its default variant, or the prop size.",
      effect: "project",
      long: true,
      undo: "snapshot",
      writes: ["base_mesh"],
      pluginPerm: "projects",
      args: { type: "object", properties: { variant: VARIANT_ARG, target_height: HEIGHT_ARG, keep_size: { type: "boolean" } } },
      run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant);
        const vdata = ctx.variantData(vid);
        const files = FIT_FILES.filter((name) => vdata.exists(name));
        if (!files.length) throw actionError("No mesh loaded on this outfit to align.");
        const meta = getVariantMeta(ctx, vid);
        const isProp = projectKind(ctx) === "prop";
        const keep = args.keep_size ?? Boolean(meta.keep_size || meta.outfit_kind === "garment");
        if (!isProp && keep) {
          const metrics = { kept_size: true };
          patchVariantMeta(ctx, vid, { align_metrics: metrics, keep_size: args.keep_size });
          return { ok: true, variant: vid, align_metrics: metrics };
        }
        const options = {
          isProp, prop: propCfg(ctx), base: defaultBase(ctx, vid, isProp),
          garment: garmentSpatialContext(ctx, vid, isProp), targetHeight: args.target_height,
        };
        const fit = files.map((file) => {
          const mesh = vdata.readBlob(file);
          const { matrix, metrics } = fitMatrix(ctx, mesh, options);
          return { file, blob: transform(ctx, mesh, matrix), matrix, metrics };
        });
        const hp = fit.find((result) => result.file === "hp_mesh.glb");
        const layerFit = fit.find((result) => result.file === "textured_mesh.glb")
          ?? fit.find((result) => result.file === "base_mesh.glb");
        if (layerFit || hp) transformMeshLayers(ctx, vid, (layerFit ?? hp).matrix, hp?.matrix ?? null);
        for (const { file, blob } of fit) vdata.writeBlob(file, blob);
        const invalidated = invalidateArtifacts(ctx, ["rigged_mesh"], vid);
        const clearedRig = discardRigBinding(vdata);
        const { blob } = fit[fit.length - 1];
        const metrics = meshMetrics(ctx, blob);
        patchVariantMeta(ctx, vid, {
          align_metrics: fit[0].metrics, mesh_metrics: metrics, keep_size: args.keep_size,
          rig_info: null, joint_overrides: null, rerig_pending: null, ...clearedRig,
        });
        return { ok: true, variant: vid, metrics, align_metrics: fit[0].metrics, invalidated };
      },
    },

    "mesh.clear_body": {
      http: "POST /mesh/clear-body",
      title: "Clear base body clipping",
      doc: "Move garment vertices clear of the Default Outfit's body.",
      effect: "project", long: true, undo: "snapshot", writes: ["mesh_edits"], pluginPerm: "projects",
      args: { type: "object", properties: {
        variant: VARIANT_ARG, mask: { type: "array", items: { type: "boolean" } },
        mask_b64: { type: "string" }, clearance_m: { type: "number", minimum: 0, maximum: 0.1 },
        smooth_iters: { type: "integer", minimum: 0, maximum: 10 },
      } },
      async run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant);
        if (vid === "default") throw actionError("Select another outfit to clear clipping against the Default Outfit.",
          "bad_request", { field: "variant" });
        if (!ctx.project.listVariants().includes("default")) throw actionError("Default Outfit not found.", "not_found");
        const baseData = ctx.variantData("default");
        const base = readBestMeshBlob(ctx, "default", ["textured", "base"])?.blob
          ?? (baseData.exists("hp_mesh.glb") ? baseData.readBlob("hp_mesh.glb") : null);
        if (!base) throw actionError("Generate or import a mesh on the Default Outfit first.");
        const src = readBestMeshBlob(ctx, vid, ["textured", "uv", "base"]);
        if (!src) throw actionError("Generate or import a low-poly mesh first.");
        let mask = args.mask;
        if (args.mask_b64 != null) {
          const encoded = args.mask_b64.trim();
          try {
            mask = encoded ? Array.from(new Uint8Array(ctx.blobs.read(blobFromInput(ctx, encoded, "mask_b64"))), Boolean) : null;
          } catch (_) {
            throw actionError("Invalid mask_b64: send base64 encoded data.", "bad_request", { field: "mask_b64" });
          }
        }
        const result = ctx.kernels.mesh_clear_body({ mesh: src.blob, base, mask,
          clearance_m: args.clearance_m ?? 0.004, smooth_iters: args.smooth_iters ?? 2 });
        const data = ctx.variantData(vid);
        let rerigged = false;
        if (result.report.moved > 0) {
          const sculpted = recordSculptLayer(ctx, data, src.blob, result.blob);
          preserveSculptPositions(ctx, data, src, result.blob);
          const hadRig = prepareRigRebuild(getVariantMeta(ctx, vid), data);
          invalidateArtifacts(ctx, ["rigged_mesh"], vid);
          patchVariantMeta(ctx, vid, { sculpted, mesh_metrics: meshMetrics(ctx, result.blob) });
          if (hadRig) rerigged = (await rebuildRig(ctx, vid)).rerigged;
        }
        return { ok: true, variant: vid, clear_report: result.report, re_rigged: rerigged,
          mesh_url: meshAssetUrl(vid, data.exists("rigged_mesh.glb") ? "rigged_mesh.glb" : src.file) };
      },
    },

    "mesh.remesh_solid": {
      http: "POST /mesh/remesh-solid",
      title: "Making mesh solid…",
      doc: "Build a solid mesh with a saved volume for further cuts.",
      effect: "project", undo: "snapshot", writes: ["base_mesh", "mesh_edits"],
      versionLabel: "Remesh as Solid", pluginPerm: "projects", long: true,
      args: { type: "object", properties: {
        variant: VARIANT_ARG, res: { type: "integer", minimum: 32, maximum: 256 },
        shell_thickness: { type: "number", minimum: 0, maximum: 0.2 }, max_faces: FACES_ARG,
      } },
      async run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant);
        const data = ctx.variantData(vid);
        const mesh = data.exists("hp_mesh.glb") ? data.readBlob("hp_mesh.glb")
          : readBestMeshBlob(ctx, vid, ["base"])?.blob;
        if (!mesh) throw actionError("Generate or import a mesh first.");
        let solid;
        try {
          solid = createSolidSource(ctx, mesh, args.res ?? 192, args.shell_thickness ?? 0);
        } catch (error) {
          throw actionError(`Could not remesh as solid (${error.message}).`);
        }
        const rebuilt = await rebuildShape(ctx, vid, solid.mesh, args.max_faces, solid.source);
        return { ...rebuilt, sdf_info: solid.info, knife_applied: 0 };
      },
    },

    "mesh.knife.state": {
      http: "GET /mesh/knife-state",
      title: "Knife cuts on an outfit",
      doc: "Read the variant's saved knife cuts.",
      effect: "read",
      args: { type: "object", properties: { variant: VARIANT_ARG } },
      run(ctx, args = {}) { return knifeState(ctx, ctx.variantData(resolveVariant(ctx, args.variant))); },
    },
    ...Object.fromEntries([
      ["cut", "Cut the mesh with a knife"], ["undo", "Undo the last knife cut"],
      ["reset", "Remove all knife cuts"], ["set", "Set the knife cuts"],
    ].map(([op, title]) => [`mesh.knife.${op}`, {
      title, doc: op === "cut" ? "Cut the model with a knife and rebuild the game mesh."
        : `${title} and rebuild the game mesh.`, http: `POST /mesh/knife-${op}`, effect: "project", undo: "snapshot",
      writes: ["base_mesh", "mesh_edits"], pluginPerm: "gpu", gpu: true, long: true,
      args: { type: "object", additionalProperties: false, properties: {
        variant: VARIANT_ARG, max_faces: FACES_ARG,
        ...((op === "cut" || op === "set") && { cuts: { type: "array" }, gap: { type: "number" } }),
      } },
      run(ctx, args = {}) { return remeshCuts(ctx, args, op); },
    }])),

    apply_cuts: {
      title: "Set knife cuts (advanced)", group: "agent", effect: "project", undo: "snapshot",
      doc: "Replace the model's whole knife-cut list and re-carve its shape.",
      writes: ["base_mesh", "mesh_edits"], pluginPerm: "gpu", gpu: true, long: true,
      args: { type: "object", properties: { variant: VARIANT_ARG, cuts: { type: "array" }, max_faces: FACES_ARG } },
      run(ctx, args) { return remeshCuts(ctx, args, "set"); },
    },

    "mesh.cut": {
      http: "POST /mesh/cut",
      title: "CSG / SDF Carve Mesh",
      doc: "Carve, undo, reset, inspect state, or suggest plane/box/cylinder CSG cuts on the variant mesh.",
      effect: "project",
      undo: "snapshot",
      writes: ["base_mesh"],
      versionLabel: "Cut mesh",
      pluginPerm: "projects",
      args: {
        type: "object",
        properties: {
          variant: { type: "string" },
          action: { type: "string", enum: ["cut", "undo", "reset", "suggest", "state"] },
          cut: { type: "object" },
          res: { type: "integer", minimum: 32, maximum: 256 },
          pad: { type: "number", minimum: 0, maximum: 0.5 },
          category: { type: "string" },
        },
      },
      run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant);
        const vdata = ctx.variantData(vid);
        const op = String(args.action || (args.cut ? "cut" : "state")).trim().toLowerCase();
        const state = vdata.exists("cuts.json") ? (vdata.readJson("cuts.json") || { cuts: [] }) : { cuts: [] };
        const cuts = Array.isArray(state.cuts) ? [...state.cuts] : [];

        if (op === "state") {
          return { ok: true, variant: vid, count: cuts.length, cuts };
        }

        const baseBlob = vdata.exists("base_mesh.glb") ? vdata.readBlob("base_mesh.glb") : null;
        if (!baseBlob) throw actionError("No base mesh found.", "not_found");

        if (op === "suggest") {
          const suggested = ctx.kernels.mesh_suggest_cuts({
            mesh: baseBlob,
            category: args.category || "character",
            band_frac: 0.02, tiny_frac: 0.04,
          });
          return { ok: true, variant: vid, suggestions: suggested.cuts };
        }

        if (op === "reset") {
          if (vdata.exists("base_mesh_precut.glb")) {
            const orig = vdata.readBlob("base_mesh_precut.glb");
            invalidateArtifacts(ctx, ["uv_mesh"], vid);
            vdata.writeBlob("base_mesh.glb", orig);
            vdata.remove("base_mesh_precut.glb");
          }
          vdata.writeJson("cuts.json", { cuts: [] });
          return { ok: true, variant: vid, reset: true, count: 0 };
        }

        if (op === "undo") {
          if (cuts.length === 0) throw actionError("No cut operations to undo.", "bad_request");
          cuts.pop();
        } else if (op === "cut") {
          const clean = sanitizeCut(args.cut);
          if (!vdata.exists("base_mesh_precut.glb")) {
            vdata.writeBlob("base_mesh_precut.glb", baseBlob);
          }
          cuts.push(clean);
        }

        const sourceForCarve = vdata.exists("base_mesh_precut.glb")
          ? vdata.readBlob("base_mesh_precut.glb")
          : baseBlob;

        let resultBlob = sourceForCarve;
        if (cuts.length > 0) {
          const res = clamp(Math.round(Number(args.res) || 96), 32, 256);
          const pad = clamp(Number(args.pad ?? 0.05), 0, 0.5);
          const carved = ctx.kernels.mesh_sdf_carve({ mesh: sourceForCarve, cuts, res, pad });
          if (carved && isBlobHandle(carved.blob)) {
            resultBlob = carved.blob;
          } else {
            throw actionError("CSG/SDF carve kernel did not return a mesh or grid.", "internal_error");
          }
        }

        const invalidated = invalidateArtifacts(ctx, ["uv_mesh"], vid);
        vdata.writeBlob("base_mesh.glb", resultBlob);
        vdata.writeJson("cuts.json", { cuts, updated_at: nowIso() });
        return { ok: true, variant: vid, count: cuts.length, cuts, metrics: meshMetrics(ctx, resultBlob), invalidated };
      },
    },

    "mesh.sculpt_apply": {
      http: "POST /mesh/sculpt",
      title: "Apply Sculpt Edits",
      doc: "Record or apply non-destructive vertex sculpt displacements and automatically re-rig if needed.",
      effect: "project",
      undo: "snapshot",
      writes: ["base_mesh"],
      versionLabel: "Apply sculpt",
      pluginPerm: "projects",
      args: {
        type: "object",
        properties: {
          variant: { type: "string" },
          after_mesh: { type: "string" },
          layer_npz: { type: "string" },
          reset: { type: "boolean" },
          rerig: { type: "boolean" },
        },
      },
      async run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant);
        const vdata = ctx.variantData(vid);
        const hit = readBestMeshBlob(ctx, vid, ["textured", "uv", "base"]);
        if (!hit) throw actionError("No mesh found to sculpt.", "not_found");

        if (args.reset) {
          if (vdata.exists("sculpt_layer.npz")) vdata.remove("sculpt_layer.npz");
          return { ok: true, variant: vid, reset: true };
        }

        let layerBlob = args.layer_npz
          ? blobFromInput(ctx, args.layer_npz, "layer_npz")
          : (vdata.exists("sculpt_layer.npz") ? vdata.readBlob("sculpt_layer.npz") : null);

        let updatedBlob = hit.blob;
        if (args.after_mesh) {
          const afterBlob = blobFromInput(ctx, args.after_mesh, "after_mesh");
          const recorded = captureSculptLayer(ctx, hit.blob, afterBlob, layerBlob);
          if (isBlobHandle(recorded)) {
            layerBlob = recorded;
            vdata.writeBlob("sculpt_layer.npz", layerBlob);
          }
          updatedBlob = afterBlob;
        } else if (layerBlob) {
          const applied = applySculptLayer(ctx, hit.blob, layerBlob);
          if (!applied || !isBlobHandle(applied.mesh_blob)) {
            throw actionError("Sculpt layer application failed.", "internal_error");
          }
          updatedBlob = applied.mesh_blob;
          if (isBlobHandle(applied.layer_blob)) {
            vdata.writeBlob("sculpt_layer.npz", applied.layer_blob);
          }
        } else {
          throw actionError("Provide either after_mesh or layer_npz to apply sculpt edits.", "bad_request");
        }

        preserveSculptPositions(ctx, vdata, hit, updatedBlob);
        const hadRig = prepareRigRebuild(getVariantMeta(ctx, vid), vdata);
        invalidateArtifacts(ctx, ["rigged_mesh"], vid);
        patchVariantMeta(ctx, vid, { sculpted: true });
        let rerig = { rerigged: false, rerig_pending: false };
        if (args.rerig !== false && hadRig) {
          rerig = await rebuildRig(ctx, vid);
        }
        return { ok: true, variant: vid, file: hit.file, metrics: meshMetrics(ctx, updatedBlob), rerig };
      },
    },

    "mesh.inspect": {
      http: "POST /mesh/inspect",
      title: "Inspect 3D Mesh Views & Ray Pick",
      doc: "Render multi-angle inspection views (with pitch, focus, wireframe, unseen overlay) and optional 3D ray picking.",
      effect: "read",
      pluginPerm: "library",
      args: {
        type: "object",
        properties: {
          variant: { type: "string" },
          views: { type: "array" },
          size: { type: "integer", minimum: 64, maximum: 1024 },
          shading: { type: "string", enum: ["textured", "lit", "flat", "normal", "uv", "unseen"] },
          wireframe: { type: "boolean" },
          supersample: { type: "integer", minimum: 1, maximum: 4 },
          pitch_deg: { type: "number", minimum: -85, maximum: 85 },
          focus: { type: "string", enum: ["full", "head", "torso", "hands", "feet"] },
          unseen_overlay: { type: "boolean" },
          contact_sheet: { type: "boolean" },
          pick: { type: "object" },
        },
      },
      run(ctx, args = {}) {
        const vid = resolveVariant(ctx, args.variant);
        const hit = readBestMeshBlob(ctx, vid, ["rigged", "textured", "uv", "base"]);
        if (!hit) throw actionError("No mesh found to inspect.", "not_found");

        const size = clamp(Math.round(Number(args.size) || 256), 64, 1024);
        const pitchDeg = clamp(Number(args.pitch_deg ?? 10), -85, 85);
        const normalizeView = (v) => {
          const raw = typeof v === "string" ? v : (v && typeof v === "object" ? v.label : "");
          const low = String(raw || "").trim().toLowerCase();
          return low === "left" ? "side" : (low || "front");
        };
        const views = Array.isArray(args.views) && args.views.length > 0
          ? args.views.map(normalizeView)
          : ["front", "right", "back", "side"];

        const rendered = ctx.kernels.mesh_render_views({
          mesh: hit.blob,
          views,
          size,
          pitch_deg: pitchDeg,
          shading: args.shading || (args.unseen_overlay ? "unseen" : "textured"),
          wireframe: Boolean(args.wireframe),
          supersample: clamp(Math.round(Number(args.supersample) || 2), 1, 4),
          focus: args.focus || "full",
          unseen_overlay: Boolean(args.unseen_overlay),
        });

        let pickResult = null;
        if (args.pick && typeof args.pick === "object") {
          pickResult = ctx.kernels.mesh_ray_pick({
            mesh: hit.blob,
            width: Number(args.pick.width || size),
            height: Number(args.pick.height || size),
            x: Number(args.pick.x || 0),
            y: Number(args.pick.y || 0),
            yaw_deg: Number(args.pick.yaw_deg || 0),
            pitch_deg: Number(args.pick.pitch_deg ?? pitchDeg),
          });
        }

        const rawViews = Array.isArray(rendered && rendered.views) ? rendered.views : [];
        let sheetB64 = null;
        if (args.contact_sheet && rawViews.length > 0) {
          const tiles = rawViews.map((v, idx) => ({
            label: v.label || views[idx] || `view_${idx}`,
            image: v.blob,
          })).filter((t) => isBlobHandle(t.image));
          if (tiles.length > 0) {
            const sheet = ctx.kernels.image_contact_sheet({ tiles, title: `${vid} (${hit.stage})`, cols: Math.min(4, tiles.length) });
            if (sheet && isBlobHandle(sheet.blob)) {
              sheetB64 = bytesToBase64(ctx.blobs.read(sheet.blob));
            }
          }
        }

        return {
          ok: true,
          variant: vid,
          stage: hit.stage,
          metrics: meshMetrics(ctx, hit.blob),
          view_count: rawViews.length,
          views: rawViews.map((v, idx) => ({
            label: v.label || views[idx] || `view_${idx}`,
            image_b64: isBlobHandle(v.blob) ? bytesToBase64(ctx.blobs.read(v.blob)) : null,
          })),
          contact_sheet_b64: sheetB64,
          pick: pickResult,
        };
      },
    },
  };
}
