// Shared helpers for Character Studio (pure ES module, zero Node/browser globals).

import { actionError, defaultVariantName, isBlobHandle, toBytes } from "../shared-2d/common.js";
export const VARIANT_ID_RE = /^[a-z0-9][a-z0-9_-]{0,63}$/;

export function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

export function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

/** A triangle budget in 100..100000. */
export function clampFaces(n) {
  return clamp(Math.trunc(Number(n)), 100, 100000);
}

export function randomSeed() {
  return Math.floor(Math.random() * 0x7fffffff);
}

export function randHex(bytes = 4) {
  let out = "";
  for (let i = 0; i < bytes; i++) {
    out += Math.floor(Math.random() * 256).toString(16).padStart(2, "0");
  }
  return out;
}

export function nowIso() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
}

export function slugify(text, fallback = "item", maxLen = 48) {
  let out = "";
  let lastUs = true;
  const s = String(text || "").trim();
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    const isAsciiAlpha = (c >= 65 && c <= 90) || (c >= 97 && c <= 122);
    const isAsciiDigit = c >= 48 && c <= 57;
    if (isAsciiAlpha || isAsciiDigit) {
      out += s[i].toLowerCase();
      lastUs = false;
    } else if (!lastUs) {
      out += "_";
      lastUs = true;
    }
  }
  out = out.replace(/^_+|_+$/g, "");
  if (out.length > maxLen) out = out.slice(0, maxLen).replace(/_+$/g, "");
  return out || fallback;
}

export function cleanVariantId(raw) {
  const s = String(raw || "").trim().toLowerCase();
  if (!VARIANT_ID_RE.test(s)) {
    throw actionError(
      `Invalid variant id '${raw}': use lowercase letters, digits, '-' or '_'.`,
      "bad_request",
      { field: "variant" },
    );
  }
  return s;
}

export function resolveVariant(ctx, rawId, missingDetail = id => `Outfit or variant '${id}' not found.`) {
  const explicit = rawId !== undefined && rawId !== null ? String(rawId).trim() : "";
  const vid = explicit || ctx.project.activeVariant() || "default";
  const clean = cleanVariantId(vid);
  const existing = ctx.project.listVariants();
  if (explicit && Array.isArray(existing) && existing.length > 0 && !existing.includes(clean)) {
    throw actionError(missingDetail(clean), "not_found", { field: "variant" });
  }
  return clean;
}

export async function outfitWarnings(ctx, variant, change) {
  const value = await ctx.runHooks("outfit.warnings", { variant, change, lost: [], stale: [] });
  const clean = rows => Array.isArray(rows)
    ? rows.filter(row => typeof row === "string" && row.trim()).map(row => row.trim().slice(0, 200))
    : [];
  return { lost: clean(value?.lost), stale: clean(value?.stale) };
}

export function readProjectData(ctx) {
  const d = ctx.project.data();
  return d && typeof d === "object" && !Array.isArray(d) ? d : {};
}

export function getVariantMeta(ctx, vid) {
  const data = readProjectData(ctx);
  const variants = data.variants && typeof data.variants === "object" ? data.variants : {};
  const entry = variants[vid];
  const defaults = { id: vid, name: vid === "default" ? defaultVariantName(projectKind(ctx)) : vid };
  return entry && typeof entry === "object" && !Array.isArray(entry) ? { ...defaults, ...entry } : defaults;
}

export function patchVariantMeta(ctx, vid, patch) {
  const data = readProjectData(ctx);
  const variants = data.variants && typeof data.variants === "object" ? { ...data.variants } : {};
  const cur = variants[vid] && typeof variants[vid] === "object" ? { ...variants[vid] }
    : { id: vid, name: vid === "default" ? defaultVariantName(projectKind(ctx)) : vid };
  for (const k of Object.keys(patch)) {
    if (patch[k] === undefined) continue;
    cur[k] = patch[k];
  }
  if (patch.mesh_metrics) {
    const { vertices, triangles } = patch.mesh_metrics;
    cur.mesh_stats = { vertices, faces: triangles };
  }
  variants[vid] = cur;
  ctx.project.setData({ variants });
  return cur;
}

export function invalidateArtifacts(ctx, ids, vid) {
  const list = Array.isArray(ids) ? ids : [ids];
  return ctx.artifacts.invalidate(list, vid ? { variant: vid } : undefined);
}

/** Write an artifact's files (`{name: blob}`, relative to `lowpoly/` for this plugin's artifacts) and data
 * keys through the kernel (CONTRACTS §28): everything downstream of it is invalidated, the artifact's
 * other files stay. */
export function writeArtifact(ctx, id, { files = {}, data = {} } = {}, vid = null) {
  const named = {};
  for (const [name, blob] of Object.entries(files)) named[`lowpoly/${name}`] = blob;
  return ctx.artifacts.write(id, { files: named, data }, vid ? { variant: vid } : undefined);
}

export function meshAssetUrl(vid, file) {
  return `/api/plugins/lowpoly/asset/variant/${file}?variant=${encodeURIComponent(vid)}`;
}

/** "prop" or "character": the open project's kind. */
export function projectKind(ctx) {
  const info = ctx.project.info();
  return info && info.kind === "prop" ? "prop" : "character";
}

export function hasMvLayouts(data) {
  if (!data) return false;
  for (let i = 0; i < 6; i++) {
    if (!data.exists(`views/layouts/positions/view_${i}.png`)) return false;
    if (!data.exists(`views/layouts/normals/view_${i}.png`)) return false;
    if (!data.exists(`views/layouts/depth/view_${i}.png`)) return false;
  }
  return true;
}

export function blobFromInput(ctx, input, fieldName = "data") {
  if (isBlobHandle(input)) return input;
  if (input === null || input === undefined || input === "") {
    throw actionError(`Missing required ${fieldName}.`, "bad_request", { field: fieldName });
  }
  const bytes = toBytes(input);
  return ctx.blobs.create(bytes);
}

export function isGlbHeader(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  return u8.length >= 20 && u8[0] === 0x67 && u8[1] === 0x6c && u8[2] === 0x54 && u8[3] === 0x46;
}

export function parseGlbJson(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (!isGlbHeader(u8)) return null;
  const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const chunkLen = view.getUint32(12, true);
  const chunkType = view.getUint32(16, true);
  if (chunkType !== 0x4e4f534a || 20 + chunkLen > u8.length) return null;
  try {
    const dec = new TextDecoder("utf-8");
    return JSON.parse(dec.decode(u8.subarray(20, 20 + chunkLen)));
  } catch (_) {
    return null;
  }
}

export function glbHasCutout(bytes) {
  const doc = parseGlbJson(bytes);
  if (!doc || !Array.isArray(doc.materials)) return false;
  return doc.materials.some((m) => m && m.alphaMode === "MASK");
}

export function validateSafeRelName(raw, field = "name") {
  const s = String(raw || "").trim();
  if (!s || s.startsWith("/") || s.endsWith("/") || s.includes("\\") || s.includes(":") || s.includes("\0")) {
    throw actionError(`Unsafe file path '${raw}'.`, "bad_request", { field });
  }
  for (const seg of s.split("/")) {
    if (!seg || seg === "." || seg === ".." || seg.startsWith(".")) {
      throw actionError(`Unsafe segment '${seg}' in path '${raw}'.`, "bad_request", { field });
    }
  }
  return s;
}

export const MESH_FILES = {
  rigged: "rigged_mesh.glb",
  textured: "textured_mesh.glb",
  baked: "baked_raw.glb",
  uv: "uv_mesh.glb",
  base: "base_mesh.glb",
  hp: "hp_mesh.glb",
};

export function bestVariantMeshFile(vdata, preference = ["rigged", "textured", "uv", "base"]) {
  for (const stage of preference) {
    const fname = MESH_FILES[stage];
    if (fname && vdata.exists(fname)) {
      return { stage, file: fname };
    }
  }
  return null;
}

export function readBestMeshBlob(ctx, vid, preference = ["rigged", "textured", "uv", "base"]) {
  const vdata = ctx.variantData(vid);
  const hit = bestVariantMeshFile(vdata, preference);
  if (!hit) return null;
  return { ...hit, blob: vdata.readBlob(hit.file) };
}

export function stageLabel(stage) {
  const map = {
    rigged: "Rigged",
    textured: "Textured",
    baked: "Baked",
    uv: "UV Unwrapped",
    base: "Mesh",
    tpose: "T-Pose",
    concept: "Concept",
  };
  return map[stage] || "Empty";
}

export function modelToken(ctx, modelId, relFile = "") {
  const info = ctx.me.modelPath(modelId);
  if (!info || !info.token) return null;
  const base = info.token.replace(/\/+$/, "");
  return relFile ? `${base}/${relFile.replace(/^\/+/, "")}` : base;
}

export function resolveModelFile(ctx, modelId, relFile, { required = false, label = modelId } = {}) {
  const info = ctx.me.modelPath(modelId);
  if (!info || !info.installed) {
    if (required) {
      throw actionError(
        `${label} is not installed. Download '${modelId}' in Setup first.`,
        "unavailable",
        { status: 400 },
      );
    }
    return null;
  }
  const base = String(info.token || "").replace(/\/+$/, "");
  return relFile ? `${base}/${relFile.replace(/^\/+/, "")}` : base;
}

/** The worker's output blob named `key` (`$out_blobs[key]`), or null. */
export function outBlob(resp, key) {
  const outs = resp && typeof resp === "object" ? resp.$out_blobs : null;
  const v = outs && typeof outs === "object" ? outs[key] : null;
  return isBlobHandle(v) ? v : null;
}

/** A tuned value, declared as a `heuristic = true` setting in
 * plugin.toml; the kernel applies `POLYSPRITE_H_<ID>` over the saved value. */
export function heuristic(ctx, id) {
  const all = ctx.me.settings();
  if (!all || !(id in all)) throw new Error(`Heuristic '${id}' is not declared in plugin.toml.`);
  return all[id];
}

/** The worker memory flags from `/vram` (`{tier, te_on_cpu, low_vram, stepped_down}`). */
export function workerPolicy(ctx) {
  const info = ctx.gpu.vram();
  const pol = info && typeof info === "object" ? info.policy : null;
  return pol && typeof pol === "object" ? pol : {};
}

// Quality presets, the 3D rows (mesh, texture). Explicit request arguments override them.
export const QUALITY_PRESETS = {
  standard: {
    mesh: { octree: 256, octree_fine: 384, steps: 5 },
    texture: { paint_steps: 8, mv_steps: 5, mv_scheduler: "beta", mv_bg_ring: 1,
      mv_cfg: 1.0, mv_cfg_steps: 0, mv_tone_match: false },
  },
  fast: {
    mesh: { octree: 192, octree_fine: 256, steps: 3 },
    texture: { paint_steps: 4, mv_steps: 4, mv_scheduler: "flow", mv_bg_ring: 1,
      mv_cfg: 1.0, mv_cfg_steps: 0, mv_tone_match: false },
  },
};

export function normalizeQuality(raw) {
  const v = typeof raw === "string" ? raw.trim().toLowerCase() : "";
  return v === "fast" || v === "standard" ? v : null;
}

export async function qualityPreset(ctx, name = null) {
  const q = normalizeQuality(name) || (await ctx.call("studio.quality", {})).quality;
  return JSON.parse(JSON.stringify(QUALITY_PRESETS[q]));
}

/** {doc, tail}: the JSON and the bytes after it (the BIN chunk). */
export function glbParts(u8) {
  if (u8.length < 20 || u8[0] !== 0x67 || u8[1] !== 0x6c || u8[2] !== 0x54 || u8[3] !== 0x46) {
    throw new Error("Not a GLB 2 file.");
  }
  const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (view.getUint32(4, true) !== 2) throw new Error("Not a GLB 2 file.");
  if (view.getUint32(8, true) !== u8.length || view.getUint32(16, true) !== 0x4e4f534a) {
    throw new Error("Invalid GLB length or JSON chunk.");
  }
  const length = view.getUint32(12, true);
  const end = 20 + length;
  if (length % 4 || end > u8.length) throw new Error("Invalid GLB JSON length.");
  return { doc: JSON.parse(new TextDecoder("utf-8").decode(u8.subarray(20, end))), tail: u8.subarray(end) };
}

export function glbBytes(doc, tail) {
  let enc = new TextEncoder().encode(JSON.stringify(doc));
  const pad = (4 - (enc.length % 4)) % 4;
  if (pad) {
    const padded = new Uint8Array(enc.length + pad);
    padded.set(enc);
    padded.fill(0x20, enc.length);
    enc = padded;
  }
  const out = new Uint8Array(20 + enc.length + tail.length);
  const view = new DataView(out.buffer);
  out.set([0x67, 0x6c, 0x54, 0x46], 0);
  view.setUint32(4, 2, true);
  view.setUint32(8, out.length, true);
  view.setUint32(12, enc.length, true);
  view.setUint32(16, 0x4e4f534a, true);
  out.set(enc, 20);
  out.set(tail, 20 + enc.length);
  return out;
}

/** The model without its animation clips, or without those whose name `dropped` picks; the skeleton and weights stay. */
export function withoutClips(bytes, dropped = () => true) {
  const { doc, tail } = glbParts(bytes);
  doc.animations = (doc.animations ?? []).filter(({ name }) => !dropped(name));
  if (!doc.animations.length) delete doc.animations;
  return glbBytes(doc, tail);
}

/** Textured materials get metallicFactor 0 (glTF's
 * default is 1); everything else is kept. Returns the bytes unchanged when nothing changed. */
export function nonmetallicAtlas(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const { doc, tail } = glbParts(u8);
  let changed = false;
  for (const m of Array.isArray(doc.materials) ? doc.materials : []) {
    const pbr = m && m.pbrMetallicRoughness;
    if (pbr && "baseColorTexture" in pbr && pbr.metallicFactor !== 0) {
      pbr.metallicFactor = 0.0;
      changed = true;
    }
  }
  return changed ? glbBytes(doc, tail) : u8;
}

/** {vertices, faces} from the accessor counts, or null. */
export function meshStats(bytes) {
  const doc = parseGlbJson(bytes);
  if (!doc) return null;
  const acc = doc.accessors;
  const meshes = doc.meshes;
  if (!Array.isArray(acc) || !Array.isArray(meshes)) return null;
  const count = (i) => (Number.isInteger(i) && i >= 0 && i < acc.length && acc[i] && Number.isInteger(acc[i].count) && acc[i].count >= 0
    ? acc[i].count : 0);
  let verts = 0;
  let faces = 0;
  for (const m of meshes) {
    for (const prim of (m && Array.isArray(m.primitives) ? m.primitives : [])) {
      if (!prim || typeof prim !== "object") continue;
      const attrs = prim.attributes && typeof prim.attributes === "object" ? prim.attributes : {};
      if ("POSITION" in attrs) verts += count(attrs.POSITION);
      if ("indices" in prim) faces += Math.floor(count(prim.indices) / 3);
    }
  }
  return verts === 0 && faces === 0 ? null : { vertices: verts, faces };
}
