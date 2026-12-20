import { getVariantMeta, randHex, readProjectData, resolveVariant, VARIANT_ID_RE } from "./common.js";
import { actionError } from "../shared-2d/common.js";

export const FIXES_FILE = "weight_fixes.npz";
export const LOW_POLY_FILES = ["uv_mesh.glb", "base_mesh.glb"];
const DEFAULT_CLIPS = ["Idle_Breathe", "Idle_Alert", "Walk_Cycle", "Run_Cycle", "Jump_Arc", "Attack_Slash", "Wave_Hello"];

export function readFirst(files, names) {
  for (const name of names) {
    if (files.exists(name)) return files.readBlob(name);
  }
  return null;
}

export function prepareRigRebuild(meta, files) {
  // Writing the texture invalidates the rigged output, which may hold the only skin.
  if (meta.rig_info && meta.rig_info.preset !== "prop_parts" && !files.exists("rig_skin.glb") && files.exists("rigged_mesh.glb")) {
    files.writeBlob("rig_skin.glb", files.readBlob("rigged_mesh.glb"));
  }
  return Boolean(meta.rig_info || meta.rerig_pending) || files.exists("rigged_mesh.glb") || files.exists("rig.json");
}

export function skeletonSignature(ctx, positions) {
  if (!Array.isArray(positions) || !positions.length ||
      !positions.every(point => Array.isArray(point) && point.length === 3 && point.every(Number.isFinite))) return null;
  const bytes = new Uint8Array(positions.length * 3 * 8);
  const view = new DataView(bytes.buffer);
  let offset = 0;
  for (const position of positions) {
    for (const value of position) {
      const scaled = value * 1e5;
      if (!Number.isFinite(scaled)) return null;
      const lower = Math.floor(scaled);
      const rounded = scaled - lower === 0.5 && lower % 2 === 0 ? lower : Math.round(scaled);
      view.setBigInt64(offset, BigInt(rounded), true);
      offset += 8;
    }
  }
  return ctx.kernels.hash_sha256({ data: bytes }).sha256.slice(0, 16);
}

export function rigVariant(ctx, variant, missingDetail) {
  const id = resolveVariant(ctx, variant, missingDetail);
  const meta = getVariantMeta(ctx, id);
  const info = meta.rig_info ?? {};
  const clips = meta.selected_clips ?? [...DEFAULT_CLIPS];
  return {
    id,
    meta,
    info,
    clips,
    preset: info.preset ?? meta.rerig_pending?.preset ?? "mixamo_22",
    bakesAnims: Array.isArray(info.animations) ? info.animations.length > 0
      : meta.rerig_pending?.animations ?? true,
    files: ctx.variantData(id),
  };
}

export function propVariant(ctx, variant) {
  if (variant != null && variant !== "" && (variant.trim() !== variant || !VARIANT_ID_RE.test(variant))) {
    throw actionError("Invalid variant id.", "bad_request", { field: "variant",
      fix: { tool: "get_state", args: {}, needs_user_ok: false } });
  }
  return rigVariant(ctx, variant, id => `Variant '${id}' not found.`);
}

export function sourceMesh(ctx, files) {
  const mesh = readFirst(files, ["textured_mesh.glb", ...LOW_POLY_FILES]);
  if (!mesh) throw actionError("Generate or import a low-poly mesh first.");
  return ctx.kernels.mesh_rig_prepare({ mesh }).blob;
}

export function meshUrl(variant, file = "rigged_mesh.glb") {
  return `/api/plugins/lowpoly/asset/variant/${file}?variant=${encodeURIComponent(variant)}&t=${randHex(3)}`;
}

export function objectName(ctx) {
  const character = readProjectData(ctx).character ?? {};
  const name = character.object_name ?? character.character_name;
  return typeof name === "string" ? name : "";
}

export function partsContext(ctx, mesh) {
  return { mesh, name: objectName(ctx), band_frac: 0.02, tiny_frac: 0.04 };
}

export function animationFiles(files) {
  return files.list("anims")
    .filter(name => /^anims\/[^/]+\.npz$/.test(name))
    .sort()
    .map(name => ({ id: name.slice(6, -4), data: files.readBlob(name) }));
}

const CLIP_RECORDS = "anims/clips.json";

/** What the user chose for each clip, by clip id. It is kept apart from the motion, so a clip that is only in the
 *  model stays there and follows later changes to the rig. A record can outlive its clip: the clip may come back.
 *  A clip the model holds is deleted by its record, so the model isn't loaded again under strokes not applied yet, and
 *  a new bake doesn't bring the clip back. */
export function clipRecords(files) {
  return files.exists(CLIP_RECORDS) ? files.readJson(CLIP_RECORDS) : {};
}

export function setClipRecord(files, id, record) {
  files.writeJson(CLIP_RECORDS, { ...clipRecords(files), [id]: record });
}

export function dropClipRecord(files, id) {
  const { [id]: dropped, ...rest } = clipRecords(files);
  if (dropped) files.writeJson(CLIP_RECORDS, rest);
}

/** Choosing clips by name brings back the deleted ones among them. */
export function restoreClips(files, names) {
  const wanted = new Set(names.map(name => name.toLowerCase()));
  const records = Object.entries(clipRecords(files));
  const kept = records.filter(([id, { deleted }]) => !(deleted && wanted.has(id)));
  if (kept.length < records.length) files.writeJson(CLIP_RECORDS, Object.fromEntries(kept));
}

export function variantArgs(properties = {}, required = []) {
  return { type: "object", properties: { variant: { type: ["string", "null"] }, ...properties }, required };
}
