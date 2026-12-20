// The open project's pictures and meshes for the agent's look-at-results tools, read through the
// library (the studio plugin never opens another plugin's files directly).
//
// They are session fields of the project and of each outfit: the
// concept, each outfit's T-pose and its meshes hp / lp / baked_raw / final / rigged, the prop parts
// (outfits/<oid>/parts.json) and the bake visibility sidecar (outfits/<oid>/bake_seen.png). The
// kernel keeps an outfit as a variant with its files under variants/<vid>/lowpoly/.
// The lowpoly plugin's summary lists each as a library asset with the ID below.

export const MESH_FILES = {
  hp: "hp_mesh.glb",
  lp: "base_mesh.glb",
  baked_raw: "baked_raw.glb",
  final: "textured_mesh.glb",
  rigged: "rigged_mesh.glb",
};

/** The asset name of the project concept. */
export const CONCEPT_ASSET = "concept";

/** A file of a variant: `variant:<vid>/lowpoly/<name>`. */
export function variantAssetId(vid, name) {
  return `variant:${vid}/lowpoly/${name}`;
}

/** A stored concept iteration (results/concepts/<id>: image.png). */
export function conceptAssetId(conceptId) {
  return `concept:${conceptId}`;
}

/** The open project: {path, kind, data, ids (Set of its asset ids)}. */
export async function openProjectFiles(ctx) {
  const info = ctx.project.info();
  if (!info) throw new ActionError("No project is currently open.", { code: "not_found", status: 404 });
  const item = await ctx.library.info(info.path);
  const ids = new Set(((item && item.assets) || []).map((a) => a.id));
  return { path: info.path, kind: info.kind, data: ctx.project.data() || {}, ids };
}

/** The named variant (the active one when left out) or not_found. */
export function requireVariant(ctx, variant) {
  const s = String(variant ?? "").trim();
  const vid = s || ctx.project.activeVariant();
  if (!(ctx.project.listVariants() || []).includes(vid)) {
    throw new ActionError(`Outfit '${vid}' not found.`, { code: "not_found", status: 404 });
  }
  return vid;
}

/** The asset ids by kind ({kind: assetId}) for the meshes the variant has. */
export function variantMeshes(files, vid) {
  const out = {};
  for (const [kind, name] of Object.entries(MESH_FILES)) {
    const id = variantAssetId(vid, name);
    if (files.ids.has(id)) out[kind] = id;
  }
  const unwrapped = variantAssetId(vid, "uv_mesh.glb");
  if (files.ids.has(unwrapped)) out.lp = unwrapped;
  return out;
}

/** The variant's own fields in the project data (the outfit's session fields). */
export function variantFields(files, vid) {
  const variants = files.data.variants && typeof files.data.variants === "object" ? files.data.variants : {};
  const v = variants[vid];
  return v && typeof v === "object" ? v : {};
}

/** Read an asset of the open project: {blob, bytes}. */
export async function readAsset(ctx, files, id) {
  const blob = await ctx.library.readAssetBlob(files.path, id);
  return { blob, bytes: new Uint8Array(ctx.blobs.read(blob)) };
}
