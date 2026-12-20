import { hasMvLayouts } from "./common.js";
import { data2d, tposeMode, tposeSettings } from "../shared-2d/defaults_2d.js";
import { cachedFileDims } from "../shared-2d/images_2d.js";
import { listConceptsSafe } from "../shared-2d/concept_bridge.js";
import { PROP_CATEGORIES, PROP_VIEWS } from "../shared-2d/presets.js";
import { skeletonSignature } from "./rig_files.js";

export const LOWPOLY_API = "/api/plugins/lowpoly";
export const CONCEPT_API = "/api/plugins/concept";

const BASE_VARIANT_STRENGTH = 0.35;

export function tposeStrength(data, id, swap, explicit) {
  const outfit = data.variants[id] || {};
  const start = swap && id !== "default" && outfit.outfit_kind !== "garment" ? BASE_VARIANT_STRENGTH : 1;
  const saved = outfit.ref_strengths
    ? outfit.ref_strengths[swap ? "cloth_swap" : "from_concept"]
    : data.ref_meta.ref_strength;
  return { ref_strength: explicit ?? saved ?? start, ref_strength_default: start };
}

export async function state2d(ctx) {
  const project = ctx.project.info();
  const d = data2d(ctx);
  if (!project) {
    const conceptList = await listConceptsSafe(ctx);
    return {
      kind: "character",
      character: d.character,
      meta: d.meta,
      ref_meta: d.ref_meta,
      bake_cfg: d.bake_cfg,
      refine_cfg: d.refine_cfg,
      mesh_source: d.mesh_source,
      max_faces: d.variants?.default?.max_faces,
      post_cfg: d.post_cfg,
      concepts: [],
      concept_plugin_enabled: conceptList.available,
      main_concept_id: null,
      main_concept_pinned: false,
      active_variant: "default",
      variants: [{
        outfit_kind: "full", double_sided: false, keep_size: false, skeleton_source: null, weight_method: "transfer",
        ...d.variants.default, id: "default", base_skeleton_stale: false, has_tpose: false,
        has_hp_mesh: false, has_lp_mesh: false, has_final_mesh: false, tpose_url: null,
        swap_palette_sig: null, has_mv_layouts: false,
      }],
      concept_url: null,
      custom_ref_url: null,
      concept_size: null,
      tpose_size: null,
      has_tpose: false,
      tpose_seed: null,
      paint_seed: null,
      seed: null,
      project: null,
    };
  }
  const files = ctx.projectData;
  const active = ctx.project.activeVariant() || "default";
  const outfit = d.variants[active];
  const swap = tposeMode(project.kind, active, outfit) === "cloth_swap";
  const defaultSig = skeletonSignature(ctx, d.variants.default.rig_info?.joint_positions);
  const variants = ctx.project.listVariants().map(id => {
    const row = d.variants?.[id] || {};
    const vfiles = ctx.variantData(id);
    const hasTpose = vfiles.exists("tpose.png");
    const baseSig = id !== "default" && row.skeleton_source === "default" ? row.rig_info?.base_skeleton_sig : null;
    const tposeUrl = hasTpose ? LOWPOLY_API + "/variants/" + encodeURIComponent(id) + "/tpose?revision="
      + encodeURIComponent(`${project.path}:${vfiles.stat("tpose.png")?.modified ?? ""}`) : null;
    return {
      outfit_kind: "full", double_sided: false, keep_size: false, skeleton_source: null, weight_method: "transfer",
      ...row, id, tpose_mode: tposeMode(project.kind, id, row), base_skeleton_stale: baseSig != null && baseSig !== defaultSig, has_tpose: hasTpose,
      has_hp_mesh: vfiles.exists("hp_mesh.glb"),
      has_lp_mesh: vfiles.exists("uv_mesh.glb") || vfiles.exists("base_mesh.glb"),
      has_final_mesh: vfiles.exists("textured_mesh.glb"),
      swap_palette_sig: row.swap_palette_sig ?? null,
      has_mv_layouts: hasMvLayouts(vfiles),
      tpose_url: tposeUrl,
      // what the 2D tools edit
      tpose_picture_url: tposeUrl && row.tpose_blocks ? tposeUrl + "&own_pixels=1" : tposeUrl,
    };
  });
  const projectPath = project.path || "";
  const tposeInfo = cachedFileDims(ctx, projectPath, `v:${active}`, ctx.variantData(active), "tpose.png");
  const hasCustomRef = files.exists("custom_ref.png");
  const customRefMod = hasCustomRef ? (files.stat?.("custom_ref.png")?.modified ?? "") : "";
  const custom_ref_url = hasCustomRef
    ? LOWPOLY_API + "/tpose/custom-ref?revision=" + encodeURIComponent(`${projectPath}:${customRefMod}`)
    : null;
  const conceptList = await listConceptsSafe(ctx);
  const concepts = (d.concepts || [])
    .filter(row => conceptList.items.some(it => it.id === row.id))
    .map(row => {
      const item = conceptList.items.find(it => it.id === row.id);
      const { id, seed, width, height, revision, meta, post_cfg } = row;
      const url = CONCEPT_API + "/concepts/" + id + "/image?revision=" + encodeURIComponent(`${projectPath}:${revision}`);
      return { id, seed, width, height, revision, meta, post_cfg, url, palette: item?.palette };
    });
  const mainId = conceptList.main_id ?? d.main_concept_id;
  const mainRow = concepts.find(row => row.id === mainId) || concepts[concepts.length - 1] || null;
  const fallbackConcept = !mainRow && conceptList.available ? cachedFileDims(ctx, projectPath, "p", files, "concept.png") : null;
  const concept_url = mainRow
    ? mainRow.url
    : (fallbackConcept?.exists ? CONCEPT_API + "/concept/image?revision=" + encodeURIComponent(`${projectPath}:${fallbackConcept.modified}`) : null);
  const concept_size = (mainRow && mainRow.width > 0 && mainRow.height > 0)
    ? [mainRow.width, mainRow.height]
    : (fallbackConcept?.dims ?? null);
  const category = d.character.category || "other";
  const propCategory = PROP_CATEGORIES[category] || PROP_CATEGORIES.other;
  const propView = Object.hasOwn(PROP_VIEWS, d.character.view) ? d.character.view : propCategory.view;
  return {
    kind: project.kind,
    character: d.character,
    meta: d.meta,
    ref_meta: { ...tposeSettings(d, active), ...tposeStrength(d, active, swap), lock_base_seed: outfit?.lock_base_seed !== false },
    seed_locks: { ...d.seed_locks, tpose: d.variants[active]?.tpose_seed_lock ?? -1 },
    bake_cfg: d.bake_cfg,
    refine_cfg: d.refine_cfg,
    mesh_source: d.mesh_source,
    max_faces: d.variants?.[active]?.max_faces,
    prop: project.kind === "prop" ? { ...d.prop, category, view: propView, categories: PROP_CATEGORIES } : undefined,
    post_cfg: d.post_cfg,
    concepts,
    concept_plugin_enabled: conceptList.available,
    main_concept_id: mainId,
    style_ref_count: d.style_refs.length,
    style_sliders: d.style_sliders,
    main_concept_pinned: d.main_concept_pinned === true,
    active_variant: active,
    variants,
    concept_url,
    custom_ref_url,
    concept_size,
    tpose_size: tposeInfo.dims,
    has_tpose: tposeInfo.exists,
    tpose_seed: d.variants?.[active]?.tpose_seed ?? null,
    paint_seed: d.variants?.[active]?.paint_seed ?? null,
    seed: d.concept_seed ?? null,
    project: { ...project, exists: true },
  };
}
