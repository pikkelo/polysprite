import { data2d } from "../shared-2d/defaults_2d.js";
import { cachedFileDims } from "../shared-2d/images_2d.js";
import { effectiveConceptPalette, summary } from "../shared-2d/palette.js";
import { PROP_CATEGORIES, PROP_VIEWS } from "../shared-2d/presets.js";

export const CONCEPT_API = "/api/plugins/concept";

export function state2d(ctx) {
  const project = ctx.project.info();
  const d = data2d(ctx);
  if (!project) {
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
      style_refs: [],
      style_ref_strength: 0.0,
      main_concept_id: null,
      main_concept_pinned: false,
      active_variant: "default",
      variants: [{ outfit_kind: "full", double_sided: false, keep_size: false, ...d.variants.default, id: "default" }],
      concept_url: null,
      concept_size: null,
      seed: null,
      project: null,
    };
  }
  const files = ctx.projectData;
  const active = ctx.project.activeVariant() || "default";
  const variants = ctx.project.listVariants().map(id => {
    const row = d.variants?.[id] || {};
    return {
      outfit_kind: "full", double_sided: false, keep_size: false,
      ...row, id,
    };
  });
  const projectPath = project.path || "";
  const concepts = (d.concepts || []).filter(row => files.exists("concepts/" + row.id + "/image.png")).map(row => {
    const { id, seed, width, height, revision, meta, post_cfg, edited_pixels } = row;
    const url = CONCEPT_API + "/concepts/" + id + "/image?revision=" + encodeURIComponent(`${projectPath}:${revision}`);
    return {
      id, seed, width, height, revision, meta, post_cfg, url,
      edited_pixels: Boolean(edited_pixels),
      palette: summary(effectiveConceptPalette(meta, post_cfg)),
    };
  });
  const style_refs = (d.style_refs || [])
    .filter((row) => row && row.id && files.exists("style_refs/" + row.id + ".png"))
    .map((row) => ({
      id: row.id,
      revision: row.revision ?? 1,
      url: CONCEPT_API + "/concept/style-refs/" + encodeURIComponent(row.id) + "/image?revision=" + (row.revision ?? 1),
    }));
  const mainRow = concepts.find(row => row.id === d.main_concept_id) || concepts[concepts.length - 1] || null;
  const conceptInfo = cachedFileDims(ctx, projectPath, "p", files, "concept.png");
  const concept_url = mainRow
    ? mainRow.url
    : (conceptInfo.exists ? CONCEPT_API + "/concept/image?revision=" + encodeURIComponent(`${projectPath}:${conceptInfo.modified}`) : null);
  const concept_size = conceptInfo.dims || (mainRow && mainRow.width > 0 && mainRow.height > 0 ? [mainRow.width, mainRow.height] : null);
  const category = d.character.category || "other";
  const propCategory = PROP_CATEGORIES[category] || PROP_CATEGORIES.other;
  const propView = Object.hasOwn(PROP_VIEWS, d.character.view) ? d.character.view : propCategory.view;
  return {
    kind: project.kind,
    character: d.character,
    meta: d.meta,
    ref_meta: d.ref_meta,
    seed_locks: d.seed_locks,
    bake_cfg: d.bake_cfg,
    refine_cfg: d.refine_cfg,
    mesh_source: d.mesh_source,
    max_faces: d.variants?.[active]?.max_faces,
    prop: project.kind === "prop" ? { ...d.prop, category, view: propView, categories: PROP_CATEGORIES } : undefined,
    post_cfg: d.post_cfg,
    concepts,
    style_refs,
    style_ref_strength: Number.isFinite(Number(d.style_ref_strength)) ? Number(d.style_ref_strength) : 0.0,
    style_sliders: d.style_sliders,
    main_concept_id: d.main_concept_id,
    main_concept_pinned: d.main_concept_pinned === true,
    active_variant: active,
    variants,
    concept_url,
    concept_size,
    seed: d.concept_seed ?? null,
    project: { ...project, exists: true },
  };
}
