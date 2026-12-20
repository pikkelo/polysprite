import {
  DEFAULT_PROMPT, DEFAULT_TPOSE_NEGATIVE, DEFAULT_TPOSE_PROMPT, PROP_CLEAN_NEGATIVE,
  PROP_CLEAN_PROMPT, PROP_DEFAULT_NEGATIVE, PROP_DEFAULT_PROMPT, defaultPortraitPostCfg, defaultPostCfg,
  defaultScenePostCfg, defaultTexCfg,
} from "./presets.js";

// A new project's style sliders; the user may remove them or add their own.
const DEFAULT_STYLE_SLIDERS = [
  { left: "Realistic", right: "Toy", words: ["realistic", "toy-like"] },
  { left: "Flat", right: "Shaded", words: ["flat shading", "detailed shading"] },
];

export const seedLockAction = (...cards) => ({
  http: "POST /seed-lock",
  title: "Keep a card's seed",
  doc: "Save the seed for this card in the project. A negative seed returns it to Random.",
  effect: "project", undo: "keep", agent: false,
  args: {
    type: "object", required: ["card", "seed"], additionalProperties: false,
    properties: { card: { type: "string", enum: cards }, seed: { type: "integer", minimum: -1 } },
  },
  run(ctx, { card, seed }) {
    ctx.project.setData({ seed_locks: { ...ctx.project.data()?.seed_locks, [card]: seed } });
    return { seed };
  },
});

export function character2dInitData(kind = "character") {
  const prop = kind === "prop";
  const prompt = prop ? PROP_DEFAULT_PROMPT : DEFAULT_PROMPT;
  const negative = prop ? PROP_DEFAULT_NEGATIVE : "";
  return {
    character: { character_name: "", gender_tag: prop ? "none" : "1other", appearance_tags: "",
      notes: "", category: "other", view: "auto" },
    concepts: [],
    style_refs: [],
    style_ref_strength: 0.0,
    style_sliders: DEFAULT_STYLE_SLIDERS,
    main_concept_id: null,
    main_concept_pinned: false,
    concept_seed: null,
    mesh_source: "auto",
    raw_concept_is_1x: false,
    cutout_manual: false,
    meta: { prompt, negative, steps: 8, cfg: 1, width: 704, height: 704 },
    ref_meta: { prompt: prop ? PROP_CLEAN_PROMPT : DEFAULT_TPOSE_PROMPT,
      negative: prop ? PROP_CLEAN_NEGATIVE : DEFAULT_TPOSE_NEGATIVE, ref_source: "concept" },
    post_cfg: defaultPostCfg(),
    portrait_post_cfg: defaultPortraitPostCfg(),
    scene_post_cfg: defaultScenePostCfg(),
    portraits: {},
    portrait_crown: {},
    custom_expressions: [],
    scenes: [],
  };
}

export function tposeMode(kind, id, outfit, mode = outfit?.tpose_mode) {
  if (kind === "prop" || id === "default") return "from_concept";
  return outfit?.outfit_kind === "garment" || mode !== "from_concept" ? "cloth_swap" : "from_concept";
}

export function tposeClothes(args, outfit, swap) {
  return {
    outfit_prompt: args.outfit_prompt ?? (swap ? outfit?.outfit_prompt : ""),
    outfit_negative: args.outfit_negative ?? (swap ? outfit?.outfit_negative : ""),
  };
}

export function tposeSettings(data, id) {
  const row = data.variants[id];
  return { ...(row?.ref_meta ?? data.ref_meta), ...row?.tpose_build };
}

export function data2d(ctx) {
  const info = ctx.project.info();
  const kind = info?.kind || "character";
  const data = info ? (ctx.project.data() || {}) : {};
  const base = { id: "default", name: kind === "prop" ? "Default Variant" : "Default Outfit",
    tex_cfg: defaultTexCfg(), paint_palette: { source: "none" } };
  return {
    ...character2dInitData(kind), ...data,
    variants: { ...data.variants, default: { ...base, ...data.variants?.default } },
  };
}
