import { removeBackgroundAction, styleSlidersAction } from "../shared-2d/pictures.js";
import { data2d, seedLockAction } from "../shared-2d/defaults_2d.js";
import { actionError } from "../shared-2d/common.js";
import { itemCfg } from "./item_cfg.js";
import { PROP_CATEGORIES, PROP_VIEWS, validateBakeCfg } from "../shared-2d/presets.js";
import { state2d } from "./state_2d.js";

const string = { type: "string" };
const identityProps = Object.fromEntries(
  ["character_name", "gender_tag", "appearance_tags", "notes", "category", "view"].map(key => [key, string]),
);

function choice(raw, options, label, field) {
  if (raw == null) return null;
  const value = raw.trim().toLowerCase();
  if (!options.includes(value)) {
    throw actionError("Unknown " + label + " '" + value + "': use " + options.join(", ") + ".", "bad_request", { field });
  }
  return value;
}

export function setIdentity(ctx, args, followName = false) {
  const category = choice(args.category, Object.keys(PROP_CATEGORIES), "prop category", "category");
  const view = choice(args.view, ["auto", ...Object.keys(PROP_VIEWS)], "prop view", "view");
  const data = data2d(ctx);
  const project = ctx.project.info();
  const prop = project.kind === "prop";
  const character = { ...data.character };
  const previous = character.category || "other";
  if (args.character_name != null) character.character_name = args.character_name.trim();
  if (args.gender_tag != null) character.gender_tag = args.gender_tag.trim() || "1other";
  if (args.appearance_tags != null) character.appearance_tags = args.appearance_tags.trim();
  if (args.notes != null) character.notes = args.notes;
  if (category != null) character.category = category;
  if (view != null) character.view = view;
  if (prop) character.gender_tag = "none";
  if (args.size_dim != null && !["height", "width", "length"].includes(args.size_dim)) {
    throw actionError("size_dim is 'height', 'width' or 'length'.", "bad_request", { field: "size_dim" });
  }
  if (args.size_m != null && (args.size_m <= 0.01 || args.size_m > 500)) {
    throw actionError("size_m must be between 0.01 and 500 metres.", "bad_request", { field: "size_m" });
  }
  const patch = { character };
  if (prop && ((category != null && category !== previous) || args.size_m != null || args.size_dim != null)) {
    const def = PROP_CATEGORIES[character.category] || PROP_CATEGORIES.other;
    const current = category != null && category !== previous ? null : data.prop;
    patch.prop = {
      size_dim: args.size_dim ?? current?.size_dim ?? def.size_dim,
      size_m: args.size_m == null ? current?.size_m ?? def.size_m : Number(args.size_m.toFixed(4)),
    };
  }
  ctx.project.setData(patch);
  if (followName && args.character_name != null && project.untitled && character.character_name) {
    ctx.project.followTitle(Array.from(character.character_name).slice(0, 80).join(""));
  }
  return state2d(ctx);
}

export function pixelConfig(ctx, args) {
  const d = data2d(ctx);
  const patch = {};
  if (args.style_ref_strength != null) patch.style_ref_strength = Math.max(-1.0, Math.min(1.5, args.style_ref_strength));
  for (const type of ["portrait", "scene"]) {
    const key = type + "_post_cfg";
    if (args[key] != null) patch[key] = itemCfg(type, d[key], args[key]);
  }
  if (args.bake_cfg != null) patch.bake_cfg = { ...d.bake_cfg, ...validateBakeCfg(args.bake_cfg) };
  if (args.refine_cfg != null) {
    patch.refine_cfg = { ...d.refine_cfg, ...args.refine_cfg };
  }
  if (args.mesh_source?.trim()) {
    patch.mesh_source = choice(args.mesh_source, ["auto", "tpose", "concept"], "mesh source", "mesh_source");
  }
  if (!Object.values(args).some(v => v != null)) {
    throw actionError("Nothing to change: give a settings object, mesh_source or max_faces.");
  }
  if (Object.keys(patch).length) ctx.project.setData(patch);
  if (args.max_faces != null) {
    const id = ctx.project.activeVariant() || "default";
    const variants = d.variants || {};
    const row = { ...variants[id], id, max_faces: Math.max(100, Math.min(100000, args.max_faces)) };
    ctx.project.setData({ variants: { ...variants, [id]: row } });
  }
  return state2d(ctx);
}

export function buildIdentityActions() {
  const objectOrNull = { type: ["object", "null"] };
  return {
    "character.meta": {
      http: "POST /character/meta",
      title: "Set name, appearance and notes",
      doc: "Rename the character or prop, and set its appearance tags and notes.",
      group: "concept",
      effect: "project",
      undo: "snapshot",
      args: { type: "object", properties: identityProps, additionalProperties: false },
      run: (ctx, args) => setIdentity(ctx, args, true),
    },
    "concept.seed_lock": seedLockAction("concept"),
    "concept.remove_background": removeBackgroundAction,
    "concept.style_sliders": { http: "POST /concept/style-sliders", ...styleSlidersAction(state2d) },
    "pixel.config": {
      http: "POST /pixel-config",
      title: "Save pixel and workspace settings",
      doc: "Save pixel post-processing and workspace configuration.",
      group: "concept",
      effect: "project",
      undo: "keep",
      args: {
        type: "object",
        properties: {
          style_ref_strength: { type: "number" },
          portrait_post_cfg: objectOrNull,
          scene_post_cfg: objectOrNull,
          bake_cfg: objectOrNull,
          refine_cfg: objectOrNull,
          mesh_source: { type: ["string", "null"] },
          max_faces: { type: ["integer", "null"] },
        },
        additionalProperties: false,
      },
      run: pixelConfig,
    },
  };
}
