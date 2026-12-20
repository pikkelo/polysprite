import { data2d, seedLockAction } from "../shared-2d/defaults_2d.js";
import { actionError, defaultVariantName } from "../shared-2d/common.js";
import { editorState, variantName } from "./editor_state.js";
import { encodeRgba, imageSize, randHex } from "../shared-2d/generate2d.js";
import { base64, decodeBase64, fit, imageReply, png, query, readBlob } from "../shared-2d/images_2d.js";
import { PROP_CATEGORIES, PROP_VIEWS, defaultTexCfg, validateBakeCfg } from "../shared-2d/presets.js";
import { offSheet, onSheet } from "../shared-2d/sheets.js";
import { state2d, tposeStrength } from "./state_2d.js";
import { INPAINT_ARGS, PICTURE_ARGS, RESTYLE_ARGS, cutoutLayers, editedPicture, styleSlidersAction } from "../shared-2d/pictures.js";

const STATE_FIX = { tool: "get_state", args: {}, needs_user_ok: false };
const ID = /^[a-z0-9_-]{1,200}$/;
const RESERVED = /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])$/;
const string = { type: "string" };
const boolean = { type: "boolean" };

const missing = id => actionError("Outfit '" + id + "' not found.", "not_found", { fix: STATE_FIX });
const modes = { enum: ["auto", "cloth_swap", "from_concept"] };
const outfitFields = {
  name: string, outfit_prompt: string, outfit_negative: string, tpose_mode: modes,
  outfit_kind: { enum: ["full", "garment"] }, source_concept_id: string, double_sided: boolean, keep_size: boolean,
};

function nameOf(raw) {
  const name = raw.trim();
  if (!name) throw actionError("Enter an outfit name.", "bad_request", { field: "name" });
  if (Array.from(name).length > 120) throw actionError("An outfit name is at most 120 characters.", "bad_request", { field: "name" });
  return name;
}

export function variantId(ctx, raw) {
  const id = raw?.trim() || ctx.project.activeVariant();
  if (!ctx.project.listVariants().includes(id)) throw missing(id);
  return id;
}

export function updateVariant(ctx, id, patch) {
  const variants = data2d(ctx).variants || {};
  const row = { ...variants[id], ...patch, id };
  ctx.project.setData({ variants: { ...variants, [id]: row } });
  return row;
}

// A new T-pose picture and what is known of it: its seed, its warning, and the blocks its pixels are stored in when it
// is pixel art (frameSheet's). Whatever is not given is cleared with the picture before it.
export async function saveTpose(ctx, id, image, known = {}) {
  await ctx.artifacts.write("tpose", { files: { "lowpoly/tpose.png": image } }, { variant: id });
  updateVariant(ctx, id, { tpose_build: null, tpose_seed: null, tpose_warning: null, tpose_blocks: null, tpose_palette: null, ...known });
}

function outfitPatch(args) {
  const patch = {};
  if (args.name != null) patch.name = nameOf(args.name);
  for (const k of ["outfit_prompt", "outfit_negative"]) {
    if (args[k] != null) patch[k] = args[k].trim();
  }
  for (const k of ["outfit_kind", "double_sided", "keep_size", "tpose_mode"]) {
    if (args[k] != null) patch[k] = args[k];
  }
  if (args.source_concept_id != null) patch.source_concept_id = args.source_concept_id.trim() || null;
  if (args.outfit_kind != null && args.keep_size == null) patch.keep_size = args.outfit_kind === "garment";
  return patch;
}

function outfitId(name) {
  return name.toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "").slice(0, 48) || "outfit";
}

export function createOutfit(ctx, args) {
  const patch = outfitPatch(args);
  const base = outfitId(patch.name);
  const ids = new Set(ctx.project.listVariants());
  let id = base;
  while (ids.has(id) || RESERVED.test(id)) id = base.slice(0, 39) + "_" + randHex();
  const garment = patch.outfit_kind === "garment";
  const defaultRig = ctx.variantData("default").exists("rigged_mesh.glb");
  const data = data2d(ctx);
  const baseOutfit = data.variants.default;
  ctx.project.createVariant(id);
  updateVariant(ctx, id, {
    outfit_prompt: "", outfit_negative: "", outfit_kind: "full", tpose_mode: garment ? "cloth_swap" : "from_concept",
    ref_strengths: garment ? {} : { from_concept: tposeStrength(data, "default", false).ref_strength },
    ref_meta: baseOutfit.ref_meta ?? data.ref_meta, tpose_build: garment ? null : baseOutfit.tpose_build ?? null,
    source_concept_id: baseOutfit.source_concept_id ?? null,
    double_sided: false, keep_size: false, tpose_seed: null, tpose_warning: null, tex_cfg: defaultTexCfg(),
    ...(defaultRig || garment ? { rig_mode: "base" } : {}), ...patch,
  });
  ctx.project.setActiveVariant(id);
  return id;
}

function independentRig(row, info, basePreset) {
  if (info?.preset === "base") info.preset = basePreset;
  if (row.rig_mode === "base") row.rig_mode = info?.preset || basePreset;
  if (row.skeleton_source === "default") row.skeleton_source = null;
  if (!info || info.skeleton_source !== "default" && !info.base_skeleton_sig) return;
  delete info.skeleton_source;
  delete info.base_skeleton_sig;
}

function variantSlotName(ids, id) {
  // Directory order can change when another outfit is added or deleted.
  const [prefix, digits] = id.split("_");
  const number = Number(digits);
  const numbered = variantName(number);
  return Number.isInteger(number) && outfitId(numbered) === prefix + "_" + digits
    ? numbered : variantName(ids.filter(key => key === "default" || key < id).length + 1);
}

function makeDefault(ctx, { variant: id }) {
  const ids = ctx.project.listVariants();
  if (!ids.includes(id)) throw missing(id);
  const variants = ctx.project.data().variants;
  const promoted = variants[id], previous = variants.default;
  if (ctx.project.info().kind !== "character" || id === "default" || promoted.outfit_kind === "garment") {
    throw actionError("Choose a full outfit variant.", "bad_request", { field: "variant" });
  }
  // Exchange the whole file trees, including one-sided files and nested view layouts.
  const base = ctx.variantData("default"), other = ctx.variantData(id);
  for (const name of new Set([...base.list(), ...other.list()])) {
    const a = base.exists(name) && base.readBlob(name);
    const b = other.exists(name) && other.readBlob(name);
    if (b) base.writeBlob(name, b);
    else base.remove(name);
    if (a) other.writeBlob(name, a);
    else other.remove(name);
    if (a) ctx.blobs.drop(a);
    if (b) ctx.blobs.drop(b);
  }
  // Match Base already baked the skeleton into this outfit's skin and preview.
  const preset = previous.rig_info?.preset || "mixamo_22";
  independentRig(promoted, promoted.rig_info, preset);
  const candidate = promoted.rig_candidate;
  if (candidate) independentRig(candidate, candidate.info, preset);
  if (promoted.rerig_pending?.preset === "base") promoted.rerig_pending.preset = preset;
  const baseName = defaultVariantName(ctx.project.info().kind);
  const otherName = variantSlotName(ids, id);
  variants.default = { ...promoted, id: "default", name: promoted.name === otherName ? baseName : promoted.name };
  variants[id] = { ...previous, id, name: previous.name === baseName ? otherName : previous.name };
  ctx.project.setData({ variants });
  const active = ctx.project.activeVariant();
  if (active === id || active === "default") ctx.project.setActiveVariant(active === id ? "default" : id);
  return editorState(ctx);
}

const OUTFIT_GENERATED_FILES = [
  "tpose.png",
  "hp_mesh.glb",
  "base_mesh.glb",
  "uv_mesh.glb",
  "baked_raw.glb",
  "textured_mesh.glb",
  "rigged_mesh.glb",
  "rig_preview.glb",
  "mv_views.json",
  "parts.json",
];

async function deleteOutfit(ctx, args) {
  const id = args.variant;
  if (id === "default") throw actionError("The default outfit can't be deleted.", "bad_request", { field: "variant" });
  if (!ID.test(id)) {
    throw actionError("That isn't an outfit id: ids are lower-case letters, digits, _ and -.",
      "bad_request", { field: "variant", fix: STATE_FIX });
  }
  const ids = ctx.project.listVariants();
  if (!ids.includes(id)) throw missing(id);
  const vfiles = ctx.variantData(id);
  if (OUTFIT_GENERATED_FILES.some(file => vfiles.exists(file))) {
    ctx.project.keepVersion("Before Delete Outfit");
  }
  ctx.project.deleteVariant(id);
  const variants = { ...data2d(ctx).variants };
  delete variants[id];
  ctx.project.setData({ variants });
  return editorState(ctx);
}

function choice(raw, options, label, field) {
  if (raw == null) return null;
  const value = raw.trim().toLowerCase();
  if (!options.includes(value)) {
    throw actionError("Unknown " + label + " '" + value + "': use " + options.join(", ") + ".", "bad_request", { field });
  }
  return value;
}

export async function setIdentity(ctx, args, followName = false) {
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

async function pixelConfig(ctx, args) {
  const d = data2d(ctx);
  const patch = {};
  if (args.bake_cfg != null) patch.bake_cfg = { ...d.bake_cfg, ...validateBakeCfg(args.bake_cfg) };
  if (args.refine_cfg != null) {
    patch.refine_cfg = { ...d.refine_cfg, ...args.refine_cfg };
  }
  if (args.mesh_source?.trim()) patch.mesh_source = choice(args.mesh_source, ["auto", "tpose", "concept"], "mesh source", "mesh_source");
  if (!Object.values(args).some(v => v != null)) throw actionError("Nothing to change: give a settings object, mesh_source or max_faces.");
  if (Object.keys(patch).length) ctx.project.setData(patch);
  if (args.max_faces != null) updateVariant(ctx, variantId(ctx), { max_faces: Math.max(100, Math.min(100000, args.max_faces)) });
  return state2d(ctx);
}

function outfitCutoutLocation(ctx, args) {
  const variant = (args.id || "").trim() || ctx.project.activeVariant();
  if (!ctx.project.listVariants().includes(variant)) throw actionError("Variant '" + variant + "' not found.", "not_found");
  const { picture, stored, blocks } = tposePicture(ctx, variant);
  return { target: "outfit", id: variant, cutout: picture, stored, blocks };
}

// A T-pose as the 2D tools edit it: pixel art at its own pixels, not the blocks it is `stored` in for the 3D steps.
function tposePicture(ctx, id) {
  const stored = readBlob(ctx.variantData(id), "tpose.png");
  const blocks = data2d(ctx).variants?.[id]?.tpose_blocks ?? null;
  return { stored, blocks, picture: stored && blocks ? offSheet(ctx, stored, blocks) : stored };
}

function outfitCutoutLayers(ctx, args) {
  const { id, cutout } = outfitCutoutLocation(ctx, args);
  if (!cutout) throw actionError("Outfit has no T-pose yet.");
  return { target: "outfit", id, ...cutoutLayers(ctx, cutout, cutout) };
}

async function outfitCutoutSave(ctx, args) {
  if (!args.cutout_b64?.trim()) throw actionError("Missing cutout_b64 image payload.", "bad_request", { field: "cutout_b64" });
  const edited = decodeBase64(ctx, args.cutout_b64);
  const location = outfitCutoutLocation(ctx, args);
  if (!location.cutout) {
    const name = data2d(ctx).variants?.[location.id]?.name || location.id;
    throw actionError("'" + name + "' has no T-pose yet.", "not_found");
  }
  const { stored, blocks } = location;
  const picture = editedPicture(ctx, location.cutout, edited);
  const changed = blocks ? onSheet(ctx, picture, blocks, stored) : picture;
  await ctx.artifacts.write("tpose", { files: { "lowpoly/tpose.png": changed } }, { variant: location.id });
  if (args.palette) updateVariant(ctx, location.id, { tpose_palette: args.palette });
  const warning = data2d(ctx).variants?.[location.id]?.tpose_warning;
  if (warning != null && ctx.project.info().kind !== "prop" && ctx.kernels.image_count_figures({ image: changed }).figures <= 1) {
    updateVariant(ctx, location.id, { tpose_warning: null });
  }
  return { ...(await state2d(ctx)), layer: outfitCutoutLayers(ctx, args) };
}

// Redraws a picture with one of Concept's actions. `variant` names the outfit whose T-pose it is, if it is one: a
// pixel-art T-pose is drawn on its sheet, and comes back at its own pixels.
async function redrawPicture(ctx, action, { variant, ...args }) {
  const tpose = variant == null ? null : tposePicture(ctx, variantId(ctx, variant));
  if (!tpose?.blocks) return ctx.call(action, args);
  const { picture, stored, blocks } = tpose;
  const sheet = (b64, what, under) => base64(ctx, onSheet(ctx, fit(ctx, decodeBase64(ctx, b64, what), picture), blocks, under));
  const own = (b64) => base64(ctx, offSheet(ctx, decodeBase64(ctx, b64), blocks));
  const [width, height] = imageSize(ctx, stored);
  const noMask = () => encodeRgba(ctx, { width, height, data: new Uint8Array(width * height * 4) });
  const out = await ctx.call(action, {
    ...args, image_b64: sheet(args.image_b64, "image_b64", stored),
    ...(args.mask_b64 && { mask_b64: sheet(args.mask_b64, "mask_b64", noMask()) }),
  });
  if (out.interrupted) return out;
  const [w, h] = imageSize(ctx, picture);
  return { ...out, width: w, height: h, image_b64: own(out.image_b64), restore_b64: own(out.restore_b64) };
}

function action(http, title, properties, required, run) {
  return {
    http, title, doc: title, group: "outfits", effect: "project", undo: "snapshot",
    args: { type: "object", properties, required, additionalProperties: false }, run,
  };
}

export function buildOutfitActions() {
  const seedLock = seedLockAction("tpose", "mesh", "paint");
  const objectOrNull = { type: ["object", "null"] };
  const target = { enum: ["outfit", "tpose"] };
  return {
    "lowpoly.pixel_config": {
      http: "POST /lowpoly/pixel-config",
      title: "Save 3D workspace settings",
      doc: "Save bake, refine, mesh source, and triangle budget settings.",
      group: "outfits",
      effect: "project",
      undo: "keep",
      agent: false,
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          bake_cfg: objectOrNull, refine_cfg: objectOrNull,
          mesh_source: { type: ["string", "null"] }, max_faces: { type: ["integer", "null"] },
        },
      },
      run: pixelConfig,
    },
    "lowpoly.cutout_layers": {
      http: "GET /lowpoly/cutout/layers",
      title: "Read outfit T-pose cutout layers",
      doc: "Read the active outfit's T-pose cutout layers for editing.",
      group: "tpose",
      effect: "read",
      agent: false,
      args: { type: "object", additionalProperties: false, properties: { id: string, target } },
      run: outfitCutoutLayers,
    },
    "lowpoly.cutout_save": {
      http: "POST /lowpoly/cutout/save",
      title: "Save outfit T-pose cutout edit",
      doc: "Apply cutout edits to an outfit's T-pose.",
      group: "tpose",
      effect: "project",
      undo: "snapshot",
      agent: false,
      args: { type: "object", additionalProperties: false, properties: { id: string, target, cutout_b64: string, palette: { type: "object" } }, required: ["cutout_b64"] },
      run: outfitCutoutSave,
    },
    "lowpoly.picture_inpaint": {
      http: "POST /lowpoly/picture/inpaint",
      title: "Inpainting picture…",
      doc: "Redraw the masked region of a T-pose or a painted view the way its concept was drawn, without saving it.",
      group: "tpose",
      effect: "read",
      gpu: true,
      agent: false,
      args: {
        type: "object", additionalProperties: false, required: ["image_b64", "mask_b64"],
        properties: { ...PICTURE_ARGS, ...INPAINT_ARGS, variant: string },
      },
      run: (ctx, args) => redrawPicture(ctx, "concept.inpaint_picture", args),
    },
    "lowpoly.picture_restyle": {
      http: "POST /lowpoly/picture/restyle",
      title: "Updating style…",
      doc: "Restyle a T-pose or a painted view the way its concept was drawn, without saving it.",
      group: "tpose",
      effect: "read",
      gpu: true,
      agent: false,
      args: {
        type: "object", additionalProperties: false, required: ["image_b64"],
        properties: { ...PICTURE_ARGS, ...RESTYLE_ARGS, variant: string },
      },
      run: (ctx, args) => redrawPicture(ctx, "concept.restyle_picture", args),
    },
    "lowpoly.seed_lock": {
      ...seedLock,
      run(ctx, args) {
        if (args.card !== "tpose") return seedLock.run(ctx, args);
        updateVariant(ctx, ctx.project.activeVariant(), { tpose_seed_lock: args.seed });
        return { seed: args.seed };
      },
    },
    "lowpoly.style_sliders": { http: "POST /lowpoly/style-sliders", ...styleSlidersAction(editorState), agent: false },
    "outfits.create": action("POST /variants/create", "Add an outfit", outfitFields, ["name"], (ctx, args) => {
      createOutfit(ctx, args);
      return editorState(ctx);
    }),
    "outfits.make_default": {
      ...action("POST /variants/make-default", "Swap a full variant with the Default Outfit",
        { variant: string }, ["variant"], makeDefault),
      agent: true, kinds: ["character"], writes: ["variants"],
      asksFirst(ctx) {
        return Object.values(data2d(ctx).variants).some(o => o.outfit_kind === "garment")
          ? "change the Default Outfit and leave garments fitted to the previous body" : null;
      },
    },
    "outfits.delete": {
      ...action("DELETE /variants/{variant}", "Delete an outfit", { variant: string }, ["variant"], deleteOutfit),
      versionLabel: "Delete Outfit", writes: ["variants"],
      asksFirst(ctx, args) {
        if (!ctx.project.listVariants().includes(args.variant)) return null;
        const name = data2d(ctx).variants?.[args.variant]?.name || args.variant;
        return "delete the outfit " + name + " with its mesh, texture and rig";
      },
    },
    "outfits.select": {
      ...action("POST /variants/select", "Switch to an outfit", { variant: string }, [], (ctx, args) => {
        ctx.project.setActiveVariant(variantId(ctx, args.variant || "default"));
        return editorState(ctx);
      }),
      undo: "keep",
    },
    "outfits.update": {
      ...action("POST /variants/update", "Rename an outfit or change its prompt",
        { ...outfitFields, variant: string }, [], (ctx, args) => {
          const id = variantId(ctx, args.variant);
          const patch = outfitPatch(args);
          if (id === "default" && patch.outfit_kind === "garment") {
            throw actionError("The default outfit must be a full outfit.", "bad_request", { field: "outfit_kind" });
          }
          if (!Object.keys(patch).length) {
            throw actionError("Nothing to change: give name, outfit_prompt, outfit_negative, outfit_kind, tpose_mode, source_concept_id, double_sided or keep_size.");
          }
          updateVariant(ctx, id, patch);
          return editorState(ctx);
        }),
      undo: "clear",
    },
  };
}

export const OUTFIT_ROUTES = {
  "GET /variants/{variant}/tpose": {
    effect: "read", asset: "project",
    run(ctx, req) {
      const id = req.params.variant;
      if (!ctx.project.listVariants().includes(id)) throw actionError("T-pose image not found.", "not_found");
      const { stored, picture } = tposePicture(ctx, id);
      const image = query(req, "own_pixels") ? picture : stored;
      if (!image) throw actionError("T-pose image not found.", "not_found");
      return imageReply(ctx, png(ctx, image, { opaque: true }));
    },
  },
};
