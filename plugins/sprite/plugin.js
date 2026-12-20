// 2D Sprites workflow plugin (`plugins/sprite`, Primary #15 "Sprites").
// Unifies free 2D derivatives, expression portraits, scenes, masked inpainting, and 1x quantized
// diff paper-doll layers for both Characters and Props, gracefully independent of `concept` & `lowpoly`.

import {
  ASPECT_PRESETS,
  EXPRESSION_PRESETS,
  FRAMING_PRESETS,
  GROUP_ID_RE,
  MEGAPIXEL_CHOICES,
  MODES,
  SCENE_ASPECT_IDS,
  SPRITE_ASPECT_IDS,
  actionError,
  copyItem,
  createGroupRecord,
  crownKey,
  decodeImageBase64,
  findGroup,
  findItem,
  isObj,
  listConcepts,
  listSources,
  loadSpriteState,
  nowStamp,
  publicGroup,
  publicItem,
  publicSource,
  randHex,
  randomSeed,
  readBlob,
  readConcept,
  saveSpriteState,
  slugify,
  sourceIdOf,
  imageReply,
} from "./lib/items.js";
import {
  addExternalSprite,
  applySpriteEdits,
  canRedraw,
  collectExportFiles,
  generateSprites,
  inpaintSprite,
  inpaintSpriteApply,
  inpaintSpritePreview,
  outfitPicture,
  previewAutoTags,
  previewOutfit,
  resolveAnimaInfo,
  resolveGroupBase,
  restyleSpritePreview,
} from "./lib/generate.js";
import { revealRawRgb } from "./shared-2d/generate2d.js";
import { data2d } from "./shared-2d/defaults_2d.js";
import { PALETTE_ARG, resolveRef } from "./shared-2d/palette.js";
import { OUTLINE_ARGS, REDRAW_ARGS, removeBackgroundAction, styleSlidersAction } from "./shared-2d/pictures.js";
import { paletteChoicesAction, paletteMineActions, paletteResolveAction } from "./shared-2d/palette_library.js";

function query(req, key) {
  const q = req?.queryParams;
  return q && Array.isArray(q[key]) && q[key].length ? String(q[key][q[key].length - 1]) : "";
}

async function activePaletteSafe(ctx) {
  try {
    return { active: (await ctx.call("palette.get", {})) || null };
  } catch (_) {
    return { active: null };
  }
}

async function getState(ctx) {
  const info = ctx.project.info();
  if (!info) {
    return {
      project: null,
      kind: "character",
      groups: [],
      sources: [],
      concepts: { concept_enabled: false, main_id: null, items: [] },
      loras: [],
      palettes: { active: null },
      presets: {
        modes: MODES,
        expressions: EXPRESSION_PRESETS,
        framings: Object.values(FRAMING_PRESETS),
        scene_aspects: SCENE_ASPECT_IDS,
        sprite_aspects: SPRITE_ASPECT_IDS,
        megapixels: MEGAPIXEL_CHOICES,
      },
    };
  }
  const state = loadSpriteState(ctx);
  const [concepts, anima, palettes, mainConcept] = await Promise.all([
    listConcepts(ctx),
    resolveAnimaInfo(ctx),
    activePaletteSafe(ctx),
    readConcept(ctx, null),
  ]);
  const hasBase = Boolean(concepts?.items?.length || state.sources.length);
  const { rows, sourceOf, pixelOf } = listSources(state, concepts);
  const groups = state.groups.map((g) => ({
    ...publicGroup(g, hasBase), source_id: sourceOf(g)?.id || null, use_pixel_lora: pixelOf(g),
  }));
  const sources = new Set(rows.map((row) => row.id));
  for (const group of groups) {
    for (const item of group.items) item.can_redraw = canRedraw(ctx, item, anima, sources.has(item.source_concept_id));
  }
  return {
    project: info,
    kind: state.kind,
    groups,
    made_from: rows,
    sources: state.sources.map(publicSource),
    concepts,
    default_subject_prompt: String(mainConcept?.subject_prompt || "").trim(),
    loras: anima.style_loras,
    palettes,
    style_sliders: data2d(ctx).style_sliders,
    presets: {
      modes: MODES,
      expressions: EXPRESSION_PRESETS,
      framings: Object.values(FRAMING_PRESETS),
      scene_aspects: SCENE_ASPECT_IDS,
      sprite_aspects: SPRITE_ASPECT_IDS,
      megapixels: MEGAPIXEL_CHOICES,
      aspects: ASPECT_PRESETS,
    },
  };
}

function createGroup(ctx, args) {
  const state = loadSpriteState(ctx);
  const name = String(args.name || "").trim().slice(0, 60);
  if (!name) throw actionError("Enter a group name.", "bad_request", { field: "name" });
  const mode = MODES.includes(args.mode) ? args.mode : "sprites";
  const from = args.copy_from ? findGroup(state, args.copy_from) : null;
  if (from && from.mode !== mode) throw actionError(`'${from.name}' is a group of ${from.mode}.`, "bad_request", { field: "mode" });
  let id = slugify(name, mode, 32);
  if (state.groups.some((g) => g.id === id) || !GROUP_ID_RE.test(id)) {
    id = `${slugify(name, mode, 24)}_${randHex(4)}`;
  }
  const group = createGroupRecord({
    id,
    name,
    mode,
    source_concept_id: args.source_concept_id || from?.source_concept_id || null,
    base_source: isObj(args.base_source) ? args.base_source : from?.base_source,
    settings: { ...from?.settings, seed: randomSeed(), ...args.settings },
  });
  if (from) {
    group.custom_expressions = from.custom_expressions;
    for (const item of from.items) {
      const copy = copyItem(ctx, state, item, group);
      if (from.crowned[crownKey(from, item)] === item.id) group.crowned[crownKey(group, copy)] = copy.id;
    }
  }
  sourceIdOf(group);
  state.groups.push(group);
  saveSpriteState(ctx, state);
  return { ok: true, group: publicGroup(group), groups: state.groups.map(publicGroup) };
}

async function updateGroup(ctx, args) {
  const state = loadSpriteState(ctx);
  const group = findGroup(state, args.group_id);
  if (typeof args.name === "string" && args.name.trim()) {
    group.name = args.name.trim().slice(0, 60);
  }
  if (args.source_concept_id !== undefined) {
    group.source_concept_id = args.source_concept_id ? String(args.source_concept_id) : null;
  }
  if (args.base_source !== undefined) {
    group.base_source = isObj(args.base_source) ? { ...args.base_source } : null;
  }
  sourceIdOf(group);
  if (args.outline !== undefined) group.settings.outline = args.outline;
  if (isObj(args.settings)) {
    group.settings = {
      ...group.settings,
      ...args.settings,
      outline: group.settings.outline,
      ...(args.settings.palette ? { palette: await resolveRef(ctx, args.settings.palette) } : {}),
      ...(isObj(args.settings.post_cfg) ? { post_cfg: { ...group.settings.post_cfg, ...args.settings.post_cfg } } : {}),
    };
  }
  if (Array.isArray(args.custom_expressions)) {
    group.custom_expressions = args.custom_expressions
      .filter((e) => isObj(e) && (e.label || e.tags))
      .slice(0, 64)
      .map((e) => {
        const label = String(e.label || e.tags).trim().slice(0, 48);
        const tags = String(e.tags || e.label).trim().slice(0, 400);
        const id = slugify(e.id || `custom_${label}`, "custom_expr", 40);
        return { id, label, tags };
      });
  }
  if (Array.isArray(args.item_order)) {
    const byId = new Map(group.items.map((it) => [it.id, it]));
    const reordered = [];
    for (const id of args.item_order) {
      if (byId.has(id)) {
        reordered.push(byId.get(id));
        byId.delete(id);
      }
    }
    for (const rest of byId.values()) reordered.push(rest);
    reordered.forEach((it, idx) => { it.order = idx; });
    group.items = reordered;
  }
  saveSpriteState(ctx, state);
  return { ok: true, group: publicGroup(group), groups: state.groups.map(publicGroup) };
}

function deleteGroup(ctx, args) {
  const state = loadSpriteState(ctx);
  const idx = state.groups.findIndex((g) => g.id === args.group_id);
  if (idx < 0) throw actionError(`Sprite group '${args.group_id}' not found.`, "not_found", { field: "group_id" });
  if (state.groups.length <= 1) {
    throw actionError("Keep at least one sprite group in the project.", "bad_request");
  }
  state.groups.splice(idx, 1);
  saveSpriteState(ctx, state);
  return { ok: true, groups: state.groups.map(publicGroup) };
}

function uploadSource(ctx, args) {
  const state = loadSpriteState(ctx);
  const decoded = decodeImageBase64(ctx, args.image_b64, "source image");
  const id = `src_${state.next_seq++}_${randHex(4)}`;
  const path = `sources/${id}.png`;
  ctx.projectData.writeBlob(path, decoded.blob);
  const rec = {
    id,
    label: String(args.label || "").trim().slice(0, 60) || `Upload ${state.sources.length + 1}`,
    path,
    width: decoded.width,
    height: decoded.height,
    created_at: nowStamp(),
  };
  state.sources.push(rec);
  if (args.group_id) {
    const g = state.groups.find((row) => row.id === args.group_id);
    if (g) {
      g.source_concept_id = `upload:${id}`;
      if (g.mode === "layers") g.base_source = { kind: "upload", id: `upload:${id}`, label: rec.label };
    }
  }
  saveSpriteState(ctx, state);
  return { ok: true, source: publicSource(rec), sources: state.sources.map(publicSource) };
}

function updateItem(ctx, args) {
  const state = loadSpriteState(ctx);
  const { group, item } = findItem(state, args.item_id);
  if (typeof args.label === "string" && args.label.trim()) {
    item.label = args.label.trim().slice(0, 80);
  }
  if (typeof args.visible === "boolean") {
    item.visible = args.visible;
  }
  if (args.crown === true) group.crowned[crownKey(group, item)] = item.id;
  item.updated_at = nowStamp();
  saveSpriteState(ctx, state);
  return { ok: true, item: publicItem(group, item), group: publicGroup(group) };
}

function deleteItem(ctx, args) {
  const state = loadSpriteState(ctx);
  const { group, item, index } = findItem(state, args.item_id);
  group.items.splice(index, 1);
  for (const [k, v] of Object.entries(group.crowned)) {
    if (v === item.id) {
      const next = group.items.find((it) => crownKey(group, it) === k);
      if (next) group.crowned[k] = next.id;
      else delete group.crowned[k];
    }
  }
  saveSpriteState(ctx, state);
  return { ok: true, deleted_id: item.id, group: publicGroup(group) };
}

function copyItemTo(ctx, args) {
  const state = loadSpriteState(ctx);
  const { group: from, item } = findItem(state, args.item_id);
  const group = findGroup(state, args.group_id);
  if (group.mode !== from.mode) {
    throw actionError(`'${group.name}' is a group of ${group.mode}. Pick a group of ${from.mode}.`, "bad_request", { field: "group_id" });
  }
  const copy = copyItem(ctx, state, item, group);
  group.crowned[crownKey(group, copy)] ||= copy.id;
  saveSpriteState(ctx, state);
  return { ok: true, item: publicItem(group, copy), group: publicGroup(group) };
}

async function exportZipAction(ctx, args = {}) {
  const entries = await collectExportFiles(ctx, args.group_id || null);
  const names = Object.keys(entries);
  if (!names.length) throw actionError("No sprites to export yet.", "bad_request");
  const { blob } = ctx.kernels.zip_create({ entries });
  const slug = slugify(ctx.project.info()?.title || ctx.project.info()?.name, "sprites", 36);
  const filename = `${slug}_sprites.zip`;
  const saved = ctx.exports.writeNewBlob(filename, blob);
  return { ok: true, ...saved, files: names, exported: true };
}

const blobSchema = { type: "object", properties: { $blob: { type: "string" } }, required: ["$blob"] };
const nullableBlob = { anyOf: [blobSchema, { type: "null" }] };
const str = { type: "string" };
const nullableStr = { type: ["string", "null"] };
const nullablePalette = { ...PALETTE_ARG, type: ["object", "null"] };
const groupSettings = { type: "object", properties: { palette: nullablePalette } };
const AUTO_TAG_ARGS = {
  auto_tags: { type: "string", description: "Replaces the prompt tags added from the settings (background, pixel art)." },
  auto_negative: { type: "string", description: "Replaces the avoid tags added for a transparent background." },
};

const GENERATE_ARGS = {
  type: "object",
  additionalProperties: false,
  required: ["group_id"],
  properties: {
    group_id: str,
    prompt: str,
    negative: str,
    label: str,
    title: str,
    source_concept_id: { ...nullableStr, description: "What it is made from: a concept's id, upload:<id>, sprite:<item id> or outfit:<group id> (the character wearing that outfit). null is the main concept. It stays the group's." },
    base_prompt: { type: "string", description: "The words about the character or prop. Without it, the group's own (its setting base_prompt), else what its source says." },
    ...AUTO_TAG_ARGS,
    aspect: str,
    megapixels: { type: "number" },
    width: { type: "integer" },
    height: { type: "integer" },
    steps: { type: "integer" },
    cfg: { type: "number" },
    seed: { type: "integer" },
    denoise: { type: "number" },
    remove_bg: { type: "boolean" },
    transparent_mode: str,
    framing: str,
    expressions: { type: "array", items: str },
    expr_id: str,
    expression_tags: str,
    extra_colors: { type: "integer" },
    extra_ref_b64: nullableStr,
    mask_b64: nullableStr,
    use_pixel_lora: { type: "boolean" },
    lora_name: str,
    lora_strength: { type: "number" },
    post_cfg: { type: "object" },
    palette: nullablePalette,
  },
};

export const pluginDefinition = {
  agentReply(answer) {
    if (!answer?.group && !Array.isArray(answer?.groups)) return answer;
    const { group, groups, ...result } = answer;
    if (result.project) return { ok: true, style_sliders: result.style_sliders };
    if (group) result.group = { id: group.id, name: group.name, mode: group.mode };
    return result;
  },
  projectKinds: {
    character: {
      label: "Character",
      plural: "Characters",
      newLabel: "New Character",
      primaryScreens: [],
      usesVariants: true,
      variantLabel: "Outfit",
      protectedVariants: { default: "Default Outfit" },
    },
    prop: {
      label: "Prop",
      plural: "Props",
      newLabel: "New Prop or Vehicle",
      primaryScreens: [],
      usesVariants: true,
      variantLabel: "Variant",
    },
  },

  screens: {
    sprites: {
      label: "Sprites",
      primary: true,
      order: 15,
      layout: "workbench",
      view: "script",
      kinds: ["character", "prop"],
      slots: ["screen.workbench"],
      doing: "Generating sprites…",
      making: "2D sprite",
    },
  },

  stages: {
    "export.files": {
      doc: "Transform, optimize, or append files before packaging an export ZIP.",
      continueOnError: true,
    },
    "sprite.post": {
      doc: "Post-process a generated or redrawn 2D sprite asset.",
    },
  },

  hooks: [
    {
      stage: "export.files",
      run: async (ctx, files) => {
        if (!ctx.project.info()) return files;
        const extra = await collectExportFiles(ctx);
        const out = { ...(isObj(files) ? files : {}) };
        for (const [name, blob] of Object.entries(extra)) {
          if (!(name in out)) out[name] = blob;
        }
        return out;
      },
    },
  ],

  actions: {
    "sprite.state": {
      title: "Read 2D Sprites workspace state",
      doc: "Return sprite groups, items, uploaded sources, available concepts (if Concept is enabled), LoRAs, and palettes. made_from lists what a group can be made from, and a group's source_id is the one it is made from now. Each item reports edited_pixels and whether its original recipe and references are available (can_redraw).",
      http: "GET /state",
      effect: "read",
      group: "sprite",
      run: getState,
    },
    "sprite.group_create": {
      title: "Create a 2D sprite group",
      doc: "Create a new named sprite group in one of the four modes: sprites, portraits, layers, or scenes. With copy_from it starts with copies of that group's pictures and its settings.",
      http: "POST /groups",
      effect: "project",
      undo: "snapshot",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["name", "mode"],
        properties: {
          name: str,
          mode: { enum: MODES },
          source_concept_id: nullableStr,
          base_source: { type: ["object", "null"] },
          settings: { ...groupSettings, type: ["object", "null"] },
          copy_from: { type: "string", description: "The id of a group of the same mode to duplicate." },
        },
      },
      run: createGroup,
    },
    "sprite.group_settings": {
      title: "Save sprite generation settings",
      doc: "Save group defaults. settings.base_prompt replaces the source description (null follows it again).",
      http: "POST /groups/{group_id}/settings",
      effect: "project",
      undo: "keep",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["group_id", "settings"],
        properties: { group_id: str, settings: groupSettings },
      },
      run: updateGroup,
    },
    "sprite.group_update": {
      title: "Update a 2D sprite group",
      doc: "Rename a group, change what it is made from (source_concept_id, as sprite.generate takes it, or base_source { id } for a layers group), reorder layers, or edit the outline. An outline is drawn around a whole layers group (null: none).",
      http: "POST /groups/{group_id}",
      effect: "project",
      undo: "snapshot",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["group_id"],
        properties: {
          group_id: str,
          name: str,
          source_concept_id: nullableStr,
          base_source: { type: ["object", "null"] },
          outline: { type: ["object", "null"] },
          custom_expressions: { type: "array" },
          item_order: { type: "array", items: str },
        },
      },
      run: updateGroup,
    },
    "sprite.group_delete": {
      title: "Delete a 2D sprite group",
      doc: "Remove a sprite group from the project (at least one group remains).",
      http: "DELETE /groups/{group_id}",
      effect: "project",
      undo: "snapshot",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["group_id"],
        properties: { group_id: str },
      },
      run: deleteGroup,
    },
    "sprite.upload_source": {
      title: "Upload a PNG reference or layer base",
      doc: "Upload a PNG into the project so Sprites can derive assets or stack layers even without the Concept plugin.",
      http: "POST /sources/upload",
      effect: "project",
      undo: "snapshot",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["image_b64"],
        properties: {
          image_b64: str,
          label: str,
          group_id: nullableStr,
        },
      },
      run: uploadSource,
    },
    "sprite.portraits_ready": {
      title: "Check whether the selected portraits already exist",
      http: "POST /portraits-ready",
      effect: "read",
      group: "sprite",
      args: GENERATE_ARGS,
      run: (ctx, args) => generateSprites(ctx, args, true),
    },
    "sprite.generate": {
      title: "Generating sprites…",
      doc: "Generate one or more 2D sprite assets inside a group according to its mode (sprites, portraits, layers, scenes). Portrait batches skip matching pictures. Supply a new seed for a new set.",
      http: "POST /generate",
      effect: "project",
      undo: "snapshot",
      gpu: true,
      long: true,
      group: "sprite",
      args: GENERATE_ARGS,
      run: generateSprites,
    },
    "sprite.auto_tags": {
      title: "Read the tags a sprite run adds by itself",
      doc: "Return the prompt and avoid tags sprite.generate adds from these settings, or with item_id, the ones inpainting that picture adds. auto_tags and auto_negative of those actions replace them.",
      http: "POST /auto-tags",
      effect: "read",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["group_id"],
        properties: {
          group_id: str,
          item_id: nullableStr,
          negative: str,
          remove_bg: { type: "boolean" },
          transparent_mode: str,
          use_pixel_lora: { type: "boolean" },
        },
      },
      run: previewAutoTags,
    },
    "sprite.outfit_preview": {
      title: "Preview an outfit with pending edits",
      http: "POST /outfit-preview",
      doc: "Draw the worn pieces with pending pictures, masks and outline.",
      effect: "read",
      group: "sprite",
      args: {
        type: "object", additionalProperties: false, required: ["group_id", "edits"],
        properties: {
          group_id: str,
          edits: { type: "array", items: { type: "object", additionalProperties: false,
            properties: { item_id: nullableStr, layer_b64: nullableStr, erase_b64: nullableStr } } },
          outline: { type: "object", additionalProperties: false, properties: OUTLINE_ARGS },
        },
      },
      run: previewOutfit,
    },
    "sprite.inpaint_preview": {
      title: "Inpainting picture…",
      doc: "Preview masked inpainting on a sprite item or layer stack without modifying project state.",
      http: "POST /inpaint-preview",
      effect: "read",
      gpu: true,
      long: true,
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["group_id", "mask_b64"],
        properties: {
          group_id: str,
          item_id: nullableStr,
          mask_b64: str,
          prompt: str,
          base_prompt: str,
          ...AUTO_TAG_ARGS,
          negative: str,
          denoise: { type: "number" },
          steps: { type: "integer" },
          cfg: { type: "number" },
          seed: { type: "integer" },
          use_pixel_lora: { type: "boolean" },
          lora_name: str,
          lora_strength: { type: "number" },
          palette: PALETTE_ARG, base_image_b64: str,
          base_cutout_b64: nullableStr,
          base_layer_b64: str,
          base_erase_b64: nullableStr,
        },
      },
      run: inpaintSpritePreview,
    },
    "sprite.restyle_preview": {
      title: "Updating style…",
      doc: "Redraw from the seed when can_redraw is true and pixels are unedited. Set use_img2img false to discard edits. Otherwise restyle from pixels. Pass from_seed through to sprite.inpaint_apply.",
      http: "POST /restyle-preview",
      effect: "read",
      gpu: true,
      long: true,
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["group_id", "item_id"],
        properties: { group_id: str, item_id: str, ...REDRAW_ARGS, palette: PALETTE_ARG, base_image_b64: str, base_layer_b64: str, base_erase_b64: nullableStr },
      },
      run: restyleSpritePreview,
    },
    "sprite.inpaint_apply": {
      title: "Apply a previewed inpaint result to a sprite or layer",
      doc: "Apply a preview in place (undoable) or save a copy. A restyle preview with from_seed true replaces pixel edits and keeps the generation seed.",
      http: "POST /inpaint-apply",
      effect: "project",
      undo: "snapshot",
      applyBefore: ["sprite.apply_edits"],
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["group_id"],
        properties: {
          group_id: str,
          item_id: nullableStr,
          draft_id: str,
          as_copy: { type: "boolean" },
          from_seed: { type: "boolean" },
          palette: PALETTE_ARG,
          label: str,
          prompt: str,
          negative: str,
          seed: { anyOf: [{ type: "integer" }, { type: "null" }] },
          pixel_lora_file: str,
          image_b64: str,
          cutout_b64: nullableStr,
          layer_b64: str,
          erase_b64: nullableStr,
          changed_pixels: { type: "integer" },
          erased_pixels: { type: "integer" },
        },
      },
      run: inpaintSpriteApply,
    },
    "sprite.inpaint": {
      title: "Inpainting picture…",
      doc: "Inpaint the painted mask region on a sprite item or over a visible paper-doll layer stack (writing a crisp 1x quantized diff layer).",
      http: "POST /inpaint",
      effect: "project",
      undo: "snapshot",
      gpu: true,
      long: true,
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["group_id", "mask_b64"],
        properties: {
          group_id: str,
          item_id: nullableStr,
          mask_b64: str,
          prompt: str,
          base_prompt: str,
          ...AUTO_TAG_ARGS,
          negative: str,
          label: str,
          denoise: { type: "number" },
          steps: { type: "integer" },
          cfg: { type: "number" },
          seed: { type: "integer" },
          use_pixel_lora: { type: "boolean" },
          lora_name: str,
          lora_strength: { type: "number" },
        },
      },
      run: inpaintSprite,
    },
    "sprite.palette_choices": paletteChoicesAction({ title: "List palettes for sprites", http: "GET /palettes/choices" }),
    "sprite.palette_resolve": paletteResolveAction({ title: "Resolve palette for sprites", http: "POST /palettes/resolve" }),
    ...paletteMineActions("sprite.palette_mine_", "/palettes/mine/"),
    "sprite.remove_background": removeBackgroundAction,
    "sprite.style_sliders": { http: "POST /style-sliders", ...styleSlidersAction(getState), agent: false },
    "sprite.apply_edits": {
      title: "Apply pending Cutout, Paint, Outline or pixel edits to a sprite",
      doc: "Commit pending pixel paint, Cutout erase/restore masks, an outline or pixel settings onto a sprite item (or strictly onto the active layer in layers mode, which takes no outline).",
      http: "POST /apply-edits",
      effect: "project",
      undo: "snapshot",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["item_id"],
        properties: {
          item_id: str,
          cutout_b64: nullableStr,
          paint_b64: nullableStr,
          erase_b64: nullableStr,
          post_cfg: { type: "object" },
          outline: { anyOf: [{ type: "object", required: ["outline"], additionalProperties: false, properties: OUTLINE_ARGS }, { type: "null" }] },
        },
      },
      run: applySpriteEdits,
    },
    "sprite.item_update": {
      title: "Update a sprite item (crown, visibility, label)",
      doc: "Crown a sprite or portrait try, toggle a paper-doll layer's visibility, or rename a sprite item.",
      http: "POST /items/{item_id}",
      effect: "project",
      undo: "snapshot",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["item_id"],
        properties: {
          item_id: str,
          label: str,
          visible: { type: "boolean" },
          crown: { type: "boolean" },
        },
      },
      run: updateItem,
    },
    "sprite.item_copy": {
      title: "Copy a sprite item to another group",
      doc: "Copy a sprite, portrait, scene or outfit piece to another group of the same mode. The copy is its own picture: changing one never changes the other.",
      http: "POST /items/{item_id}/copy",
      effect: "project",
      undo: "snapshot",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["item_id", "group_id"],
        properties: { item_id: str, group_id: str },
      },
      run: copyItemTo,
    },
    "sprite.item_delete": {
      title: "Delete a sprite item",
      doc: "Remove a sprite, portrait try, scene, or layer from its group.",
      http: "DELETE /items/{item_id}",
      effect: "project",
      undo: "snapshot",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["item_id"],
        properties: { item_id: str },
      },
      run: deleteItem,
    },
    "sprite.add": {
      title: "Add an external 2D sprite, portrait, or scene into Sprites",
      doc: "Add an existing PNG (blob handle or image_b64) into the matching Sprites group. Supply the generation seed when known.",
      http: "POST /add",
      effect: "project",
      undo: "snapshot",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          mode: { enum: MODES },
          group_id: nullableStr,
          image: nullableBlob,
          image_b64: str,
          cutout_image: nullableBlob,
          label: str,
          title: str,
          prompt: str,
          expr_id: str,
          tags: str,
          framing: str,
          seed: { type: "integer" },
          already_1x: { type: "boolean" }, pixel_lora_file: str,
          source_concept_id: nullableStr,
        },
      },
      run: addExternalSprite,
    },
    "sprite.export": {
      title: "Export 2D sprites and layers to a ZIP archive",
      doc: "Package crowned portraits, scenes, sprites and outfits. Each sprites/<outfit>/ has 00_base.png, numbered pieces, masks/ with matching filenames, manifest.json with piece order, visibility, masks and outline, and composite.png when worn or outlined.",
      http: "POST /export",
      effect: "project",
      undo: "keep",
      group: "sprite",
      args: {
        type: "object",
        additionalProperties: false,
        properties: { group_id: nullableStr },
      },
      run: exportZipAction,
    },
  },

  routes: {
    "GET /item/{item_id}/image": {
      effect: "read",
      asset: "project",
      run(ctx, req) {
        const state = loadSpriteState(ctx);
        const { item } = findItem(state, String(req.params?.item_id || "").trim());
        const which = query(req, "which").toLowerCase();
        if (which === "erase") {
          const eBlob = item.erase_path ? readBlob(ctx.projectData, item.erase_path) : null;
          if (!eBlob) throw actionError("Sprite erase mask not found.", "not_found");
          return imageReply(ctx, eBlob);
        }
        if (which === "restore") {
          const blob = readBlob(ctx.projectData, item.path);
          if (!blob) throw actionError("Sprite image not found.", "not_found");
          return imageReply(ctx, revealRawRgb(ctx, blob, true));
        }
        const blob = readBlob(ctx.projectData, item.path);
        if (!blob) throw actionError("Sprite image not found.", "not_found");
        return imageReply(ctx, blob);
      },
    },
    "GET /source/{source_id}/image": {
      effect: "read",
      asset: "project",
      run(ctx, req) {
        const state = loadSpriteState(ctx);
        const sid = String(req.params?.source_id || "").trim();
        const rec = state.sources.find((s) => s.id === sid);
        const blob = rec ? readBlob(ctx.projectData, rec.path) : null;
        if (!blob) throw actionError("Uploaded source image not found.", "not_found");
        return imageReply(ctx, blob);
      },
    },
    "GET /group/{group_id}/base": {
      effect: "read",
      asset: "project",
      async run(ctx, req) {
        const state = loadSpriteState(ctx);
        const group = findGroup(state, String(req.params?.group_id || "").trim());
        const base = await resolveGroupBase(ctx, state, group);
        if (!base?.blob) throw actionError("No base image set for this layer group.", "not_found");
        return imageReply(ctx, base.blob);
      },
    },
    "GET /group/{group_id}/worn": {
      effect: "read",
      asset: "project",
      async run(ctx, req) {
        const state = loadSpriteState(ctx);
        const group = findGroup(state, String(req.params?.group_id || "").trim());
        const base = await resolveGroupBase(ctx, state, group);
        if (!base) throw actionError("No base image set for this layer group.", "not_found");
        return imageReply(ctx, outfitPicture(ctx, group, base));
      },
    },
    "GET /concept/{concept_id}/image": {
      effect: "read",
      asset: "project",
      async run(ctx, req) {
        const concept = await readConcept(ctx, String(req.params?.concept_id || "").trim());
        if (!concept) throw actionError("Concept image not found.", "not_found");
        return imageReply(ctx, concept.image || concept.cutout);
      },
    },
    "GET /export-zip": {
      effect: "read",
      async run(ctx, req) {
        const groupId = query(req, "group_id") || null;
        const rawEntries = await collectExportFiles(ctx, groupId);
        if (!Object.keys(rawEntries).length) throw actionError("No sprites to export yet.", "bad_request");
        const hooked = (await ctx.runHooks("export.files", rawEntries)) || rawEntries;
        // The hooks add what belongs in a whole project's ZIP, this plugin's other groups too.
        const entries = groupId ? Object.fromEntries(Object.entries(hooked).filter(([name]) => name in rawEntries)) : hooked;
        const { blob } = ctx.kernels.zip_create({ entries });
        const slug = slugify(ctx.project.info()?.title || ctx.project.info()?.name, "sprites", 36);
        const of = groupId ? slugify(findGroup(loadSpriteState(ctx), groupId).name, "group", 32) : "sprites";
        return {
          status: 200,
          content_type: "application/zip",
          body: ctx.blobs.read(blob),
          filename: `${slug}_${of}.zip`,
        };
      },
    },
  },

  pages: [
    {
      id: "sprite.workbench",
      title: "Sprites",
      slot: "screen.workbench",
      screen: "sprites",
      kit: "core",
      scripts: [
        "shared-2d/card_rows.js",
        "shared-2d/extra_screens.js",
        "shared-2d/style_options.js",
        "shared-2d/style_sliders.js",
        "shared-2d/palette_panel.js",
        "shared-2d/image_outline.js",
        "shared-2d/image_inpaint.js",
        "shared-2d/image_style.js",
        "shared-2d/picture_looks.js",
        "shared-2d/image_cutout.js",
        "shared-2d/image_paint.js",
        "workbench.js",
      ],
      styles: ["shared-2d/image_paint.css", "shared-2d/image_style.css", "workbench.css"],
    },
  ],
};

if (typeof definePlugin === "function") {
  definePlugin(pluginDefinition);
}

export default pluginDefinition;
