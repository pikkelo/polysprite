import { defaultPostCfg } from "../shared-2d/presets.js";
import { data2d } from "../shared-2d/defaults_2d.js";
import { actionError } from "../shared-2d/common.js";
import {
  addConcept, applyOutlineConcept, conceptEntry, conceptImages, deleteConcept, drawConcept, listConcepts, makeMain, readConcept,
  reprocessConcept, restoreConcept, savePaintedConcept,
} from "./concept_gallery.js";
import { buildConceptGenerateActions } from "./concept_generate.js";
import { base64, decodeBase64, decodeBase64Bytes, decodeImage, fit, imageForm, imageReply, png, query, readBlob, slugify } from "../shared-2d/images_2d.js";
import { PALETTE_ARG, normalize, resolveRef } from "../shared-2d/palette.js";
import { state2d } from "./state_2d.js";
import { OUTLINE_ARGS, cutoutLayers as pictureCutoutLayers } from "../shared-2d/pictures.js";

const string = { type: "string" };
const boolean = { type: "boolean" };
const object = { type: "object" };
const target = { enum: ["concept", "outfit", "tpose"] };
const WHICH = ["auto", "concept", "custom_ref"];

const POST_FIELDS = {
  enabled: boolean, remove_bg: boolean,
  alpha_threshold: { min: 0, max: 1 },
  grid_mode: { enum: ["div4", "auto", "fixed", "none"] },
  target_px: { clamp: [16, 512] },
  outline: { enum: ["none", "inner", "outer"] },
  outline_color: { enum: ["darker", "solid"] },
  outline_darken: { min: 0, max: 1 },
  outline_hex: string,
  dither: { enum: ["none", "bayer-2", "bayer-4", "bayer-8"] },
  dither_amount: { min: 0, max: 1 },
  dither_band: { clamp: [1, 64] },
  palette_swap: PALETTE_ARG,
};

function postError(field, message) {
  throw actionError("post_cfg" + (field ? "." + field : "") + ": " + message, "bad_request", { field: "post_cfg" });
}

export function postPatch(raw) {
  if (raw == null) return {};
  if (typeof raw !== "object" || Array.isArray(raw)) postError("", "Expected an object.");
  const patch = {};
  for (const [key, value] of Object.entries(raw)) {
    if (!Object.hasOwn(POST_FIELDS, key)) postError(key, "Extra inputs are not permitted");
    if (value == null) continue;
    const rule = POST_FIELDS[key];
    if (rule.enum && !rule.enum.includes(value)) postError(key, "Expected " + rule.enum.join(", ") + ".");
    if (rule.type && typeof value !== rule.type) postError(key, "Expected " + rule.type + ".");
    if (rule.min !== undefined && (!Number.isFinite(value) || value < rule.min || value > rule.max)) {
      postError(key, "Expected a number from " + rule.min + " to " + rule.max + ".");
    }
    let v = value;
    if (rule.clamp) {
      if (!Number.isInteger(value)) postError(key, "Expected an integer.");
      v = Math.max(rule.clamp[0], Math.min(rule.clamp[1], value));
    }
    if (key === "outline_hex") {
      v = value.trim();
      if (!v.startsWith("#")) v = "#" + v;
      if (!/^#[0-9a-f]{6}$/i.test(v)) postError(key, "a color like #141013");
      v = v.toLowerCase();
    }
    patch[key] = key === "palette_swap" ? normalize(v) : v;
  }
  return patch;
}

function result(ctx, row) {
  return { ...state2d(ctx), size: [row.width, row.height] };
}

async function upload(ctx, req) {
  const fields = imageForm(req);
  const field = fields.get("file") || fields.get("image");
  if (!field) throw actionError("Choose an image file to upload.");
  let rawPatch;
  const cfg = fields.get("post_cfg")?.bytes;
  if (cfg?.length) {
    try { rawPatch = JSON.parse(new TextDecoder().decode(cfg)); } catch (_) {
      postError("", "Invalid JSON.");
    }
  }
  return storeUpload(ctx, decodeImage(ctx, field.bytes), postPatch(rawPatch));
}

// An uploaded picture keeps its size: only generated pixel art is shrunk.
async function storeUpload(ctx, { raw, transparent }, patch) {
  const d = data2d(ctx);
  const { remove_bg = d.post_cfg.remove_bg, ...settings } = patch;
  const postCfg = { ...defaultPostCfg(), ...settings, remove_bg };
  const ready = (transparent || !remove_bg) && !Object.keys(settings).length;
  const row = await addConcept(ctx, {
    raw, image: ready ? raw : null, cut: transparent ? raw : null, seed: null, meta: d.meta, postCfg,
    already1x: true,
  });
  return { ...result(ctx, row), concept_result_id: row.id };
}

function download(ctx, value) {
  value ||= "auto";
  const which = value.trim().toLowerCase();
  if (!WHICH.includes(which)) {
    throw actionError("which is one of " + WHICH.join(", ") + ", not '" + value + "'.", "bad_request", { field: "which" });
  }
  const files = ctx.projectData;
  const blob = which === "auto" || which === "concept"
    ? readBlob(files, "concept.png")
    : readBlob(files, "custom_ref.png");
  const label = which === "custom_ref" ? "reference" : "concept";
  if (!blob) throw actionError("There's no " + label + " image yet.", "not_found");
  const name = which === "custom_ref" ? "concept_custom_ref.png" : "concept.png";
  return imageReply(ctx, png(ctx, blob, { opaque: true }), name);
}

function styleRefImage(ctx, req) {
  const id = String(req.params?.id || "").trim();
  if (!id || id.includes("/") || id.includes("\\") || id.includes("..")) {
    throw actionError("Invalid style reference id.", "bad_request", { field: "id" });
  }
  const rel = `style_refs/${id}.png`;
  if (!ctx.projectData.exists(rel)) throw actionError("Style reference not found.", "not_found");
  return imageReply(ctx, ctx.projectData.readBlob(rel));
}

function conceptImage(ctx, req) {
  const id = req.params.result_id;
  conceptEntry(ctx, id);
  const which = query(req, "which") || "image";
  if (which !== "image") throw actionError("which must be image.", "bad_request", { field: "which" });
  const { image } = conceptImages(ctx, id);
  if (!image) throw actionError("The concept image is missing.", "not_found");
  return imageReply(ctx, image);
}

async function pixelPreview(ctx, id, args) {
  const row = conceptEntry(ctx, id);
  const { image, cutout } = conceptImages(ctx, id);
  if (!image) throw actionError("The concept image is missing.", "not_found");
  const patch = postPatch(args.post_cfg);
  const next = { ...row, post_cfg: { ...row.post_cfg, ...patch } };
  if (patch.grid_mode === "div4" && row.seed == null) next.raw_is_1x = false;
  const edit = args.cutout_b64?.trim() ? fit(ctx, decodeBase64(ctx, args.cutout_b64), image) : null;
  const pal = args.palette == null ? undefined : await resolveRef(ctx, args.palette);
  return (await drawConcept(ctx, next, image, edit || cutout, Boolean(edit || row.cutout_manual), pal)).image;
}

function exportZip(ctx) {
  const d = data2d(ctx);
  const name = slugify(d.character?.character_name, "character", 40);
  const entries = {};
  let count = 0;
  for (const row of d.concepts) {
    const { image } = conceptImages(ctx, row.id);
    if (image) entries[name + "_concept_" + (++count) + ".png"] = image;
  }
  if (!count) throw actionError("No concepts yet. Generate or upload one first.", "not_found");
  const { blob } = ctx.kernels.zip_create({ entries });
  return { status: 200, content_type: "application/zip", body: ctx.blobs.read(blob), filename: name + "_concepts.zip" };
}

function conceptCutoutLocation(ctx, args) {
  const id = (args.id || "").trim();
  const main = data2d(ctx).main_concept_id;
  if (id && id !== main) conceptEntry(ctx, id);
  return { target: "concept", id: id === main ? "" : id, ...conceptImages(ctx, id || null) };
}

async function cutoutLayers(ctx, args) {
  const t = args.target || "concept";
  if (t === "outfit" || t === "tpose") {
    return ctx.call("lowpoly.cutout_layers", args);
  }
  const { id, image, cutout } = conceptCutoutLocation(ctx, args);
  if (!image) throw actionError("No concept image yet.");
  return { target: "concept", id, ...pictureCutoutLayers(ctx, image, cutout) };
}

async function cutoutSave(ctx, args) {
  const t = args.target || "concept";
  if (t === "outfit" || t === "tpose") {
    return ctx.call("lowpoly.cutout_save", args);
  }
  if (!args.cutout_b64?.trim()) throw actionError("Missing cutout_b64 image payload.", "bad_request", { field: "cutout_b64" });
  const edited = decodeBase64(ctx, args.cutout_b64);
  const location = conceptCutoutLocation(ctx, args);
  if (!location.image) throw actionError("Generate or upload a concept first.", "not_found");
  await reprocessConcept(ctx, location.id, {}, edited);
  return { ...state2d(ctx), layer: await cutoutLayers(ctx, args) };
}

function action(http, title, effect, properties, required, run) {
  return {
    http, title, doc: title, group: "concept", effect, ...(effect === "project" ? { undo: "snapshot" } : {}),
    args: { type: "object", properties, required, additionalProperties: false }, run,
  };
}

export function buildConceptActions() {
  return {
    ...buildConceptGenerateActions(),
    "concept.list": {
      title: "List concepts",
      doc: "List the project's concept images and their dimensions, cutout availability, and palettes.",
      group: "concept",
      effect: "read",
      agent: false,
      args: { type: "object", properties: {}, additionalProperties: false },
      run: (ctx) => listConcepts(ctx),
    },
    "concept.read": {
      title: "Read a concept",
      doc: "Read a concept image, its cutout, subject prompt, identity, style, post-processing, and palette.",
      group: "concept",
      effect: "read",
      agent: false,
      args: { type: "object", properties: { id: { type: ["string", "null"] } }, additionalProperties: false },
      run: (ctx, args) => readConcept(ctx, args?.id ?? null),
    },
    "character.state": action("GET /state", "Read the project state", "read", {}, [], state2d),
    "concept.download": {
      title: "Download the concept image", doc: "Get the Concept image or the uploaded reference for a Studio download.",
      group: "concept", effect: "read", agent: "a download for the window",
      args: { type: "object", properties: { which: string }, additionalProperties: false },
      run: (ctx, args) => download(ctx, args.which),
    },
    "concept.upload": {
      ...action("POST /concept/upload-image", "Upload a concept image", "project",
        { image_b64: string, post_cfg: object }, ["image_b64"],
        (ctx, args) => storeUpload(ctx, decodeImage(ctx, decodeBase64Bytes(args.image_b64, "file")), postPatch(args.post_cfg))),
      long: true,
    },
    "concept.postprocess": action("POST /concept/postprocess", "Apply the pixel settings", "project",
      { result_id: string, post_cfg: object }, [], async (ctx, args) => result(ctx, await reprocessConcept(ctx, args.result_id, postPatch(args.post_cfg)))),
    "concept.paint_save": {
      ...action("POST /concept/paint-save", "Save painted concept pixels", "project",
        { result_id: string, image_b64: string }, ["image_b64"], async (ctx, args) => {
          if (!args.image_b64?.trim()) throw actionError("Missing image_b64 image payload.", "bad_request", { field: "image_b64" });
          const edited = decodeBase64(ctx, args.image_b64, "painted image");
          return result(ctx, await savePaintedConcept(ctx, args.result_id, edited));
        }),
      applyBefore: ["concept.postprocess", "concept.outline_apply"],
    },
    "concept.outline_apply": {
      ...action("POST /concept/outline-apply", "Bake a 1px outline onto a concept", "project",
        {
          result_id: string,
          ...OUTLINE_ARGS,
          as_copy: boolean,
        },
        ["outline"],
        async (ctx, args) => {
          const row = await applyOutlineConcept(ctx, args.result_id, args);
          return { ...result(ctx, row), concept_result_id: row.id };
        }),
    },
    "concept.preview": action("POST /concept/preview", "Preview the pixel settings", "read",
      { result_id: string, post_cfg: object, cutout_b64: string, palette: PALETTE_ARG }, [], async (ctx, args) => {
        const id = args.result_id ?? data2d(ctx).main_concept_id;
        return { preview_b64: id ? base64(ctx, await pixelPreview(ctx, id, args)) : null };
      }),
    "concepts.main": action("POST /concepts/main", "Use a concept as the main reference", "project",
      { result_id: { type: ["string", "null"] }, pinned: boolean }, [], (ctx, args) => {
        makeMain(ctx, args.result_id, args.pinned !== false);
        return state2d(ctx);
      }),
    "concepts.delete": action("DELETE /concepts/{result_id}", "Delete a concept iteration", "project",
      { result_id: string }, ["result_id"], (ctx, args) => {
        const undo = deleteConcept(ctx, args.result_id);
        return { ...state2d(ctx), undo };
      }),
    "concepts.restore": action("POST /concepts/restore", "Undo deleting a concept iteration", "project",
      { token: string }, ["token"], (ctx, args) => {
        const restored_concept_id = restoreConcept(ctx, args.token);
        return { ...state2d(ctx), restored_concept_id };
      }),
    "cutout.layers": action("GET /cutout/layers", "Read the cutout editor's layers", "read",
      { id: string, target }, [], cutoutLayers),
    "cutout.save": {
      ...action("POST /cutout/save", "Apply a cutout edit", "project",
        { id: string, target, cutout_b64: string }, ["cutout_b64"], cutoutSave),
      applyBefore: ["concept.postprocess", "concept.outline_apply"],
    },
  };
}

export const CONCEPT_ROUTES = {
  "POST /concept/upload": { effect: "project", undo: "snapshot", run: upload },
  "GET /download/concept": { effect: "read", run: (ctx, req) => download(ctx, query(req, "which")) },
  "GET /concept/image": {
    effect: "read", asset: "project", run(ctx, req) {
      const image = conceptImages(ctx).image;
      if (!image) throw actionError("The concept image is missing.", "not_found");
      return imageReply(ctx, image);
    },
  },
  "GET /concepts/{result_id}/image": { effect: "read", asset: "project", run: conceptImage },
  "GET /concept/style-refs/{id}/image": { effect: "read", asset: "project", run: styleRefImage },
  "POST /concepts/{result_id}/pixel-preview": {
    effect: "read", async run(ctx, req) {
      const args = req.body || {};
      const fields = ["post_cfg", "cutout_b64", "palette"];
      const unknown = Object.keys(args).filter(key => !fields.includes(key));
      if (unknown.length) {
        throw actionError(`Unknown field: ${unknown.join(", ")}.`, "bad_request", { field: unknown[0], unknown });
      }
      return imageReply(ctx, await pixelPreview(ctx, req.params.result_id, args));
    },
  },
  "GET /concepts/export-zip": { effect: "read", run: exportZip },
};
