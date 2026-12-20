import { data2d } from "../shared-2d/defaults_2d.js";
import { actionError, isBlobHandle } from "../shared-2d/common.js";
import {
  decodeRgba, encodeRgba, hasTransparency, imageSize, preserveHiddenRgb, randHex, removeBgIfOpaque, revealRawRgb,
} from "../shared-2d/generate2d.js";
import { fit, readBlob, writeBlob } from "../shared-2d/images_2d.js";
import { effectiveConceptPalette, summary as paletteSummary } from "../shared-2d/palette.js";
import { editedPicture, outlinePicture, pixelPicture } from "../shared-2d/pictures.js";
import * as trash from "./trash.js";

const FILES = { image: "image.png" };
const MAIN = { image: "concept.png" };
const FIX = { tool: "generate_concept", args: {}, needs_user_ok: true };
export const noConcept = () => actionError("Generate or upload a concept image first.", "bad_request", { fix: FIX });
const key = () => randHex() + randHex() + randHex() + randHex();

function paths(id) {
  if (!/^[a-z0-9_-]{1,200}$/.test(id)) throw actionError("That concept is no longer in this project.", "not_found");
  return Object.fromEntries(Object.entries(FILES).map(([which, name]) => [which, "concepts/" + id + "/" + name]));
}

export function conceptEntry(ctx, id) {
  const found = data2d(ctx).concepts.find(row => row.id === id);
  if (!found) throw actionError("That concept is no longer in this project.", "not_found");
  return found;
}

export function conceptImages(ctx, id) {
  const files = ctx.projectData;
  if (id == null) {
    const image = readBlob(files, MAIN.image);
    return { image, cutout: image && hasTransparency(ctx, image) ? image : null };
  }
  const names = paths(id);
  const image = readBlob(files, names.image);
  return { image, cutout: image && hasTransparency(ctx, image) ? image : null };
}

export function applyMask(ctx, src, mask) {
  const image = decodeRgba(ctx, src);
  const alpha = decodeRgba(ctx, fit(ctx, mask, src)).data;
  for (let index = 0; index < alpha.length; index += 4) image.data[index + 3] = alpha[index];
  return encodeRgba(ctx, image);
}

export function maskBlob(ctx, cutout) {
  const { width, height, data } = decodeRgba(ctx, cutout);
  const alpha = new Uint8Array(width * height);
  for (let i = 0; i < alpha.length; i++) alpha[i] = data[i * 4 + 3];
  return ctx.nd.fromBlob(ctx.blobs.create(alpha), "uint8", [height, width]).toImage({ format: "png" });
}

export function mergeManualCutout(ctx, row, src, newAutoCut, styleChanged = false) {
  if (!row?.cutout_manual) return { cut: newAutoCut, manual: false };
  const stored = conceptImages(ctx, row.id);
  if (!stored.cutout) return { cut: newAutoCut, manual: false };
  if (!styleChanged) {
    return { cut: applyMask(ctx, src, maskBlob(ctx, stored.cutout)), manual: true };
  }
  const baseCut = newAutoCut || removeBgIfOpaque(ctx, src);
  const oldAuto = removeBgIfOpaque(ctx, revealRawRgb(ctx, stored.image));
  const out = decodeRgba(ctx, src);
  const baseData = decodeRgba(ctx, fit(ctx, baseCut, src)).data;
  const oldData = decodeRgba(ctx, fit(ctx, oldAuto, src)).data;
  const manData = decodeRgba(ctx, fit(ctx, stored.cutout, src)).data;
  const len = Math.min(out.data.length, baseData.length, oldData.length, manData.length);
  for (let i = 0; i < len; i += 4) {
    const aNew = baseData[i + 3];
    const aOld = oldData[i + 3];
    const aMan = manData[i + 3];
    const diff = aMan - aOld;
    out.data[i + 3] = diff < -2 ? Math.min(aNew, aMan) : diff > 2 ? Math.max(aNew, aMan) : aNew;
  }
  return { cut: encodeRgba(ctx, out), manual: true };
}

export function conceptAssets(ctx) {
  const files = ctx.projectData;
  return data2d(ctx).concepts.flatMap(row => {
    const name = paths(row.id).image;
    return files.exists(name) ? [{
      id: "concept:" + row.id, type: "image/png", label: "Concept", variant: null,
      rel_path: "data/concept/" + name, url: "",
      meta: { width: row.width, height: row.height, revision: row.revision },
    }] : [];
  });
}

function conceptCharacter(row, character) {
  return {
    gender_tag: row.meta?.gender_tag ?? character?.gender_tag,
    appearance_tags: row.meta?.appearance_tags ?? character?.appearance_tags,
  };
}

export function listConcepts(ctx) {
  const d = data2d(ctx);
  const files = ctx.projectData;
  const rows = (d.concepts || []).filter(row => files.exists("concepts/" + row.id + "/image.png"));
  const mainId = d.main_concept_id || (rows.length ? rows[rows.length - 1].id : null);
  const items = rows.map((row, idx) => {
    const imgs = conceptImages(ctx, row.id);
    const palette = effectiveConceptPalette(row.meta, row.post_cfg);
    return {
      id: row.id,
      label: `Concept ${idx + 1}`,
      is_main: row.id === mainId,
      character: conceptCharacter(row, d.character),
      revision: row.revision,
      width: row.width || 0,
      height: row.height || 0,
      has_cutout: Boolean(imgs.cutout),
      palette: paletteSummary(palette), picture_palette: palette,
      seed: row.seed ?? null,
      meta: { pixel_lora_file: row.meta?.pixel_lora_file, lora_file: row.meta?.lora_file, lora_strength: row.meta?.lora_strength },
    };
  });
  return { main_id: mainId, items };
}

export function readConcept(ctx, id = null) {
  const d = data2d(ctx);
  const files = ctx.projectData;
  const rows = (d.concepts || []).filter(row => files.exists("concepts/" + row.id + "/image.png"));
  const targetId = (typeof id === "string" && id.trim()) ? id.trim() : d.main_concept_id;
  let row = targetId ? rows.find(r => r.id === targetId) : null;
  let images = null;
  let idx = -1;
  if (row) {
    idx = rows.indexOf(row);
    // The main concept's file is the one other plugins and outside edits change.
    images = conceptImages(ctx, row.id === d.main_concept_id ? null : row.id);
  } else if (!targetId || targetId === d.main_concept_id) {
    const mainImgs = conceptImages(ctx, null);
    if (mainImgs.image) {
      images = mainImgs;
      row = {
        id: d.main_concept_id || "main",
        meta: d.meta || {},
        post_cfg: d.post_cfg || {},
        raw_is_1x: d.raw_concept_is_1x === true,
      };
    }
  }
  if (!row || !images || !images.image) {
    throw actionError("No concept image yet.", "not_found");
  }
  const palette = effectiveConceptPalette(row.meta, row.post_cfg);
  const character = { ...d.character, ...conceptCharacter(row, d.character) };
  const subjectPrompt = [character.appearance_tags, row.meta?.prompt].filter(Boolean).join(", ");
  return {
    id: row.id,
    label: idx >= 0 ? `Concept ${idx + 1}` : "Concept",
    is_main: row.id === d.main_concept_id || idx < 0,
    image: images.image,
    cutout: images.cutout || null,
    subject_prompt: subjectPrompt,
    character,
    style: {
      pixel_lora_file: row.meta?.pixel_lora_file || "",
      lora_file: row.meta?.lora_file || "",
      lora_strength: row.meta?.lora_strength ?? 1,
      extra_lora_file: row.meta?.extra_lora_file || "",
      extra_lora_strength: row.meta?.extra_lora_strength ?? 1,
      style_x: row.meta?.style_x ?? 0,
      style_y: row.meta?.style_y ?? 0,
      outline_tag: row.meta?.outline_tag || "auto",
      palette_tag: row.meta?.palette_tag || "auto",
    },
    post_cfg: row.post_cfg || d.post_cfg || {},
    palette,
    raw_is_1x: row.raw_is_1x === true,
  };
}

function store(ctx, row, image) {
  const names = paths(row.id);
  const next = { ...row, revision: key() };
  const concepts = data2d(ctx).concepts.slice();
  const index = concepts.findIndex(v => v.id === row.id);
  if (index < 0) concepts.push(next);
  else concepts[index] = next;
  writeBlob(ctx.projectData, names.image, image);
  ctx.project.setData({ concepts });
  return next;
}

export async function drawConcept(ctx, row, src, cut, manual, pal = effectiveConceptPalette(row.meta, row.post_cfg)) {
  if (!src) throw actionError("The concept image is missing.", "not_found");
  const cfg = row.post_cfg;
  const drawn = pixelPicture(ctx, src, cut, cfg, { manual, already1x: row.raw_is_1x, pal });
  const hooked = await ctx.runHooks("concept.post", {
    image: drawn.image, cutout: drawn.cutout, post_cfg: cfg,
  });
  const image = preserveHiddenRgb(ctx, src, isBlobHandle(hooked) ? hooked : isBlobHandle(hooked?.image) ? hooked.image : drawn.image);
  return { image, cutout: drawn.cutout };
}

// A stored picture is final: pixel art is at 1x from then on, so later edits never shrink it again.
const storedIs1x = (postCfg) => postCfg?.enabled !== false;

async function render(ctx, row, src, cut, manual = false) {
  const drawn = await drawConcept(ctx, row, src, cut, manual);
  const [width, height] = imageSize(ctx, drawn.image);
  const stored = { ...row, raw_is_1x: storedIs1x(row.post_cfg), width, height, cutout_manual: manual };
  return { row: store(ctx, stored, drawn.image), image: drawn.image };
}

function setMain(ctx, row, pinned, syncIdentity = true, image = conceptImages(ctx, row.id).image) {
  if (!image) throw actionError("The concept image is missing. Generate another concept.", "not_found");
  const data = data2d(ctx);
  // Main Concept edits keep existing T-poses and models, even when the reference changes.
  writeBlob(ctx.projectData, MAIN.image, image);
  const patch = {
    main_concept_id: row.id, concept_seed: row.seed, raw_concept_is_1x: row.raw_is_1x,
    cutout_manual: row.cutout_manual, meta: row.meta, post_cfg: row.post_cfg,
  };
  if (pinned !== undefined) patch.main_concept_pinned = pinned;
  if (syncIdentity) {
    const character = { ...data.character };
    if (typeof row.meta?.gender_tag === "string") {
      character.gender_tag = ctx.project.info().kind === "prop" ? "none" : row.meta.gender_tag;
    }
    if (typeof row.meta?.appearance_tags === "string") character.appearance_tags = row.meta.appearance_tags;
    patch.character = character;
  }
  ctx.project.setData(patch);
}

export async function addConcept(ctx, { raw, cut, seed, meta, postCfg, already1x, image = null, forceMain = false, manual = false, editedPixels = false }) {
  const data = data2d(ctx);
  const main = data.main_concept_id;
  if (!data.concepts.length && !main) {
    const old = conceptImages(ctx);
    if (old.image) {
      const [width, height] = imageSize(ctx, old.image);
      const row = store(ctx, { id: key(), seed: data.concept_seed, meta: data.meta, post_cfg: data.post_cfg,
        raw_is_1x: data.raw_concept_is_1x, cutout_manual: data.cutout_manual, width, height }, old.image);
      ctx.project.setData({ main_concept_id: row.id });
    }
  }
  const src = image || raw;
  const row = { id: key(), seed, meta, post_cfg: postCfg, raw_is_1x: already1x, edited_pixels: Boolean(editedPixels) };
  let rendered;
  if (image) {
    const hooked = await ctx.runHooks("concept.post", { image, cutout: cut, post_cfg: postCfg });
    const finalImage = preserveHiddenRgb(ctx, src, isBlobHandle(hooked) ? hooked : isBlobHandle(hooked?.image) ? hooked.image : image);
    const [width, height] = imageSize(ctx, finalImage);
    rendered = {
      row: store(ctx, { ...row, raw_is_1x: storedIs1x(postCfg), width, height, cutout_manual: manual }, finalImage),
      image: finalImage,
    };
  } else {
    rendered = await render(ctx, row, src, cut, manual);
  }
  if (forceMain || !main || !data.main_concept_pinned) {
    setMain(ctx, rendered.row, forceMain ? undefined : false, !forceMain, rendered.image);
  }
  return rendered.row;
}

export function makeMain(ctx, id, pinned) {
  if (pinned && !id) throw actionError("Pick a concept to pin as Main.", "bad_request", { field: "result_id" });
  const d = data2d(ctx);
  const selected = pinned ? id : d.concepts.at(-1)?.id;
  if (selected) setMain(ctx, conceptEntry(ctx, selected), pinned);
  else ctx.project.setData({ main_concept_pinned: false });
}

export async function reprocessConcept(ctx, id, patch = {}, edit = undefined) {
  const main = data2d(ctx).main_concept_id;
  id ||= main;
  if (!id) throw noConcept();
  const row = conceptEntry(ctx, id);
  const stored = conceptImages(ctx, id);
  const prev = stored.image;
  if (!prev) throw actionError("The concept image is missing.", "not_found");
  const next = { ...row, post_cfg: { ...row.post_cfg, ...patch } };
  if (patch.grid_mode === "div4" && row.seed == null) next.raw_is_1x = false;
  const manual = edit === undefined ? row.cutout_manual : Boolean(edit);
  let cut = stored.cutout;
  if (edit !== undefined) {
    cut = edit ? editedPicture(ctx, prev, edit) : preserveHiddenRgb(ctx, prev, removeBgIfOpaque(ctx, revealRawRgb(ctx, prev)));
    if (!Object.keys(patch).length) {
      const hooked = await ctx.runHooks("concept.post", { image: cut, cutout: cut, post_cfg: next.post_cfg });
      const finalImg = preserveHiddenRgb(ctx, prev, isBlobHandle(hooked) ? hooked : isBlobHandle(hooked?.image) ? hooked.image : cut);
      const [width, height] = imageSize(ctx, finalImg);
      const nextRow = store(ctx, { ...next, width, height, cutout_manual: manual }, finalImg);
      if (id === main) setMain(ctx, nextRow, undefined, false, finalImg);
      return nextRow;
    }
  }
  const rendered = await render(ctx, next, edit !== undefined ? cut : prev, cut, manual);
  const finalImg = preserveHiddenRgb(ctx, prev, rendered.image);
  if (finalImg !== rendered.image) {
    writeBlob(ctx.projectData, paths(id).image, finalImg);
    rendered.image = finalImg;
  }
  if (id === main) setMain(ctx, rendered.row, undefined, false, rendered.image);
  return rendered.row;
}

export async function savePaintedConcept(ctx, id, editedBlob) {
  const main = data2d(ctx).main_concept_id;
  id ||= main;
  if (!id) throw noConcept();
  const row = conceptEntry(ctx, id);
  const stored = conceptImages(ctx, id);
  const preserved = editedPicture(ctx, stored.image, editedBlob);
  const cut = hasTransparency(ctx, preserved) ? preserved : null;
  const manual = Boolean(cut);
  const hooked = await ctx.runHooks("concept.post", {
    image: preserved,
    cutout: cut,
    post_cfg: row.post_cfg,
  });
  const finalImage = preserveHiddenRgb(ctx, preserved, isBlobHandle(hooked) ? hooked : isBlobHandle(hooked?.image) ? hooked.image : preserved);
  const [fw, fh] = imageSize(ctx, finalImage);
  const nextPostCfg = { ...(row.post_cfg || {}), outline: "none" };
  const nextRow = store(ctx, {
    ...row,
    post_cfg: nextPostCfg,
    width: fw,
    height: fh,
    raw_is_1x: storedIs1x(row.post_cfg),
    cutout_manual: manual,
    edited_pixels: true,
  }, finalImage);
  if (id === main) setMain(ctx, nextRow, undefined, false, finalImage);
  return nextRow;
}

export async function applyOutlineConcept(ctx, id, {
  outline = "outer",
  outline_color = "darker",
  outline_darken = 0.5,
  outline_hex = "#141013",
  as_copy = false,
} = {}) {
  const main = data2d(ctx).main_concept_id;
  id ||= main;
  if (!id) throw noConcept();
  const row = conceptEntry(ctx, id);
  const src = conceptImages(ctx, id).image;
  if (!src) throw actionError("The concept image is missing.", "not_found");
  const outlined = outlinePicture(ctx, src, { outline, outline_color, outline_darken, outline_hex });
  const nextPostCfg = { ...(row.post_cfg || {}), outline: "none" };
  const cut = hasTransparency(ctx, outlined) ? outlined : null;
  const manual = Boolean(cut);
  if (as_copy) {
    return addConcept(ctx, {
      image: outlined,
      cut,
      seed: row.seed,
      meta: row.meta,
      postCfg: nextPostCfg,
      already1x: true,
      manual,
      editedPixels: true,
    });
  }
  const hooked = await ctx.runHooks("concept.post", {
    image: outlined,
    cutout: cut,
    post_cfg: nextPostCfg,
  });
  const finalImage = preserveHiddenRgb(ctx, src, isBlobHandle(hooked) ? hooked : isBlobHandle(hooked?.image) ? hooked.image : outlined);
  const [fw, fh] = imageSize(ctx, finalImage);
  const nextRow = store(ctx, {
    ...row,
    post_cfg: nextPostCfg,
    width: fw,
    height: fh,
    raw_is_1x: storedIs1x(nextPostCfg),
    cutout_manual: manual,
    edited_pixels: true,
  }, finalImage);
  if (id === main) setMain(ctx, nextRow, undefined, false, finalImage);
  return nextRow;
}

export async function replaceConcept(ctx, id, { raw, image, cut, meta, postCfg, already1x, editedPixels, freshAlpha = false }) {
  const row = conceptEntry(ctx, id);
  const src = image || raw;
  const styleChanged = meta.style_x !== row.meta.style_x || meta.style_y !== row.meta.style_y;
  const merged = freshAlpha ? { cut, manual: false } : mergeManualCutout(ctx, row, src, cut, styleChanged);
  const rendered = await render(
    ctx,
    {
      ...row,
      meta,
      post_cfg: postCfg,
      raw_is_1x: already1x,
      edited_pixels: editedPixels !== undefined ? Boolean(editedPixels) : Boolean(row.edited_pixels),
    },
    src,
    merged.cut,
    merged.manual,
  );
  if (id === data2d(ctx).main_concept_id) setMain(ctx, rendered.row, undefined, true, rendered.image);
  return rendered.row;
}

export async function replaceInpaintedConcept(ctx, id, { raw, image, cut, meta, postCfg, already1x, manual }) {
  const row = conceptEntry(ctx, id);
  const src = image || raw;
  const nextRow = {
    ...row,
    // Keep the original generation seed so decoupled Seed restyle reproduces the same character.
    seed: row.seed ?? null,
    meta: meta || row.meta,
    post_cfg: postCfg || row.post_cfg,
    raw_is_1x: already1x ?? row.raw_is_1x,
    edited_pixels: true,
  };
  const rendered = await render(ctx, nextRow, src, cut, Boolean(manual ?? row.cutout_manual));
  if (id === data2d(ctx).main_concept_id) setMain(ctx, rendered.row, undefined, false, rendered.image);
  return rendered.row;
}

export function deleteConcept(ctx, id) {
  const row = conceptEntry(ctx, id);
  const d = data2d(ctx);
  const index = d.concepts.findIndex(v => v.id === id);
  const concepts = d.concepts.filter(v => v.id !== id);
  const main = d.main_concept_id === id;
  const pinned = d.main_concept_pinned;
  const files = paths(id);
  const token = trash.put(ctx, "concepts", { row, ...files }, Object.keys(files), { index, main, pinned });
  ctx.project.setData({ concepts });
  if (main) {
    const next = pinned ? concepts[Math.min(index, concepts.length - 1)] : concepts.at(-1);
    if (next) setMain(ctx, next, false);
    else {
      writeBlob(ctx.projectData, MAIN.image, null);
      ctx.project.setData({ main_concept_id: null, main_concept_pinned: false, concept_seed: null,
        cutout_manual: false, raw_concept_is_1x: false });
    }
  }
  return token;
}

export function restoreConcept(ctx, token) {
  const record = trash.peek(ctx, "concepts", token);
  const { row } = record.entry;
  const concepts = data2d(ctx).concepts.slice();
  if (concepts.some(v => v.id === row.id)) throw actionError("A concept with that id is already there.", "conflict");
  trash.take(ctx, "concepts", token);
  concepts.splice(Math.min(record.extra.index, concepts.length), 0, row);
  ctx.project.setData({ concepts });
  if (record.extra.main) setMain(ctx, row, record.extra.pinned);
  return row.id;
}
