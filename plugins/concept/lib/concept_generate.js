import { data2d } from "../shared-2d/defaults_2d.js";
import { actionError } from "../shared-2d/common.js";
import {
  addConcept, applyMask, conceptEntry, conceptImages, drawConcept, maskBlob, mergeManualCutout,
  replaceConcept, replaceInpaintedConcept,
} from "./concept_gallery.js";
import {
  applyStyle, alphaStepsFor, animaGenerate, animaInfo, animaLastRun, animaLoras, autoPromptTags, currentQuality, decodeRgba, encodeRgba, f32,
  flag, hasTransparency, imageSize, modelName, ownAlpha, pixelDecode, preserveHiddenRgb, presetFor, randomSeed, removeBgIfOpaque, revealRawRgb, stopped,
  toWhiteRgb,
} from "../shared-2d/generate2d.js";
import { base64, decodeBase64, fit } from "../shared-2d/images_2d.js";
import { NONE, effectiveConceptPalette, isLimited, normalize, paletteTagFor, papifyPayload, resolveRef, rows as paletteRows } from "../shared-2d/palette.js";
import { INPAINT_ARGS, PICTURE_ARGS, OUTLINE_TAG, REDRAW_ARGS, RESTYLE_ARGS, STYLE_ARGS, pixelPicture } from "../shared-2d/pictures.js";
import { renderPixelGrid } from "../shared-2d/pixel_grid.js";
import { DEFAULT_PROMPT, PROP_DEFAULT_NEGATIVE, PROP_DEFAULT_PROMPT } from "../shared-2d/presets.js";
import {
  clampPixelStyle, conceptFinalPrompt, ensureWhiteBgFallback, isInternalPixelLora, joinNegatives, singleLoraList, stripNegativeTags, withAutoNegatives, promptSeenFrom,
} from "../shared-2d/prompts.js";
import { state2d } from "./state_2d.js";

const STYLE_REF_MAX = 3;
const STYLE_SNAP_CFG = { enabled: true, remove_bg: false, grid_mode: "none", outline: "none", dither: "none", palette_mode: "none" };

function snapStyleRef(ctx, blob, pal) {
  const { colors, anchors } = paletteRows(pal);
  if (!colors.length) return blob;
  return renderPixelGrid(ctx, blob, null, STYLE_SNAP_CFG, { already1x: true, kw: { palette: colors, anchors } });
}

function styleRefSlots(ctx, data, info, args, targetPalette) {
  if (args.use_style_refs === false) return null;
  const snapRef = info.default_snapref_adapter;
  const saved = Array.isArray(data.style_refs) ? data.style_refs : [];
  const blobs = [];
  if (Array.isArray(args.style_ref_b64s) && args.style_ref_b64s.length) {
    for (const raw of args.style_ref_b64s.slice(0, STYLE_REF_MAX)) {
      if (typeof raw === "string" && raw.trim()) blobs.push(decodeBase64(ctx, raw, "style_ref_b64s"));
    }
  } else {
    for (const row of saved.slice(0, STYLE_REF_MAX)) {
      const rel = `style_refs/${row.id}.png`;
      if (row?.id && ctx.projectData.exists(rel)) blobs.push(ctx.projectData.readBlob(rel));
    }
  }
  if (!blobs.length) return null;
  const rawStrength = args.style_ref_strength ?? data.style_ref_strength ?? 0.0;
  const strength = f32(Math.max(-1.0, Math.min(1.5, Number(rawStrength) || 0.0)));
  const limited = isLimited(targetPalette);
  const slots = blobs.map((blob) => {
    const white = toWhiteRgb(ctx, blob);
    let prepared = limited ? snapStyleRef(ctx, white, targetPalette) : white;
    const [w, h] = imageSize(ctx, prepared);
    const maxSide = Math.max(w, h);
    if (maxSide > 0 && maxSide < 512) {
      const k = Math.max(2, Math.floor(704 / maxSide));
      prepared = ctx.kernels.image_resize({ image: prepared, width: w * k, height: h * k, filter: "nearest" }).blob;
    }
    return { image: prepared, mode: "style", logit_bias: strength };
  });
  return { ref_adapter: snapRef, ref_slots: slots };
}

const slidersKey = (list) => JSON.stringify((list ?? []).map((s) => [s.left, s.right, s.value]));

function loraPairs(meta) {
  const loras = singleLoraList(meta.lora_file, meta.lora_strength).map(([name, strength]) => [name, f32(strength)]);
  const extra = meta.extra_lora_file;
  if (extra.trim() && meta.extra_lora_strength !== 0 && !loras.some(([name]) => name === extra)) {
    loras.push([extra, f32(meta.extra_lora_strength)]);
  }
  return loras;
}

// The pixels a restyle starts from, and the size it draws them at.
function restyleBase(ctx, id) {
  const { image, cutout } = conceptImages(ctx, id);
  if (!image) throw actionError("The concept image is missing.", "not_found");
  const [width, height] = imageSize(ctx, image);
  const scale = Math.max(1, Math.min(4, Math.floor(1024 / Math.max(width, height, 1))));
  const snap64 = (v) => Math.max(512, Math.min(1024, Math.round((v * scale) / 64) * 64 || 704));
  return { image, cutout, size: [snap64(width), snap64(height)] };
}

// `base` is restyleBase's, for a picture that is not a concept.
async function buildPlan(ctx, args, style = null, base = null) {
  for (const field of ["lora_file", "extra_lora_file", "unet_name"]) {
    if (args[field] != null) modelName(args[field], field);
  }
  const data = data2d(ctx);
  const kind = ctx.project.info().kind;
  const prop = kind === "prop";
  const q = presetFor(await currentQuality(ctx)).concept;
  const info = await animaInfo(ctx);
  const from = style ? style.meta : args;
  const character = { ...data.character };
  if (from.gender_tag != null) character.gender_tag = prop ? "none" : from.gender_tag.trim();
  if (from.appearance_tags != null) character.appearance_tags = from.appearance_tags.trim();
  const savedCutout = ctx.project.data().post_cfg?.remove_bg;
  const postCfg = style ? { ...style.post_cfg } : {
    ...data.post_cfg, remove_bg: savedCutout ?? q.remove_bg, ...args.post_cfg, palette_swap: { ...NONE },
  };
  const genPalette = style ? normalize(from.gen_palette ?? from.palette) : await resolveRef(ctx, args.palette);
  const swap = style ? (args.palette_swap == null ? normalize(postCfg.palette_swap) : await resolveRef(ctx, args.palette_swap)) : NONE;
  const targetPalette = isLimited(swap) ? swap : genPalette;
  const useImg2Img = Boolean(
    style && (args.mask_b64 != null || style.seed == null || (args.use_img2img === false ? false : (style.edited_pixels || args.use_img2img === true))),
  );
  const decoupledFromEdits = Boolean(style && style.edited_pixels && !useImg2Img);
  const seed = style
    ? (useImg2Img && Number.isInteger(args.seed) && args.seed >= 0 ? args.seed : (style.seed ?? randomSeed()))
    : (args.seed == null || args.seed < 0 ? randomSeed() : args.seed);
  const styleX = clampPixelStyle(args.style_x);
  const styleY = clampPixelStyle(args.style_y);
  const genX = style ? clampPixelStyle(from.gen_style_x ?? from.style_x) : styleX;
  const genY = style ? clampPixelStyle(from.gen_style_y ?? from.style_y) : styleY;
  const meta = {
    ...(style ? from : data.meta),
    prompt: from.prompt ?? (prop ? PROP_DEFAULT_PROMPT : DEFAULT_PROMPT),
    negative: from.negative ?? (prop ? PROP_DEFAULT_NEGATIVE : ""),
    lora_file: (style && style.seed == null && !from.lora_file)
      ? (data.meta.lora_file || info.default_lora || "")
      : (from.lora_file ?? (style && !useImg2Img ? "" : data.meta.lora_file ?? (info.default_lora || ""))),
    lora_strength: from.lora_strength ?? (style ? 1 : data.meta.lora_strength ?? 1),
    width: (style ? from.width || null : from.width ?? data.meta.width) ?? 704,
    height: (style ? from.height || null : from.height ?? data.meta.height) ?? 704,
    steps: (style ? from.steps || null : from.steps) ?? q.steps,
    cfg: from.cfg ?? 1,
    sampler: from.sampler ?? "euler",
    scheduler: from.scheduler ?? "sgm_uniform",
    use_identity: from.use_identity ?? true,
    extra_lora_file: from.extra_lora_file ?? "",
    extra_lora_strength: from.extra_lora_strength ?? 1,
    style_strengths: from.style_strengths ?? {},
    style_x: styleX, style_y: styleY, gen_style_x: genX, gen_style_y: genY,
    style_sliders: args.style_sliders ?? from.style_sliders ?? [],
    gen_style_sliders: style ? (from.gen_style_sliders ?? from.style_sliders ?? []) : (args.style_sliders ?? []),
    outline_tag: args.outline_tag ?? from.outline_tag ?? "auto",
    palette_tag: from.palette_tag || "auto",
    palette: genPalette, gen_palette: genPalette,
    gender_tag: character.gender_tag || "", appearance_tags: character.appearance_tags || "",
  };
  const rawUnet = from.unet_name?.trim() || null;
  const installedUnets = info.choices?.models;
  const unetName = (!style && !args._savedMeta)
    ? rawUnet
    : (rawUnet && Array.isArray(installedUnets) && installedUnets.includes(rawUnet) ? rawUnet : null);
  // The project's saved model is a past run's, not a choice: only an asked-for model is sent.
  delete meta.unet_name;
  if (unetName) meta.unet_name = unetName;
  // Automatic tags changed by hand belong to this picture, not to the next one.
  for (const key of ["auto_tags", "auto_negative"]) {
    if (from[key] != null) meta[key] = from[key];
    else delete meta[key];
  }
  // The second style is always the user's own pick: a missing file is an error, not a silent skip.
  const extra = meta.extra_lora_file.trim();
  if (extra && meta.extra_lora_strength !== 0) {
    const same = (a, b) => a.replace(/\\/g, "/") === b.replace(/\\/g, "/");
    const { all_loras, item } = await animaLoras(ctx, extra);
    if (!all_loras.some((file) => same(file, extra))) {
      throw actionError(`The style “${item.name}” is missing. Pick another style or None.`, "unavailable", { status: 400 });
    }
  }
  const loras = loraPairs(meta);
  const hasPixelLora = style ? isInternalPixelLora(meta.lora_file) && meta.lora_strength !== 0
    : loras.some(([name, strength]) => isInternalPixelLora(name) && strength !== 0);
  // Only pixel art goes through the pixel grid; other styles keep their full-size picture.
  postCfg.enabled = hasPixelLora;
  const styleChanged = genX !== styleX || genY !== styleY;
  const styleChangedFromSaved = Boolean(style && (
    clampPixelStyle(from.style_x) !== styleX || clampPixelStyle(from.style_y) !== styleY
    || meta.outline_tag !== (from.outline_tag || "auto")
    || slidersKey(from.style_sliders) !== slidersKey(meta.style_sliders)));
  if (style && !useImg2Img && styleChanged && !hasPixelLora) throw actionError("Enable Pixel Art to adjust style axes on this concept.");
  const wantRemoveBg = flag(postCfg, "remove_bg", q.remove_bg);
  const alphaAdapter = info.paths?.alpha_adapter ?? null;
  const wantRgba = wantRemoveBg && alphaAdapter !== null;
  let corePrompt = conceptFinalPrompt(meta.prompt, kind, character, meta.use_identity);
  if (from.auto_tags == null && wantRemoveBg && !wantRgba) corePrompt = ensureWhiteBgFallback(corePrompt);
  const tags = (x, y, pal, outlineTag) => autoPromptTags(ctx, corePrompt, loras, wantRgba, {
    styleX: x, styleY: y, outlineTag, autoTags: from.auto_tags,
    paletteTag: paletteTagFor(pal, meta.palette_tag, { maxSide: Math.max(meta.width, meta.height) }),
  }, info.style_loras);
  // On Tune (style !== null), keep the original concept's Color feel (genPalette) so Palette swap
  // never flips "rich palette" <-> "limited palette" in the text prompt and redraws the character.
  const prompt = tags(styleX, styleY, style ? genPalette : targetPalette, meta.outline_tag);
  const pixel = pixelDecode(info, postCfg, loras);
  const alphaPass = wantRgba;
  const genArgs = {
    unet_name: unetName,
    prompt,
    negative: withAutoNegatives(meta.negative, wantRemoveBg, from.auto_negative),
    width: meta.width,
    height: meta.height,
    steps: meta.steps,
    cfg: f32(meta.cfg),
    seed,
    sampler: meta.sampler,
    scheduler: meta.scheduler,
    loras,
    alpha: alphaPass,
    alpha_steps: alphaStepsFor(pixel),
    pixel_decode: pixel,
    include_pixel_fields: true,
  };
  let mask = null;
  if (useImg2Img) {
    const { image: baseBlob, cutout, size: [genW, genH] } = base || restyleBase(ctx, style.id);
    const [curW, curH] = imageSize(ctx, baseBlob);
    const defaultDenoise = styleChangedFromSaved ? 0.60 : 0.40;
    const denoise = Math.max(0.15, Math.min(0.85, Number(args.denoise ?? defaultDenoise)));
    const baseSteps = meta.steps || 8;
    // Start at an advanced step on the native turbo schedule (e.g. 3 steps at d=0.38, 5 at d=0.60).
    const tailSteps = Math.max(2, Math.min(baseSteps, Math.round(baseSteps * denoise)));
    genArgs.width = genW;
    genArgs.height = genH;
    genArgs.steps = tailSteps;
    if (!args.skipInitImage) {
      const resizedInit = (curW === genW && curH === genH)
        ? baseBlob
        : ctx.kernels.image_resize({ image: baseBlob, width: genW, height: genH, filter: "nearest" }).blob;
      genArgs.init_image = toWhiteRgb(ctx, resizedInit);
      // A painted area: only it is repainted, and the concept is pasted back as it was outside it.
      if (args.mask_b64 != null) {
        const mask1x = args.mask_b64.trim() && fit(ctx, decodeBase64(ctx, args.mask_b64, "mask_b64"), baseBlob);
        if (!mask1x || !decodeRgba(ctx, mask1x).data.some((_, i, pixels) => i % 4 === 0 && maskPixel(pixels, i))) {
          throw actionError("Paint an area or choose Whole.", "bad_request", { field: "mask_b64" });
        }
        genArgs.mask = ctx.kernels.image_resize({ image: mask1x, width: genW, height: genH, filter: "nearest" }).blob;
        mask = { mask1x, base: baseBlob, baseCut: hasTransparency(ctx, baseBlob) ? baseBlob : (cutout || null) };
      }
    }
    genArgs.denoise = f32(denoise);
    meta.width = genW;
    meta.height = genH;
  }
  const papSteps = useImg2Img ? genArgs.steps : meta.steps;
  const papify = papifyPayload(targetPalette, { blockSize: hasPixelLora ? 4 : 2, steps: papSteps });
  if (papify) {
    if (useImg2Img) {
      if (papSteps <= 2) papify.project_steps = [0];
      else if (papSteps === 3) papify.project_steps = [0, 1];
      else if (papSteps === 4) papify.project_steps = [1, 2];
      else papify.project_steps = papify.project_steps.filter((s) => s < papSteps - 1);
    }
    genArgs.papify = papify;
  }
  if (!useImg2Img) {
    const styleRefs = styleRefSlots(ctx, data, info, args, targetPalette);
    if (styleRefs) {
      genArgs.ref_adapter = styleRefs.ref_adapter;
      genArgs.ref_slots = styleRefs.ref_slots;
    }
  }
  applyStyle(genArgs, meta.style_sliders, style && !useImg2Img ? {
    basePrompt: tags(genX, genY, genPalette, from.outline_tag), styleChanged, swap: isLimited(swap),
  } : null);
  if (style) postCfg.palette_swap = swap;
  return { genArgs, meta, seed, postCfg, targetPalette, pixel, styleChanged, styleChangedFromSaved, useImg2Img, decoupledFromEdits, mask };
}

// Draws a plan, and puts the picture in its painted area when it has one: { image, cut (null: opaque), genRes }, or
// null when it was stopped. `finish` takes what was drawn { image, cut } before that; `view` is the camera that sees it.
async function drawPlan(ctx, plan, { view = null, finish = (drawn) => drawn } = {}) {
  if (view) plan.genArgs.prompt = promptSeenFrom(plan.genArgs.prompt, view);
  let genRes = null;
  try {
    genRes = await animaGenerate(ctx, plan.genArgs);
  } catch (error) {
    if (!stopped(ctx, error)) throw error;
  }
  plan.meta.pixel_lora_file = genRes?.pixel_lora_file || "";
  if (genRes?.unet_name) plan.meta.unet_name = genRes.unet_name;
  const raw = genRes?.image ?? null;
  if (!raw) return null;
  const drawn = finish({ image: raw, cut: hasTransparency(ctx, raw) ? ownAlpha(ctx, raw, genRes.used_alpha_tae === true) : null });
  if (!plan.mask) return { ...drawn, genRes };
  const { base, baseCut, mask1x } = plan.mask;
  const image = maskedComposite(ctx, base, baseCut, drawn.image, drawn.cut, mask1x, plan.postCfg.remove_bg !== false);
  return { image, cut: hasTransparency(ctx, image) ? image : null, genRes };
}

async function generate(ctx, args, mode, includePrompt = false) {
  const preview = mode === "preview";
  const style = mode !== "generate" ? conceptEntry(ctx, args.result_id) : null;
  const cachedB64 = args.image_b64?.trim() || "";
  const skipInitImage = Boolean(mode === "apply" && style && cachedB64);
  const plan = await buildPlan(ctx, { ...args, previewRgb: preview, skipInitImage }, style);
  const restyleMode = plan.useImg2Img ? "img2img" : "seed";

  // Fast commit when style_apply receives cached preview bytes (avoids a second GPU run).
  if (mode === "apply" && style && cachedB64) {
    const img = decodeBase64(ctx, cachedB64, "image_b64");
    const cut = hasTransparency(ctx, img) ? img : null;
    const already1x = typeof args.already1x === "boolean" ? args.already1x : plan.pixel;
    const next = {
      image: img,
      cut,
      seed: plan.seed,
      meta: plan.meta,
      postCfg: plan.postCfg,
      already1x,
      editedPixels: Boolean(plan.useImg2Img || (!plan.decoupledFromEdits && style.edited_pixels)),
      freshAlpha: Boolean(plan.decoupledFromEdits || plan.styleChangedFromSaved),
    };
    let row;
    if (!args.as_copy) {
      row = await replaceConcept(ctx, style.id, next);
    } else {
      if (style.cutout_manual && !cut && !plan.decoupledFromEdits && !plan.styleChangedFromSaved) {
        const merged = mergeManualCutout(ctx, style, img, cut, plan.styleChangedFromSaved);
        next.cut = merged.cut;
        next.manual = merged.manual;
      }
      row = await addConcept(ctx, next);
    }
    return {
      ...state2d(ctx),
      concept_result_id: row.id,
      size: [row.width, row.height],
      interrupted: false,
      seed: plan.seed,
      used_pixel_tae: already1x,
      restyle_mode: restyleMode,
    };
  }

  const drawn = await drawPlan(ctx, plan);
  if (!drawn) return { ...(preview ? { ok: true } : state2d(ctx)), interrupted: true };
  const { image: genImg, cut: ownCut, genRes } = drawn;
  if (preview) {
    const [width, height] = imageSize(ctx, genImg);
    const hasPendingCut = Boolean(args.cutout_b64?.trim());
    // Always compute fresh alpha whenever the shape can change (style shift, img2img, or decoupled seed restyle)
    // so a stale cutout mask is never slapped onto a new silhouette.
    const reuseOldCutout = !plan.useImg2Img && !plan.decoupledFromEdits && !plan.styleChangedFromSaved
      && (hasPendingCut || style.cutout_manual);
    if (!reuseOldCutout) {
      const cut = ownCut || (plan.postCfg.remove_bg !== false ? removeBgIfOpaque(ctx, genImg) : null);
      const picture = (await drawConcept(
        ctx,
        { ...style, meta: plan.meta, post_cfg: plan.postCfg, raw_is_1x: plan.pixel },
        genImg,
        cut,
        plan.useImg2Img ? Boolean(cut) : false,
        plan.targetPalette,
      )).image;
      const [dw, dh] = imageSize(ctx, picture);
      return {
        ok: true, interrupted: false,
        pixel_lora_file: plan.meta.pixel_lora_file,
        preview_b64: base64(ctx, picture),
        image_b64: base64(ctx, picture),
        already1x: true,
        preview_transparent: Boolean(cut),
        width: dw, height: dh,
        style_x: plan.meta.style_x, style_y: plan.meta.style_y,
        seed: plan.seed,
        restyle_mode: restyleMode,
      };
    }
    if (plan.postCfg.remove_bg !== false) {
      const cutSrc = hasPendingCut ? decodeBase64(ctx, args.cutout_b64) : conceptImages(ctx, style.id).cutout;
      if (cutSrc) {
        const isManual = Boolean(hasPendingCut || style.cutout_manual);
        const previewCut = applyMask(ctx, genImg, maskBlob(ctx, cutSrc));
        const picture = (await drawConcept(
          ctx,
          { ...style, meta: plan.meta, post_cfg: plan.postCfg, raw_is_1x: plan.pixel },
          genImg,
          previewCut,
          isManual,
          plan.targetPalette,
        )).image;
        const [dw, dh] = imageSize(ctx, picture);
        return {
          ok: true, interrupted: false,
          pixel_lora_file: plan.meta.pixel_lora_file,
          preview_b64: base64(ctx, picture),
          image_b64: base64(ctx, picture),
          already1x: true,
          preview_transparent: true,
          width: dw, height: dh,
          style_x: plan.meta.style_x, style_y: plan.meta.style_y,
          seed: plan.seed,
          restyle_mode: "seed",
        };
      }
    }
    return {
      ok: true, interrupted: false,
      pixel_lora_file: plan.meta.pixel_lora_file,
      preview_b64: base64(ctx, genImg),
      image_b64: base64(ctx, genImg),
      already1x: plan.pixel,
      preview_transparent: false,
      width, height,
      style_x: plan.meta.style_x, style_y: plan.meta.style_y,
      seed: plan.seed,
      restyle_mode: "seed",
    };
  }
  const next = {
    raw: genImg, cut: ownCut, seed: plan.seed, meta: plan.meta, postCfg: plan.postCfg, already1x: plan.pixel,
    editedPixels: Boolean(plan.useImg2Img || (!plan.decoupledFromEdits && style?.edited_pixels)),
    freshAlpha: Boolean(plan.decoupledFromEdits || plan.styleChangedFromSaved),
  };
  let row;
  if (style && !args.as_copy) {
    row = await replaceConcept(ctx, style.id, next);
  } else {
    if (style && style.cutout_manual && !plan.decoupledFromEdits && !plan.styleChangedFromSaved) {
      const merged = mergeManualCutout(ctx, style, genImg, ownCut, plan.styleChangedFromSaved);
      next.cut = merged.cut;
      next.manual = merged.manual;
    }
    row = await addConcept(ctx, next);
  }
  return { ...state2d(ctx), concept_result_id: row.id, size: [row.width, row.height],
    interrupted: false, seed: plan.seed, used_pixel_tae: plan.pixel,
    restyle_mode: restyleMode,
    last_run: animaLastRun(genRes),
    ...(includePrompt ? { final_prompt: plan.genArgs.prompt } : {}) };
}

export async function generateAgentConcept(ctx, { extra_tags, ...args }) {
  const data = data2d(ctx);
  const base = data.meta.prompt?.trim() || (ctx.project.info().kind === "prop" ? PROP_DEFAULT_PROMPT : DEFAULT_PROMPT);
  const extra = extra_tags?.replace(/^[,\s]+|[,\s]+$/gu, "");
  const prompt = args.prompt ?? base;
  const next = { ...args, prompt: extra ? `${prompt.replace(/[,\s]+$/gu, "")}, ${extra}` : prompt };
  const result = await generate(ctx, next, "generate", true);
  if (!result.interrupted && args.prompt == null && extra) {
    ctx.project.setData({ meta: { ...data2d(ctx).meta, prompt: base } });
  }
  return result;
}

const string = { type: "string" };
const number = { type: "number" };
const natural = { type: "integer", minimum: 0 };
const object = { type: "object" };
const boolean = { type: "boolean" };
const style = { result_id: string, ...REDRAW_ARGS };

function action(http, title, effect, properties, required, mode) {
  return { http, title, doc: title, group: "concept", effect, gpu: true,
    ...(effect === "project" ? { undo: "snapshot" } : {}),
    args: { type: "object", properties, required, additionalProperties: false }, run: (ctx, args) => generate(ctx, args, mode) };
}

function maskPixel(pixels, i) {
  return pixels[i] >= 128 && pixels[i + 3] >= 128;
}

function compositeByMask(ctx, baseBlob, genBlob, maskBlobRef) {
  const baseImg = decodeRgba(ctx, fit(ctx, baseBlob, genBlob));
  const genImg = decodeRgba(ctx, genBlob);
  const maskImg = decodeRgba(ctx, fit(ctx, maskBlobRef, genBlob));
  const out = new Uint8Array(baseImg.data);
  const len = Math.min(out.length, genImg.data.length, maskImg.data.length);
  for (let i = 0; i < len; i += 4) {
    if (maskPixel(maskImg.data, i)) {
      out[i] = genImg.data[i];
      out[i + 1] = genImg.data[i + 1];
      out[i + 2] = genImg.data[i + 2];
      out[i + 3] = genImg.data[i + 3];
    }
  }
  return encodeRgba(ctx, { width: genImg.width, height: genImg.height, data: out });
}

// The generated picture inside the mask, the concept as it was outside; with background removal each side
// keeps its own cutout.
function maskedComposite(ctx, base, baseCut, genImg, genCut, mask1x, removeBg) {
  const rgb = compositeByMask(ctx, base, genImg, mask1x);
  if (!removeBg) return rgb;
  return preserveHiddenRgb(ctx, rgb, compositeByMask(ctx, baseCut || base, genCut || removeBgIfOpaque(ctx, genImg), mask1x));
}

// The concept an inpaint pass edits: its picture, or the page's with edits not applied yet, and its cutout.
function inpaintedConcept(ctx, args) {
  const targetId = args.result_id || data2d(ctx).main_concept_id;
  if (!targetId) throw actionError("Generate or upload a concept image first.", "bad_request");
  const row = conceptEntry(ctx, targetId);
  const imgs = conceptImages(ctx, row.id);
  const image = args.base_image_b64?.trim() ? decodeBase64(ctx, args.base_image_b64, "base_image_b64") : imgs.image;
  if (!image) throw actionError("The concept image is missing.", "not_found");
  return { row, image, cutout: imgs.cutout || null };
}

// The size a picture is drawn at: the one it was generated at, else its own, with small pixel art enlarged.
function inpaintSize(row, width, height) {
  if (row.seed != null && Number(row.meta?.width) >= 384 && Number(row.meta?.height) >= 384) {
    return [Math.round(Number(row.meta.width) / 16) * 16, Math.round(Number(row.meta.height) / 16) * 16];
  }
  const maxSide = Math.max(width, height, 1);
  const scale = maxSide < 384 ? Math.max(4, Math.round(704 / maxSide)) : 1;
  const snap64 = (v) => Math.max(384, Math.min(1280, Math.round((v * scale) / 64) * 64));
  return [snap64(width), snap64(height)];
}

// Draws the masked part of `image` again, the way `row` was generated (its meta, post_cfg and seed). `finish` takes
// the drawn picture { image, cut } before it is put in the mask.
async function runInpaintPass(ctx, args, { row: baseRow, image: displayBlob, cutout = null, ...how }) {
  const baseCut = hasTransparency(ctx, displayBlob) ? displayBlob : cutout;
  const [dispW, dispH] = imageSize(ctx, displayBlob);
  const [genW, genH] = inpaintSize(baseRow, dispW, dispH);
  const resizedDisp = (dispW === genW && dispH === genH)
    ? displayBlob
    : ctx.kernels.image_resize({ image: displayBlob, width: genW, height: genH, filter: "nearest" }).blob;
  const initImg = toWhiteRgb(ctx, resizedDisp);
  const maskRaw = decodeBase64(ctx, args.mask_b64, "mask_b64");
  const mask1x = fit(ctx, maskRaw, displayBlob);
  const [m1W, m1H] = imageSize(ctx, mask1x);
  const genMask = (m1W === genW && m1H === genH)
    ? mask1x
    : ctx.kernels.image_resize({ image: mask1x, width: genW, height: genH, filter: "nearest" }).blob;
  const denoise = Math.max(0.05, Math.min(1.0, Number(args.denoise ?? 0.75)));
  const userNeg = String(args.negative || "").trim();
  const hasCustomBase = typeof args.base_prompt === "string";
  const basePromptRaw = hasCustomBase ? args.base_prompt.trim() : (baseRow.meta?.prompt || "");
  const basePrompt = userNeg
    ? stripNegativeTags(basePromptRaw, userNeg)
    : basePromptRaw;
  const prompt = args.prompt?.trim()
    ? [basePrompt, args.prompt.trim()].filter(Boolean).join(", ")
    : basePrompt;
  const baseAppearance = hasCustomBase
    ? ""
    : (baseRow.meta?.appearance_tags ?? data2d(ctx).character?.appearance_tags ?? "");
  const appearance_tags = userNeg ? stripNegativeTags(baseAppearance, userNeg) : baseAppearance;
  const combinedNeg = joinNegatives(baseRow.meta?.negative, userNeg);
  const baseGenPalette = baseRow.meta?.gen_palette ?? baseRow.meta?.palette;
  const baseSwap = normalize(baseRow.post_cfg?.palette_swap);
  const plan = await buildPlan(ctx, {
    ...baseRow.meta,
    _savedMeta: true,
    prompt,
    appearance_tags,
    negative: combinedNeg,
    width: genW,
    height: genH,
    seed: args.seed,
    use_style_refs: args.use_style_refs,
    post_cfg: baseRow.post_cfg,
    palette: baseGenPalette,
  });
  if (isLimited(baseSwap)) {
    plan.postCfg = { ...plan.postCfg, palette_swap: baseSwap };
    const hasPixelLora = loraPairs(plan.meta).some(([name, strength]) => isInternalPixelLora(name) && strength !== 0);
    const pap = papifyPayload(baseSwap, { blockSize: hasPixelLora ? 4 : 2, steps: plan.meta.steps });
    if (pap) plan.genArgs.papify = pap;
  }
  if (ctx.cancelled()) return { interrupted: true };
  plan.mask = { base: displayBlob, baseCut, mask1x };
  Object.assign(plan.genArgs, { init_image: initImg, mask: genMask, denoise: f32(denoise), pixel_decode: plan.pixel, stage: "concept_inpaint" });
  const drawn = await drawPlan(ctx, plan, how);
  if (!drawn) return { interrupted: true };
  return {
    interrupted: false,
    baseRow,
    plan,
    genRes: drawn.genRes,
    genW,
    genH,
    compImg: drawn.image,
    compCut: drawn.cut,
  };
}

async function inpaintConceptPreview(ctx, args) {
  const pass = await runInpaintPass(ctx, args, inpaintedConcept(ctx, args));
  if (pass.interrupted) return { ok: true, interrupted: true };
  const { baseRow, plan, genRes, genW, genH, compImg, compCut } = pass;
  const previewRow = {
    ...baseRow,
    seed: plan.seed,
    meta: { ...plan.meta, width: genW, height: genH },
    post_cfg: plan.postCfg,
    raw_is_1x: plan.pixel,
  };
  const drawn = await drawConcept(ctx, previewRow, compImg, compCut, Boolean(baseRow.cutout_manual));
  const [width, height] = imageSize(ctx, drawn.image);
  return {
    ok: true,
    interrupted: false,
    seed: plan.seed,
    width,
    height,
    image_b64: base64(ctx, drawn.image),
    restore_b64: base64(ctx, revealRawRgb(ctx, drawn.image)),
    already1x: true, pixel_lora_file: genRes.pixel_lora_file,
    last_run: animaLastRun(genRes),
  };
}

// A picture another plugin keeps (an outfit's T-pose, a painted view), drawn the way its concept was: the concept's row
// for it and the size it is drawn at. `finish` gives what was drawn the picture's own size and the concept's palette. A
// picture that shows something else than its concept comes with `own` words and colors, { prompt, palette }.
function keptPicture(ctx, args, own = {}) {
  const image = decodeBase64(ctx, args.image_b64, "image_b64");
  const [width, height] = imageSize(ctx, image);
  const { concepts, main_concept_id, meta, post_cfg } = data2d(ctx);
  const drawn = concepts.find((c) => c.id === (args.concept_id || main_concept_id)) || { seed: null, meta, post_cfg };
  const palette = own.palette ? normalize(own.palette) : effectiveConceptPalette(drawn.meta, drawn.post_cfg);
  const concept = {
    ...drawn,
    meta: {
      ...drawn.meta,
      ...(own.prompt != null && { prompt: own.prompt, auto_tags: null }),
      ...(own.palette && { palette, gen_palette: palette }),
    },
  };
  const size = inpaintSize({}, width, height);
  const row = {
    seed: concept.seed, meta: concept.meta,
    // only pixel art that was enlarged is decoded back to its pixels
    post_cfg: { ...concept.post_cfg, ...(own.palette && { palette_swap: NONE }), remove_bg: hasTransparency(ctx, image), grid_mode: size[0] > width ? "div4" : "none" },
  };
  const finish = ({ image: drawn, cut }, pal = palette) => {
    const [fitted, ownCut] = [fit(ctx, drawn, image), cut && fit(ctx, cut, image)];
    if (!isLimited(pal)) return { image: fitted, cut: ownCut };
    const cfg = { enabled: true, remove_bg: !!ownCut, grid_mode: "none", outline: "none", dither: "none" };
    const inPalette = pixelPicture(ctx, fitted, ownCut, cfg, { manual: !!ownCut, already1x: true, pal }).image;
    return { image: inPalette, cut: ownCut && inPalette };
  };
  return { image, size, row, how: { view: args.view, finish } };
}

function keptPictureResult(ctx, image, seed, genRes) {
  const [width, height] = imageSize(ctx, image);
  return {
    ok: true, interrupted: false, seed, width, height, pixel_lora_file: genRes.pixel_lora_file,
    image_b64: base64(ctx, image), restore_b64: base64(ctx, revealRawRgb(ctx, image)),
    last_run: animaLastRun(genRes),
  };
}

async function inpaintPicture(ctx, args) {
  const { image, row, how } = keptPicture(ctx, args, { palette: args.palette });
  const pass = await runInpaintPass(ctx, args, { row: { ...row, seed: null }, image, ...how });
  return pass.interrupted ? { ok: true, interrupted: true } : keptPictureResult(ctx, pass.compImg, pass.plan.seed, pass.genRes);
}

async function restylePicture(ctx, args) {
  const { image, size, row, how } = keptPicture(ctx, args, args);
  const plan = await buildPlan(ctx, { style_sliders: [], ...args, use_img2img: true }, row, { image, cutout: null, size });
  const drawn = await drawPlan(ctx, plan, { ...how, finish: (raw) => how.finish(raw, plan.targetPalette) });
  if (!drawn) return { ok: true, interrupted: true };
  const cut = drawn.cut || (plan.postCfg.remove_bg ? removeBgIfOpaque(ctx, drawn.image) : null);
  return keptPictureResult(ctx, cut ? preserveHiddenRgb(ctx, drawn.image, cut) : drawn.image, plan.seed, drawn.genRes);
}

async function inpaintConceptApply(ctx, args) {
  const targetId = args.result_id || data2d(ctx).main_concept_id;
  if (!targetId) throw actionError("Generate or upload a concept image first.", "bad_request");
  const baseRow = conceptEntry(ctx, targetId);
  if (!args.image_b64?.trim()) throw actionError("Missing image_b64 image payload.", "bad_request", { field: "image_b64" });
  const img = decodeBase64(ctx, args.image_b64, "image_b64");
  const cut = hasTransparency(ctx, img) ? img : null;
  const seed = baseRow.seed ?? null;
  const already1x = typeof args.already1x === "boolean" ? args.already1x : Boolean(baseRow.raw_is_1x);
  const manual = Boolean(baseRow.cutout_manual);
  const meta = args.pixel_lora_file == null ? baseRow.meta : { ...baseRow.meta, pixel_lora_file: args.pixel_lora_file };
  const row = args.as_copy === true
    ? await addConcept(ctx, {
        image: img,
        cut,
        seed,
        meta,
        postCfg: baseRow.post_cfg,
        already1x,
        manual,
        editedPixels: true,
      })
    : await replaceInpaintedConcept(ctx, baseRow.id, {
        image: img,
        cut,
        meta,
        postCfg: baseRow.post_cfg,
        already1x,
        manual,
      });
  return {
    ...state2d(ctx),
    concept_result_id: row.id,
    size: [row.width, row.height],
    interrupted: false,
    seed,
  };
}

async function inpaintConcept(ctx, args) {
  const pass = await runInpaintPass(ctx, args, inpaintedConcept(ctx, args));
  if (pass.interrupted) return { ...state2d(ctx), interrupted: true };
  const { baseRow, plan, genRes, genW, genH, compImg, compCut } = pass;
  const nextMeta = { ...plan.meta, width: genW, height: genH };
  const origSeed = baseRow.seed ?? null;
  const row = args.as_copy === false
    ? await replaceInpaintedConcept(ctx, baseRow.id, {
        image: compImg,
        cut: compCut,
        meta: nextMeta,
        postCfg: plan.postCfg,
        already1x: plan.pixel,
        manual: Boolean(baseRow.cutout_manual),
      })
    : await addConcept(ctx, {
        image: compImg,
        cut: compCut,
        seed: origSeed,
        meta: nextMeta,
        postCfg: plan.postCfg,
        already1x: plan.pixel,
        manual: Boolean(baseRow.cutout_manual),
        editedPixels: true,
      });
  return {
    ...state2d(ctx),
    concept_result_id: row.id,
    size: [row.width, row.height],
    interrupted: false,
    seed: plan.seed,
    last_run: animaLastRun(genRes),
  };
}

export function buildConceptGenerateActions() {
  return {
    "concept.generate": action("POST /concept/generate", "Generating concept…", "project", {
      prompt: string, negative: string, unet_name: string, lora_file: string, lora_strength: number,
      ...STYLE_ARGS, palette: object, gender_tag: string,
      appearance_tags: string, outline_tag: OUTLINE_TAG,
      palette_tag: { enum: ["auto", "limited palette", "rich palette"] },
      extra_lora_file: string, extra_lora_strength: number, style_strengths: object, width: natural, height: natural, steps: natural,
      cfg: number, seed: { type: "integer" }, sampler: string, scheduler: string, use_identity: boolean,
      auto_tags: string, auto_negative: string, post_cfg: {}, use_style_refs: boolean, style_ref_strength: number,
      style_ref_b64s: { type: "array", items: string, maxItems: STYLE_REF_MAX },
    }, [], "generate"),
    "concept.style_ref.add": {
      http: "POST /concept/style-ref",
      title: "Add a project style reference",
      doc: "Attach up to three style reference images to guide 2D concept art style.",
      group: "concept",
      effect: "project",
      undo: "snapshot",
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          image_b64: string,
          concept_id: string,
          label: string,
          style_ref_strength: number,
        },
      },
      run(ctx, args) {
        const d = data2d(ctx);
        const list = Array.isArray(d.style_refs) ? d.style_refs.filter((r) => r?.id && ctx.projectData.exists(`style_refs/${r.id}.png`)) : [];
        let blob = null;
        if (args.image_b64?.trim()) {
          blob = decodeBase64(ctx, args.image_b64, "image_b64");
        } else if (args.concept_id?.trim()) {
          blob = conceptImages(ctx, args.concept_id.trim()).image;
        }
        if (blob) {
          if (list.length >= STYLE_REF_MAX) {
            throw actionError(`You can attach at most ${STYLE_REF_MAX} style references.`, "bad_request");
          }
          const id = `sr_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
          ctx.projectData.writeBlob(`style_refs/${id}.png`, blob);
          list.push({ id, revision: 1, label: args.label?.trim() || "" });
        }
        const patch = { style_refs: list };
        if (args.style_ref_strength != null) {
          patch.style_ref_strength = Math.max(-1.0, Math.min(1.5, Number(args.style_ref_strength) || 0.0));
        }
        ctx.project.setData(patch);
        return state2d(ctx);
      },
    },
    "concept.style_ref.remove": {
      http: "POST /concept/style-ref/remove",
      title: "Remove project style references",
      doc: "Remove one or all project style references.",
      group: "concept",
      effect: "project",
      undo: "snapshot",
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          id: string,
          clear: boolean,
        },
      },
      run(ctx, args) {
        const d = data2d(ctx);
        let list = Array.isArray(d.style_refs) ? [...d.style_refs] : [];
        if (args.clear === true) {
          for (const row of list) {
            if (row?.id && ctx.projectData.exists(`style_refs/${row.id}.png`)) {
              ctx.projectData.remove(`style_refs/${row.id}.png`);
            }
          }
          list = [];
        } else if (args.id?.trim()) {
          const target = args.id.trim();
          list = list.filter((row) => row?.id !== target);
          if (ctx.projectData.exists(`style_refs/${target}.png`)) {
            ctx.projectData.remove(`style_refs/${target}.png`);
          }
        }
        ctx.project.setData({ style_refs: list });
        return state2d(ctx);
      },
    },
    "concept.inpaint_preview": {
      http: "POST /concept/inpaint-preview",
      title: "Inpainting picture…",
      doc: "Redraw the masked region of a concept and return the composited preview without modifying the project.",
      group: "concept",
      effect: "read",
      gpu: true,
      args: {
        type: "object",
        additionalProperties: false,
        required: ["mask_b64"],
        properties: { result_id: string, ...INPAINT_ARGS, base_image_b64: string },
      },
      run: inpaintConceptPreview,
    },
    "concept.inpaint_picture": {
      title: "Inpainting picture…",
      doc: "Redraw the masked region of a picture the way a concept was drawn and return it at its own size, without saving it.",
      group: "concept",
      effect: "read",
      pluginPerm: "gpu",
      gpu: true,
      agent: false,
      args: {
        type: "object",
        additionalProperties: false,
        required: ["image_b64", "mask_b64"],
        properties: { ...PICTURE_ARGS, ...INPAINT_ARGS },
      },
      run: inpaintPicture,
    },
    "concept.restyle_picture": {
      title: "Updating style…",
      doc: "Restyle a picture from its pixels, the way a concept was drawn, and return it at its own size, without saving it.",
      group: "concept",
      effect: "read",
      pluginPerm: "gpu",
      gpu: true,
      agent: false,
      args: {
        type: "object",
        additionalProperties: false,
        required: ["image_b64"],
        properties: { ...PICTURE_ARGS, ...RESTYLE_ARGS, prompt: string },
      },
      run: restylePicture,
    },
    "concept.inpaint_apply": {
      http: "POST /concept/inpaint-apply",
      title: "Apply inpainted concept pixels",
      doc: "Commit a previewed inpaint result onto the concept in place (undoable) or save it as a copy.",
      group: "concept",
      effect: "project",
      undo: "snapshot",
      applyBefore: ["concept.postprocess", "cutout.save", "concept.paint_save", "concept.outline_apply"],
      args: {
        type: "object",
        additionalProperties: false,
        required: ["image_b64"],
        properties: {
          result_id: string,
          image_b64: string,
          seed: { anyOf: [{ type: "integer" }, { type: "null" }] },
          already1x: boolean, pixel_lora_file: string,
          as_copy: boolean,
        },
      },
      run: inpaintConceptApply,
    },
    "concept.inpaint": {
      http: "POST /concept/inpaint",
      title: "Inpainting picture…",
      doc: "Redraw the masked region of a concept and commit the result (in place when as_copy=false, else as a new gallery item).",
      group: "concept",
      effect: "project",
      undo: "snapshot",
      gpu: true,
      args: {
        type: "object",
        additionalProperties: false,
        required: ["mask_b64"],
        properties: {
          result_id: string,
          mask_b64: string,
          prompt: string,
          base_prompt: string,
          negative: string,
          denoise: { type: "number", minimum: 0.05, maximum: 1 },
          seed: { type: "integer" },
          as_copy: boolean,
        },
      },
      run: inpaintConcept,
    },
    "concept.style_preview": action("POST /concept/style-preview", "Updating style…",
      "read", { ...style, cutout_b64: string }, ["result_id"], "preview"),
    "concept.style_apply": action("POST /concept/style-apply", "Applying style…",
      "project", {
        ...style,
        as_copy: boolean,
        image_b64: string,
        already1x: boolean,
      }, ["result_id"], "apply"),
  };
}
