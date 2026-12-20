import { base64, decodeBase64, decodeBase64Bytes, decodeImage, fit, imageForm, imageReply, readBlob } from "../shared-2d/images_2d.js";
import { data2d, tposeClothes, tposeMode, tposeSettings } from "../shared-2d/defaults_2d.js";
import { invalidateArtifacts } from "./common.js";
import { actionError } from "../shared-2d/common.js";
import { NO_CONCEPT_MSG, readConceptSafe } from "../shared-2d/concept_bridge.js";
import {
  alphaStepsFor, animaGenerate, animaInfo, animaLastRun, autoPromptTags, currentQuality, cutoutOf, decodeRgba, encodeRgba,
  f32, imageSize, preserveHiddenRgb, presetFor, randomSeed, stopped, toWhiteRgb,
} from "../shared-2d/generate2d.js";
import { saveTpose, updateVariant, variantId } from "./outfits2d.js";
import {
  DEFAULT_3D_LORA, DEFAULT_LORA, DEFAULT_TPOSE_ASPECT, DEFAULT_TPOSE_NEGATIVE, DEFAULT_TPOSE_PROMPT,
  PROP_CLEAN_NEGATIVE, PROP_CLEAN_PROMPT, TPOSE_ASPECT_IDS, tposeSize,
} from "../shared-2d/presets.js";
import {
  TPOSE_BUILD_ARGS, tposeBuildPrompt, PIXEL_STYLE_AXIS, TPOSE_3D_CLAY_TAGS, TPOSE_PIXEL_CONFLICT_NEGATIVES, clampPixelStyle, ensureWhiteBgFallback, isInternalPixelLora,
  joinNegatives, singleLoraList, stripNegativeTags, stripTags, composeTposePrompt, withAutoNegatives,
} from "../shared-2d/prompts.js";
import { frameSheet, resizeRef } from "../shared-2d/sheets.js";
import { state2d, tposeStrength } from "./state_2d.js";

const MODES = ["auto", "from_concept", "cloth_swap"];

async function reference(ctx, data, args, outfit, fromDefault) {
  const source = args.ref_source ?? "concept";
  const custom = readBlob(ctx.projectData, "custom_ref.png");
  const id = args.concept_id?.trim() || outfit.source_concept_id || null;
  const concept = !fromDefault && source !== "custom" ? await readConceptSafe(ctx, id) : null;
  const image = concept?.image ?? null;
  let blob;
  if (fromDefault) blob = fromDefault;
  else if (source === "custom") blob = custom || image;
  else blob = image || custom;
  if (!blob) throw actionError(NO_CONCEPT_MSG, "bad_request");
  const nearest = ((concept ? concept.raw_is_1x : data.raw_concept_is_1x) && blob === image)
    || Math.max(...imageSize(ctx, blob)) <= 384;
  return { blob, nearest, source };
}

function styles(args, swap) {
  const strength = args.lora_strength ?? 1;
  const workerStrength = swap && args.use_3d_lora_on_swap === false ? 0 : f32(swap ? args.swap_lora_3d_strength ?? 1 : strength);
  if (!["use_tpose_lora", "use_pixel_lora", "extra_lora_file", "extra_lora_strength"].some(k => args[k] != null)) {
    const file = args.lora_file ?? DEFAULT_3D_LORA;
    return { loras: singleLoraList(file, workerStrength), meta: { lora_file: file, lora_strength: strength } };
  }
  const useTpose = args.use_tpose_lora !== false, usePixel = args.use_pixel_lora === true;
  const extra = args.extra_lora_file?.trim() || "", extraStrength = args.extra_lora_strength ?? 1;
  const loras = [];
  if (useTpose && workerStrength !== 0) loras.push([DEFAULT_3D_LORA, workerStrength]);
  if (usePixel) loras.push(...singleLoraList(DEFAULT_LORA, 1));
  if (extra && extraStrength !== 0 && !loras.some(([name]) => name === extra)) loras.push([extra, f32(extraStrength)]);
  return {
    loras, useTpose, usePixel,
    meta: {
      lora_file: useTpose ? DEFAULT_3D_LORA : usePixel ? DEFAULT_LORA : extra, lora_strength: strength,
      use_tpose_lora: useTpose, use_pixel_lora: usePixel, extra_lora_file: extra, extra_lora_strength: extraStrength,
    },
  };
}

// Strip untouched base character pixels from a garment image using 1x diff against the base T-pose
// inside the optional painted mask so modular garments keep only newly added garment geometry/pixels.
export function stripBaseBodyDiff(ctx, genBlob, baseBlob, maskBlob = null, threshold = 10) {
  const genFitted = fit(ctx, genBlob, baseBlob);
  const baseRgba = decodeRgba(ctx, baseBlob);
  const genRgba = decodeRgba(ctx, genFitted);
  const maskRgba = maskBlob ? decodeRgba(ctx, fit(ctx, maskBlob, baseBlob)) : null;
  const { width, height, data: g } = genRgba;
  const b = baseRgba.data;
  const m = maskRgba ? maskRgba.data : null;
  const out = new Uint8Array(g.length);
  out.set(g);
  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    if (out[p + 3] < 16) {
      out[p + 3] = 0;
      continue;
    }
    if (m && (m[p] < 128 || m[p + 3] < 128)) {
      // Outside the painted garment mask: always strip base body.
      out[p + 3] = 0;
      continue;
    }
    const baseOpaque = b[p + 3] >= 128;
    if (baseOpaque) {
      const dr = Math.abs(out[p] - b[p]);
      const dg = Math.abs(out[p + 1] - b[p + 1]);
      const db = Math.abs(out[p + 2] - b[p + 2]);
      if (dr + dg + db <= threshold * 3) {
        out[p + 3] = 0;
      }
    }
  }
  return encodeRgba(ctx, { width, height, data: out });
}

async function planTpose(ctx, args) {
  const id = variantId(ctx, args.variant);
  const d = data2d(ctx), kind = ctx.project.info().kind, prop = kind === "prop";
  const edits = {};
  for (const k of ["outfit_prompt", "outfit_negative"]) if (args[k] != null) edits[k] = args[k].trim();
  const mode = args.mode?.trim().toLowerCase();
  if (MODES.includes(mode)) edits.tpose_mode = mode;
  if (args.concept_id != null) edits.source_concept_id = args.concept_id.trim() || null;
  const outfit = Object.keys(edits).length ? updateVariant(ctx, id, edits) : d.variants[id] || {};
  const defaults = ctx.variantData("default");
  const base = readBlob(defaults, "tpose.png");
  const swap = tposeMode(kind, id, outfit) === "cloth_swap";
  const clothes = tposeClothes(args, outfit, swap);
  // No card shows these: the call or the preset decides them, never an earlier picture.
  const { steps: _steps, cfg: _cfg, ref_adapter: _adapter, lora_file: _lora, ...saved } = tposeSettings(d, id);
  const resize = args.aspect != null || args.megapixels != null;
  const explicitSize = args.width != null || args.height != null;
  if (resize && explicitSize) throw actionError("Choose shape and megapixels, or explicit width and height.");
  if (swap && !base) throw actionError("Generate the Default Outfit's T-pose first.", "bad_request", { field: "mode" });
  const q = presetFor(await currentQuality(ctx)).tpose;
  const restoreSize = !resize && !explicitSize && saved.width && saved.height;
  const megapixels = restoreSize ? saved.megapixels : args.megapixels ?? q.megapixels;
  const [w, h] = restoreSize ? [saved.width, saved.height] : tposeSize(args.aspect ?? (prop ? "1:1" : DEFAULT_TPOSE_ASPECT), megapixels);
  const width = args.width ?? w, height = args.height ?? h;
  const { ref_strength: refStrength } = tposeStrength(d, id, swap, args.ref_strength);
  args = { ...saved, ...args };
  const ref = await reference(ctx, d, args, outfit, swap ? base : null);
  const steps = args.steps ?? q.steps, cfg = args.cfg ?? 1;
  const seed = args.seed >= 0 ? args.seed
    : swap && args.lock_base_seed !== false && d.variants.default?.tpose_seed != null ? d.variants.default.tpose_seed : randomSeed();
  const refMegapixels = args.ref_megapixels ?? 0.25;
  const removeBg = args.remove_bg !== false, useIdentity = args.use_identity !== false;
  const info = await animaInfo(ctx);
  const alphaPath = info.paths?.alpha_adapter ?? null;
  const rgba = removeBg && q.rgba_alpha && alphaPath !== null;
  const style = styles(args, swap);
  const rawPrompt = args.prompt ?? (prop ? PROP_CLEAN_PROMPT : DEFAULT_TPOSE_PROMPT);
  const rawNegative = args.negative ?? (prop ? PROP_CLEAN_NEGATIVE : DEFAULT_TPOSE_NEGATIVE);
  const basePrompt = style.useTpose === false ? stripTags(rawPrompt, TPOSE_3D_CLAY_TAGS) : rawPrompt;
  let { prompt } = composeTposePrompt(basePrompt, kind, d.character, swap, useIdentity, clothes);
  if (args.auto_tags == null && removeBg && !rgba) prompt = ensureWhiteBgFallback(prompt);
  const styleX = clampPixelStyle(args.style_x), styleY = clampPixelStyle(args.style_y);
  prompt = autoPromptTags(ctx, prompt, style.loras, rgba, { styleX, styleY, autoTags: args.auto_tags }, info.style_loras);
  const ownNegative = style.usePixel ? stripTags(rawNegative, TPOSE_PIXEL_CONFLICT_NEGATIVES) : rawNegative;
  const negative = withAutoNegatives(joinNegatives(ownNegative, clothes.outfit_negative), removeBg, args.auto_negative);
  const pixelTae = info.paths?.pixel_tae ?? null;
  const pixel = pixelTae !== null && style.loras.some(([r, n]) => n !== 0 && isInternalPixelLora(r));
  const resizedRef = resizeRef(ctx, ref.blob, f32(refMegapixels), ref.nearest);
  const snaprefAdapter = info.default_snapref_adapter;
  const useSnapRef = !swap && !args.ref_adapter && Boolean(snaprefAdapter);
  const styleBlend = f32(args.style_blend ?? 0.30);
  const genArgs = {
    unet_name: args.unet_name ?? null,
    width,
    height,
    cfg: f32(cfg),
    steps,
    sampler: args.sampler ?? "euler",
    scheduler: args.scheduler ?? "sgm_uniform",
    loras: style.loras,
    ...(useSnapRef
      ? {
          ref_adapter: snaprefAdapter,
          ref_slots: [{ image: resizedRef, mode: "char", mode_blend_to: "cs", mode_blend: styleBlend, logit_bias: f32(0) }],
        }
      : {
          ref_image: resizedRef,
          ref_adapter: args.ref_adapter || null,
        }),
    ref_strength: f32(refStrength),
    alpha: rgba,
    alpha_steps: alphaStepsFor(pixel),
    pixel_decode: pixel,
  };
  const build = prop || swap ? null : { build: args.build ?? 0, build_sliders: args.build_sliders ?? [] };
  if (build) prompt = tposeBuildPrompt(prompt, build);
  const meta = {
    ...style.meta, prompt: rawPrompt, negative: rawNegative, ref_source: ref.source, ref_adapter: args.ref_adapter ?? "",
    ref_guidance: args.ref_guidance ?? 1, ref_end: args.ref_end ?? 1,
    ref_megapixels: refMegapixels, remove_bg: removeBg, steps, cfg, width, height, use_identity: useIdentity,
    megapixels: explicitSize || megapixels == null ? width * height / 1000000 : megapixels,
  };
  if (args.style_x != null) meta.style_x = styleX;
  if (args.style_y != null) meta.style_y = styleY;
  return {
    id, swap, prop, build, refStrength, genArgs, prompt, negative, meta, seed, pixel, removeBg, base, outfit,
    guard: !prop && removeBg && outfit.outfit_kind !== "garment",
  };
}

async function generate(ctx, args) {
  const plan = await planTpose(ctx, args);
  if (ctx.cancelled()) throw actionError("Stopped.", "cancelled", { status: 409 });
  const genRes = await animaGenerate(ctx, { ...plan.genArgs, prompt: plan.prompt, negative: plan.negative, seed: plan.seed });
  const raw = genRes?.image ?? null;
  if (!raw) return { ...(await state2d(ctx)), interrupted: true };
  const usedAlpha = Boolean(genRes.used_alpha_tae || genRes.used_pixel_alpha_tae);
  const cut = plan.removeBg ? cutoutOf(ctx, raw, usedAlpha) : raw;
  // Extra figures only raise a warning: erasing them or re-rolling is the user's call.
  const count = plan.guard ? ctx.kernels.image_count_figures({ image: cut }).figures : 1;
  let [image, norm, blocks] = frameSheet(ctx, raw, cut, plan);
  if (!plan.prop && plan.id !== "default" && plan.outfit?.outfit_kind === "garment" && plan.base && args.strip_base !== false) {
    image = stripBaseBodyDiff(ctx, image, plan.base, null);
    blocks = null; // the base body it was cut along has blocks of its own
  }
  const warning = count > 1 ? "Detected " + count + " figures — erase extras in Edit Cutout or re-roll." : null;
  // Cutout Restore reads the picture's colours back from under its transparent pixels.
  const mode = plan.swap ? "cloth_swap" : "from_concept";
  await saveTpose(ctx, plan.id, preserveHiddenRgb(ctx, norm, image), {
    ref_strengths: { ...plan.outfit.ref_strengths, [mode]: plan.refStrength },
    ref_meta: { ...plan.meta, pixel_lora_file: genRes.pixel_lora_file || "" },
    tpose_build: plan.build ?? plan.outfit.tpose_build ?? null, tpose_seed: plan.seed, tpose_warning: warning, tpose_blocks: blocks, lock_base_seed: args.lock_base_seed !== false,
  });
  return {
    ...(await state2d(ctx)), interrupted: false, seed: plan.seed, size: imageSize(ctx, image), last_run: animaLastRun(genRes),
    mode_used: mode, used_pixel_tae: plan.pixel, tpose_warning: warning,
  };
}

function overlayRgba(ctx, underBlob, overBlob) {
  const under = decodeRgba(ctx, underBlob);
  const over = decodeRgba(ctx, fit(ctx, overBlob, underBlob));
  const out = new Uint8Array(under.data);
  const o = over.data;
  const len = Math.min(out.length, o.length);
  for (let i = 0; i < len; i += 4) {
    const oa = o[i + 3] / 255;
    if (oa <= 0) continue;
    if (oa >= 0.996) {
      out[i] = o[i];
      out[i + 1] = o[i + 1];
      out[i + 2] = o[i + 2];
      out[i + 3] = o[i + 3];
    } else {
      const ua = out[i + 3] / 255;
      const na = oa + ua * (1 - oa);
      if (na > 0) {
        out[i] = Math.round((o[i] * oa + out[i] * ua * (1 - oa)) / na);
        out[i + 1] = Math.round((o[i + 1] * oa + out[i + 1] * ua * (1 - oa)) / na);
        out[i + 2] = Math.round((o[i + 2] * oa + out[i + 2] * ua * (1 - oa)) / na);
        out[i + 3] = Math.round(na * 255);
      }
    }
  }
  return encodeRgba(ctx, { width: under.width, height: under.height, data: out });
}

async function runGarmentInpaintGen(ctx, args, { persistOutfitMeta = false } = {}) {
  const hasExplicitVariant = typeof args.variant === "string" && args.variant.trim() !== "";
  const id = (persistOutfitMeta || hasExplicitVariant) ? variantId(ctx, args.variant) : null;
  if (persistOutfitMeta && id === "default") {
    throw actionError("Select a garment outfit (not the Default Outfit) to inpaint a garment.", "bad_request", { field: "variant" });
  }
  const defaults = ctx.variantData("default");
  const base = readBlob(defaults, "tpose.png");
  if (!base) throw actionError("Generate or upload the Default Outfit's T-pose first.", "bad_request");
  const maskRaw = decodeBase64(ctx, args.mask_b64, "mask_b64");
  const fittedMask = fit(ctx, maskRaw, base);
  const [baseW, baseH] = imageSize(ctx, base);
  const d = data2d(ctx);
  const refMeta = tposeSettings(d, id ?? "default");
  const outfit = persistOutfitMeta
    ? updateVariant(ctx, id, {
        outfit_kind: "garment",
        ...(args.outfit_prompt != null ? { outfit_prompt: args.outfit_prompt.trim() } : {}),
        ...(args.outfit_negative != null ? { outfit_negative: args.outfit_negative.trim() } : {}),
      })
    : (id && d.variants[id] ? d.variants[id] : {});
  const q = presetFor(await currentQuality(ctx)).tpose;
  const info = await animaInfo(ctx);
  const seed = Number.isInteger(args.seed) && args.seed >= 0 ? args.seed : randomSeed();
  const denoise = Math.max(0.1, Math.min(1.0, Number(args.denoise ?? 0.78)));
  const garmentDesc = (args.outfit_prompt ?? outfit.outfit_prompt ?? "").trim();
  const negExtra = (args.outfit_negative ?? outfit.outfit_negative ?? "").trim();

  // Match the Default T-pose's exact diffusion size (never run Anima at 1x 176x176 pixel resolution!)
  let genW;
  let genH;
  if (Number(refMeta.width) >= 384 && Number(refMeta.height) >= 384) {
    genW = Math.round(Number(refMeta.width) / 16) * 16;
    genH = Math.round(Number(refMeta.height) / 16) * 16;
  } else {
    const maxSide = Math.max(baseW, baseH, 1);
    const scale = maxSide < 384 ? Math.max(4, Math.round(704 / maxSide)) : 1;
    const snap64 = (v) => Math.max(384, Math.min(1280, Math.round((v * scale) / 64) * 64));
    genW = snap64(baseW);
    genH = snap64(baseH);
  }

  // Inherit the Default T-pose's exact LoRA / style stack (Pixel Art LoRA, Extra Style LoRA, style_x/y, etc.)
  const hasSavedLoraMeta = ["use_tpose_lora", "use_pixel_lora", "extra_lora_file", "lora_file"].some((k) => refMeta[k] != null);
  const style = hasSavedLoraMeta
    ? styles(refMeta, false)
    : (Math.max(baseW, baseH) <= 384
        ? styles({ use_tpose_lora: false, use_pixel_lora: true }, false)
        : styles({ use_tpose_lora: true, use_pixel_lora: false }, false));
  const pixelTae = info.paths?.pixel_tae ?? null;
  const pixel = pixelTae !== null && style.loras.some(([r, n]) => n !== 0 && isInternalPixelLora(r));
  const styleX = clampPixelStyle(refMeta.style_x);
  const styleY = clampPixelStyle(refMeta.style_y);

  const kind = ctx.project.info().kind;
  const hasCustomBase = args.base_prompt != null;
  let basePromptText = hasCustomBase
    ? String(args.base_prompt).trim()
    : composeTposePrompt(
        style.useTpose === false ? stripTags(refMeta.prompt || DEFAULT_TPOSE_PROMPT, TPOSE_3D_CLAY_TAGS) : (refMeta.prompt || DEFAULT_TPOSE_PROMPT),
        kind,
        d.character,
        false,
        refMeta.use_identity !== false,
      ).prompt;
  if (style.useTpose === false) basePromptText = stripTags(basePromptText, TPOSE_3D_CLAY_TAGS);
  if (negExtra) basePromptText = stripNegativeTags(basePromptText, negExtra);
  const prompt = [basePromptText, garmentDesc].filter(Boolean).join(", ");
  const baseNegRaw = refMeta.negative || DEFAULT_TPOSE_NEGATIVE;
  const baseNeg = style.usePixel ? stripTags(baseNegRaw, TPOSE_PIXEL_CONFLICT_NEGATIVES) : baseNegRaw;
  const negative = withAutoNegatives(joinNegatives(baseNeg, negExtra), true);
  const rgba = Boolean(info.paths?.alpha_adapter);

  const initSrc = args.prev_composited_b64?.trim()
    ? fit(ctx, decodeBase64(ctx, args.prev_composited_b64, "prev_composited_b64"), base)
    : base;
  const genInit = (baseW === genW && baseH === genH)
    ? initSrc
    : ctx.kernels.image_resize({ image: initSrc, width: genW, height: genH, filter: "nearest" }).blob;
  const genMask = (baseW === genW && baseH === genH)
    ? fittedMask
    : ctx.kernels.image_resize({ image: fittedMask, width: genW, height: genH, filter: "nearest" }).blob;

  if (ctx.cancelled()) return { id, interrupted: true };
  const installedUnets = info.choices?.models;
  const garmentUnet = refMeta.unet_name && Array.isArray(installedUnets) && installedUnets.includes(refMeta.unet_name)
    ? refMeta.unet_name
    : null;
  let genRes = null;
  try {
    genRes = await animaGenerate(ctx, {
      unet_name: garmentUnet,
      prompt: autoPromptTags(ctx, prompt, style.loras, rgba, { styleX, styleY }, info.style_loras),
      negative,
      width: genW,
      height: genH,
      steps: args.steps ?? refMeta.steps ?? q.steps,
      cfg: f32(refMeta.cfg ?? 1),
      seed,
      sampler: refMeta.sampler ?? "euler",
      scheduler: refMeta.scheduler ?? "sgm_uniform",
      loras: style.loras,
      init_image: toWhiteRgb(ctx, genInit),
      mask: genMask,
      denoise: f32(denoise),
      alpha: rgba,
      alpha_steps: alphaStepsFor(pixel),
      pixel_decode: pixel,
      stage: "garment_inpaint",
    });
  } catch (error) {
    if (!stopped(ctx, error)) throw error;
  }
  const raw = genRes?.image ?? null;
  if (!raw) return { id, interrupted: true };
  const usedAlpha = Boolean(genRes.used_alpha_tae || genRes.used_pixel_alpha_tae);
  const cut = cutoutOf(ctx, raw, usedAlpha);
  let stripped = args.strip_base !== false ? stripBaseBodyDiff(ctx, cut, base, fittedMask) : fit(ctx, cut, base);
  if (args.prev_stripped_b64?.trim()) {
    const prevStripped = fit(ctx, decodeBase64(ctx, args.prev_stripped_b64, "prev_stripped_b64"), base);
    stripped = overlayRgba(ctx, prevStripped, stripped);
  }
  const composited = overlayRgba(ctx, base, stripped);
  return { id, interrupted: false, raw, cut, stripped, composited, seed, lastRun: animaLastRun(genRes) };
}

async function garmentInpaint(ctx, args) {
  const res = await runGarmentInpaintGen(ctx, args, { persistOutfitMeta: true });
  if (res.interrupted) return { ...(await state2d(ctx)), interrupted: true };
  await saveTpose(ctx, res.id, preserveHiddenRgb(ctx, res.raw, res.stripped), { tpose_seed: res.seed });
  return {
    ...(await state2d(ctx)),
    interrupted: false,
    seed: res.seed,
    size: imageSize(ctx, res.stripped),
    mode_used: "garment_inpaint",
    last_run: res.lastRun,
  };
}

async function garmentInpaintPreview(ctx, args) {
  const res = await runGarmentInpaintGen(ctx, args, { persistOutfitMeta: false });
  if (res.interrupted) return { ok: true, interrupted: true };
  const [width, height] = imageSize(ctx, res.stripped);
  return {
    ok: true,
    interrupted: false,
    preview_b64: base64(ctx, res.stripped),
    composited_b64: base64(ctx, res.composited),
    raw_b64: base64(ctx, res.raw),
    width,
    height,
    seed: res.seed,
  };
}

async function garmentInpaintApply(ctx, args) {
  const id = variantId(ctx, args.variant);
  if (id === "default") throw actionError("Select a garment outfit (not the Default Outfit) to apply a garment.", "bad_request", { field: "variant" });
  const stripped = decodeBase64(ctx, args.stripped_b64, "stripped_b64");
  const raw = args.raw_b64?.trim() ? decodeBase64(ctx, args.raw_b64, "raw_b64") : stripped;
  const seed = Number.isInteger(args.seed) && args.seed >= 0 ? args.seed : null;
  await saveTpose(ctx, id, preserveHiddenRgb(ctx, raw, stripped), {
    outfit_kind: "garment",
    ...(args.outfit_prompt != null ? { outfit_prompt: args.outfit_prompt.trim() } : {}),
    ...(args.outfit_negative != null ? { outfit_negative: args.outfit_negative.trim() } : {}),
    tpose_seed: seed,
  });
  return {
    ...(await state2d(ctx)),
    interrupted: false,
    seed,
    size: imageSize(ctx, stripped),
    mode_used: "garment_inpaint",
  };
}

async function saveReference(ctx, bytes) {
  const { raw, width, height } = decodeImage(ctx, bytes);
  const id = ctx.project.activeVariant();
  const data = data2d(ctx);
  const meta = data.variants[id].ref_meta ?? data.ref_meta;
  const steps = meta.steps ?? presetFor(await currentQuality(ctx)).tpose.steps;
  ctx.projectData.writeBlob("custom_ref.png", raw);
  updateVariant(ctx, id, { ref_meta: { ...meta, steps, ref_source: "custom" } });
  return { ...(await state2d(ctx)), size: [width, height] };
}

async function saveDirectTpose(ctx, bytes, variant) {
  const id = variantId(ctx, variant);
  const { raw, width, height } = decodeImage(ctx, bytes);
  await saveTpose(ctx, id, raw);
  return { ...(await state2d(ctx)), variant: id, size: [width, height] };
}

function uploadRef(ctx, req) {
  const fields = imageForm(req);
  const field = fields.get("file") || fields.get("image");
  if (!field?.bytes.length) throw actionError("Choose an image file for the reference.", "bad_request", { field: "file" });
  return saveReference(ctx, field.bytes);
}

const strings = ["prompt", "negative", "unet_name", "ref_adapter", "lora_file", "extra_lora_file",
  "sampler", "scheduler", "variant", "mode", "concept_id", "outfit_prompt", "outfit_negative", "auto_tags", "auto_negative"];
const flags = ["use_tpose_lora", "use_pixel_lora", "remove_bg", "lock_base_seed", "use_3d_lora_on_swap", "use_identity", "strip_base"];
const numbers = ["lora_strength", "extra_lora_strength", "ref_strength", "ref_guidance", "ref_end", "ref_megapixels",
  "cfg", "swap_lora_3d_strength"];
const fields = (keys, type) => Object.fromEntries(keys.map(key => [key, { type }]));
const natural = { type: "integer", minimum: 0 };

export const TPOSE_ACTIONS = {
  "tpose.upload_ref": {
    http: "POST /tpose/upload-ref-image", title: "Upload a reference", group: "tpose",
    doc: "Save the image to use as a custom reference for the T-pose.",
    effect: "project", undo: "snapshot", agent: false,
    args: { type: "object", additionalProperties: false, required: ["image_b64"], properties: { image_b64: { type: "string" } } },
    run(ctx, args) { return saveReference(ctx, decodeBase64Bytes(args.image_b64, "file")); },
  },
  "tpose.upload": {
    http: "POST /tpose/upload", title: "Upload a T-pose or Clean View", group: "tpose",
    doc: "Upload a ready T-pose or prop Clean View PNG directly for the active variant.",
    effect: "project", undo: "snapshot", writes: ["tpose"],
    args: { type: "object", additionalProperties: false, required: ["image_b64"], properties: { image_b64: { type: "string" }, variant: { type: "string" } } },
    run(ctx, args) { return saveDirectTpose(ctx, decodeBase64Bytes(args.image_b64, "file"), args.variant); },
  },
  "tpose.clear": {
    title: "Clear the T-pose or Clean View", doc: "Clear the variant's T-pose so the next mesh can use the concept.",
    http: "POST /tpose/clear", group: "tpose", effect: "project", undo: "snapshot", writes: ["tpose"],
    args: { type: "object", additionalProperties: false, properties: { variant: { type: "string" } } },
    async run(ctx, args) {
      const id = variantId(ctx, args.variant);
      await invalidateArtifacts(ctx, "tpose", id);
      updateVariant(ctx, id, { tpose_build: null, tpose_seed: null, tpose_warning: null, tpose_blocks: null });
      return state2d(ctx);
    },
  },
  "tpose.generate": {
    title: "Generating T-Pose…", doc: "Generate and frame a T-pose (4:3 by default) or prop Clean View (square by default) from its reference.",
    http: "POST /tpose/generate", group: "tpose", gpu: true, effect: "project", undo: "snapshot",
    versionLabel: "T-Pose", writes: ["tpose"],
    args: {
      type: "object", additionalProperties: false,
      properties: {
        ...fields(strings, "string"), ...fields(flags, "boolean"), ...fields(numbers, "number"),
        ref_source: { enum: ["concept", "custom"] },
        ...TPOSE_BUILD_ARGS,
        style_x: PIXEL_STYLE_AXIS, style_y: PIXEL_STYLE_AXIS, aspect: { enum: TPOSE_ASPECT_IDS }, megapixels: { type: "number", minimum: 0.25, maximum: 2 },
        width: natural, height: natural, steps: natural, seed: { type: "integer" },
      },
    },
    run: generate,
  },
  "tpose.garment_inpaint": {
    title: "Inpaint a modular garment",
    doc: "Inpaint a garment over the base character's T-pose using a mask and automatically strip the underlying base body.",
    http: "POST /tpose/garment-inpaint", group: "tpose", gpu: true, effect: "project", undo: "snapshot",
    versionLabel: "Garment", writes: ["tpose"],
    args: {
      type: "object", additionalProperties: false, required: ["mask_b64", "outfit_prompt"],
      properties: {
        variant: { type: "string" },
        mask_b64: { type: "string" },
        outfit_prompt: { type: "string" },
        outfit_negative: { type: "string" },
        base_prompt: { type: "string" },
        denoise: { type: "number", minimum: 0.1, maximum: 1 },
        steps: natural,
        seed: { type: "integer" },
        strip_base: { type: "boolean" },
      },
    },
    run: garmentInpaint,
  },
  "tpose.garment_inpaint_preview": {
    title: "Inpainting garment…",
    doc: "Inpaint a garment over the base T-pose and return stripped and composited previews without modifying the project.",
    http: "POST /tpose/garment-inpaint-preview", group: "tpose", gpu: true, effect: "read", agent: false,
    args: {
      type: "object", additionalProperties: false, required: ["mask_b64"],
      properties: {
        variant: { type: "string" },
        mask_b64: { type: "string" },
        outfit_prompt: { type: "string" },
        outfit_negative: { type: "string" },
        base_prompt: { type: "string" },
        denoise: { type: "number", minimum: 0.1, maximum: 1 },
        steps: natural,
        seed: { type: "integer" },
        strip_base: { type: "boolean" },
        prev_stripped_b64: { type: "string" },
        prev_composited_b64: { type: "string" },
      },
    },
    run: garmentInpaintPreview,
  },
  "tpose.garment_inpaint_apply": {
    title: "Applying garment…",
    doc: "Commit a cached garment inpaint preview to the active garment variant's T-pose.",
    http: "POST /tpose/garment-inpaint-apply", group: "tpose", effect: "project", undo: "snapshot", agent: false,
    versionLabel: "Garment", writes: ["tpose"],
    args: {
      type: "object", additionalProperties: false, required: ["stripped_b64"],
      properties: {
        variant: { type: "string" },
        stripped_b64: { type: "string" },
        raw_b64: { type: "string" },
        outfit_prompt: { type: "string" },
        outfit_negative: { type: "string" },
        seed: { type: ["integer", "null"] },
      },
    },
    run: garmentInpaintApply,
  },
};

export const TPOSE_ROUTES = {
  "POST /tpose/upload-ref": { effect: "project", undo: "snapshot", run: uploadRef },
  "GET /tpose/custom-ref": {
    effect: "read", asset: "project", run(ctx) {
      const blob = readBlob(ctx.projectData, "custom_ref.png");
      if (!blob) throw actionError("There's no reference image yet.", "not_found");
      return imageReply(ctx, blob);
    },
  },
};
