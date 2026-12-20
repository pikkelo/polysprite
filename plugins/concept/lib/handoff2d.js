import { character2dInitData, data2d } from "../shared-2d/defaults_2d.js";
import { actionError, isBlobHandle } from "../shared-2d/common.js";
import { addConcept } from "./concept_gallery.js";
import {
  alphaStepsFor, animaGenerate, animaInfo, autoPromptTags, cutoutOf, f32, hasTransparency, imageSize, paletteKw,
  pixelDecode, preserveHiddenRgb, processConcept, randomSeed, toWhiteRgb,
} from "../shared-2d/generate2d.js";
import { png } from "../shared-2d/images_2d.js";
import { itemCfg } from "./item_cfg.js";
import { setIdentity } from "./identity.js";
import { GENERATION_FIT, PALETTE_ARG, mainConceptPalette, NONE, resolveRef, paletteFlowShift, paletteTagFor, papifyPayload } from "../shared-2d/palette.js";
import { DEFAULT_LORA, defaultPostCfg } from "../shared-2d/presets.js";
import { PIXEL_STYLE_AXIS, ensureWhiteBgFallback, isInternalPixelLora, singleLoraList, withAutoNegatives } from "../shared-2d/prompts.js";
import { resize, resizeRef } from "../shared-2d/sheets.js";
import { state2d } from "./state_2d.js";

function checkedImageBlob(ctx, value, field) {
  if (!isBlobHandle(value)) throw actionError(field + ": provide a blob handle.", "bad_request", { field });
  try { return png(ctx, value); } catch (_) {
    throw actionError(field + ": couldn't decode image.", "bad_request", { field });
  }
}

function checkVersion(ctx, args) {
  if (args.expect_version != null && args.expect_version !== ctx.project.info().version) {
    throw actionError("The project changed. Try again.", "stale", { status: 409, field: "expect_version" });
  }
}

async function generate2d(ctx, args) {
  const cutout = args.cutout !== false, post = args.pixel_post ?? "concept";
  const hasProject = Boolean(ctx.project.info());
  const d = hasProject ? data2d(ctx) : character2dInitData();
  let prompt = args.prompt?.trim() || "";
  if (!prompt) throw actionError("Enter a prompt to generate an image.", "bad_request", { field: "prompt" });
  const width = args.width ?? 768, height = args.height ?? 768, steps = Math.max(1, args.steps ?? 8);
  for (const [field, value] of Object.entries({ width, height })) {
    if (value < 64 || value > 2048) {
      throw actionError(`${field} must be from 64 to 2048.`, "bad_request", { field });
    }
  }
  const info = await animaInfo(ctx);
  const pal = args.palette != null ? await resolveRef(ctx, args.palette) : hasProject ? mainConceptPalette(ctx) : NONE;
  const loras = singleLoraList(args.lora_file?.trim() ?? DEFAULT_LORA, f32(args.lora_strength ?? 1));
  const hasAlpha = cutout && Boolean(info.paths?.alpha_adapter);
  if (args.auto_tags == null && cutout && !hasAlpha) prompt = ensureWhiteBgFallback(prompt);
  prompt = autoPromptTags(ctx, prompt, loras, hasAlpha, {
    styleX: args.style_x, styleY: args.style_y, autoTags: args.auto_tags,
    paletteTag: paletteTagFor(pal, args.palette_tag, { maxSide: Math.max(width, height) }),
  }, info.style_loras);
  const postCfg = post === "portrait" ? { ...defaultPostCfg(), ...itemCfg("portrait", d.portrait_post_cfg, args.post_cfg_override) }
    : { ...d.post_cfg, ...args.post_cfg_override };
  postCfg.remove_bg = cutout;
  postCfg.enabled = loras.some(([r, s]) => isInternalPixelLora(r) && s !== 0);
  const pixel = post !== "none" && args.init_image == null && pixelDecode(info, postCfg, loras);
  const seed = args.seed >= 0 ? args.seed : randomSeed();
  const genArgs = {
    unet_name: args.unet_name ?? null,
    prompt,
    negative: withAutoNegatives(args.negative ?? "", cutout),
    width,
    height,
    steps,
    cfg: f32(args.cfg ?? 1),
    seed,
    sampler: "euler",
    scheduler: "sgm_uniform",
    loras,
    alpha: hasAlpha,
    alpha_steps: alphaStepsFor(pixel),
    pixel_decode: pixel,
    include_pixel_fields: true,
  };
  if (args.ref_image != null) {
    const ref = checkedImageBlob(ctx, args.ref_image, "ref_image");
    const resized = resizeRef(ctx, ref, 0.5, Math.max(...imageSize(ctx, ref)) <= 384);
    const snaprefAdapter = info.default_snapref_adapter;
    if (snaprefAdapter) {
      genArgs.ref_adapter = snaprefAdapter;
      genArgs.ref_slots = [{ image: resized, mode: "char", mode_blend_to: "cs", mode_blend: f32(0.30), logit_bias: f32(0) }];
      genArgs.ref_strength = f32(1);
    } else {
      genArgs.ref_image = resized;
      genArgs.ref_strength = f32(args.ref_strength ?? 0.95);
    }
  }
  if (args.init_image != null) {
    let init = toWhiteRgb(ctx, checkedImageBlob(ctx, args.init_image, "init_image"));
    const [w, h] = imageSize(ctx, init);
    if (Math.max(w, h) <= 384 && (w !== width || h !== height)) init = resize(ctx, init, width, height, true);
    genArgs.init_image = init;
    genArgs.denoise = f32(args.denoise ?? 1);
  }
  const papify = papifyPayload(pal, { blockSize: loras.some(([r, s]) => isInternalPixelLora(r) && s !== 0) ? 4 : 2, steps });
  if (papify) {
    genArgs.papify = papify;
    const flowShift = paletteFlowShift(pal, GENERATION_FIT);
    if (flowShift != null) genArgs.flow_shift = flowShift;
  }
  ctx.progress(0, args.stage || "generate_anima");
  const genRes = await animaGenerate(ctx, genArgs);
  const raw = genRes?.image ?? null;
  if (!raw || ctx.cancelled()) throw actionError("Stopped.", "cancelled", { status: 409 });
  const cut = cutout ? cutoutOf(ctx, raw, genRes.used_alpha_tae === true) : null;
  const image = post === "none" ? cut || raw
    : preserveHiddenRgb(ctx, raw, processConcept(ctx, raw, cut, postCfg, { already1x: pixel, kw: paletteKw(pal) }));
  return {
    image: png(ctx, image), cutout: cut, seed, used_pixel_tae: pixel, pixel_art: postCfg.enabled, unet_name: genRes.unet_name, pixel_lora_file: genRes.pixel_lora_file,
  };
}

// The handed-off picture is final (generate.2d already drew it); width, height and unet_name are how it was
// generated, kept so a regenerate from this concept runs the same way.
async function handoffConcept(ctx, args) {
  checkVersion(ctx, args);
  const image = checkedImageBlob(ctx, args.image, "image");
  const d = data2d(ctx);
  const [imageW, imageH] = imageSize(ctx, image);
  const meta = { ...d.meta, width: args.width ?? imageW, height: args.height ?? imageH };
  meta.pixel_lora_file = args.pixel_lora_file || "";
  delete meta.unet_name;
  if (args.unet_name) meta.unet_name = args.unet_name;
  if (args.prompt != null) meta.prompt = args.prompt.trim();
  if (args.negative != null) meta.negative = args.negative.trim();
  await addConcept(ctx, {
    raw: image, image, cut: hasTransparency(ctx, image) ? image : null, forceMain: true, seed: args.seed ?? null, meta,
    postCfg: { ...d.post_cfg, enabled: args.pixel_art !== false }, already1x: true,
  });
  return state2d(ctx);
}

const string = { type: "string" }, number = { type: "number" }, int = { type: "integer" }, bool = { type: "boolean" };
const blob = { type: "object", properties: { $blob: string }, required: ["$blob"] };

function action(title, effect, properties, required, run) {
  return {
    title, doc: title, effect, group: "handoff", pluginPerm: effect === "project" ? "projects" : "gpu",
    ...(effect === "project" ? { undo: "snapshot" } : {}),
    args: { type: "object", properties, required, additionalProperties: false }, run,
  };
}

export const HANDOFF_ACTIONS = {
  "generate.2d": {
    ...action("Generate a 2D image", "read", {
      prompt: string, negative: string, ref_image: blob, ref_strength: number, init_image: blob, denoise: number,
      width: int, height: int, steps: int, cfg: number, seed: int, lora_file: string, lora_strength: number,
      style_x: PIXEL_STYLE_AXIS, style_y: PIXEL_STYLE_AXIS, unet_name: string, cutout: bool, pixel_post: { enum: ["concept", "portrait", "none"] },
      post_cfg_override: { type: "object" }, palette: PALETTE_ARG, palette_tag: string, auto_tags: string, stage: string,
    }, ["prompt"], generate2d),
    gpu: true,
  },
  "handoff.concept": action("Set the main concept", "project", {
    image: blob, seed: int, width: int, height: int, pixel_art: bool, unet_name: string, pixel_lora_file: string, prompt: string, negative: string, expect_version: int,
  }, ["image"], handoffConcept),
  "handoff.identity": action("Set the identity", "project", {
    character_name: string, gender_tag: string, appearance_tags: string, notes: string, category: string, view: string,
    size_m: number, size_dim: string, expect_version: int,
  }, [], (ctx, args) => {
    checkVersion(ctx, args);
    return setIdentity(ctx, args);
  }),
};
