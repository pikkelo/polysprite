import { data2d, tposeClothes, tposeMode, tposeSettings } from "./defaults_2d.js";
import { animaInfo, autoPromptTags, currentQuality, defaultAutoTags, presetFor } from "./generate2d.js";
import {
  DEFAULT_3D_LORA, DEFAULT_LORA, DEFAULT_PROMPT, DEFAULT_TPOSE_PROMPT, FRAMING_PRESETS,
  PROP_CLEAN_PROMPT, PROP_DEFAULT_PROMPT,
} from "./presets.js";
import {
  TPOSE_BUILD_ARGS, tposeBuildPrompt, PIXEL_STYLE_AXIS, autoNegativeTags, composeCharacterPrompt, composeIdentityPrompt, composeTposePrompt, ensureWhiteBgFallback, singleLoraList, stripTags, TPOSE_3D_CLAY_TAGS,
} from "./prompts.js";

const savedString = (row, key) => typeof row?.[key] === "string" ? row[key] : undefined;
const savedBoolean = (row, key) => typeof row?.[key] === "boolean" ? row[key] : undefined;
const savedNumber = (row, key) => Number.isFinite(row?.[key]) ? row[key] : undefined;

function withIdentity(character, args) {
  const next = { ...character };
  for (const key of ["gender_tag", "appearance_tags", "character_name"]) {
    if (args[key] != null) next[key] = args[key].trim();
  }
  for (const key of ["category", "view"]) {
    if (args[key] != null) next[key] = args[key].trim().toLowerCase();
  }
  return next;
}

function addLora(loras, file, strength) {
  if (file.trim() && strength !== 0 && !loras.some(([name]) => name === file)) loras.push([file, strength]);
}

function tposePrompt(ctx, args, data, projectKind, character, tposeStrength) {
  const saved = tposeSettings(data, args.variant ?? ctx.project.activeVariant());
  const variant = args.variant ?? ctx.project.activeVariant();
  const outfit = data.variants?.[variant];
  const prop = projectKind === "prop";
  const swap = tposeMode(projectKind, variant, outfit, args.mode) === "cloth_swap";
  const fallback = prop ? PROP_CLEAN_PROMPT : DEFAULT_TPOSE_PROMPT;
  let base = (args.prompt ?? savedString(saved, "prompt") ?? fallback).trim();
  const names = ["use_tpose_lora", "use_pixel_lora", "extra_lora_file"];
  const requestedToggles = [...names, "extra_lora_strength"].some(key => args[key] != null);
  const savedToggles = args.lora_file == null && names.some(key => Object.hasOwn(saved, key));
  const strength = args.lora_strength ?? savedNumber(saved, "lora_strength") ?? 1;
  const removeBg = args.remove_bg ?? savedBoolean(saved, "remove_bg");
  let loras;
  if (requestedToggles || savedToggles) {
    const useTpose = args.use_tpose_lora ?? savedBoolean(saved, "use_tpose_lora") ?? true;
    const usePixel = args.use_pixel_lora ?? savedBoolean(saved, "use_pixel_lora") ?? false;
    const extra = (args.extra_lora_file ?? savedString(saved, "extra_lora_file") ?? "").trim();
    const extraStrength = args.extra_lora_strength ?? savedNumber(saved, "extra_lora_strength") ?? 1;
    loras = [];
    if (useTpose) addLora(loras, DEFAULT_3D_LORA, strength);
    else base = stripTags(base, TPOSE_3D_CLAY_TAGS);
    if (usePixel) for (const [file, weight] of singleLoraList(DEFAULT_LORA, 1)) addLora(loras, file, weight);
    addLora(loras, extra, extraStrength);
  } else {
    loras = singleLoraList(args.lora_file ?? savedString(saved, "lora_file") ?? DEFAULT_3D_LORA, strength);
  }
  const identity = composeTposePrompt(base, projectKind, character, swap, args.use_identity !== false, tposeClothes(args, outfit, swap));
  const strengthMeta = tposeStrength?.(data, variant, swap, args.ref_strength);
  return { ...identity, saved, loras, removeBg, build: !prop && !swap, strengthMeta };
}

function conceptPrompt(args, data, projectKind, character) {
  const { meta, post_cfg: post } = data;
  const base = args.prompt ?? savedString(meta, "prompt") ?? (projectKind === "prop" ? PROP_DEFAULT_PROMPT : DEFAULT_PROMPT);
  const identity = args.use_identity === false
    ? { prompt: base, added: [], conflict: null }
    : composeIdentityPrompt(base, projectKind, character, true);
  if (!identity.added.length && identity.dropped == null) identity.prompt = base;
  const loras = singleLoraList(args.lora_file ?? savedString(meta, "lora_file") ?? DEFAULT_LORA,
    args.lora_strength ?? savedNumber(meta, "lora_strength") ?? 1);
  return { ...identity, loras, removeBg: args.remove_bg ?? savedBoolean(post, "remove_bg") };
}

async function previewPrompt(ctx, args, refinePrompt, tposeStrength) {
  const kind = (args.kind || "concept").trim().toLowerCase();
  const data = data2d(ctx);
  if (kind === "refine" && refinePrompt) {
    const variant = args.variant ?? ctx.project.activeVariant();
    return { kind, prompt: refinePrompt(ctx, data.variants[variant] || {}) };
  }
  const projectKind = ctx.project.info()?.kind || "character";
  const character = withIdentity(data.character, args);
  const quality = presetFor(await currentQuality(ctx));
  const tpose = kind === "tpose", portrait = kind === "portrait", scene = kind === "scene";
  let plan;
  if (tpose) {
    plan = tposePrompt(ctx, args, data, projectKind, character, tposeStrength);
  } else if (portrait || scene) {
    const framing = (args.framing || "bust").trim();
    const frame = Object.hasOwn(FRAMING_PRESETS, framing) ? FRAMING_PRESETS[framing] : FRAMING_PRESETS.bust;
    const text = (args.prompt || "").trim();
    plan = {
      prompt: portrait ? composeCharacterPrompt(frame.tags, text, character) : composeCharacterPrompt(text, "", character),
      loras: singleLoraList(args.lora_file ?? "", args.lora_strength ?? 1),
      removeBg: portrait && (args.transparent_mode || "anima_rgba") !== "solid_white",
      added: [], conflict: null,
    };
  } else {
    plan = conceptPrompt(args, data, projectKind, character);
  }
  if (kind === "concept" || portrait || scene) {
    const saved = kind === "concept" ? data.meta : null;
    addLora(plan.loras, args.extra_lora_file ?? savedString(saved, "extra_lora_file") ?? "",
      args.extra_lora_strength ?? savedNumber(saved, "extra_lora_strength") ?? 1);
  }
  const info = await animaInfo(ctx);
  const removeBg = plan.removeBg ?? (tpose || portrait || (!scene && quality.concept.remove_bg));
  const rgba = removeBg && (tpose ? quality.tpose.rgba_alpha ?? true : !scene) && Boolean(info.paths?.alpha_adapter);
  let whiteBgPrefix = null;
  if (portrait && (!removeBg || !rgba)) whiteBgPrefix = "solid white background, simple background, flat background, no shadow";
  else if ((kind === "concept" || tpose) && removeBg && !rgba) whiteBgPrefix = "solid white background";
  const saved = tpose ? plan.saved : data.meta;
  const rawTag = (args.palette_tag ?? (kind === "concept" ? savedString(saved, "palette_tag") : undefined) ?? "auto")
    .trim().toLowerCase();
  const paletteTag = ["limited palette", "rich palette"].includes(rawTag) ? rawTag
    : args.limited_palette ? "limited palette" : kind === "concept" || portrait || scene ? "rich palette" : null;
  const options = {
    styleX: args.style_x ?? savedNumber(saved, "style_x"),
    styleY: args.style_y ?? savedNumber(saved, "style_y"),
    outlineTag: args.outline_tag ?? (kind === "concept" ? savedString(saved, "outline_tag") : undefined),
    paletteTag,
  };
  const autoTags = defaultAutoTags(ctx, plan.prompt, plan.loras, rgba, { ...options, whiteBgPrefix }, info.style_loras);
  let prompt = plan.prompt;
  if (args.auto_tags == null && whiteBgPrefix !== null) {
    prompt = portrait ? [whiteBgPrefix, prompt.trim()].filter(Boolean).join(", ") : ensureWhiteBgFallback(prompt);
  }
  prompt = autoPromptTags(ctx, prompt, plan.loras, rgba, { ...options, autoTags: args.auto_tags }, info.style_loras);
  return {
    ...plan.strengthMeta,
    kind, prompt: plan.build ? tposeBuildPrompt(prompt, { ...saved, ...args }) : prompt,
    added: plan.added, conflict: plan.conflict, gender_tag: savedString(character, "gender_tag") ?? "1other", auto_tags: autoTags,
    auto_negative: autoNegativeTags(args.negative ?? savedString(saved, "negative") ?? "", removeBg),
  };
}

const fields = (type, keys) => Object.fromEntries(keys.split(" ").map(key => [key, { type }]));

// Each plugin names the action for the screen it serves; what it composes is the same.
export function promptPreviewAction(declaration, refinePrompt, tposeStrength) {
  return {
    ...declaration,
    effect: "read", agent: false,
    args: { type: "object", additionalProperties: false, properties: {
      ...fields("string", "kind prompt negative variant mode outfit_prompt outfit_negative gender_tag appearance_tags character_name category view lora_file extra_lora_file transparent_mode framing outline_tag palette_tag auto_tags"),
      ...fields("boolean", "use_identity use_tpose_lora use_pixel_lora remove_bg limited_palette"),
      ...fields("number", "lora_strength extra_lora_strength"),
      ...(tposeStrength ? fields("number", "ref_strength") : {}),
      ...TPOSE_BUILD_ARGS,
      style_x: PIXEL_STYLE_AXIS, style_y: PIXEL_STYLE_AXIS,
    } },
    run: (ctx, args) => previewPrompt(ctx, args, refinePrompt, tposeStrength),
  };
}
