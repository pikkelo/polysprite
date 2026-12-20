// Canonical defaults, presets, and config validators for Character & Prop workflows.

import { actionError, HEX_COLOR_RE } from "./common.js";

// Model files, relative to the Anima model folder.
export const PIXEL_ART_LORA = "loras/pixel_art.safetensors";
export const GAMECG_STYLE_LORA = "loras/gamecg.safetensors";
export const DEFAULT_LORA = PIXEL_ART_LORA;
export const DEFAULT_3D_LORA = "adapters/front_tpose.safetensors";
export const DEFAULT_REF_ADAPTER = "adapters/anima_ref_adapter_v2_r64.safetensors";
export const DEFAULT_ALPHA_ADAPTER = "adapters/alpha.safetensors";
export const DEFAULT_MVPAINT_ADAPTER = "adapters/mvpaint.safetensors";
export const DEFAULT_PIXEL_TAE = "pixel_tae.safetensors";
export const DEFAULT_PIXEL_ALPHA_TAE = "pixel_alpha_tae.safetensors";
export const DEFAULT_HY_PREVIEW_TAE = "hy3d_paint/preview_tae.safetensors";

// Quality presets. B2 keeps the concept and tpose rows, B3 the mesh and
// texture rows. Explicit request arguments override them.
export const QUALITY_PRESETS = {
  standard: {
    concept: { steps: 8, remove_bg: true },
    tpose: { megapixels: 0.5, steps: 8, rgba_alpha: true },
  },
  fast: {
    concept: { steps: 4, remove_bg: false },
    tpose: { megapixels: 0.5, steps: 4, rgba_alpha: false },
  },
};

export const DEFAULT_PROMPT = "simple background, full body";
export const DEFAULT_TPOSE_PROMPT = "3d render, front view, t pose, extended arms, full body";
export const DEFAULT_TPOSE_NEGATIVE = "";

export const PROP_DEFAULT_PROMPT =
  "no humans, single object, solo, centered, full view, simple background, flat background, no shadow";
export const PROP_DEFAULT_NEGATIVE = "person, character, hands, multiple objects, cropped";
export const PROP_CLEAN_PROMPT =
  "no humans, single object, solo, centered, full view, simple background, flat background, " +
  "no shadow, 3d render, clay render, flat even lighting, matte finish";
export const PROP_CLEAN_NEGATIVE =
  "lines, 2d, pixel art, cel shading, person, character, hands, multiple objects, cropped, " +
  "rim lighting, specular highlight, glossy, shiny, backlight";

export const TPOSE_RESOLUTION = {
  default_megapixels: 0.5,
  min: 0.25,
  max: 2.0,
  step: 0.05,
  alignment: 32,
  square_alignment: 64,
};
export const DEFAULT_TPOSE_ASPECT = "4:3";
export const TPOSE_ASPECT_IDS = ["3:2", "4:3", "1:1", "3:4", "2:3"];

export function tposeSize(aspect, megapixels) {
  const parts = String(aspect || DEFAULT_TPOSE_ASPECT).split(":");
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  if (!Number.isInteger(w) || !Number.isInteger(h) || w <= 0 || h <= 0) {
    throw actionError(`Invalid aspect ratio '${aspect}'.`, "bad_request", { field: "aspect" });
  }
  const grid = w === h ? TPOSE_RESOLUTION.square_alignment : TPOSE_RESOLUTION.alignment;
  const mp = Number(megapixels);
  if (!Number.isFinite(mp) || mp < TPOSE_RESOLUTION.min || mp > TPOSE_RESOLUTION.max) {
    throw actionError("megapixels must be between 0.25 and 2.0.", "bad_request", { field: "megapixels" });
  }
  const unit = Math.max(grid, Math.floor(Math.sqrt((mp * 1_000_000) / (w * h)) / grid + 0.5) * grid);
  return [w * unit, h * unit];
}

export const EXPRESSION_PRESETS = [
  { id: "neutral", label: "Neutral", tags: "neutral expression, calm, looking at viewer, closed mouth" },
  { id: "happy", label: "Happy", tags: "happy, bright smile, cheerful, open mouth, looking at viewer" },
  { id: "angry", label: "Angry", tags: "angry, furrowed brows, glaring, annoyed, looking at viewer" },
  { id: "sad", label: "Sad", tags: "sad, downcast eyes, worried, slight frown, teary eyes" },
  { id: "surprised", label: "Surprised", tags: "surprised, wide eyes, open mouth, shocked, looking at viewer" },
  { id: "smug", label: "Smug", tags: "smug, confident smirk, half-closed eyes, grin, looking at viewer" },
  { id: "embarrassed", label: "Embarrassed", tags: "embarrassed, blush, shy, flustered" },
  { id: "determined", label: "Determined", tags: "determined, serious expression, sharp gaze, confident" },
];

export const FRAMING_PRESETS = {
  headshot: { id: "headshot", label: "Face", tags: "close-up portrait, head and shoulders, face focus, centered, solo" },
  bust: { id: "bust", label: "Bust", tags: "portrait, upper body, bust shot, centered, solo" },
  half_body: { id: "half_body", label: "Waist", tags: "cowboy shot, waist up, upper body, centered, solo" },
};

export const SCENE_ASPECTS = [
  { id: "16:9", label: "16:9 Widescreen (1344x768)", width: 1344, height: 768 },
  { id: "3:2", label: "3:2 Landscape (1216x832)", width: 1216, height: 832 },
  { id: "1:1", label: "1:1 Square (1024x1024)", width: 1024, height: 1024 },
  { id: "2:3", label: "2:3 Vertical CG (832x1216)", width: 832, height: 1216 },
];

export function sceneDefaultSize(aspect) {
  const hit = SCENE_ASPECTS.find((a) => a.id === aspect);
  return hit ? [hit.width, hit.height] : [1280, 720];
}

export const PROP_CATEGORIES = {
  vehicle: { label: "Vehicle", view: "three_quarter", size_dim: "length", size_m: 4.2, long_axis: "z", tris: 2000, tag: "vehicle focus" },
  weapon: { label: "Weapon / Handheld", view: "side", size_dim: "length", size_m: 1.0, long_axis: "z", tris: 800, tag: "weapon focus" },
  item: { label: "Item", view: "three_quarter", size_dim: "height", size_m: 0.3, long_axis: "x", tris: 600 },
  pickup: { label: "Pickup / Collectible", view: "top_three_quarter", size_dim: "width", size_m: 0.3, long_axis: "x", tris: 300 },
  furniture: { label: "Furniture / Environment", view: "three_quarter", size_dim: "width", size_m: 0.8, long_axis: "x", tris: 500 },
  other: { label: "Other", view: "three_quarter", size_dim: "height", size_m: 1.0, long_axis: "x", tris: 1500 },
};

export const PROP_VIEWS = {
  three_quarter: { label: "3/4 view", tags: "three-quarter view" },
  side: { label: "Side view", tags: "from side, side view" },
  top_three_quarter: { label: "3/4 from above", tags: "three-quarter view, from above" },
  front: { label: "Front view", tags: "front view" },
};

export const ANIM_LIBRARY = [
  { id: "Idle_Breathe", label: "Idle", default: true, duration_s: 2.4 },
  { id: "Idle_Alert", label: "Ready", default: true, duration_s: 1.8 },
  { id: "Walk_Cycle", label: "Walk", default: true, duration_s: 1.2 },
  { id: "Run_Cycle", label: "Run", default: true, duration_s: 0.76 },
  { id: "Jump_Arc", label: "Jump", default: true, duration_s: 1.2 },
  { id: "Fall_Loop", label: "Fall", default: false, duration_s: 1.0 },
  { id: "Attack_Slash", label: "Attack", default: true, duration_s: 1.0 },
  { id: "Cast_Spell", label: "Cast", default: false, duration_s: 1.6 },
  { id: "Hurt_Flinch", label: "Hurt", default: false, duration_s: 0.8 },
  { id: "Sit_Pose", label: "Sit", default: false, duration_s: 2.4 },
  { id: "Wave_Hello", label: "Wave", default: true, duration_s: 2.0 },
];
export const DEFAULT_CLIPS = ANIM_LIBRARY.filter((c) => c.default).map((c) => c.id);
export const ANIM_LIBRARY_IDS = new Set(ANIM_LIBRARY.map((c) => c.id));

export const MIXAMO_BONES = [
  "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
  "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
  "RightShoulder", "RightArm", "RightForeArm", "RightHand",
  "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
  "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
];

export const DEFAULT_TARGET_HEIGHT = 1.8;
export const TEX_SIZES = [64, 128, 256, 512, 1024, 2048];
export const DITHERS = ["none", "bayer-2", "bayer-4", "bayer-8"];
export const OUTLINES = ["none", "darker", "black", "color"];
export const OUTLINE_WIDTH_MIN = 0.002;
export const OUTLINE_WIDTH_MAX = 0.03;
export const OUTLINE_WIDTH_DEFAULT = 0.005;
export const OUTLINE_COLOR_DEFAULT = "#141013";

export const BAKE_CFG_KEYS = new Set([
  "symfill", "flat_panels", "paint_lowpoly", "paint_pixel_lora", "strict_palette",
  "paint_lora_file", "paint_lora_strength", "paint_backend",
  "paint_quality", "paint_resolution", "paint_source",
]);

export function defaultPostCfg() {
  return {
    enabled: true,
    remove_bg: true,
    alpha_threshold: 0.6,
    grid_mode: "div4",
    target_px: 256,
    outline: "none",
    outline_color: "darker",
    outline_darken: 0.5,
    outline_hex: "#141013",
    dither: "none",
    dither_amount: 0.1,
    dither_band: 1,
    palette_swap: { source: "none" },
  };
}

export function defaultPortraitPostCfg() {
  return {
    enabled: true,
    alpha_threshold: 0.6,
    grid_mode: "div4",
    target_px: 256,
    outline: "none",
    outline_color: "darker",
    outline_darken: 0.5,
    outline_hex: "#141013",
    dither: "none",
    dither_amount: 0.1,
    dither_band: 1,
  };
}

export function defaultScenePostCfg() {
  return {
    enabled: true,
    grid_mode: "div4",
    target_px: 256,
    dither: "none",
    dither_amount: 0.1,
    dither_band: 1,
    extra_colors: 0,
  };
}

export function defaultTexCfg() {
  return {
    tex_size: 512,
    palette_swap: { source: "none" },
    dither: "none",
    dither_amount: 0.1,
    shading: { ramps: [], global: { brightness: 0.0, contrast: 0.0 } },
    outline: "none",
    outline_width: OUTLINE_WIDTH_DEFAULT,
    outline_color: OUTLINE_COLOR_DEFAULT,
  };
}

export function validateBakeCfg(raw) {
  if (raw === null || raw === undefined) return {};
  if (typeof raw !== "object" || Array.isArray(raw)) {
    throw actionError("bake_cfg must be an object.", "bad_request", { field: "bake_cfg" });
  }
  const unknown = Object.keys(raw).filter((k) => !BAKE_CFG_KEYS.has(k)).sort();
  if (unknown.length > 0) {
    const texHint = unknown.some((k) => ["tex_size", "palette_swap", "dither", "dither_amount", "shading"].includes(k))
      ? " The texture's size, palette swap, dither and shading are the outfit's tex_cfg (texture.set_cfg)."
      : "";
    throw actionError(
      `Unknown bake_cfg key(s): ${unknown.join(", ")}. Valid keys: ${Array.from(BAKE_CFG_KEYS).sort().join(", ")}.${texHint}`,
      "bad_request",
      { field: "bake_cfg" },
    );
  }
  return { ...raw };
}

export function normalizeTexCfg(raw, { strict = false, normalizePaletteFn = null, normalizeShadingFn = null } = {}) {
  const out = defaultTexCfg();
  if (raw === null || raw === undefined) return out;
  if (typeof raw !== "object" || Array.isArray(raw)) {
    if (strict) throw actionError("tex_cfg must be an object.", "bad_request", { field: "tex_cfg" });
    return out;
  }
  const validKeys = new Set(Object.keys(out));
  const unknown = Object.keys(raw).filter((k) => !validKeys.has(k)).sort();
  if (unknown.length > 0 && strict) {
    throw actionError(
      `Unknown tex_cfg key(s): ${unknown.join(", ")}. Valid keys: ${Array.from(validKeys).join(", ")}.`,
      "bad_request",
      { field: "tex_cfg" },
    );
  }
  if ("tex_size" in raw) {
    const sz = raw.tex_size;
    if (Number.isInteger(sz) && TEX_SIZES.includes(sz)) out.tex_size = sz;
    else if (strict) throw actionError(`tex_size is one of ${TEX_SIZES.join(", ")}.`, "bad_request", { field: "tex_cfg" });
  }
  if ("dither" in raw) {
    if (typeof raw.dither === "string" && DITHERS.includes(raw.dither)) out.dither = raw.dither;
    else if (strict) throw actionError(`dither must be one of ${DITHERS.join(", ")}.`, "bad_request", { field: "tex_cfg" });
  }
  if ("dither_amount" in raw) {
    const da = raw.dither_amount;
    if (typeof da === "number" && Number.isFinite(da) && da >= 0 && da <= 1) out.dither_amount = da;
    else if (strict) throw actionError("dither_amount must be between 0 and 1.", "bad_request", { field: "tex_cfg" });
  }
  if ("palette_swap" in raw && normalizePaletteFn) {
    try {
      out.palette_swap = normalizePaletteFn(raw.palette_swap);
    } catch (e) {
      if (strict) throw actionError(`palette_swap: ${e.message}`, "bad_request", { field: "tex_cfg" });
    }
  }
  if ("shading" in raw) {
    if (raw.shading !== null && (typeof raw.shading !== "object" || Array.isArray(raw.shading))) {
      if (strict) throw actionError("shading must be an object: {ramps, global}.", "bad_request", { field: "tex_cfg" });
    } else if (raw.shading && normalizeShadingFn) {
      const { ramps, global } = raw.shading;
      if (ramps?.length || global?.brightness || global?.contrast) {
        out.shading = normalizeShadingFn(raw.shading);
      }
    }
  }
  if ("outline" in raw) {
    if (typeof raw.outline === "string" && OUTLINES.includes(raw.outline)) out.outline = raw.outline;
    else if (strict) throw actionError(`outline must be one of ${OUTLINES.join(", ")}.`, "bad_request", { field: "tex_cfg" });
  }
  if ("outline_width" in raw) {
    const ow = raw.outline_width;
    if (typeof ow === "number" && Number.isFinite(ow) && ow >= OUTLINE_WIDTH_MIN && ow <= OUTLINE_WIDTH_MAX) {
      out.outline_width = Math.round(ow * 10000) / 10000;
    } else if (strict) {
      throw actionError(`outline_width must be between ${OUTLINE_WIDTH_MIN} and ${OUTLINE_WIDTH_MAX}.`, "bad_request", { field: "tex_cfg" });
    }
  }
  if ("outline_color" in raw) {
    const oc = typeof raw.outline_color === "string" ? raw.outline_color.trim() : "";
    if (HEX_COLOR_RE.test(oc)) out.outline_color = oc.toLowerCase();
    else if (strict) throw actionError("outline_color must be a #rrggbb hex color.", "bad_request", { field: "tex_cfg" });
  }
  return out;
}
