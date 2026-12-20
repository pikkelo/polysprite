// What the picture tools do to one picture, whichever screen it belongs to: each plugin finds and stores its
// own pictures (a concept, an outfit's T-pose, a texture view) and calls these for the edit itself.
import { alphaStepsFor, animaMvPaint, decodeRgba, encodeRgba, toWhiteRgb, hasTransparency, imageSize, ownAlpha, paletteKw, preserveHiddenRgb, processConcept, removeBgIfOpaque, revealRawRgb } from "./generate2d.js";
import { PALETTE_ARG } from "./palette.js";
import { PIXEL_STYLE_AXIS } from "./prompts.js";
import { base64, decodeBase64, fit } from "./images_2d.js";

const string = { type: "string" };
// What an inpaint pass is asked for, whichever picture it edits: the argument schema of every inpaint preview.
export const INPAINT_ARGS = {
  mask_b64: string, prompt: string, base_prompt: string, negative: string,
  denoise: { type: "number", minimum: 0.05, maximum: 1 }, seed: { type: "integer" },
  use_style_refs: { type: "boolean" }, // false: without the project's style references
};

// A picture another plugin keeps, as the actions that redraw it take it: the concept it was made from, and the camera
// [elevation, azimuth] that sees it, when it isn't drawn from the concept's own view.
export const PICTURE_ARGS = {
  concept_id: { type: ["string", "null"] }, image_b64: string, palette: { ...PALETTE_ARG, type: ["object", "null"] },
  view: { type: "array", items: { type: "number" }, minItems: 2, maxItems: 2 },
};

const wordAxis = { type: "number", minimum: -2.5, maximum: 2.5 };
const words = { type: "array", items: { type: "string", maxLength: 60 }, minItems: 2, maxItems: 2 };
// A slider between two ends in words. An empty left end makes a one-way slider (0 to its right end).
const ends = { left: { type: "string", maxLength: 40 }, right: { type: "string", minLength: 1, maxLength: 40 }, words };

// What a picture's style is asked for: the Pixel Art LoRA's two axes, and the word sliders that were moved.
export const STYLE_ARGS = {
  style_x: PIXEL_STYLE_AXIS, style_y: PIXEL_STYLE_AXIS,
  style_sliders: {
    type: "array", maxItems: 24,
    items: { type: "object", required: ["left", "right", "value"], additionalProperties: false, properties: { ...ends, value: wordAxis } },
  },
};

// What a restyle is asked for, whichever picture it edits. With a mask only that area changes.
export const RESTYLE_ARGS = {
  ...STYLE_ARGS, palette_swap: PALETTE_ARG, mask_b64: string, denoise: { type: "number", minimum: 0.15, maximum: 1 }, seed: { type: "integer" },
};

export const OUTLINE_TAG = { enum: ["auto", "black outline", "colored outline"] };
export const REDRAW_ARGS = { ...RESTYLE_ARGS, outline_tag: OUTLINE_TAG, use_img2img: { type: "boolean" } };

// The action that saves the project's slider list, for each plugin whose pages edit it. `state` is its result.
export const styleSlidersAction = (state) => ({
  title: "Set the style sliders",
  doc: "Set the project's style sliders: two ends in words, or one word for a one-way slider.",
  group: "concept",
  effect: "project",
  undo: "snapshot",
  args: {
    type: "object", required: ["sliders"], additionalProperties: false,
    properties: {
      sliders: {
        type: "array", maxItems: 16,
        items: { type: "object", required: ["left", "right"], additionalProperties: false, properties: ends },
      },
    },
  },
  run(ctx, { sliders }) {
    ctx.project.setData({ style_sliders: sliders.map((s) => ({ ...s, left: s.left.trim(), right: s.right.trim() })) });
    return state(ctx);
  },
});

const smallPixelArt = (width, height) => Math.max(width, height) < 384;

// The size a picture is drawn at: the one it was generated at, else its own, with small pixel art enlarged.
export function inpaintSize(row, width, height) {
  if (row.seed != null && Number(row.meta?.width) >= 384 && Number(row.meta?.height) >= 384) {
    return [Math.round(Number(row.meta.width) / 16) * 16, Math.round(Number(row.meta.height) / 16) * 16];
  }
  const maxSide = Math.max(width, height, 1);
  const scale = smallPixelArt(width, height) ? Math.max(4, Math.round(704 / maxSide)) : 1;
  const snap64 = (v) => Math.max(384, Math.min(1280, Math.round((v * scale) / 64) * 64));
  return [snap64(width), snap64(height)];
}

// Each frame can run only its own plugin's routed actions.
export const removeBackgroundAction = {
  http: "POST /remove-background",
  title: "Remove Background",
  doc: "Preview the picture with the background removed.",
  effect: "read", gpu: true, long: true, agent: false,
  args: { type: "object", properties: { image_b64: string }, required: ["image_b64"], additionalProperties: false },
  async run(ctx, { image_b64 }) {
    const image = decodeBase64(ctx, image_b64);
    const [width, height] = imageSize(ctx, image);
    const pixel = smallPixelArt(width, height);
    const pass = await animaMvPaint(ctx, {
      mode: "alpha", image: toWhiteRgb(ctx, image), pixel_decode: pixel, steps: alphaStepsFor(pixel), seed: 0,
    });
    if (pass.interrupted) return { interrupted: true };

    const cut = decodeRgba(ctx, pass.image);
    const source = decodeRgba(ctx, image);
    for (let i = 3; i < cut.data.length; i += 4) cut.data[i] = Math.min(source.data[i], cut.data[i]);
    const cutout = preserveHiddenRgb(ctx, image, ownAlpha(ctx, encodeRgba(ctx, cut), pass.used_alpha_tae));
    return { cutout_b64: base64(ctx, cutout) };
  },
};

// Restore needs the hidden colors even when the picture already has a cutout.
export function cutoutLayers(ctx, image, cutout = null) {
  const raw = revealRawRgb(ctx, image, true);
  const cut = cutout || image;
  const [width, height] = imageSize(ctx, cut);
  return { width, height, cutout_b64: base64(ctx, cut), raw_b64: base64(ctx, raw) };
}

// A picture a page edited (Cut Out, Paint) at the size of `base`, keeping the colors under base's
// transparent pixels so Restore can bring them back later.
export function editedPicture(ctx, base, edited) {
  return preserveHiddenRgb(ctx, base, fit(ctx, edited, base));
}

// A picture's pixel-art look with `cfg`. `cut` is its cutout, or null to remove an opaque background when
// cfg asks for it.
export function pixelPicture(ctx, src, cut, cfg, { manual = false, already1x = false, pal } = {}) {
  if (cfg.remove_bg !== false && !cut) cut = removeBgIfOpaque(ctx, src);
  const image = preserveHiddenRgb(ctx, src, processConcept(ctx, src, cut, cfg, {
    manualCutout: manual, already1x, kw: paletteKw(pal),
  }));
  return { image, cutout: cut };
}

// A 1px outline, as the actions that draw one take it.
export const OUTLINE_ARGS = {
  outline: { enum: ["inner", "outer"] }, outline_color: { enum: ["darker", "solid"] },
  outline_darken: { type: "number", minimum: 0, maximum: 1 }, outline_hex: string,
};

// A 1px outline drawn onto a picture at its own size.
export function outlinePicture(ctx, src, { outline = "outer", outline_color = "darker", outline_darken = 0.5, outline_hex = "#141013" } = {}) {
  const hasAlpha = hasTransparency(ctx, src);
  return preserveHiddenRgb(ctx, src, processConcept(ctx, src, hasAlpha ? src : null, {
    enabled: true, remove_bg: hasAlpha, grid_mode: "none", outline, outline_color, outline_darken, outline_hex,
  }, { manualCutout: hasAlpha, already1x: true }));
}
