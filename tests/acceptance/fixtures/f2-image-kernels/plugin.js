import { bytesToBase64 } from "./shared-2d/common.js";
import { hasTransparency, removeBgIfOpaque } from "./shared-2d/generate2d.js";
import { resizeRef, stitchRef } from "./shared-2d/sheets.js";
import { prepareFor3d } from "./lib/image_prepare.js";
import { preparePaintSilhouette, renderPixelGrid } from "./shared-2d/pixel_grid.js";
import { effectiveConceptPalette, flatColors, isLimited, papifyPayload } from "./shared-2d/palette.js";

function imageBlob(ctx, image) {
  return ctx.blobs.create(Uint8Array.from(atob(image), value => value.charCodeAt(0)));
}

function pixels(ctx, blob) {
  return { image: bytesToBase64(ctx.blobs.read(blob)) };
}

function action(name, fields, run) {
  return {
    title: name,
    http: `POST /${name}`,
    effect: "read",
    args: { type: "object", properties: { image: { type: "string" }, ...fields }, required: ["image"] },
    run: (ctx, { image, ...options }) => run(ctx, imageBlob(ctx, image), options),
  };
}

export default definePlugin({ actions: {
  "f2_image_kernels.remove_bg": action("remove-bg", {}, (ctx, image) => pixels(ctx, removeBgIfOpaque(ctx, image))),
  "f2_image_kernels.has_transparency": action("has-transparency", {},
    (ctx, image) => ({ transparent: hasTransparency(ctx, image) })),
  "f2_image_kernels.decontaminate": action("decontaminate", {
    alpha_cutoff: { type: "integer" }, strip_cast_shadows: { type: "boolean" },
  }, (ctx, image, args) => pixels(ctx, ctx.kernels.image_decontaminate({ image, ...args }).blob)),
  "f2_image_kernels.palette_extract": action("palette-extract", {
    colors: { type: "integer" }, opaque_only: { type: "boolean" },
  }, (ctx, image, args) => ctx.kernels.palette_extract({ image, ...args })),
  "f2_image_kernels.prepare_3d": action("prepare-3d", {
    min_side: { type: "integer" }, border_ratio: { type: "number" },
  }, (ctx, image, args) => pixels(ctx, prepareFor3d(ctx, image, args).blob)),
  "f2_image_kernels.prepare_paint_ref": action("prepare-paint-ref", {},
    (ctx, image) => pixels(ctx, preparePaintSilhouette(ctx, image))),
  "f2_image_kernels.resize": action("resize", {
    width: { type: "integer" }, height: { type: "integer" }, filter: { type: "string" },
  }, (ctx, image, args) => pixels(ctx, ctx.kernels.image_resize({ image, ...args }).blob)),
  "f2_image_kernels.optimize": action("optimize", {
    level: { type: "integer" },
  }, (ctx, image, args) => pixels(ctx, ctx.kernels.image_optimize_png({ image, ...args }).blob)),
  "f2_image_kernels.stitch_ref": action("stitch-ref", {
    extra: { type: "string" }, primary_nearest: { type: "boolean" },
  }, (ctx, image, args) => pixels(ctx, stitchRef(ctx, image, imageBlob(ctx, args.extra), args.primary_nearest))),
  "f2_image_kernels.resize_ref": action("resize-ref", {
    megapixels: { type: "number" },
  }, (ctx, image, args) => pixels(ctx, resizeRef(ctx, image, args.megapixels))),
  "f2_image_kernels.process_concept": action("process-concept", {
    cutout: { type: "string" }, cfg: { type: "object" }, palette: { type: "array" },
  }, (ctx, image, { cutout, cfg, palette }) => pixels(ctx, renderPixelGrid(
    ctx, image, cutout ? imageBlob(ctx, cutout) : null, cfg,
    { kw: palette ? { palette } : {} },
  ))),
  "f2_image_kernels.tone_match": action("tone-match", {
    views: { type: "array" }, depths: { type: "array" }, strength: { type: "number" },
  }, (ctx, reference, { views, depths, strength }) => {
    const { blobs } = ctx.kernels.image_tone_match({ views: views.map(view => imageBlob(ctx, view)), reference,
      strength, depths: depths.map(depth => imageBlob(ctx, depth)) });
    return { views: blobs.map(blob => bytesToBase64(ctx.blobs.read(blob))) };
  }),
  "f2_image_kernels.papify": action("papify", {}, async ctx => {
    const sweetie = (await ctx.call("palette.get", { id: "sweetie-16-1x", kind: "classic" })).palette;
    const pico = (await ctx.call("palette.get", { id: "pico-8-1x", kind: "classic" })).palette;
    const none = { source: "none" };
    return { pay: papifyPayload(sweetie, { blockSize: 4, steps: 8 }), palette_colors: flatColors(sweetie),
      limited: isLimited(sweetie), none: isLimited(none), noPayload: papifyPayload(none),
      preset: sweetie, override: pico,
      kept: effectiveConceptPalette({ palette: sweetie }, { palette_swap: none }),
      overridden: effectiveConceptPalette({ palette: sweetie }, { palette_swap: pico }) };
  }),
  "f2_image_kernels.palette_strip": {
    ...action("palette-strip", { rgb: { type: "array" }, meta: { type: "object" } }, (ctx, _image, { rgb, meta }) => {
      const { blob } = ctx.kernels.palette_encode_strip({ colors: rgb, meta });
      ctx.me.data.writeBlob("p.png", blob);
      const stored = ctx.me.data.readBlob("p.png");
      return { png: bytesToBase64(ctx.blobs.read(stored)), strip: ctx.kernels.palette_read_strip({ image: stored }),
        files: ctx.me.data.list(""), absent: ctx.me.data.exists("missing.png") };
    }),
    effect: "global",
  },
} });
