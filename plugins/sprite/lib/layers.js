// 1x Quantized Diff Layer engine for `plugins/sprite` (Outfits / Layers paper-doll stack).
//
// Core invariant:
//   1. Quantize the composited generated/inpainted image FIRST with `image_pixel_grid` + the
//      project palette onto the base sprite's exact 1x pixel grid (gridW x gridH).
//   2. Diff `gen_1x` against `visible_stack_1x` inside the dilated mask via `ctx.nd`:
//      exact `diff === 0` -> `alpha = 0`, eliminating diffusion noise halos on untouched
//      body pixels and preventing pixel-grid phase drift.

import { preserveHiddenRgb } from "../shared-2d/generate2d.js";
import { imageSize } from "./items.js";

export function fitNearest(ctx, blob, width, height) {
  const [w, h] = imageSize(ctx, blob);
  if (w === width && h === height) return blob;
  return ctx.kernels.image_resize({ image: blob, width, height, filter: "nearest" }).blob;
}

// 3x3 separable morphological dilation on a 2D bool array [h, w] using ctx.nd.
export function dilateMaskNd(nd, mask2d, radius = 1) {
  const r = Math.max(0, Math.round(Number(radius) || 0));
  if (r <= 0) return mask2d.copy();
  const [h, w] = mask2d.shape;
  let out = mask2d.copy();
  for (let step = 0; step < r; step++) {
    const curY = out.copy();
    if (h > 1) {
      out.set(`1:${h}, :`, out.get(`1:${h}, :`).or(curY.get(`0:${h - 1}, :`)));
      out.set(`0:${h - 1}, :`, out.get(`0:${h - 1}, :`).or(curY.get(`1:${h}, :`)));
    }
    const curX = out.copy();
    if (w > 1) {
      out.set(`:, 1:${w}`, out.get(`:, 1:${w}`).or(curX.get(`:, 0:${w - 1}`)));
      out.set(`:, 0:${w - 1}`, out.get(`:, 0:${w - 1}`).or(curX.get(`:, 1:${w}`)));
    }
  }
  return out;
}

// Alpha-over composite of base + ordered visible layers at exact 1x grid (gridW x gridH).
// Each entry in `layerBlobs` may be a plain blob handle or `{ add, erase }`, where `erase`
// punches out underlying pixels (`destination-out`) before `add` is drawn (`source-over`).
export function compositeStack1x(ctx, baseBlob, layerBlobs, gridW, gridH) {
  const { nd } = ctx;
  const run = () => {
    const baseFit = fitNearest(ctx, baseBlob, gridW, gridH);
    let acc = nd.fromImage(baseFit);
    for (const entry of layerBlobs || []) {
      if (!entry) continue;
      const isObjEntry = typeof entry === "object" && !entry.$blob;
      const eraseBlob = isObjEntry ? (entry.erase || null) : null;
      const addBlob = isObjEntry ? (entry.add || null) : entry;
      if (eraseBlob) {
        const eraseFit = fitNearest(ctx, eraseBlob, gridW, gridH);
        const er = nd.fromImage(eraseFit).astype("float32");
        const keepMask = er.get(":, :, 3:4").div(255).neg().add(1);
        const dst = acc.astype("float32");
        const nextA = dst.get(":, :, 3:4").mul(keepMask);
        const rgbU8 = nd.where(nextA.gt(0), dst.get(":, :, 0:3"), 0).astype("uint8");
        const aU8 = nextA.round().clip(0, 255).astype("uint8");
        acc = nd.concatenate([rgbU8, aU8], { axis: -1 });
      }
      if (!addBlob) continue;
      const layerFit = fitNearest(ctx, addBlob, gridW, gridH);
      const src = nd.fromImage(layerFit).astype("float32");
      const dst = acc.astype("float32");
      const sa = src.get(":, :, 3:4").div(255);
      const da = dst.get(":, :, 3:4").div(255);
      const invSa = sa.neg().add(1);
      const outA = sa.add(da.mul(invSa));
      const safeA = outA.maximum(1e-6);
      const outRgb = src
        .get(":, :, 0:3")
        .mul(sa)
        .add(dst.get(":, :, 0:3").mul(da).mul(invSa))
        .div(safeA);
      const rgbU8 = nd.where(outA.gt(0), outRgb.round().clip(0, 255), 0).astype("uint8");
      const aU8 = outA.mul(255).round().clip(0, 255).astype("uint8");
      acc = nd.concatenate([rgbU8, aU8], { axis: -1 });
    }
    return acc.toImage({ format: "png" });
  };
  return typeof nd.withTemporaryArrays === "function" ? nd.withTemporaryArrays(run) : run();
}

// Quantize any generated/composited image onto the exact 1x pixel grid and project palette.
export function quantizeToBaseGrid1x(ctx, blob, { gridW, gridH, paletteKw = {}, postCfg = {}, cutout = null } = {}) {
  const settings = {
    enabled: true,
    remove_bg: postCfg.remove_bg !== false,
    alpha_threshold: postCfg.alpha_threshold ?? 0.6,
    grid_mode: "fixed",
    target_px: Math.max(gridW, gridH),
    outline: postCfg.outline || "none",
    outline_color: postCfg.outline_color || "darker",
    outline_darken: postCfg.outline_darken ?? 0.5,
    outline_hex: postCfg.outline_hex || "#141013",
    dither: postCfg.dither || "none",
    dither_amount: postCfg.dither_amount ?? 0.1,
    dither_band: postCfg.dither_band ?? 1,
    palette_mode: "none",
  };
  const grid = { width: gridW, height: gridH, divide_by_four: false };
  const quantized = ctx.kernels.image_pixel_grid({
    image: blob,
    cutout: cutout || null,
    settings,
    grid,
    ...(paletteKw || {}),
    manual_cutout: false,
    strip_cast_shadows: false,
  }).blob;
  return fitNearest(ctx, quantized, gridW, gridH);
}

// Extract a 1x overlay diff layer from a generated/inpainted composite over the visible stack.
// Untouched pixels (`diff === 0`) and pixels outside the dilated mask become fully transparent (alpha = 0).
export function extractDiffLayer1x(
  ctx,
  {
    generatedBlob,
    visibleStack1xBlob,
    maskBlob = null,
    gridW,
    gridH,
    paletteKw = {},
    postCfg = {},
    dilateRadius = 1,
    cutoutBlob = null,
  },
) {
  const gen1xBlob = preserveHiddenRgb(ctx, generatedBlob, quantizeToBaseGrid1x(ctx, generatedBlob, {
    gridW,
    gridH,
    paletteKw,
    postCfg,
    cutout: cutoutBlob,
  }));
  const stack1xBlob = fitNearest(ctx, visibleStack1xBlob, gridW, gridH);
  const maskFit = maskBlob ? fitNearest(ctx, maskBlob, gridW, gridH) : null;

  const { nd } = ctx;
  const run = () => {
    const gen = nd.fromImage(gen1xBlob);
    const stack = nd.fromImage(stack1xBlob);
    const stackAlpha = stack.get(":, :, 3");
    const genAlpha = gen.get(":, :, 3");
    const diffRgb = gen.get(":, :, 0:3").ne(stack.get(":, :, 0:3")).any({ axis: -1 });
    const diffAlpha = genAlpha.ne(stackAlpha);
    let keep = diffRgb.or(diffAlpha).and(genAlpha.gt(0));
    let hidden = genAlpha.eq(0);
    let erased = stackAlpha.gt(0).and(hidden);

    if (maskFit) {
      const m = nd.fromImage(maskFit);
      const rawMask = m.get(":, :, 0").gt(127).or(m.get(":, :, 1").gt(127)).or(m.get(":, :, 2").gt(127));
      const dilated = dilateMaskNd(nd, rawMask, dilateRadius);
      keep = keep.and(dilated);
      hidden = hidden.and(dilated);
      erased = erased.and(rawMask);
    }

    const out = gen.copy();
    out.set(keep.or(hidden).not(), 0);

    const erasedPixels = Number(erased.countNonzero());
    let eraseBlob = null;
    if (erasedPixels > 0) {
      const zeroRgb = gen.get(":, :, 0:3").mul(0);
      const eraseA = gen.get(":, :, 3:4").mul(0);
      eraseA.set(erased, 255);
      eraseBlob = nd.concatenate([zeroRgb, eraseA], { axis: -1 }).toImage({ format: "png" });
    }

    return {
      layerBlob: out.toImage({ format: "png" }),
      eraseBlob,
      gen1xBlob,
      changedPixels: Number(keep.countNonzero()),
      erasedPixels,
    };
  };

  return typeof nd.withTemporaryArrays === "function" ? nd.withTemporaryArrays(run) : run();
}

// Apply a cutout RGBA edit strictly to the active layer (never alters the base underneath).
export function applyLayerCutout(ctx, layerBlob, editedRgbaBlob) {
  const [w, h] = imageSize(ctx, layerBlob);
  return fitNearest(ctx, editedRgbaBlob, w, h);
}
