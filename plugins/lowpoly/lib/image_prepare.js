const MAX_SIDE = 16384;
const MAX_PIXELS = 64 * 1024 * 1024;

function checkSize(width, height) {
  if (width < 1 || height < 1 || width > MAX_SIDE || height > MAX_SIDE || width * height > MAX_PIXELS) {
    throw new ActionError(
      `The prepared picture must be 1 to ${MAX_SIDE} pixels a side and at most 64 megapixels; got ${width}x${height}.`,
    );
  }
}

export function prepareFor3d(ctx, image, { min_side: minSide, border_ratio: borderRatio }) {
  const { kernels } = ctx;
  const raster = kernels.image_rgba_pixels({ image, decontaminate_alpha: 24, bounds_alpha: 24 });
  if (minSide == null) throw new ActionError("Missing required field 'min_side'.");
  if (!Number.isInteger(minSide) || minSide < 0) throw new ActionError("'min_side' must be a whole number of 0 or more.");
  if (minSide > MAX_SIDE) throw new ActionError(`min_side must be at most ${MAX_SIDE} pixels; got ${minSide}.`);
  if (borderRatio == null) throw new ActionError("Missing required field 'border_ratio'.");
  if (typeof borderRatio !== "number" || !Number.isFinite(borderRatio)) throw new ActionError("'border_ratio' must be a finite number.");
  if (borderRatio < 0 || borderRatio > 0.4) throw new ActionError(`border_ratio must be 0 to 0.4; got ${borderRatio}.`);
  const bounds = raster.transparent ? raster.bounds : null;
  const crop = bounds ?? [0, 0, raster.width, raster.height];
  let [width, height] = crop.slice(2);
  let x = 0, y = 0;
  if (bounds) {
    const fr = Math.fround;
    const fill = Math.max(fr(1 - fr(2 * fr(borderRatio))), fr(0.2));
    const side = Math.max(Math.round(fr(Math.max(width, height) / fill)), 1);
    checkSize(side, side);
    x = Math.floor(Math.max(side - width, 0) / 2);
    y = Math.floor(Math.max(side - height, 0) / 2);
    width = height = side;
  }
  const longest = Math.max(width, height);
  let scale = 1;
  if (longest < minSide && longest > 0) {
    scale = Math.max(Math.ceil(minSide / longest), 2);
    checkSize(width * scale, height * scale);
  }
  return kernels.image_render_white_rgb({
    rgba: raster.blob, source_width: raster.width, source_height: raster.height,
    crop, x, y, width, height, scale,
  });
}
