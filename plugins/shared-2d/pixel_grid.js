const fr = Math.fround;

function gridTarget(ctx, image, cutout, settings, already1x) {
  if (settings.enabled === false) return null;
  const useCutout = cutout && typeof cutout !== "boolean" && settings.remove_bg !== false;
  const { width, height } = ctx.kernels.image_probe({ image: useCutout ? cutout : image });
  const box = { width, height, divide_by_four: false };
  const mode = typeof settings.grid_mode === "string" ? settings.grid_mode : "div4";
  if (mode === "div4" && !already1x) {
    return { width: Math.max(1, Math.floor(width / 4)), height: Math.max(1, Math.floor(height / 4)), divide_by_four: true };
  }
  if (mode === "auto") {
    const { pixel_scale: scale } = ctx.kernels.image_info({ image, white_scale: true });
    return { width: Math.max(1, Math.floor(width / scale)), height: Math.max(1, Math.floor(height / scale)), divide_by_four: false };
  }
  if (mode === "fixed") {
    const size = Number.isInteger(settings.target_px) && settings.target_px >= 0 ? settings.target_px : 256;
    const ratio = fr(Math.max(16, Math.min(size, 512)) / Math.max(width, height, 1));
    box.width = Math.max(1, Math.round(fr(width * ratio)));
    box.height = Math.max(1, Math.round(fr(height * ratio)));
  }
  return box;
}

export function renderPixelGrid(ctx, image, cutout, settings, { manualCutout = false, already1x = false, kw = {} } = {}) {
  const grid = gridTarget(ctx, image, cutout, settings, already1x);
  return ctx.kernels.image_pixel_grid({
    image, cutout, settings, grid, ...kw,
    manual_cutout: manualCutout === true, strip_cast_shadows: kw.strip_cast_shadows === true,
  }).blob;
}

export function preparePaintSilhouette(ctx, image) {
  return ctx.kernels.image_silhouette_rgb({ image, size: 1024, rim: 10, luma_threshold: 15 }).blob;
}
