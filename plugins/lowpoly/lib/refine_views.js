function resampleFilter(paletteSnap) {
  return paletteSnap ? "triangle" : "lanczos3";
}

export function prepareRefineView(ctx, {
  image, target, res, depth, normal, position, paletteSnap, edgeHold, controlKind,
}) {
  const window = edgeHold && depth ? {
    margin: 24, hold_band: 6.0, hold_feather: 10.0, hold_strength: 0.3,
  } : null;
  const depthControl = controlKind === "depth";
  const control = controlKind === "none" ? null : {
    kind: controlKind, use_depth_plane: depthControl && Boolean(depth), position_only: depthControl,
    normal, position,
  };
  return ctx.kernels.image_sample_window({
    image, target, res, filter: resampleFilter(paletteSnap), depth, window, control,
  });
}

export function compositeRefineView(ctx, prepared, generated, paletteSnap) {
  return ctx.kernels.image_composite_window({
    base: prepared.base, crop: prepared.crop, generated, filter: resampleFilter(paletteSnap),
    restore_mask: paletteSnap ? prepared.depth : null,
  }).blob;
}
