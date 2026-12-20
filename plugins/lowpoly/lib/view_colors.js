export function guardSideViews(ctx, views, cameras, positions, depths) {
  const reference = [];
  const targets = [];
  const aligned = (angle, axis) => Math.abs(Math.fround(angle - axis)) < 1;
  for (const [i, [elevation, azimuth]] of cameras.entries()) {
    if (i >= views.length || Math.abs(Math.fround(elevation)) >= 1) continue;
    const angle = Math.fround(azimuth);
    if (aligned(angle, 0) || aligned(angle, 180)) reference.push(i);
    if (aligned(angle, 90) || aligned(angle, 270) || aligned(angle, -90)) targets.push(i);
  }
  return ctx.kernels.image_transfer_slice_colors({
    views, positions, depths, reference, targets,
    slices: 24, erode: 10, soft_erode: 4, distance: 0.16, blend: 0.85,
  }).blobs;
}
