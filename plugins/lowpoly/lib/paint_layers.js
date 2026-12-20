export function recordPaintLayer(ctx, mesh, texture, base, previous) {
  const fill = base ?? ctx.kernels.mesh_base_texture({ mesh }).blob;
  const prepared = ctx.kernels.image_prepare_alpha({
    image: texture, fill, alpha_cutoff: 128, strict_fill: Boolean(base),
  });
  const canRecord = base && prepared.fill_width === prepared.width && prepared.fill_height === prepared.height;
  const layer = canRecord
    ? ctx.kernels.geometry_compare_texture({ mesh, texture: prepared.blob, base, previous }).blob
    : null;
  return { texture: prepared.blob, layer };
}

export function applyPaintLayer(ctx, mesh, baseImage, layer) {
  const texture = ctx.kernels.geometry_project_texture({
    mesh, image: baseImage, samples: layer,
  }).blob;
  return texture ? ctx.kernels.mesh_edit({ mesh, texture }).blob : null;
}
