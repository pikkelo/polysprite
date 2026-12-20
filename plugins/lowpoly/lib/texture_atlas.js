export function readTextureAtlas(ctx, mesh, size, useMode = false) {
  const image = ctx.kernels.mesh_base_texture({ mesh, raw: true }).blob;
  if (!image) return { atlas: null };
  const side = size ? Math.min(2048, Math.max(32, size)) : 0;
  return ctx.kernels.image_sample_rgb_alpha({ image, size: side, use_mode: useMode });
}

export function patchTextureAtlas(ctx, mesh, texture, mask = null) {
  return ctx.kernels.mesh_edit({
    mesh, texture, texture_mask: mask, texture_sampler: "nearest",
  }).blob;
}
