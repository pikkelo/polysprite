const SOURCE_TAG = "polysprite-bake-seen";
const LEVELS = [[0, 0], [64, 128], [160, 192], [224, 255]];

export function readBakeMask(ctx, image) {
  const { tag, ...result } = ctx.kernels.image_luma_levels({ image, levels: LEVELS, tag: SOURCE_TAG });
  return result.mask ? { ...result, source: tag ?? "bake" } : result;
}

export function transferBakeMask(ctx, mask, oldMesh, newMesh) {
  return ctx.kernels.geometry_uv_transfer_mask({
    mask, old_mesh: oldMesh, new_mesh: newMesh, tag: SOURCE_TAG, default_tag: "bake",
  }).blob;
}
