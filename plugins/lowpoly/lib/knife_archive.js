const conversion = {
  latents: "float32", to_aligned: "float64", octree: "int32-scalar", shape_model: "string",
  cuts: "string", sdf_grid: "float32", sdf_bounds: "float32",
};

// The shape decoder reads and writes this many features per sample.
const SHAPE_FEATURES = 64;

function checkMatrix(matrix) {
  if (!Array.isArray(matrix)) throw new ActionError("Matrix must be a 16-element array.");
  if (matrix.length !== 16) throw new ActionError("Matrix must have 16 elements.");
  if (!matrix.every(Number.isFinite)) throw new ActionError("Matrix element must be finite.");
}

function readArchive(ctx, data, message) {
  try {
    const result = ctx.nd.load(data, { only: Object.keys(conversion), convert: conversion });
    if (!result.latents || result.to_aligned?.size !== 16 || result.cuts === undefined || result.octree === undefined) {
      throw new Error("Incomplete archive.");
    }
    if (!result.sdf_bounds?.size && result.latents.shape.at(-1) !== SHAPE_FEATURES) {
      throw new Error("Unsupported sample layout.");
    }
    return {
      latents: result.latents, matrix: Array.from(result.to_aligned.ravel().toTyped()),
      octree: Math.max(result.octree, result.sdf_grid ? 32 : 64), model: result.shape_model || "hy3d",
      grid: result.sdf_bounds?.size ? result.sdf_grid : null,
      bounds: result.sdf_bounds?.size ? result.sdf_bounds.ravel().get(0).item() : null,
      regions: ctx.kernels.geometry_prepare_regions({ regions: JSON.parse(result.cuts) }),
    };
  } catch (error) {
    if (error.code === "cancelled" || error.code === "timeout") throw error;
    throw new ActionError(message);
  }
}

function writeArchive(nd, { latents, matrix, octree, model, grid, bounds, regions }) {
  const arrays = {};
  if (grid) {
    arrays.sdf_grid = grid.reshape([octree, octree, octree]);
    arrays.sdf_bounds = nd.array(bounds, "float32");
  }
  arrays.latents = latents;
  arrays.octree = nd.array(octree, "int32");
  arrays.to_aligned = nd.array(matrix, "float64").reshape([4, 4]);
  arrays.cuts = regions.text;
  arrays.shape_model = model || "hy3d";
  return nd.savez(arrays, { float16: { latents: true, sdf_grid: true } });
}

export function createLatentSource(ctx, latents, matrix, octree, model) {
  checkMatrix(matrix);
  const size = ctx.blobs.size(latents);
  if (!size || size % 256 || !Number.isInteger(octree) || octree < 64 || octree > 512) {
    throw new ActionError("Invalid shape latent buffer or sample grid size.");
  }
  const { nd } = ctx;
  return nd.withTemporaryArrays(() => writeArchive(nd, {
    latents: nd.fromBlob(latents, "float32", [1, size / 256, SHAPE_FEATURES]), matrix, octree, model, regions: { text: "[]" },
  }));
}

export function knifeArchiveState(ctx, source) {
  const message = "The cut source could not be read.";
  return ctx.nd.withTemporaryArrays(() => {
    try {
      const { regions } = readArchive(ctx, source, message);
      return { knife_applied: regions.items.length, cuts: regions.items };
    } catch (error) {
      if (error.message !== message) throw error;
      return { knife_applied: -1, cuts: [] };
    }
  });
}

export function moveKnifeArchive(ctx, source, matrix) {
  checkMatrix(matrix);
  return ctx.nd.withTemporaryArrays(() => {
    const value = readArchive(ctx, source, "knife3d: invalid hp_knife NPZ bytes");
    const product = new Array(16).fill(0);
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        for (let k = 0; k < 4; k++) product[i * 4 + j] += matrix[i * 4 + k] * value.matrix[k * 4 + j];
      }
    }
    const regions = ctx.kernels.geometry_prepare_regions({ regions: value.regions.items, transform: matrix });
    return writeArchive(ctx.nd, { ...value, regions, matrix: product });
  });
}

export function planKnifeCut(ctx, source, cuts) {
  return ctx.nd.withTemporaryArrays(() => {
    const value = readArchive(ctx, source, "The cut source could not be read.");
    value.regions = ctx.kernels.geometry_prepare_regions({ regions: cuts });
    const active = value.regions.items.filter(cut => cut.enabled);
    const { regions: local } = ctx.kernels.geometry_regions_to_local({ regions: active, matrix: value.matrix });
    let result;
    if (value.grid) {
      if (value.octree < 32 || value.octree > 256) throw new ActionError("The cut source has an invalid grid size.");
      result = ctx.kernels.geometry_extract_scalar_field({
        field: value.grid, resolution: value.octree, bounds: value.bounds, regions: local,
      });
    } else {
      if (!value.latents.size || value.octree > 512) throw new ActionError("The cut source has invalid shape samples.");
      result = { latents: value.latents.toBlob(), cuts_raw: local, octree: value.octree };
    }
    return { ...result, source: writeArchive(ctx.nd, value), matrix: value.matrix, active };
  });
}

export function finishKnifeCut(ctx, mesh, active) {
  return ctx.kernels.geometry_region_components({ mesh, regions: active });
}

export function createSolidSource(ctx, mesh, res, shellThickness) {
  const { nd, kernels } = ctx;
  return nd.withTemporaryArrays(() => {
    const sampled = kernels.geometry_sample_scalar_field({ mesh, resolution: res, padding: shellThickness }, { nd: true });
    const { mesh: raw } = kernels.geometry_extract_scalar_field({
      field: sampled.grid, resolution: res, bounds: sampled.bounds, regions: [],
    });
    const result = kernels.mesh_transform({ mesh: raw, matrix: sampled.matrix }).blob;
    const source = writeArchive(nd, {
      latents: nd.zeros([0, SHAPE_FEATURES], "float32"), matrix: sampled.matrix, octree: res, model: "sdf_grid",
      grid: sampled.grid, bounds: sampled.bounds, regions: { text: "[]" },
    });
    return { mesh: result, source, info: sampled.info };
  });
}
