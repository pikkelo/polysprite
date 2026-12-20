function readPoints(nd, layer) {
  if (!layer) return null;
  try {
    const { points } = nd.load(layer);
    if (points && ["float16", "float32", "float64"].includes(points.dtype)
      && points.size && points.size % 3 === 0) {
      return points.astype("float32").reshape([-1, 3]);
    }
  } catch (error) {
    if (error.code === "cancelled" || error.code === "nd_limit") throw error;
  }
  return null;
}

export function carryRemoved(ctx, mesh, layer) {
  const { nd, kernels } = ctx;
  return nd.withTemporaryArrays(() => {
    const points = readPoints(nd, layer);
    if (!points) return { blob: mesh, dropped: 0 };
    return kernels.geometry_prune_components({
      mesh, points, radius_fraction: 0.012, weld_fraction: 1e-5, coverage: 0.6,
      scale_floor: 1e-9, patch_weld: 1e-4,
    });
  });
}

export function pruneVertices(ctx, mesh, vertices, previous) {
  const { nd, kernels } = ctx;
  return nd.withTemporaryArrays(() => {
    const mask = nd.fromBlob(vertices, "uint8").ne(0);
    if (!mask.any()) return { blob: null, layer: null };
    const positions = kernels.mesh_positions({ mesh }, { nd: true });
    if (positions.shape[0] !== mask.size) {
      throw new ActionError("The deleted parts don't match this mesh. Reload it and try again.");
    }
    const points = positions.get(mask);
    const pruned = kernels.geometry_prune_triangles({ mesh, vertices: mask.toBlob(), weld: 1e-5 }).blob;
    const { blob, stats } = kernels.mesh_compact({ mesh: pruned });
    if (stats.tris === 0) throw new ActionError("Cannot delete every triangle of the mesh.");
    const old = readPoints(nd, previous);
    return {
      blob,
      layer: nd.savezCompressed({ points: old ? nd.concatenate([old, points]) : points }),
      carry: nd.savezCompressed({ points }),
    };
  });
}
