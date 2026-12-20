const attribute = "_WIGGLE";

export function carryWiggle(ctx, data, mesh) {
  const sources = ["textured_mesh.glb", "uv_mesh.glb", "base_mesh.glb", "rigged_mesh.glb"]
    .filter((file) => data.exists(file)).map((file) => data.readBlob(file));
  return carryWiggleFrom(ctx, mesh, sources);
}

export function carryWiggleFrom(ctx, mesh, sources) {
  const { kernels, nd } = ctx;
  for (const source of sources) {
    const result = nd.withTemporaryArrays(() => {
      const src = kernels.geometry_surface_vectors({ mesh: source, attribute, skip_invalid: true }, { nd: true });
      if (!src?.vectors) return null;
      const target = kernels.geometry_surface_vectors({ mesh, attribute }, { nd: true });
      if (target.vectors) return mesh;
      const rows = kernels.geometry_nearest_rows({ source: src.positions, samples: target.positions }, { nd: true });
      return kernels.geometry_write_vectors({
        mesh, attribute, vectors: src.vectors.get(rows), unit_interval: true,
      }).blob;
    });
    if (result) return result;
  }
  return mesh;
}
