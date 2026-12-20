export function fingerprint(ctx, mesh) {
  const { kernels } = ctx;
  const encoder = new TextEncoder();
  const { positions, triangles, vertex_count, triangle_count, primitive_layout } = kernels.geometry_scene_arrays({ mesh });
  const vertexCountBytes = encoder.encode(String(vertex_count));
  const hashes = [positions, vertexCountBytes];
  return {
    vertex_count,
    positions: kernels.hash_sha256({ data: hashes }).sha256,
    fingerprint: kernels.hash_sha256({ data: [
      ...hashes, triangles, encoder.encode(`:${triangle_count}`), primitive_layout,
    ] }).sha256,
  };
}

export function samePositions(ctx, mesh, other, tolerance) {
  if (!Number.isFinite(tolerance)) throw new ActionError("'tolerance' must be a finite number.");
  if (tolerance < 0) throw new ActionError("Tolerance must be non-negative.");
  const { nd, kernels } = ctx;
  const a = kernels.geometry_scene_arrays({ mesh, positions_only: true });
  const b = kernels.geometry_scene_arrays({ mesh: other, positions_only: true });
  if (a.vertex_count !== b.vertex_count) return false;
  return nd.withTemporaryArrays(() => {
    const shape = [a.vertex_count, 3];
    const ap = nd.fromBlob(a.positions, "float32", shape);
    const bp = nd.fromBlob(b.positions, "float32", shape);
    const rows = 65536;
    for (let start = 0; start < a.vertex_count; start += rows) {
      const slice = `${start}:${start + rows}`;
      const matches = nd.withTemporaryArrays(() =>
        ap.get(slice).astype("float64").sub(bp.get(slice)).abs().le(tolerance).all());
      if (!matches) return false;
    }
    return true;
  });
}
