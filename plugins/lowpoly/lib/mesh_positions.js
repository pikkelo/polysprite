// Read the edited positions once when copying them to several material variants of the mesh.
export function meshPositionCopies(ctx, from) {
  if (!from) throw new ActionError("Missing required field 'from'.");
  const { kernels } = ctx;
  const positions = kernels.mesh_positions({ mesh: from }, { nd: true }).toBlob();
  return mesh => kernels.mesh_edit({ mesh, match_surface: from, positions }).blob;
}
