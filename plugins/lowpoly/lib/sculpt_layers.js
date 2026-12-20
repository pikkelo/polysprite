function saveLayer(nd, { pos, disp, nrm, cur_base = pos, cur_disp = disp }) {
  return nd.savezCompressed({ version: nd.array(1, "int32"), pos, disp, nrm, cur_base, cur_disp });
}

export function captureSculptLayer(ctx, before, after, previous) {
  return ctx.nd.withTemporaryArrays(() => {
    const plan = ctx.kernels.geometry_capture_displacement({ before, after, reference: previous }, { nd: true });
    if (plan.mismatch) return previous;
    return plan.pos ? saveLayer(ctx.nd, plan) : null;
  });
}

export function applySculptLayer(ctx, mesh, layer) {
  return ctx.nd.withTemporaryArrays(() => {
    const plan = ctx.kernels.geometry_sample_displacement({ mesh, reference: layer }, { nd: true });
    if (!plan.pos) return { mesh_blob: mesh, layer_blob: layer, applied: false };
    const meshBlob = plan.changed ? ctx.kernels.mesh_edit({
      mesh, positions: plan.cur_base.add(plan.cur_disp).toBlob(),
    }).blob : mesh;
    return { mesh_blob: meshBlob, layer_blob: saveLayer(ctx.nd, plan), applied: plan.changed };
  });
}
