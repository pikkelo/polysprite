export function withWeightFixes(ctx, result, fixes) {
  if (!fixes) return result;
  const applied = ctx.kernels.geometry_apply_weight_edits({ mesh: result.blob, edits: fixes });
  if (applied === null) return result;
  const info = { ...result.info, weight_fixes: "error" in applied
    ? { count: applied.count, status: "error", applied: 0, message: applied.error }
    : applied.report };
  return { blob: applied.blob ?? result.blob, info };
}
