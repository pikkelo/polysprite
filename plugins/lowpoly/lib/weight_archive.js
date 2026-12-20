import { transformPositionRows } from "./layer_transform.js";

const labels = new Map([
  ["Spine1", "Spine 2"], ["Spine2", "Chest"], ["Arm", "UpperArm"], ["ForeArm", "Forearm"],
  ["UpLeg", "Thigh"], ["Leg", "Shin"], ["ToeBase", "Toe"],
]);

function friendlyName(name) {
  const token = name.split(/[:|]/).at(-1).replace(/^mixamorig[0-9_]*/i, "");
  const [core, side] = token.startsWith("Left") && token.length > 4 ? [token.slice(4), ".L"]
    : token.startsWith("Right") && token.length > 5 ? [token.slice(5), ".R"] : [token, ""];
  return (labels.get(core) ?? core) + side;
}

export function readWeights(ctx, mesh, fixes) {
  const { names, parents, vertex_count, fixes: status } = ctx.kernels.geometry_weight_structure({ mesh, fixes });
  const bones = names.slice(0, parents.length).map((name, i) => ({ name, label: friendlyName(name), parent: parents[i] }));
  return { bones, vertex_count, fixes: status };
}

export function applyWeightArchive(ctx, mesh, planned) {
  if (!planned.edits) return { ...planned, blob: null };
  if (planned.blob) return { ...planned, fixes: planned.edits };
  const result = ctx.kernels.geometry_apply_weight_edits({ mesh, edits: planned.edits });
  if (!result || "error" in result) {
    throw new ActionError(result?.error ?? "Invalid saved weight edits.", { code: "internal", status: 500 });
  }
  return { ...planned, blob: result.blob, report: result.report, fixes: planned.edits };
}

export function transformWeightArchive(ctx, edits, matrix) {
  return ctx.nd.withTemporaryArrays(() => {
    const input = ctx.kernels.geometry_weight_positions({ edits }, { nd: true });
    if (!input) return null;
    const positions = transformPositionRows(ctx.nd, input.positions, matrix);
    return ctx.kernels.geometry_weight_positions({ edits, positions }).blob;
  });
}
