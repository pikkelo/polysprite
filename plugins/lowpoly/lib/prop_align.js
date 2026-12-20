import { transformMeshLayers } from "./mesh.js";
import { patchVariantMeta, readProjectData } from "./common.js";
import { actionError } from "../shared-2d/common.js";
import { PROP_SIZE_PRESETS } from "./prop_presets.js";
import { loadParts, saveParts } from "./prop_parts.js";
import { transformParts } from "./part_transform.js";
import { FIXES_FILE, propVariant, variantArgs } from "./rig_files.js";
import { transformWeightArchive } from "./weight_archive.js";

const DIMS = ["width", "height", "length"];
const MESH_FILES = ["hp_mesh.glb", "base_mesh.glb", "uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb"];
const IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];

function wrap(value, period) {
  return ((value % period) + period) % period;
}

function multiply(a, b) {
  return a.map(row => row.map((_, col) => row.reduce((sum, entry, index) => sum + entry * b[index][col], 0)));
}

function sizeOptions(args) {
  let { size_dim: dim, size_m: size } = args;
  if (args.preset) {
    const preset = PROP_SIZE_PRESETS.find(p => p.id === args.preset);
    if (!preset) {
      throw actionError(`No size preset '${args.preset}'. The presets are ${PROP_SIZE_PRESETS.map(p => p.id).join(", ")}.`,
        "bad_request", { field: "preset" });
    }
    dim ||= preset.size_dim;
    size ??= preset.size_m;
  }
  if (dim != null && !DIMS.includes(dim)) throw actionError("Size dimension must be one of length, width, height.", "bad_request", { field: "size_dim" });
  if (size != null && !(size >= 0.001 && size <= 1000)) throw actionError("Size must be between 0.001 and 1000 m.", "bad_request", { field: "size_m" });
  return { dim, size };
}

function moveMeshSpaceFiles(ctx, files, matrix) {
  const doc = loadParts(ctx, files);
  if (doc) saveParts(ctx, files, transformParts(doc, matrix));
  if (files.exists(FIXES_FILE)) {
    const fixes = files.readBlob(FIXES_FILE);
    const blob = transformWeightArchive(ctx, fixes, matrix);
    if (blob) files.writeBlob(FIXES_FILE, blob);
  }

}

function align(ctx, args) {
  if (ctx.project.info()?.kind !== "prop") throw actionError("Front & Size is for prop projects.");
  const rig = propVariant(ctx, args.variant);
  const { files } = rig;
  const { dim, size } = sizeOptions(args);
  const present = MESH_FILES.filter(file => files.exists(file));
  if (!present.length) throw actionError("No mesh on this variant to align yet.", "bad_request",
    { fix: { tool: "generate_mesh", args: {}, needs_user_ok: true } });
  const quarter = wrap(args.rotate_quarter ?? 0, 4);
  const flip = Boolean(args.flip);
  const prop = { ...readProjectData(ctx).prop };
  const sizeDim = dim ?? prop.size_dim ?? "height";
  const target = size ?? prop.size_m ?? 1;
  const resize = dim != null || size != null;
  const mesh = files.readBlob(present[0]);
  if (ctx.kernels.mesh_info({ mesh }).vertices === 0) throw actionError("Reference mesh is empty.");
  const fit = ctx.kernels.mesh_align_object({
    mesh, size_dim: sizeDim, target_size: null, quarter_turns: quarter, flip,
    auto_forward: false, long_axis: "x", tip_forward: false,
  });
  const extents = DIMS.map(name => Math.max(fit.info.dims_m[name], 1e-6));
  const index = DIMS.indexOf(sizeDim) < 0 ? 1 : DIMS.indexOf(sizeDim);
  const scale = resize ? target / extents[index] : 1;
  const delta = fit.matrix.map((row, i) => i < 3 ? row.map(value => value * scale) : row);
  const scaled = delta.flat();
  const moved = present.map(file => [
    file, ctx.kernels.mesh_transform({ mesh: files.readBlob(file), matrix: scaled }).blob,
  ]);
  for (const [file, blob] of moved) files.writeBlob(file, blob);
  moveMeshSpaceFiles(ctx, files, delta);
  transformMeshLayers(ctx, rig.id, scaled);
  if (files.exists("rigged_mesh.glb")) files.remove("rigged_mesh.glb");
  for (const file of files.list("icons")) files.remove(file);

  const prev = rig.meta.align_metrics?.prop ? rig.meta.align_metrics : {};
  const matrix = multiply(delta, prev.matrix ?? IDENTITY);
  const [width, height, length] = extents.map(value => value * scale);
  const determinant = matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
    - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
    + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]);
  prop.size_dim = sizeDim;
  prop.size_m = resize ? target : extents[index];
  const metrics = {
    prop: true, dims_m: { length, width, height }, size_dim: sizeDim, size_m: prop.size_m,
    extents: [width, height, length], matrix, translation: matrix.slice(0, 3).map(row => row[3]),
    scale_factor: Math.cbrt(Math.abs(determinant)), auto_yaw_deg: prev.auto_yaw_deg ?? 0,
    yaw_deg: wrap((prev.yaw_deg ?? 0) + 90 * quarter + (flip ? 180 : 0), 360),
    quarter_turns: wrap((prev.quarter_turns ?? 0) + quarter, 4), flip: Boolean(prev.flip) !== flip, last_delta: delta,
  };
  const active = ["textured_mesh.glb", "uv_mesh.glb", "base_mesh.glb", "hp_mesh.glb"].find(file => files.exists(file));
  const stats = active ? ctx.kernels.mesh_info({ mesh: files.readBlob(active) }) : null;
  ctx.project.setData({ prop });
  patchVariantMeta(ctx, rig.id, {
    align_metrics: metrics, rig_info: null, joint_overrides: null, icon_sizes: [],
    ...(stats && { mesh_stats: { vertices: stats.vertices, faces: stats.triangles } }),
  });
  return { variant: rig.id, align_metrics: metrics };
}

export function buildAlignActions() {
  return {
    "prop.align": {
      doc: "Turn, ground or resize the prop and move the associated parts.",
      effect: "project", undo: "snapshot", title: "Front & Size", group: "prop", kinds: ["prop"],
      http: "POST /props/align", pluginPerm: "projects",
      args: variantArgs({
        rotate_quarter: { type: "integer" }, flip: { type: "boolean" },
        size_dim: { type: "string" }, size_m: { type: "number" }, preset: { type: "string" },
      }),
      run: align,
    },
  };
}
