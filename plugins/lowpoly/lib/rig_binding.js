const f32 = Math.fround;

function applyJointPositions(names, original, overrides) {
  if (names.length !== original.length) throw new ActionError("Joint names and positions must have the same length.");
  if (overrides == null) return { positions: original, changed: false };
  let positions;
  if (Array.isArray(overrides)) {
    if (overrides.length !== names.length) {
      throw new ActionError(`Expected finite (${names.length}, 3) joint_positions, got length ${overrides.length}.`);
    }
    positions = overrides.map((row, i) => {
      if (!Array.isArray(row) || row.length !== 3) throw new ActionError(`Invalid finite (N, 3) joint_positions at row ${i}.`);
      if (!row.every(Number.isFinite)) throw new ActionError(`Non-finite coordinate in joint_positions at row ${i}.`);
      return row.map(f32);
    });
  } else if (typeof overrides === "object") {
    positions = original.slice();
    const index = new Map(names.map((name, i) => [name, i]));
    for (const [name, xyz] of Object.entries(overrides)) {
      const i = index.get(name) ?? index.get("mixamorig:" + name);
      if (i === undefined) throw new ActionError(`Unknown joint override bone name: '${name}'`);
      if (!Array.isArray(xyz) || xyz.length !== 3 || !xyz.every(Number.isFinite)) {
        throw new ActionError(`Invalid finite 3D coordinates for joint '${name}'`);
      }
      positions[i] = xyz.map(f32);
    }
  } else {
    throw new ActionError("Invalid joint_positions: expected list of [x,y,z] or bone map.");
  }
  const changed = positions.some((row, i) => row.some((v, j) => Math.abs(f32(v - original[i][j])) > f32(1e-4)));
  return { positions, changed };
}

export function makeRigScaffold(ctx, mesh, skeleton, preset, overrides, seedWiggle) {
  const { kernels, nd } = ctx;
  const { bones, parents, joint_positions } = kernels.mesh_rig_read({ mesh: skeleton, weights: false });
  const { positions, changed } = applyJointPositions(bones, joint_positions, overrides);
  const { vertex_count } = kernels.geometry_scene_arrays({ mesh, count_only: true });
  const { blob } = nd.withTemporaryArrays(() => {
    const indices = nd.zeros([vertex_count, 4], "uint16");
    const weights = nd.zeros([vertex_count, 4], "float32");
    weights.set(":,0", 1);
    return kernels.geometry_bind_skeleton({
      mesh, bones, parents, joint_positions: positions, indices: indices.toBlob(), weights: weights.toBlob(),
      preset, include_test_anims: false, selected_clips: [], imported: [], joint_overrides: null,
      auto_seed_wiggle: seedWiggle,
    });
  });
  return { blob, joint_positions: positions, changed };
}

export function assembleRigBinding(ctx, mesh, skin, preset, options) {
  const { kernels } = ctx;
  const binding = kernels.geometry_read_binding({ mesh: skin });
  if (options.bones && options.bones.length !== binding.bones.length) {
    throw new ActionError(`The rig has ${binding.bones.length} joints, not ${options.bones.length}.`);
  }
  return kernels.geometry_bind_skeleton({
    ...binding, bones: options.bones ?? binding.bones, mesh, preset,
    include_test_anims: options.includeAnims, selected_clips: options.clips, imported: options.imported,
    joint_overrides: options.joints, auto_seed_wiggle: options.wiggle,
  });
}
