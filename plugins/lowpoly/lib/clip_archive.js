import { glbParts } from "./common.js";

const tracks = [
  ["r", "rot_joints", "rot_quats", [0, 0, 0, 1]],
  ["t", "trans_joints", "trans_vecs", [0, 0, 0]],
  ["s", "scale_joints", "scale_vecs", [1, 1, 1]],
];
const importedJoints = [
  "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
  "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
  "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
];
const fr = Math.fround;
const record = value => value && typeof value === "object" && !Array.isArray(value);
const string = (value, fallback) => typeof value === "string" ? value : fallback;
const validFps = fps => Number.isFinite(fps) && fps > 0 ? fps : 30;

function orderedNames(joints) {
  return Object.keys(joints).sort((a, b) => {
    const left = Array.from(a, c => c.codePointAt(0)), right = Array.from(b, c => c.codePointAt(0));
    const end = Math.min(left.length, right.length);
    for (let i = 0; i < end; i++) {
      if (left[i] !== right[i]) return left[i] - right[i];
    }
    return left.length - right.length;
  });
}

function frameCount({ root, joints }) {
  if (root?.length) return root.length;
  for (const name of orderedNames(joints)) {
    const { r, t, s } = joints[name];
    const count = r?.length || t?.length || s?.length;
    if (count) return count;
  }
  return 0;
}

function duration(clip) {
  const count = frameCount(clip);
  return count > 1 ? fr(Math.round(fr(fr(fr(count - 1) / validFps(clip.fps)) * 100)) / 100) : 0;
}

export function propPresetClip(ctx, params, doc, id) {
  const sampled = ctx.kernels.geometry_component_motion_tracks({ ...params, doc, preset: id });
  const clip = {
    ...sampled, id, space: "local_delta", source: "preset", meta: { core: { preset: id } },
  };
  return { ...clip, duration: duration(clip) };
}

/** The animation the model calls `name`, as a clip. */
export function modelClip(id, glb, name) {
  const { doc, tail } = glbParts(glb);
  const animation = doc.animations.find(anim => anim.name === name);
  const read = index => {
    const { bufferView, byteOffset = 0, count, type } = doc.accessors[index];
    const start = tail.byteOffset + 8 + (doc.bufferViews[bufferView].byteOffset ?? 0) + byteOffset;
    const width = { SCALAR: 1, VEC3: 3, VEC4: 4 }[type];
    return readRows(new Float32Array(tail.buffer.slice(start, start + count * width * 4)), 0, count, width);
  };
  const skin = doc.skins?.[0];
  const rootNode = skin?.skeleton ?? skin?.joints[0];
  const joints = Object.create(null);
  let times, root;
  for (const { sampler, target } of animation.channels) {
    const { input, output } = animation.samplers[sampler];
    const { name, rotation = [0, 0, 0, 1], translation = [0, 0, 0], scale = [1, 1, 1] } = doc.nodes[target.node];
    times ??= read(input); // one clock for the whole clip: the rig kernels bake every track on the same frames
    const rows = read(output);
    const joint = name.replace(/^mixamorig:/, "");
    if (target.path === "translation") {
      const t = rows.map(row => row.map((value, i) => value - translation[i]));
      if (target.node === rootNode) root = t;
      else (joints[joint] ??= { r: [] }).t = t;
    } else if (target.path === "rotation") {
      const [x, y, z, w] = rotation;
      (joints[joint] ??= {}).r = rows.map(([a, b, c, d]) => [
        w * a - x * d - y * c + z * b, w * b + x * c - y * d - z * a,
        w * c - x * b + y * a - z * d, w * d + x * a + y * b + z * c,
      ]);
    } else {
      (joints[joint] ??= { r: [] }).s = rows.map(row => row.map((value, i) => value / scale[i]));
    }
  }
  const clip = {
    id, name: animation.name, space: "local_delta", fps: (times.length - 1) / (times.at(-1)[0] - times[0][0]),
    source: "preset", joints, meta: { core: { preset: id } },
  };
  if (root) clip.root = root;
  return { ...clip, duration: duration(clip) };
}

export function encodeClip(ctx, clip) {
  const { nd } = ctx;
  return nd.withTemporaryArrays(() => {
    if (typeof clip.name !== "string") throw new ActionError("clip: missing field `name`");
    const joints = clip.joints ?? {};
    const frames = frameCount({ ...clip, joints });
    if (frames < 2) throw new ActionError("Clip must have at least 2 frames.");
    const names = orderedNames(joints);
    const columns = Object.fromEntries(tracks.map(([field, key]) => [key, names.filter(name => joints[name][field]?.length)]));
    const hasRoot = Boolean(clip.root?.length >= frames);
    const header = {
      format: 2, space: clip.space || "local_delta", name: clip.name, fps: validFps(fr(clip.fps)),
      source: clip.source ?? "preset", frames, ...columns, has_root: hasRoot, meta: record(clip.meta) ? clip.meta : {},
    };
    const arrays = {};
    for (const [field, key, member, fill] of tracks) {
      const selected = columns[key];
      if (!selected.length) continue;
      const width = fill.length;
      const flat = new Float32Array(selected.length * frames * width);
      selected.forEach((name, row) => {
        const track = joints[name][field];
        for (let f = 0; f < frames; f++) {
          flat.set(track[f] ?? fill, (row * frames + f) * width);
        }
      });
      arrays[member] = nd.frombuffer(flat, "float32", [selected.length, frames, width]);
    }
    if (hasRoot) arrays.root = nd.array(clip.root.slice(0, frames), "float32");
    return nd.savezCompressed(arrays, { json: { "clip.json": header }, json_floats: { "clip.json": ["fps"] } });
  });
}

function readRows(flat, start, frames, width) {
  const rows = [];
  if (ArrayBuffer.isView(flat)) {
    const end = Math.min(start + frames * width, flat.length);
    for (let i = start; i + width <= end; i += width) rows.push(Array.from(flat.subarray(i, i + width)));
    return rows;
  }
  const batch = 65536;
  for (let i = 0; i < frames && start + i * width < flat.size; i += batch) {
    const first = start + i * width;
    const end = Math.min(start + (i + batch) * width, start + frames * width, flat.size);
    rows.push(...readRows(flat.get(`${first}:${end}`).toTyped(), 0, batch, width));
  }
  return rows;
}

const exportSmall = array => array.size <= 4 * 1024 * 1024 ? array.toTyped() : array;

const modernFloats = ["rot_quats", "trans_vecs", "scale_vecs", "root", "times"];
const importedFloats = ["times", "rot_quats", "hips_offset"];

export function decodeClip(ctx, id, data) {
  const { nd } = ctx;
  return nd.withTemporaryArrays(() => {
    const entries = nd.load(data, {
      json: ["clip.json"], only: modernFloats, convert: Object.fromEntries(modernFloats.map(name => [name, "float32"])),
      flatten: Object.fromEntries(modernFloats.map(name => [name, true])),
    });
    const h = entries["clip.json"];
    if (!Object.hasOwn(entries, "clip.json")) return decodeImported(nd, id, data);
    const frames = Number.isSafeInteger(h?.frames) && h.frames >= 0 ? h.frames : entries.times?.size ?? 0;
    const joints = Object.create(null);
    for (const [field, key, member, fill] of tracks) {
      if (!Array.isArray(h?.[key]) || !entries[member]) continue;
      const width = fill.length;
      const values = exportSmall(entries[member]);
      h[key].forEach((name, row) => {
        if (typeof name !== "string") return;
        joints[name] ??= { r: [] };
        joints[name][field] = readRows(values, row * frames * width, frames, width);
      });
    }
    const clip = {
      id, name: string(h?.name, id), space: string(h?.space, "local_delta"),
      fps: fr(typeof h?.fps === "number" ? h.fps : 30), source: string(h?.source, "preset"), joints,
      meta: record(h?.meta) ? h.meta : {},
    };
    if (entries.root) {
      const root = readRows(entries.root, 0, frames, 3);
      if (root.length === frames) clip.root = root;
    }
    clip.duration = duration(clip);
    return clip;
  });
}

// The layout the retarget kernel writes for imported motion files: rotations only, by humanoid joint number.
function decodeImported(nd, id, data) {
  const { times, rot_quats, hips_offset, rot_indices, name } = nd.load(data, {
    only: [...importedFloats, "rot_indices", "name"],
    convert: { times: "float32", rot_quats: "float32", hips_offset: "float32", rot_indices: "indices", name: "string" },
    flatten: Object.fromEntries(importedFloats.map(name => [name, true])),
  });
  if (!times || !rot_quats || !hips_offset || !rot_indices || name === undefined) {
    throw new ActionError("Unreadable clip .npz archive.");
  }
  const frames = times.size;
  const joints = Object.create(null);
  const rotations = exportSmall(rot_quats);
  rot_indices.forEach((index, row) => {
    const joint = importedJoints[index];
    if (joint === undefined) return;
    const r = readRows(rotations, row * frames * 4, frames, 4);
    if (r.length === frames) joints[joint] = { r };
  });
  const dt = frames > 1 ? fr(fr(times.get(frames - 1).item() - times.get(0).item()) / fr(frames - 1)) : 0;
  const fps = dt > fr(1e-4) ? Math.round(fr(1 / dt)) : 30;
  const clip = { id, name, space: "local_delta", fps, source: "import", joints, meta: {} };
  if (Math.floor(hips_offset.size / 3) === frames) clip.root = readRows(hips_offset, 0, frames, 3);
  clip.duration = duration(clip);
  return clip;
}
