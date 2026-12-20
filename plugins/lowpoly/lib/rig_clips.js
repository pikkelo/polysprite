import { suggestPartNames } from "./part_names.js";
import { parseGlbJson, patchVariantMeta, withoutClips } from "./common.js";
import { actionError } from "../shared-2d/common.js";
import { decodeClip, encodeClip, modelClip, propPresetClip } from "./clip_archive.js";
import { choices, readPartsDocument } from "./parts_metadata.js";
import { animationFiles, clipRecords, dropClipRecord, LOW_POLY_FILES, partsContext, readFirst, rigVariant, setClipRecord,
  variantArgs as args } from "./rig_files.js";
import { ANIM_LIBRARY, CLIP_IDS } from "./rig_anims.js";

const PLAY = ["loop", "once", "idle"];
const DEFAULT_SETTINGS = { play: "loop", in_place: false, export: true };
const PRESET_ROLES = {
  drive: ["wheel", "Which parts are the wheels?"],
  turret_sweep: ["turret", "Which part is the turret?"],
  fire: ["barrel", "Which part is the barrel?"],
  open_close: ["lid", "Which part is the lid or door?"],
  spin: ["rotor", "Which part spins?"],
  wave: ["antenna", "Which part sways?"],
};

function clipId(name) {
  return (name.trim().replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").toLowerCase() || "clip").slice(0, 48);
}

function object(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function partsRecord(ctx, files, variant, rigged) {
  if (!files.exists("parts.json")) return null;
  const doc = readPartsDocument(ctx, files.readBlob("parts.json"));
  if (!doc) return null;
  const mesh = rigged ?? readFirst(files, ["textured_mesh.glb", ...LOW_POLY_FILES]);
  let suggested = {};
  if (mesh) {
    try {
      suggested = suggestPartNames(ctx, partsContext(ctx, mesh), doc);
    } catch {
      // A parts document can still be read when there is no usable source mesh.
    }
  }
  const names = new Map(doc.parts.map(part => [part.id, part.name]));
  const parts = doc.parts.map(part => ({
    id: part.id,
    name: part.name || part.id,
    suggested_name: suggested[part.id] ?? null,
    joint: part.name || part.id,
    parent: names.get(part.parent) ?? null,
    rigid: true,
    role: part.role || "rigid",
    pivot: part.pivot ?? [0, 0, 0],
    axis: part.axis ?? [0, 1, 0],
    limits: part.limits ?? [-45, 45],
    chain: part.chain || 1,
  }));
  const joints = parts.map(({ joint, rigid, ...part }) => ({
    ...part, rotation: [0, 0, 0, 1], source: "part",
  }));
  return { version: 2, variant, kind: "parts", skeleton: "parts_only", joints, parts };
}

export function readUnifiedRig(ctx, variant) {
  const { id, files, meta, info } = rigVariant(ctx, variant);
  if (files.exists("rig.json")) {
    try {
      const record = files.readJson("rig.json");
      if (object(record) && record.joints != null) return record;
    } catch {
      // Reconstruct the record from the underlying rig if the saved record is unreadable.
    }
  }
  const rigged = readFirst(files, ["rigged_mesh.glb"]);
  const parts = partsRecord(ctx, files, id, rigged);
  if (parts) return parts;
  let joints = [];
  if (rigged) {
    try {
      const binding = ctx.kernels.mesh_rig_read({ mesh: rigged, weights: false });
      const names = binding.bones.map(name => name.replace(/^mixamorig:/, ""));
      joints = names.map((name, i) => ({
        id: `j_${i}`, name, parent: names[binding.parents[i]] ?? null,
        pivot: binding.joint_positions[i] ?? [0, 0, 0],
        rotation: [0, 0, 0, 1], axis: [0, 1, 0], source: "auto", role: "still",
        limits: [-180, 180], chain: 1,
      }));
    } catch {
      // Imported static meshes have no binding to report.
    }
  }
  const mode = meta.rig_mode || "mixamo_22";
  const preset = info.preset || mode;
  const kind = preset === "free" ? "free" : preset === "parts_only" ? "parts" : "humanoid";
  const skeleton = mode === "base" ? "base" : kind === "parts" ? "parts_only" : kind;
  return {
    version: 2, variant: id, kind, skeleton,
    skeleton_source: meta.skeleton_source ?? null, weight_method: meta.weight_method ?? null,
    joints, parts: [],
  };
}

function storedClips(ctx, files) {
  const clips = [];
  for (const { id, data } of animationFiles(files)) {
    try {
      clips.push(decodeClip(ctx, id, data));
    } catch {
      // An unreadable clip should not hide the other clips.
    }
  }
  return clips;
}

function settingsOf(records, id) {
  return { ...DEFAULT_SETTINGS, ...records[id] };
}

function withSettings(motion, records) {
  const settings = settingsOf(records, motion.id);
  return { ...motion, animation: motion.name, ...settings, loop: settings.play === "loop" };
}

/** The settings in `input`; the ones it leaves out stay as they are in `current`. */
function readSettings(input, current = DEFAULT_SETTINGS) {
  const { loop, stepped_fps = current.stepped_fps } = input;
  const play = input.play ?? (loop == null ? current.play : loop ? "loop" : "once");
  if (!PLAY.includes(play)) throw actionError("play must be one of ('loop', 'once', 'idle').");
  const stepped = stepped_fps == null ? null : Math.trunc(Number(stepped_fps));
  if (stepped !== null && !(stepped >= 1 && stepped <= 60)) {
    throw actionError("stepped_fps must be an integer between 1 and 60, or null.");
  }
  const name = input.name || current.name;
  return {
    play, in_place: Boolean(input.in_place ?? current.in_place), export: Boolean(input.export ?? current.export),
    ...(stepped !== null && { stepped_fps: stepped }), ...(name && { name }),
  };
}

function summary(clip) {
  const builtIn = clip.name === clip.animation && ANIM_LIBRARY.find(({ id }) => id === clip.animation);
  return {
    id: clip.id, name: clip.name, label: builtIn ? builtIn.label : clip.name, animation: clip.animation, fps: clip.fps ?? 30, stepped_fps: clip.stepped_fps ?? null,
    play: clip.play, loop: clip.loop, in_place: clip.in_place, export: clip.export, source: clip.source ?? "preset",
    duration: clip.duration ?? 0, meta: object(clip.meta) ? clip.meta : {},
  };
}

/** `base`, or `base` with the first number that is not in `taken`. */
function free(base, taken, gap = " ", length = Infinity) {
  let value = base;
  for (let i = 2; taken.has(value); i++) value = base.slice(0, length - `${gap}${i}`.length) + gap + i;
  return value;
}

const freeId = (name, taken) => free(clipId(name), new Set(taken), "_", 48);

function riggedModel(ctx, files) {
  const mesh = readFirst(files, ["rigged_mesh.glb"]);
  return mesh && new Uint8Array(ctx.blobs.read(mesh));
}

function animationNames(glb) {
  return (parseGlbJson(glb)?.animations ?? []).map(anim => anim.name);
}

/** Every clip with its settings, each under its own id and name: the stored ones with their tracks, then the ones
 *  that are only in the model `glb`. `animation` is what the model calls the clip. Those the user deleted from the
 *  model are marked `deleted`. */
function everyClip(ctx, { files, info }, glb = riggedModel(ctx, files)) {
  const records = clipRecords(files);
  const clips = storedClips(ctx, files);
  for (const name of new Set(glb ? animationNames(glb) : info.animations ?? [])) {
    // A model tells its animations apart by name alone, so a stored clip with that name is the same clip.
    if (!name || clips.some(clip => clip.name === name)) continue;
    const id = freeId(name, clips.map(clip => clip.id));
    clips.push({ id, name, meta: { core: { preset: id } } });
  }
  const names = new Set();
  return clips.map(clip => {
    const named = withSettings(clip, records);
    if (named.deleted) return named;
    named.name = free(named.name, names); // a clip that came later, such as an import, can bring a name already in use
    names.add(named.name);
    return named;
  });
}

function allClips(ctx, variant, glb) {
  return everyClip(ctx, variant, glb).filter(clip => !clip.deleted);
}

/** A free rig's joints can be anything, so the built-in and imported motions don't fit it. */
const takesClips = ({ files, preset }) => preset !== "free" && files.exists("rigged_mesh.glb");

/** The built-in clips `clips.preset` can add: those the rig doesn't have yet. */
function missingPresets(variant, clips) {
  if (!takesClips(variant)) return [];
  const { preset } = variant;
  const there = new Set(clips.map(clip => clip.animation));
  const library = preset === "prop_parts" ? choices.clip_library : ANIM_LIBRARY;
  return library.filter(({ id, names = [id] }) => names.some(name => !there.has(name))).map(({ id, label }) => ({ id, label }));
}

export function listUnifiedClips(ctx, variant) {
  return allClips(ctx, rigVariant(ctx, variant)).map(summary);
}

function missingClip(id) {
  return actionError(`Clip '${id}' not found.`, "not_found");
}

function withTracks(clip, glb) {
  return clip.joints ? clip : { ...modelClip(clip.id, glb, clip.animation), ...clip };
}

function getClip(ctx, variant, requested) {
  const glb = riggedModel(ctx, variant.files);
  const clip = allClips(ctx, variant, glb).find(({ id }) => id === clipId(requested));
  if (!clip || !(clip.joints || glb)) throw missingClip(requested);
  return withTracks(clip, glb);
}

function skeletonPresetClip(ctx, files, requested) {
  const id = CLIP_IDS.find(name => name.toLowerCase() === requested);
  const mesh = readFirst(files, ["rigged_mesh.glb"]);
  if (!id || !mesh) throw missingClip(requested);
  const { joint_positions: joints } = ctx.kernels.mesh_rig_read({ mesh, weights: false });
  return ctx.kernels.skeleton_preset_tracks({ id, joints, origin: joints[0] ?? [0, 0.9, 0] }).clip;
}

function requireStored(files, requested) {
  if (!files.exists(`anims/${clipId(requested)}.npz`)) throw missingClip(requested);
}

function validateClip(clip, id) {
  if (!object(clip)) throw actionError("Clip must be an object.");
  const name = String(clip.name || id || "Clip").trim();
  if (!name) throw actionError("Clip name cannot be empty.");
  const space = clip.space || "local_delta";
  if (!["local_delta", "local_abs"].includes(space)) throw actionError("Clip space must be 'local_delta' or 'local_abs'.");
  const fps = Number(clip.fps || 30);
  if (!(fps >= 1 && fps <= 120)) throw actionError("Clip fps must be between 1 and 120.");
  const joints = clip.joints || {};
  const root = clip.root ?? null;
  if (!object(joints)) throw actionError("clip.joints must be an object.");
  if (!Object.keys(joints).length && !root) throw actionError("Clip must contain at least one joint track or root track.");
  const meta = clip.meta ?? {};
  if (!object(meta)) throw actionError("clip.meta must be an object.");
  return {
    id, name, space, fps, source: String(clip.source || "plugin"), joints, root, meta,
  };
}

function syncAnimations(ctx, variant) {
  if (!object(variant.meta.rig_info)) return;
  const animations = allClips(ctx, variant).map(clip => clip.animation);
  patchVariantMeta(ctx, variant.id, { rig_info: { ...variant.info, animations } });
}

function saveClip(ctx, variant, input, requested = null, owner = null) {
  const { files } = variant;
  if (!object(input)) throw actionError("Clip must be an object.");
  const every = everyClip(ctx, variant);
  const clips = every.filter(clip => !clip.deleted);
  const replacing = requested !== null;
  const id = replacing ? clipId(requested) : freeId(String(input.name || "clip"),
    [...every.map(clip => clip.id), ...files.list("anims").map(file => file.replace(/^anims\/|\.npz$/g, ""))]);
  const previous = clips.find(clip => clip.id === id);
  const others = clips.filter(clip => clip !== previous);
  const name = String(input.name ?? "").trim();
  const animation = previous?.animation ?? free(name, new Set(others.map(clip => clip.animation)));
  const clip = validateClip({ ...input, name: animation }, id);
  const settings = readSettings({ ...input, name: free(name, new Set(others.map(other => other.name))) },
    settingsOf(clipRecords(files), replacing ? id : null));
  if (owner) {
    const incoming = clip.meta;
    clip.meta = { ...previous?.meta };
    if (Object.hasOwn(incoming, owner)) clip.meta[owner] = incoming[owner];
    else if (Object.keys(incoming).length) clip.meta[owner] = incoming;
    clip.source = "plugin";
  }
  files.writeBlob(`anims/${id}.npz`, encodeClip(ctx, clip));
  setClipRecord(files, id, settings);
  syncAnimations(ctx, variant);
  return { clip: getClip(ctx, variant, id) };
}

function addPreset(ctx, variant, clip) {
  const there = everyClip(ctx, variant).find(({ animation }) => animation === clip.name);
  if (!there) return saveClip(ctx, variant, clip);
  if (there.deleted) {
    dropClipRecord(variant.files, there.id);
    syncAnimations(ctx, variant);
  }
  return { clip: getClip(ctx, variant, there.id) };
}

function saveSettings(ctx, variant, requested, input) {
  const { files } = variant;
  const { id } = getClip(ctx, variant, requested);
  setClipRecord(files, id, readSettings(input, settingsOf(clipRecords(files), id)));
  return { clip: getClip(ctx, variant, id) };
}

/** {blob, clips}: `mesh` with the clips ticked for export, each under its name and with its settings, and their
 *  names. With `animations` false it has none. */
export function exportClips(ctx, variant, mesh, animations = true) {
  const glb = new Uint8Array(ctx.blobs.read(mesh));
  if (!animations) return { blob: ctx.blobs.create(withoutClips(glb)), clips: [] };
  const v = rigVariant(ctx, variant);
  const records = clipRecords(v.files);
  const clips = allClips(ctx, v, glb).filter(clip => clip.export);
  const asBaked = clip => !clip.joints && !records[clip.id] && clip.name === clip.animation;
  const kept = clips.filter(asBaked).map(clip => clip.name);
  const changed = clips.filter(clip => !asBaked(clip)).map(clip => withTracks(clip, glb));
  const base = kept.length < animationNames(glb).length
    ? ctx.blobs.create(withoutClips(glb, name => !kept.includes(name))) : mesh;
  return {
    blob: changed.length ? ctx.kernels.mesh_anim_embed({ mesh: base, clips: changed, replace: false }).blob : base,
    clips: [...kept, ...changed.map(clip => clip.name)],
  };
}

export function renameClipJoints(ctx, variant, renames) {
  const { files } = rigVariant(ctx, variant);
  for (const clip of storedClips(ctx, files)) {
    const tracks = Object.entries(clip.joints ?? {});
    if (!tracks.some(([name]) => renames[name] && renames[name] !== name)) continue;
    clip.joints = Object.fromEntries(tracks.map(([name, track]) => [renames[name] || name, track]));
    const blob = encodeClip(ctx, clip);
    files.writeBlob(`anims/${clip.id}.npz`, blob);
  }
}

export function buildClipActions() {
  const read = { effect: "read", group: "clips", pluginPerm: "library" };
  const edit = { effect: "project", undo: "snapshot", group: "clips", pluginPerm: "projects" };
  const clip_id = { type: "string" };
  const clip = { type: "object" };
  return {
    "rig.read": {
      doc: "Read the unified skeleton or parts rig with named joints and pivots.",
      ...read, title: "Read the rig", http: "GET /rig/unified", args: args({}),
      run: (ctx, args) => readUnifiedRig(ctx, args.variant),
    },
    "clips.list": {
      doc: "List stored and baked clips with their playback settings and metadata, the built-in clips that clips.preset can add (presets), and whether the rig takes built-in and imported clips (can_add).",
      ...read, title: "List animation clips", http: "GET /clips", args: args({}),
      run(ctx, args) {
        const variant = rigVariant(ctx, args.variant);
        const clips = listUnifiedClips(ctx, args.variant);
        return { clips, presets: missingPresets(variant, clips), can_add: takesClips(variant) };
      },
    },
    "clips.get": {
      doc: "Read one clip with its sampled joint tracks, playback settings and metadata.",
      ...read, title: "Get an animation clip", http: "GET /clips/{clip_id}", args: args({ clip_id }, ["clip_id"]),
      run: (ctx, args) => getClip(ctx, rigVariant(ctx, args.variant), args.clip_id),
    },
    "clips.add": {
      doc: "Save a new clip to the variant.",
      ...edit, title: "Add a clip", http: "POST /clips", args: args({ clip }, ["clip"]),
      run: (ctx, args) => saveClip(ctx, rigVariant(ctx, args.variant), args.clip, null, ctx.callerPlugin),
    },
    "clips.replace": {
      doc: "Replace the tracks of a stored clip. Its name and the settings the new clip leaves out stay.",
      ...edit, title: "Update a clip", http: "PUT /clips/{clip_id}", args: args({ clip_id, clip }, ["clip_id", "clip"]),
      run(ctx, args) {
        const v = rigVariant(ctx, args.variant);
        if (!ctx.callerPlugin) requireStored(v.files, args.clip_id);
        return saveClip(ctx, v, args.clip, args.clip_id, ctx.callerPlugin);
      },
    },
    "clips.rename": {
      doc: "Change the name a clip goes by, also in the exported model.",
      ...edit, title: "Rename a clip", http: "POST /clips/{clip_id}/rename",
      args: args({ clip_id, name: { type: "string" } }, ["clip_id", "name"]),
      run(ctx, args) {
        const name = args.name.trim();
        if (!name) throw actionError("New clip name cannot be empty.");
        const v = rigVariant(ctx, args.variant);
        const { id } = getClip(ctx, v, args.clip_id);
        const others = allClips(ctx, v).filter(clip => clip.id !== id);
        return saveSettings(ctx, v, id, { name: free(name, new Set(others.map(clip => clip.name))) });
      },
    },
    "clips.duplicate": {
      doc: "Save an independent copy of the clip.",
      ...edit, title: "Duplicate a clip", http: "POST /clips/{clip_id}/duplicate", args: args({ clip_id }, ["clip_id"]),
      run(ctx, args) {
        const v = rigVariant(ctx, args.variant);
        const old = getClip(ctx, v, args.clip_id);
        return saveClip(ctx, v, { ...old, name: `${old.name} copy` });
      },
    },
    "clips.delete": {
      doc: "Remove a clip from the variant, also one that is baked into the model.",
      ...edit, title: "Delete a clip", http: "DELETE /clips/{clip_id}", args: args({ clip_id }, ["clip_id"]),
      run(ctx, args) {
        const v = rigVariant(ctx, args.variant);
        const clip = allClips(ctx, v).find(({ id }) => id === clipId(args.clip_id));
        if (!clip) throw missingClip(args.clip_id);
        if (clip.joints) v.files.remove(`anims/${clip.id}.npz`);
        dropClipRecord(v.files, clip.id);
        const baked = everyClip(ctx, v).find(({ animation }) => animation === clip.animation);
        if (baked) setClipRecord(v.files, baked.id, { deleted: true });
        syncAnimations(ctx, v);
        return { clips: listUnifiedClips(ctx, v.id) };
      },
    },
    "clips.settings": {
      doc: "Set the playback mode, stepped frame rate, in-place motion or whether the clip is exported; its own motion stays as it is.",
      ...edit, title: "Change a clip's settings", http: "POST /clips/{clip_id}/settings",
      args: args({ clip_id, play: { type: "string" }, stepped_fps: { type: "integer" },
        clear_stepped_fps: { type: "boolean" }, in_place: { type: "boolean" }, export: { type: "boolean" } }, ["clip_id"]),
      run(ctx, { variant, clip_id, clear_stepped_fps, ...settings }) {
        if (clear_stepped_fps) settings.stepped_fps = null;
        return saveSettings(ctx, rigVariant(ctx, variant), clip_id, settings);
      },
    },
    "clips.preset": {
      doc: "Add a built-in clip or ask for the part role it needs. A clip that is already there is returned as it is.",
      ...edit, title: "Add a preset clip", http: "POST /clips/preset",
      args: args({ preset_id: { type: "string" } }, ["preset_id"]),
      run(ctx, args) {
        const v = rigVariant(ctx, args.variant);
        const id = args.preset_id.trim().toLowerCase();
        const rig = readUnifiedRig(ctx, v.id);
        if (rig.kind !== "parts") return addPreset(ctx, v, skeletonPresetClip(ctx, v.files, id));
        const needed = Object.hasOwn(PRESET_ROLES, id) ? PRESET_ROLES[id] : null;
        if (needed && !rig.joints.some(joint => joint.role === needed[0])) {
          return { needs_role: needed[0], prompt: needed[1], preset_id: id };
        }
        const data = readFirst(v.files, ["parts.json"]);
        const mesh = readFirst(v.files, ["rigged_mesh.glb", "textured_mesh.glb", ...LOW_POLY_FILES]);
        if (!data || !mesh) throw actionError("Find Parts first before adding a prop preset clip.");
        const doc = readPartsDocument(ctx, data);
        return addPreset(ctx, v, propPresetClip(ctx, partsContext(ctx, mesh), doc, id));
      },
    },
  };
}
