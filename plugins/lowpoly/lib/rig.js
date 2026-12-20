import { glbHasCutout, parseGlbJson, patchVariantMeta, randHex } from "./common.js";
import { actionError } from "../shared-2d/common.js";
import { buildClipActions, listUnifiedClips, readUnifiedRig } from "./rig_clips.js";
import { fingerprint, samePositions as sameMeshPositions } from "./rig_geometry.js";
import { withWeightFixes } from "./rig_fixes.js";
import { assembleRigBinding, makeRigScaffold } from "./rig_binding.js";
import { animationFiles, FIXES_FILE, LOW_POLY_FILES, meshUrl, readFirst, rigVariant, skeletonSignature, sourceMesh, variantArgs } from "./rig_files.js";
import { GODOT_WIGGLE, THREE_WIGGLE, UNITY_WIGGLE } from "./rig_shaders.js";
import { buildWeightActions } from "./rig_weights.js";
import { buildAnimActions, importAnimation, selectedClips } from "./rig_anims.js";
import { rebakeProp } from "./prop_parts.js";

export { listUnifiedClips, readUnifiedRig };

const PRESETS = ["base", "mixamo_22", "free"];
const BONES = [
  "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftShoulder", "LeftArm",
  "LeftForeArm", "LeftHand", "RightShoulder", "RightArm", "RightForeArm", "RightHand",
  "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
];
const schemas = {
  preset: { type: "string", enum: PRESETS },
  weight_method: { type: ["string", "null"], enum: ["transfer", "reskin", null] },
  selected_clips: { type: ["array", "null"], items: { type: "string" } },
};

function modelBinding(ctx, mesh, weights = false) {
  return ctx.kernels.mesh_rig_read({ mesh, weights });
}

function reprepare(ctx, mesh) {
  return ctx.kernels.mesh_rig_prepare({ mesh }).blob;
}

function assembleModel(ctx, mesh, skin, preset, options = {}) {
  const {
    includeAnims = false, clips = [], imported = [], joints = null, bones = null, wiggle = preset === "mixamo_22",
  } = options;
  return assembleRigBinding(ctx, mesh, skin, preset, { includeAnims, clips, imported, joints, bones, wiggle });
}

async function generateSkin(ctx, mesh, preset, skeleton = null) {
  const humanoid = preset === "mixamo_22";
  const response = await ctx.call("skintokens.rig", {
    mesh,
    skeleton: skeleton ?? null,
    humanoid,
    beam_width: 1,
  });
  if (ctx.cancelled() || response.interrupted) throw actionError("Rigging stopped.", "cancelled", { status: 409 });
  const raw = response.mesh;
  if (!raw) throw actionError("Rigging did not return a model.", "internal");
  const prepared = reprepare(ctx, raw);
  const incoming = fingerprint(ctx, prepared);
  const original = fingerprint(ctx, mesh);
  if (incoming.fingerprint !== original.fingerprint && incoming.positions !== original.positions
      && !sameMeshPositions(ctx, mesh, raw, 1e-6)) {
    throw actionError("Rigging changed the mesh vertex order. The previous rig was kept.");
  }
  if (humanoid && modelBinding(ctx, raw).bones.length !== BONES.length) {
    throw actionError("Humanoid rigging did not produce 22 joints.");
  }
  return assembleModel(ctx, mesh, raw, preset, { bones: humanoid ? BONES.map(name => "mixamorig:" + name) : null }).blob;
}

function baseRig(ctx, variant) {
  if (variant.id === "default") {
    throw actionError("The Default Outfit cannot use Base Rig on itself.", "bad_request", { field: "preset" });
  }
  if (!ctx.project.listVariants().includes("default")) {
    throw actionError("Rig the Default Outfit first before using Base Rig.", "bad_request", { field: "preset" });
  }
  const base = rigVariant(ctx, "default");
  const mesh = readFirst(base.files, ["rig_skin.glb", "rigged_mesh.glb"]);
  if (!mesh) throw actionError("Rig the Default Outfit first before using Base Rig.", "bad_request", { field: "preset" });
  const binding = modelBinding(ctx, mesh);
  let preset = base.info.preset;
  if (!["mixamo_22", "free"].includes(preset)) {
    preset = binding.bones.length === 22 && binding.bones.every(name => name.startsWith("mixamorig:")) ? "mixamo_22" : "free";
  }
  return { mesh, preset, signature: skeletonSignature(ctx, base.info.joint_positions ?? binding.joint_positions) };
}

async function baseSkin(ctx, variant, mesh, method, rigidLooseParts = true) {
  const base = baseRig(ctx, variant);
  let skin;
  if (method === "reskin") {
    const scaffold = makeRigScaffold(ctx, mesh, base.mesh, base.preset, null, false).blob;
    skin = await generateSkin(ctx, mesh, base.preset, scaffold);
  } else {
    skin = ctx.kernels.mesh_rig_transfer({
      mesh, base: base.mesh, rigid_loose_parts: rigidLooseParts, smooth_iters: 2,
      preset: base.preset, auto_seed_wiggle: base.preset === "mixamo_22",
    }).blob;
  }
  return { ...base, skin };
}

function samePositions(current, original, atol = 1e-5, rtol = 0) {
  return current.length === original.length && current.every((position, i) =>
    position.every((value, j) => Math.abs(value - original[i][j]) <= atol + rtol * Math.abs(original[i][j])));
}

function assemble(ctx, variant, mesh, skin, preset, { includeAnims, clips, base = skin, keepFixes = true, wiggle = true }) {
  const result = assembleModel(ctx, mesh, skin, preset, {
    includeAnims, clips, imported: animationFiles(variant.files), wiggle,
  });
  const original = modelBinding(ctx, base).joint_positions;
  const current = modelBinding(ctx, skin).joint_positions;
  result.info.auto_joint_positions = original;
  result.info.has_custom_joints = !samePositions(current, original);
  if (!keepFixes) return result;
  return withWeightFixes(ctx, result, readFirst(variant.files, [FIXES_FILE]));
}

function writeApplied(ctx, variant, result, extra = {}) {
  variant.files.writeBlob("rigged_mesh.glb", result.blob);
  patchVariantMeta(ctx, variant.id, { rig_info: result.info, ...extra });
  return { variant: variant.id, mesh_url: meshUrl(variant.id), rig_info: result.info };
}

function meshStats(ctx, mesh) {
  const doc = parseGlbJson(ctx.blobs.read(mesh));
  let vertices = 0;
  let faces = 0;
  for (const model of doc?.meshes ?? []) {
    for (const primitive of model.primitives ?? []) {
      vertices += doc.accessors?.[primitive.attributes?.POSITION]?.count ?? 0;
      faces += Math.floor((doc.accessors?.[primitive.indices]?.count ?? 0) / 3);
    }
  }
  return vertices || faces ? { vertices, faces } : null;
}

export async function rebake(ctx, vid, options = {}) {
  const variant = rigVariant(ctx, vid);
  const mesh = sourceMesh(ctx, variant.files);
  const clips = options.selectedClips == null ? variant.clips : selectedClips(options.selectedClips);
  const includeAnims = options.includeAnims ?? true;
  if (variant.preset === "prop_parts") {
    return rebakeProp(ctx, variant, mesh);
  }
  let skin = readFirst(variant.files, ["rig_skin.glb", "rigged_mesh.glb"]);
  if (!skin) throw actionError("Generate a rig first.");
  let base = readFirst(variant.files, ["rig_base.glb"]) ?? skin;
  const changed = fingerprint(ctx, reprepare(ctx, skin)).fingerprint !== fingerprint(ctx, mesh).fingerprint;
  const isBase = variant.preset === "base" || variant.meta.skeleton_source === "default";
  const method = variant.meta.weight_method || variant.info.weight_method || "transfer";
  if (changed && options.allowGpu === false && isBase && method === "reskin") {
    const rerig_pending = { preset: variant.preset, animations: includeAnims };
    patchVariantMeta(ctx, variant.id, { rerig_pending });
    return { variant: variant.id, mesh_url: null, rerigged: false, rerig_pending };
  }
  let signature = isBase ? variant.info.base_skeleton_sig : null;
  let preset = variant.preset;
  if (isBase && changed) {
    ({ skin, preset, signature } = await baseSkin(ctx, variant, mesh, method));
    base = skin;
  } else if (isBase && !["mixamo_22", "free"].includes(preset)) {
    preset = baseRig(ctx, variant).preset;
  } else if (changed && options.allowGpu === false) {
    skin = ctx.kernels.mesh_rig_transfer({
      mesh, base: skin, rigid_loose_parts: false, smooth_iters: 0,
      preset, auto_seed_wiggle: false,
    }).blob;
  } else if (changed) {
    const scaffold = makeRigScaffold(ctx, mesh, skin, preset, null, true).blob;
    skin = await generateSkin(ctx, mesh, preset, scaffold);
  }
  const result = assemble(ctx, variant, mesh, skin, preset, { includeAnims, clips, base, keepFixes: options.keepFixes ?? true });
  if (isBase) {
    result.info.skeleton_source = "default";
    result.info.weight_method = method;
    if (signature) result.info.base_skeleton_sig = signature;
  }
  if (changed) variant.files.writeBlob("rig_skin.glb", skin);
  return writeApplied(ctx, variant, result, { selected_clips: clips, rerig_pending: null });
}

function findCandidate(variant, id, message) {
  const candidate = variant.meta.rig_candidate;
  if (!candidate || candidate.id !== id) throw actionError(message, "stale", { status: 409 });
  return candidate;
}

async function preview(ctx, args) {
  const variant = rigVariant(ctx, args.variant);
  const preset = args.preset ?? "mixamo_22";
  const method = args.weight_method ?? "transfer";
  const clips = args.selected_clips == null ? variant.clips : selectedClips(args.selected_clips);
  const mesh = sourceMesh(ctx, variant.files);
  const base = preset === "base" ? await baseSkin(ctx, variant, mesh, method, args.rigid_loose_parts ?? true) : null;
  const skin = base?.skin ?? await generateSkin(ctx, mesh, preset);
  const effective = base?.preset ?? preset;
  const keepFixes = effective === "mixamo_22" && variant.info.preset === "mixamo_22";
  const result = assemble(ctx, variant, mesh, skin, effective, { includeAnims: args.include_test_anims ?? true, clips, keepFixes });
  if (base) {
    result.info.base_skeleton_sig = base.signature;
    result.info.skeleton_source = "default";
    result.info.weight_method = method;
  }
  if (ctx.cancelled()) throw actionError("Rigging stopped.", "cancelled", { status: 409 });
  const candidate = {
    id: randHex(16), preset: effective, rig_mode: preset, skeleton_source: base ? "default" : null,
    weight_method: method, mesh: fingerprint(ctx, mesh).fingerprint, info: result.info, selected_clips: clips, keep_fixes: keepFixes,
  };
  variant.files.writeBlob("rig_next.glb", skin);
  variant.files.writeBlob("rig_preview.glb", result.blob);
  patchVariantMeta(ctx, variant.id, {
    rig_candidate: candidate, rig_mode: preset, ...(base && { weight_method: method }),
  });
  return { variant: variant.id, candidate_id: candidate.id, preview: true,
    mesh_url: meshUrl(variant.id, "rig_preview.glb"), rig_info: result.info };
}

function accept(ctx, args) {
  const variant = rigVariant(ctx, args.variant);
  const candidate = findCandidate(variant, args.candidate_id, "That rig preview is no longer available. Generate it again.");
  if (fingerprint(ctx, sourceMesh(ctx, variant.files)).fingerprint !== candidate.mesh) {
    throw actionError("The mesh changed after rigging. Generate a new preview.", "stale", { status: 409 });
  }
  const base = variant.files.readBlob("rig_next.glb");
  const applied = variant.files.readBlob("rig_preview.glb");
  variant.files.writeBlob("rig_base.glb", base);
  variant.files.writeBlob("rig_skin.glb", base);
  if (!candidate.keep_fixes && variant.files.exists(FIXES_FILE)) variant.files.remove(FIXES_FILE);
  return writeApplied(ctx, variant, { blob: applied, info: candidate.info }, {
    rig_mode: candidate.rig_mode, skeleton_source: candidate.skeleton_source,
    weight_method: candidate.weight_method, rig_candidate: null, joint_overrides: null, rerig_pending: null,
    selected_clips: candidate.selected_clips, mesh_stats: meshStats(ctx, applied),
  });
}

function readJoints(ctx, args) {
  const variant = rigVariant(ctx, args.variant);
  if (args.candidate) {
    return { ...findCandidate(variant, args.candidate, "That rig preview is no longer available.").info, variant: variant.id };
  }
  const current = readFirst(variant.files, ["rig_skin.glb", "rigged_mesh.glb"]);
  if (!current) throw actionError("Generate a rig first.");
  const { bones, parents, joint_positions } = modelBinding(ctx, current);
  const base = readFirst(variant.files, ["rig_base.glb"]) ?? current;
  const original = modelBinding(ctx, base).joint_positions;
  return {
    variant: variant.id, preset: variant.preset, bone_count: bones.length, bones, parents, joint_positions,
    auto_joint_positions: original, has_custom_joints: !samePositions(joint_positions, original, 1e-8, 1e-5),
  };
}

function readPreviewBinding(ctx, args) {
  const variant = rigVariant(ctx, args.variant);
  const candidate = findCandidate(variant, args.candidate, "That rig preview is no longer available.");
  const previous = readFirst(variant.files, ["rigged_mesh.glb"]);
  return {
    binding: modelBinding(ctx, variant.files.readBlob("rig_preview.glb"), true), info: candidate.info,
    previous_binding: previous ? modelBinding(ctx, previous, true) : null, previous_info: variant.info,
  };
}

async function applyJoints(ctx, args) {
  const variant = rigVariant(ctx, args.variant);
  const current = readFirst(variant.files, ["rig_skin.glb", "rigged_mesh.glb"]);
  if (!current) throw actionError("Generate a rig first.");
  if (args.joint_positions == null && !args.reset_joints) throw actionError("Provide joint positions or reset_joints.");
  const base = readFirst(variant.files, ["rig_base.glb"]) ?? current;
  const mesh = sourceMesh(ctx, variant.files);
  const scaffold = makeRigScaffold(ctx, mesh, base, variant.preset, args.reset_joints ? null : args.joint_positions, false);
  const skin = await generateSkin(ctx, mesh, variant.preset, scaffold.blob);
  const result = assemble(ctx, variant, mesh, skin, variant.preset, {
    includeAnims: variant.bakesAnims, clips: variant.clips, base,
  });
  variant.files.writeBlob("rig_skin.glb", skin);
  if (!variant.files.exists("rig_base.glb")) variant.files.writeBlob("rig_base.glb", base);
  return writeApplied(ctx, variant, result, { joint_overrides: scaffold.changed ? scaffold.joint_positions : null });
}

export function wiggleShader(engine, cutout) {
  const e = engine.trim().toLowerCase();
  const note = "// Alpha cutout: this atlas has transparent texels (glTF alphaMode MASK, cutoff 0.5).\n";
  if (e === "unity") {
    const prefix = note + "// Use an opaque / Alpha Clipping material (URP Lit: Alpha Clipping on, Threshold 0.5, Render Face\n"
      + "// Front) - or in a custom shader: clip(albedo.a - 0.5); with Cull Back.\n\n";
    return { name: "polysprite_wiggle.hlsl", text: (cutout ? prefix : "") + UNITY_WIGGLE };
  }
  if (e === "three") {
    const prefix = note + "// GLTFLoader already sets material.alphaTest = 0.5, transparent = false, side = THREE.FrontSide.\n\n";
    return { name: "polysprite_wiggle_three.js", text: (cutout ? prefix : "") + THREE_WIGGLE };
  }
  if (e !== "godot") throw actionError("No wiggle shader for '" + engine + "'. Pick godot, unity or three.", "bad_request", { field: "engine" });
  const text = cutout ? GODOT_WIGGLE.replace("render_mode cull_disabled,",
    note + "// Opaque pipeline (correct depth sorting); back faces culled so holes are see-through.\nrender_mode cull_back,")
    .replace("    ALBEDO = col.rgb;\n", "    ALBEDO = col.rgb;\n    ALPHA = col.a;\n    ALPHA_SCISSOR_THRESHOLD = 0.5;\n") : GODOT_WIGGLE;
  return { name: "polysprite_wiggle.gdshader", text };
}

function shaderRoute(ctx, req) {
  const engine = req.queryParams.engine?.[0] ?? "godot";
  const raw = req.queryParams.cutout?.[0];
  let cutout;
  if (raw != null) {
    const value = raw.toLowerCase();
    if (!["true", "false", "1", "0"].includes(value)) throw actionError("cutout must be true or false.", "bad_request", { field: "cutout" });
    cutout = ["true", "1"].includes(value);
  } else {
    const { files } = rigVariant(ctx, req.queryParams.variant?.[0]);
    cutout = ["rigged_mesh.glb", "textured_mesh.glb"].some(file =>
      files.exists(file) && glbHasCutout(files.read(file)));
  }
  const shader = wiggleShader(engine, cutout);
  return {
    status: 200, content_type: "text/plain; charset=utf-8", filename: shader.name,
    headers: { "cache-control": "no-store, no-cache, must-revalidate, max-age=0" },
    body: new TextEncoder().encode(shader.text),
  };
}

function autoWiggle(ctx, args) {
  const variant = rigVariant(ctx, args.variant);
  const { files } = variant;
  const binding = readFirst(files, ["rig_skin.glb", "rigged_mesh.glb"]);
  if (!binding || variant.preset === "free") throw actionError("Generate a humanoid rig first.");
  const joint_overrides = modelBinding(ctx, binding).joint_positions;
  const lowPoly = LOW_POLY_FILES.find(file => files.exists(file));
  const targets = [["final", "textured_mesh.glb"], ["lp", lowPoly], ["baked_raw", "baked_raw.glb"], ["rigged", "rigged_mesh.glb"]];
  let info;
  for (const [kind, file] of targets) {
    if (!file || !files.exists(file)) continue;
    const result = ctx.kernels.mesh_rig_wiggle({ mesh: files.readBlob(file), intensity: args.intensity ?? 1, joint_overrides });
    files.writeBlob(file, result.blob);
    if (!info || kind === "rigged" || kind === "final") info = result.info;
  }
  if (!info) throw actionError("Generate or import a 3D mesh first.", "bad_request",
    { fix: { tool: "generate_mesh", args: {}, needs_user_ok: true } });
  if (variant.meta.rig_info) {
    patchVariantMeta(ctx, variant.id, {
      rig_info: { ...variant.info, has_wiggle: info.has_wiggle, wiggle_active_verts: info.wiggle_active_verts },
    });
  }
  const [active_kind, file] = [targets[3], targets[0], targets[1], ["hp", "hp_mesh.glb"]]
    .find(([, file]) => file && files.exists(file)) ?? targets[0];
  return { variant: variant.id, active_kind, wiggle_info: info, mesh_url: meshUrl(variant.id, file) };
}

export const RIG_ARTIFACTS = {
  rig_binding: {
    label: "Rig binding", scopedToVariant: true, kinds: ["character"],
    files: ["lowpoly/rig_base.glb", "lowpoly/rig_skin.glb", "lowpoly/rig.json"],
    dataKeys: ["rig_info", "rig_mode", "skeleton_source", "weight_method", "joint_overrides", "rerig_pending"],
  },
  rig_preview: {
    label: "Rig preview", scopedToVariant: true, kinds: ["character"],
    files: ["lowpoly/rig_preview.glb", "lowpoly/rig_next.glb"], dataKeys: ["rig_candidate"],
  },
  weight_fixes: { label: "Weight fixes", scopedToVariant: true, kinds: ["character"], files: ["lowpoly/weight_fixes.npz"] },
  clips: { label: "Animation clips", scopedToVariant: true, files: ["lowpoly/anims/*.npz", "lowpoly/anims/clips.json"], dataKeys: ["selected_clips", "custom_anims"] },
};

export const RIG_ROUTES = {
  "GET /mesh/wiggle-shader": { effect: "read", run: shaderRoute },
  "POST /anims/upload": { effect: "project", undo: "snapshot", run: (ctx, req) => importAnimation(ctx, req, rebake) },
};

export function buildRigActions() {
  const read = { effect: "read", group: "rig", kinds: ["character"] };
  const edit = { effect: "project", undo: "snapshot", group: "rig", kinds: ["character"] };
  const candidate = { type: "string" };
  return {
    ...buildClipActions(),
    ...buildWeightActions(rebake),
    ...buildAnimActions(rebake),
    "rig.type": {
      doc: "Choose the next rig type without changing the applied skeleton.",
      ...edit, undo: "keep", title: "Choose rig type", http: "POST /mesh/rig/type",
      args: variantArgs({ preset: schemas.preset, weight_method: schemas.weight_method }, ["preset"]),
      run(ctx, args) {
        const variant = rigVariant(ctx, args.variant);
        if (args.preset === "base") baseRig(ctx, variant);
        patchVariantMeta(ctx, variant.id, { rig_mode: args.preset, weight_method: args.weight_method ?? undefined });
        return { variant: variant.id };
      },
    },
    "rig.auto": {
      doc: "Generate a binding and preview while keeping the currently applied rig.",
      ...edit, undo: "keep", gpu: true, long: true, title: "Rigging model…", http: "POST /mesh/rig",
      args: variantArgs({ ...schemas, rigid_loose_parts: { type: "boolean" }, include_test_anims: { type: "boolean" } }),
      run: preview,
    },
    "rig.accept": {
      doc: "Apply the requested preview if the mesh still matches the one used to generate it.",
      ...edit, title: "Apply the rig", writes: ["rigged_mesh", "rig_binding"],
      versionLabel: "Auto-Rig", http: "POST /mesh/rig/accept",
      args: variantArgs({ candidate_id: candidate }, ["candidate_id"]), run: accept,
    },
    "rig.joints": {
      doc: "Read the current or preview skeleton and the original positions used by Reset.",
      ...read, title: "Skeleton joints", http: "GET /mesh/joints", args: variantArgs({ candidate }), run: readJoints,
    },
    "rig.binding": {
      doc: "Read the full skin binding for the preview and the previously applied rig.",
      ...read, title: "Rig preview binding", http: "GET /mesh/rig/binding",
      args: variantArgs({ candidate }, ["candidate"]), run: readPreviewBinding,
    },
    "rig.joints.apply": {
      doc: "Update joint positions and re-predict weights on the same skeleton hierarchy.",
      ...edit, gpu: true, long: true, title: "Apply joint positions", http: "POST /mesh/joints",
      args: variantArgs({ joint_positions: {}, reset_joints: { type: "boolean" } }), run: applyJoints,
    },
    "rig.auto_wiggle": {
      doc: "Seed wiggle weights on the loose parts of every mesh in the variant.",
      ...edit, title: "Setting jiggle weights…", http: "POST /mesh/auto-wiggle",
      args: variantArgs({ intensity: { type: "number", minimum: 0, maximum: 2 } }), run: autoWiggle,
    },
  };
}
