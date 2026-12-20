import { guardSideViews } from "./lib/view_colors.js";
import { applySculptLayer } from "./lib/sculpt_layers.js";
import { readBakeMask, transferBakeMask } from "./lib/bake_mask.js";
import { carryRemoved } from "./lib/removed_layer.js";
import { finishKnifeCut, knifeArchiveState, moveKnifeArchive, planKnifeCut } from "./lib/knife_archive.js";
import { applyWeightArchive, readWeights, transformWeightArchive } from "./lib/weight_archive.js";
import { withWeightFixes } from "./lib/rig_fixes.js";
import { carryWiggleFrom } from "./lib/wiggle.js";
import { choices as partsChoices, encodePartsDocument, partsPayload, readPartsDocument, setPartsRoot, updatePartsDocument } from "./lib/parts_metadata.js";
import { transformParts } from "./lib/part_transform.js";
import { renderPartsText } from "./lib/parts_text.js";
import { patchTextureAtlas, readTextureAtlas } from "./lib/texture_atlas.js";
import { assembleRigBinding, makeRigScaffold } from "./rig_binding.js";
import { bytesToBase64 } from "./shared-2d/common.js";
import { glbHasCutout, isGlbHeader, nonmetallicAtlas } from "./lib/common.js";

function readMesh(encoded) {
  return Uint8Array.from(atob(encoded), byte => byte.charCodeAt(0));
}

function meshPositions(ctx, mesh) {
  return Array.from(new Float32Array(ctx.kernels.mesh_positions({ mesh }).data));
}

export default definePlugin({ actions: {
  "probe_mesh_kernels.outline_hull": {
    title: "Build an inverted hull",
    http: "POST /outline-hull",
    effect: "read",
    args: { type: "object", required: ["mesh", "mode"], properties: {
      mesh: { type: "string" }, mode: { type: "string" }, width: { type: "number" }, color: { type: "string" },
    } },
    run(ctx, { mesh, ...options }) {
      const input = ctx.blobs.create(readMesh(mesh));
      const result = ctx.kernels.mesh_outline_hull({ mesh: input, ...options });
      return { mesh: bytesToBase64(ctx.blobs.read(result.blob)) };
    },
  },
  "probe_mesh_kernels.read_glb": {
    title: "Inspect the material and atlas",
    http: "POST /read-glb",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: { mesh: { type: "string" } } },
    run(ctx, { mesh }) {
      const bytes = readMesh(mesh);
      const cutout = glbHasCutout(bytes);
      const result = isGlbHeader(bytes) ? ctx.kernels.mesh_base_texture({ mesh: ctx.blobs.create(bytes) }) : null;
      return { cutout, atlas: result?.blob ? bytesToBase64(ctx.blobs.read(result.blob)) : null };
    },
  },
  "probe_mesh_kernels.texture_post": {
    title: "Process a raw atlas through the variant texture action",
    http: "POST /texture-post",
    effect: "read",
    args: { type: "object", required: ["raw", "variant"], properties: {
      raw: { type: "string" }, variant: { type: "string" },
    } },
    async run(ctx, { raw, variant }) {
      const image = ctx.blobs.create(readMesh(raw));
      const { image: result } = await ctx.call("texture.post_raw", { raw: image, variant });
      return { image: bytesToBase64(ctx.blobs.read(result)) };
    },
  },
    "probe_mesh_kernels.patch_atlas": {
      title: "Replace a GLB atlas while retaining its source mask",
      http: "POST /patch-atlas",
      effect: "read",
      args: { type: "object", required: ["mesh", "atlas", "size"], properties: {
        mesh: { type: "string" }, atlas: { type: "string" }, size: { type: "integer" },
      } },
      run(ctx, { mesh, atlas, size }) {
        const source = ctx.blobs.create(readMesh(mesh));
        const { mask } = readTextureAtlas(ctx, source, size);
        const image = ctx.blobs.create(readMesh(atlas));
        const patched = patchTextureAtlas(ctx, source, image, mask);
        return { mesh: bytesToBase64(ctx.blobs.read(patched)) };
      },
    },
  "probe_mesh_kernels.atlas_is_nonmetallic": {
    title: "Check whether the material rewrite would alter the textured mesh",
    http: "POST /atlas-is-nonmetallic",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: { mesh: { type: "string" } } },
    run(ctx, { mesh }) {
      const bytes = readMesh(mesh);
      return { unchanged: nonmetallicAtlas(bytes) === bytes };
    },
  },
  "probe_mesh_kernels.read_rig": {
    title: "Inspect the learned skin and bones",
    http: "POST /read-rig",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: { mesh: { type: "string" } } },
    run(ctx, { mesh }) {
      return ctx.kernels.mesh_rig_read({ mesh: ctx.blobs.create(readMesh(mesh)), weights: true });
    },
  },
  "probe_mesh_kernels.rig_prepare": {
    title: "Prepare the original mesh for binding",
    http: "POST /rig-prepare",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: { mesh: { type: "string" } } },
    run(ctx, { mesh }) {
      const { blob } = ctx.kernels.mesh_rig_prepare({ mesh: ctx.blobs.create(readMesh(mesh)) });
      return { mesh: bytesToBase64(ctx.blobs.read(blob)) };
    },
  },
  "probe_mesh_kernels.rig_transfer": {
    title: "Transfer weights from the supplied skeleton",
    http: "POST /rig-transfer",
    effect: "read",
    args: { type: "object", required: ["mesh", "base", "rigid_loose_parts", "smooth_iters"], properties: {
      mesh: { type: "string" }, base: { type: "string" }, rigid_loose_parts: { type: "boolean" },
      smooth_iters: { type: "integer" },
    } },
    run(ctx, { mesh, base, ...options }) {
      const { blob } = ctx.kernels.mesh_rig_transfer({ mesh: ctx.blobs.create(readMesh(mesh)),
        base: ctx.blobs.create(readMesh(base)), preset: "mixamo_22", auto_seed_wiggle: true, ...options });
      return { mesh: bytesToBase64(ctx.blobs.read(blob)) };
    },
  },
  "probe_mesh_kernels.rig_assemble": {
    title: "Assemble the CPU rig with exact inputs",
    http: "POST /rig-assemble",
    effect: "read",
    args: { type: "object", additionalProperties: false, required: ["mesh", "skin"], properties: {
      mesh: { type: "string" }, skin: { type: "string" }, preset: { type: "string" }, selected_clips: { type: "array" },
      joint_overrides: {}, imported: { type: "array" }, include_test_anims: { type: "boolean" },
    } },
    run(ctx, { mesh, skin, preset = "mixamo_22", selected_clips = null, joint_overrides = null, imported = [],
      include_test_anims = true }) {
      const read = encoded => ctx.blobs.create(readMesh(encoded));
      const base = read(mesh), binding = read(skin);
      const result = assembleRigBinding(ctx, base, binding, preset, { includeAnims: include_test_anims,
        clips: selected_clips, imported: imported.map(({ id, data }) => ({ id, data: read(data) })),
        joints: joint_overrides, wiggle: true });
      const wiggle = ctx.kernels.mesh_rig_wiggle({ mesh: result.blob, intensity: 1.0, joint_overrides: null });
      return { mesh: bytesToBase64(ctx.blobs.read(result.blob)), info: result.info, wiggle: wiggle.info };
    },
  },
  "probe_mesh_kernels.rig_scaffold": {
    title: "Validate the joint override shape",
    http: "POST /rig-scaffold",
    effect: "read",
    args: { type: "object", required: ["mesh", "skin", "joint_overrides"], properties: {
      mesh: { type: "string" }, skin: { type: "string" }, joint_overrides: {},
    } },
    run(ctx, { mesh, skin, joint_overrides }) {
      const read = encoded => ctx.blobs.create(readMesh(encoded));
      const result = makeRigScaffold(ctx, read(mesh), read(skin), "mixamo_22", joint_overrides, false);
      return { joint_positions: result.joint_positions, changed: result.changed };
    },
  },
  "probe_mesh_kernels.rig_retarget": {
    title: "Retarget the original clip and read its metadata",
    http: "POST /rig-retarget",
    effect: "read",
    args: { type: "object", required: ["mesh", "filename"], properties: {
      mesh: { type: "string" }, filename: { type: "string" },
    } },
    run(ctx, { mesh, filename }) {
      const { clips } = ctx.kernels.mesh_anim_retarget({ data: ctx.blobs.create(readMesh(mesh)), filename, hips_y: 0.92 });
      const meta = ctx.kernels.mesh_anim_meta({ clips: clips.map(({ id, blob }) => ({ id, data: blob })) }).clips;
      return { meta, clips: clips.map(({ blob, ...clip }) => ({ ...clip, npz: bytesToBase64(ctx.blobs.read(blob)) })) };
    },
  },
  "probe_mesh_kernels.weight_probe": {
    title: "Observe assigned weights and their persisted fixes",
    http: "POST /weight-probe",
    effect: "read",
    args: { type: "object", required: ["mesh", "info"], properties: { mesh: { type: "string" }, info: { type: "object" } } },
    run(ctx, { mesh, info }) {
      const input = ctx.blobs.create(readMesh(mesh));
      const edit = (fixes, bone, center, radius) => {
        const plan = ctx.kernels.geometry_edit_weight_rows({
          mesh: input, fixes, op: "assign", bone, center, radius,
          whole_parts: false, iterations: 4, strength: 0.5,
        });
        return applyWeightArchive(ctx, input, plan);
      };
      const edited = edit(null, "Hips", [0, 1.65, 0], 0.3);
      const none = edit(edited.fixes, "Head", [9, 9, 9], 0.01);
      const reapplied = applyWeightArchive(ctx, edited.blob, ctx.kernels.geometry_relocate_weight_rows({
        mesh: edited.blob, fixes: edited.fixes,
      }));
      const again = withWeightFixes(ctx, { blob: input, info }, edited.fixes);
      const unedited = withWeightFixes(ctx, { blob: input, info }, null);
      const moved = transformWeightArchive(ctx, edited.fixes,
        [[1, 0, 0, 0], [0, 1, 0, 0.5], [0, 0, 1, 0], [0, 0, 0, 1]]);
      const binding = ctx.kernels.mesh_rig_read({ mesh: edited.blob, weights: true });
      const encode = blob => bytesToBase64(ctx.blobs.read(blob));
      return { changed: edited.changed, report: edited.report, fixed: encode(edited.fixes), mesh: encode(edited.blob),
        binding, positions: meshPositions(ctx, edited.blob), none, reapplied: { before: reapplied.before, report: reapplied.report },
        again: { mesh: encode(again.blob), info: again.info }, unedited: encode(unedited.blob), moved: encode(moved) };
    },
  },
  "probe_mesh_kernels.weight_commit": {
    title: "Validate the original weight-row saves",
    http: "POST /weight-commit",
    effect: "read",
    args: { type: "object", required: ["mesh", "fixes", "vertex_count", "bones", "vidx", "joints", "weights"], properties: {
      mesh: { type: "string" }, fixes: { type: "string" }, vertex_count: { type: "integer" }, bones: { type: "array" },
      vidx: { type: "string" }, joints: { type: "string" }, weights: { type: "string" },
    } },
    run(ctx, { mesh, fixes, vertex_count, bones, vidx, joints, weights }) {
      const read = encoded => ctx.blobs.create(readMesh(encoded));
      const input = read(mesh);
      const plan = ctx.kernels.geometry_prepare_weight_rows({
        mesh: input, fixes: read(fixes), vertex_count, bones,
        vidx: read(vidx), joints: read(joints), weights: read(weights),
      });
      const { report } = applyWeightArchive(ctx, input, plan);
      return { report };
    },
  },
  "probe_mesh_kernels.parts_probe": {
    title: "Observe native parts detection and baking",
    http: "POST /parts-probe",
    effect: "read",
    args: { type: "object", required: ["mesh", "name", "guess_roles"], properties: {
      mesh: { type: "string" }, name: { type: "string" }, guess_roles: { type: "boolean" },
    } },
    run(ctx, { mesh, name, guess_roles }) {
      const context = { mesh: ctx.blobs.create(readMesh(mesh)), band_frac: 0.03, tiny_frac: 0.04 };
      const { doc } = ctx.kernels.mesh_parts_detect({ ...context, prev: null, name, guess_roles });
      const blob = encodePartsDocument(ctx, doc);
      const mem = ctx.kernels.geometry_component_membership({ ...context, doc });
      const vertex_count = new Int32Array(mem.indices.data).length;
      const encode = asset => bytesToBase64(ctx.blobs.read(asset));
      const bake = mode => ctx.kernels.mesh_parts_bake({ ...context, doc, name, mode, toon: true, clips: null });
      const skinned = bake("skinned"), nodes = bake("nodes");
      const layout = ctx.kernels.geometry_component_layout({ ...context, doc, ungrouped: true });
      const text = renderPartsText(doc, layout, "skinned", skinned.info, name);
      const load = data => readPartsDocument(ctx, data);
      const readText = value => load(ctx.blobs.create(new TextEncoder().encode(value)));
      return { doc, vertex_count, text, saved: encode(blob), loaded: load(blob), invalid_docs: [readText("{}"), readText("nonsense")],
        skinned: { mesh: encode(skinned.blob), info: skinned.info }, nodes: { mesh: encode(nodes.blob), info: nodes.info } };
    },
  },
  "probe_mesh_kernels.icon_probe": {
    title: "Observe CPU icon pixels and part coverage",
    http: "POST /icon-probe",
    effect: "read",
    args: { type: "object", required: ["mesh", "sizes"], properties: {
      mesh: { type: "string" }, sizes: { type: "array" }, palette: { type: "array" }, shading: { type: "string" },
    } },
    run(ctx, { mesh, sizes, palette = null, shading = "soft" }) {
      const input = ctx.blobs.create(readMesh(mesh));
      const view = { yaw_deg: 45, pitch_deg: 30 };
      const { icons } = ctx.kernels.mesh_render_icons({ mesh: input, sizes, palette, shading, ...view,
        outline: "outer", outline_color: "darker", outline_darken: 0.5, outline_hex: "#141013" });
      const parts = { mesh: input, band_frac: 0.02, tiny_frac: 0.04 };
      const { doc } = ctx.kernels.mesh_parts_detect({ ...parts, name: "Cube", prev: null, guess_roles: false });
      const { pixels } = ctx.kernels.mesh_parts_icon_pixels({ ...parts, doc, ...view, size: 32 });
      return { pixels, icons: Object.entries(icons).map(([size, blob]) => {
        const rgba = ctx.kernels.image_decode_rgba_nd({ image: blob });
        return { size: Number(size), png: bytesToBase64(ctx.blobs.read(blob)), shape: rgba.$nd.shape,
          rgba: bytesToBase64(new Uint8Array(rgba.data)) };
      }) };
    },
  },
  "probe_mesh_kernels.parts_edits": {
    title: "Observe native parts update, merge and split",
    http: "POST /parts-edits",
    effect: "read",
    args: { type: "object", required: ["mesh", "pivot"], properties: {
      mesh: { type: "string" }, pivot: { type: "array" }, update_id: { type: "string" },
    } },
    run(ctx, { mesh, pivot, update_id }) {
      const name = "Chest";
      const clone = value => JSON.parse(JSON.stringify(value));
      const context = { mesh: ctx.blobs.create(readMesh(mesh)), band_frac: 0.03, tiny_frac: 0.04 };
      const { doc } = ctx.kernels.mesh_parts_detect({ ...context, prev: null, name, guess_roles: false });
      const root = doc.root;
      const lid = doc.parts.find(part => part.id !== root).id;
      const update = updatePartsDocument(clone(doc), [{ id: update_id ?? lid, pivot, role: "lid" }]);
      const recomputed = ctx.kernels.mesh_parts_recompute({ ...context, doc: update.doc, id: lid, only_pivot_axis: false });
      const flipped = { doc: setPartsRoot(clone(doc), lid) };
      const merged = ctx.kernels.mesh_parts_merge({ ...context, doc, ids: [root, lid], into: root });
      const split = ctx.kernels.mesh_parts_split({ ...context, doc: merged.doc, id: root, name });
      const mem = ctx.kernels.geometry_component_membership({ ...context, doc: split.doc });
      const compToPart = [];
      mem.groups.forEach((comps, pIdx) => comps.forEach(c => { compToPart[c] = pIdx; }));
      const parts = Array.from(new Int32Array(mem.indices.data)).map(c => compToPart[c]);
      const vertices = { vertex_count: parts.length, parts };
      const reconciled = ctx.kernels.mesh_parts_reconcile({ ...context, doc, name });
      const matrix = [[1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]];
      const transformed = { doc: transformParts(doc, matrix) };
      const payload = partsPayload(doc, ctx.kernels.geometry_component_layout({ ...context, doc }));
      return { doc, root, lid, update, recomputed, flipped, merged, split, vertices, reconciled, transformed, payload,
        choices: partsChoices };
    },
  },
  "probe_mesh_kernels.read_skin": {
    title: "Read the weight editor's skin",
    http: "POST /read-skin",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: {
      mesh: { type: "string" }, fixes: { type: "string" },
    } },
    run(ctx, { mesh, fixes }) {
      const input = ctx.blobs.create(readMesh(mesh));
      const skin = readWeights(ctx, input, fixes ? ctx.blobs.create(readMesh(fixes)) : null);
      return { ...skin, positions: meshPositions(ctx, input) };
    },
  },
  "probe_mesh_kernels.positions": {
    title: "Read the mesh's vertex positions",
    http: "POST /positions",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: { mesh: { type: "string" } } },
    run(ctx, { mesh }) {
      return { positions: meshPositions(ctx, ctx.blobs.create(readMesh(mesh))) };
    },
  },
  "probe_mesh_kernels.align": {
    title: "Inspect the expected alignment matrix",
    http: "POST /align",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: {
      mesh: { type: "string" }, base: { type: "string" }, target_height: { type: "number" },
    } },
    run(ctx, { mesh, base, target_height }) {
      const input = ctx.blobs.create(readMesh(mesh));
      return base ? ctx.kernels.mesh_align_to_base({ mesh: input, base: ctx.blobs.create(readMesh(base)) })
        : ctx.kernels.mesh_align_canonical({ mesh: input, target_height });
    },
  },
  "probe_mesh_kernels.align_prop": {
    title: "Read the canonical Prop alignment matrix",
    http: "POST /align-prop",
    effect: "read",
    args: { type: "object", required: ["mesh", "size_dim"], properties: {
      mesh: { type: "string" }, size_dim: { enum: ["width", "height", "length"] },
      target_size: { type: "number" }, long_axis: { enum: ["x", "z"] },
      quarter_turns: { type: "integer" }, flip: { type: "boolean" }, auto_forward: { type: "boolean" },
    }, additionalProperties: false },
    run(ctx, { mesh, ...options }) {
      return ctx.kernels.mesh_align_object({ mesh: ctx.blobs.create(readMesh(mesh)), ...options });
    },
  },
  "probe_mesh_kernels.transform": {
    title: "Transform the mesh with a matrix",
    http: "POST /transform",
    effect: "read",
    args: { type: "object", required: ["mesh", "matrix"], properties: {
      mesh: { type: "string" }, matrix: { type: "array", items: { type: "number" } },
    }, additionalProperties: false },
    run(ctx, { mesh, matrix }) {
      const result = ctx.kernels.mesh_transform({ mesh: ctx.blobs.create(readMesh(mesh)), matrix });
      return { mesh: bytesToBase64(ctx.blobs.read(result.blob)) };
    },
  },
  "probe_mesh_kernels.clean": {
    title: "Clean the high-poly mesh",
    http: "POST /clean",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: { mesh: { type: "string" } } },
    run(ctx, { mesh }) {
      const result = ctx.kernels.mesh_clean({ mesh: ctx.blobs.create(readMesh(mesh)) });
      return { triangles: result.triangles, positions: meshPositions(ctx, result.blob),
        mesh: bytesToBase64(ctx.blobs.read(result.blob)) };
    },
  },
  "probe_mesh_kernels.carry_wiggle": {
    title: "Carry nearest vertex wiggle weights",
    http: "POST /carry-wiggle",
    effect: "read",
    args: { type: "object", required: ["mesh", "source"], properties: {
      mesh: { type: "string" }, source: { type: "string" },
    } },
    run(ctx, { mesh, source }) {
      const input = ctx.blobs.create(readMesh(mesh));
      const from = ctx.blobs.create(readMesh(source));
      const blob = carryWiggleFrom(ctx, input, [from]);
      return { mesh: bytesToBase64(ctx.blobs.read(blob)) };
    },
  },
  "probe_mesh_kernels.knife_finish": {
    title: "Read which applied cuts separated the mesh",
    http: "POST /knife-finish",
    effect: "read",
    args: { type: "object", required: ["mesh", "source"], properties: {
      mesh: { type: "string" }, source: { type: "string" },
    } },
    run(ctx, { mesh, source }) {
      const read = encoded => ctx.blobs.create(readMesh(encoded));
      const { cuts } = knifeArchiveState(ctx, read(source));
      return finishKnifeCut(ctx, read(mesh), cuts.filter(cut => cut.enabled));
    },
  },
  "probe_mesh_kernels.suggest_cuts": {
    title: "Suggest cuts for the mesh",
    http: "POST /suggest-cuts",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: {
      mesh: { type: "string" }, category: { type: "string" },
    }, additionalProperties: false },
    run(ctx, { mesh, category = "character" }) {
      return ctx.kernels.mesh_suggest_cuts({ mesh: ctx.blobs.create(readMesh(mesh)), category,
        band_frac: 0.02, tiny_frac: 0.04 });
    },
  },
  "probe_mesh_kernels.carry_removed": {
    title: "Carry the removed geometry through a rebuild",
    http: "POST /carry-removed",
    effect: "read",
    args: { type: "object", required: ["mesh", "layer"], properties: {
      mesh: { type: "string" }, layer: { type: "string" },
    } },
    run(ctx, { mesh, layer }) {
      const result = carryRemoved(ctx, ctx.blobs.create(readMesh(mesh)), ctx.blobs.create(readMesh(layer)));
      return { mesh: bytesToBase64(ctx.blobs.read(result.blob)), dropped: result.dropped };
    },
  },
  "probe_mesh_kernels.carry_sculpt": {
    title: "Carry the sculpt through a rebuild",
    http: "POST /carry-sculpt",
    effect: "read",
    args: { type: "object", required: ["mesh", "layer"], properties: {
      mesh: { type: "string" }, layer: { type: "string" },
    } },
    run(ctx, { mesh, layer }) {
      const result = applySculptLayer(ctx, ctx.blobs.create(readMesh(mesh)), ctx.blobs.create(readMesh(layer)));
      return { positions: meshPositions(ctx, result.mesh_blob), applied: result.applied };
    },
  },
  "probe_mesh_kernels.knife": {
    title: "Inspect the cut source, transform and worker payload",
    http: "POST /knife",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: {
      mesh: { type: "string" }, matrix: { type: "array", items: { type: "number" } },
      cuts: { type: "array", items: { type: "object" } },
    } },
    run(ctx, { mesh, matrix, cuts }) {
      const source = ctx.blobs.create(readMesh(mesh));
      const state = knifeArchiveState(ctx, source);
      if (!matrix) return state;
      const moved = moveKnifeArchive(ctx, source, matrix);
      const next = knifeArchiveState(ctx, moved);
      const plan = planKnifeCut(ctx, moved, cuts);
      return { ...next, matrix: plan.matrix, cuts_raw: plan.cuts_raw };
    },
  },
  "probe_mesh_kernels.cameras": {
    title: "Read camera choices and their ViewKit indices",
    http: "POST /cameras",
    effect: "read",
    args: { type: "object", required: ["cameras"], properties: {
      cameras: { type: "array" },
    } },
    run(ctx, { cameras }) {
      const active = ctx.kernels.mesh_active_views();
      const info = ctx.kernels.mesh_camera_info({ cameras });
      return { ...active, ...info };
    },
  },
  "probe_mesh_kernels.layouts": {
    title: "Render the paint layouts and guard side views",
    http: "POST /layouts",
    effect: "read",
    args: { type: "object", required: ["mesh", "cameras", "res"], properties: {
      mesh: { type: "string" }, cameras: { type: "array" }, res: { type: "integer" },
      painted: { type: "array", items: { type: "string" } }, direct: { type: "boolean" },
    } },
    run(ctx, { mesh, cameras, res, painted, direct }) {
      const read = encoded => ctx.blobs.create(readMesh(encoded));
      const encode = blobs => blobs.map(blob => bytesToBase64(ctx.blobs.read(blob)));
      const layouts = ctx.kernels.mesh_render_mv_layouts({ mesh: direct ? readMesh(mesh) : read(mesh), cameras, res });
      const guarded = painted && guardSideViews(ctx, painted.map(read), cameras, layouts.pos_blobs, layouts.depth_blobs);
      return { positions: encode(layouts.pos_blobs), normals: encode(layouts.nrm_blobs), depths: encode(layouts.depth_blobs),
        frame: layouts.frame, camera_info: layouts.camera_info, ...(guarded && { guarded: encode(guarded) }) };
    },
  },
  "probe_mesh_kernels.bake_views": {
    title: "Bake the painted views",
    http: "POST /bake-views",
    effect: "read",
    args: { type: "object", required: ["mesh", "views", "cameras", "weights", "cfg"], properties: {
      mesh: { type: "string" }, views: { type: "array", items: { type: "string" } },
      painted_orig: { type: "array", items: { type: "string" } }, depths: { type: "array", items: { type: "string" } },
      cameras: { type: "array" }, weights: { type: "array", items: { type: "number" } },
      object_kind: { type: "boolean" }, cfg: { type: "object" },
    }, additionalProperties: false },
    run(ctx, { mesh, views, painted_orig, depths, object_kind = false, ...args }) {
      const read = encoded => ctx.blobs.create(readMesh(encoded));
      const encode = blob => bytesToBase64(ctx.blobs.read(blob));
      const result = ctx.kernels.mesh_bake_views({ ...args, mesh: read(mesh), views: views.map(read), object_kind,
        painted_orig: painted_orig?.map(read), depths: depths?.map(read) });
      const atlas = ctx.kernels.mesh_base_texture({ mesh: result.blob });
      return { mesh: encode(result.blob), mask: encode(result.bake_seen), atlas: encode(atlas.blob),
        view_palette: result.view_palette };
    },
  },
  "probe_mesh_kernels.relayout": {
    title: "Apply texture density and remap the old bake",
    http: "POST /relayout",
    effect: "read",
    args: { type: "object", required: ["mesh", "uv_layout", "texel_stamps", "atlas_px"], properties: {
      mesh: { type: "string" }, uv_layout: { enum: ["axis", "xatlas"] }, texel_stamps: { type: "array" },
      atlas_px: { type: "integer" }, old_bake: { type: "string" }, mask: { type: "string" },
    } },
    run(ctx, { mesh, old_bake, mask, ...args }) {
      const read = encoded => ctx.blobs.create(readMesh(encoded));
      const encode = blob => bytesToBase64(ctx.blobs.read(blob));
      const old = old_bake ? read(old_bake) : null;
      const layout = ctx.kernels.mesh_relayout_uv({ mesh: read(mesh), old_bake: old, ...args });
      const result = { mesh: encode(layout.blob), stats: layout.stats };
      if (mask) {
        const raw = ctx.kernels.mesh_remap_bake({ old_bake: old, new_mesh: layout.blob }).blob;
        const seen = transferBakeMask(ctx, read(mask), old, raw);
        result.raw = encode(raw);
        result.mask = encode(seen);
      }
      return result;
    },
  },
  "probe_mesh_kernels.density_mesh": {
    title: "Build the mesh fixture for density",
    http: "POST /density-mesh",
    effect: "read",
    args: { type: "object", required: ["mesh"], properties: {
      mesh: { type: "string" }, atlas: { type: "string" }, plain: { type: "boolean" },
    } },
    run(ctx, { mesh, atlas, plain }) {
      const input = ctx.blobs.create(readMesh(mesh));
      const base = plain ? ctx.kernels.mesh_plain({ mesh: input }).blob
        : ctx.kernels.mesh_unwrap_uv({ mesh: input, mode: "xatlas" }).blob;
      const textured = atlas && ctx.kernels.mesh_edit({ mesh: base,
        texture: ctx.blobs.create(readMesh(atlas)), texture_sampler: "linear" }).blob;
      const encode = blob => bytesToBase64(ctx.blobs.read(blob));
      return { mesh: encode(base), textured: textured ? encode(textured) : null };
    },
  },
  "probe_mesh_kernels.surface_matches": {
    title: "Compare mesh triangle surfaces",
    http: "POST /surface-matches",
    effect: "read",
    args: { type: "object", required: ["mesh", "target", "fraction"], properties: {
      mesh: { type: "string" }, target: { type: "string" }, fraction: { type: "number" },
    } },
    run(ctx, { mesh, target, fraction }) {
      return ctx.kernels.mesh_surface_matches({ source: ctx.blobs.create(readMesh(mesh)),
        target: ctx.blobs.create(readMesh(target)), fraction });
    },
  },
  "probe_mesh_kernels.read_bake_seen": {
    title: "Read the stored bake coverage mask",
    http: "POST /read-bake-seen",
    effect: "read",
    args: { type: "object", required: ["image"], properties: { image: { type: "string" } } },
    run(ctx, { image }) {
      const result = readBakeMask(ctx, ctx.blobs.create(readMesh(image)));
      return { ...result, mask: result.mask ? bytesToBase64(ctx.blobs.read(result.mask)) : null };
    },
  },
  "probe_mesh_kernels.build_character_mesh": {
    title: "Build the character low-poly mesh by hand",
    http: "POST /build-character-mesh",
    effect: "read",
    args: { type: "object", required: ["mesh", "target_faces", "detail_stamps"], properties: {
      mesh: { type: "string" }, target_faces: { type: "integer" }, detail_stamps: { type: "array" },
    } },
    run(ctx, { mesh, target_faces, detail_stamps }) {
      const result = ctx.kernels.mesh_build_low_poly({ mesh: ctx.blobs.create(readMesh(mesh)), target_faces,
        planar_weight: 0.002, rgf_sigma_frac: 0.008, visibility_min_weight: 0.12, visibility_gamma: 1.3,
        auto_symmetry: true, flip_slivers: true, layout: "axis", detail_stamps, texel_stamps: [], charts: [] });
      return { mesh: bytesToBase64(ctx.blobs.read(result.blob)) };
    },
  },
  "probe_mesh_kernels.seed_wiggle": {
    title: "Put the fixture's original wiggle values on a GLB",
    http: "POST /seed-wiggle",
    effect: "read",
    args: { type: "object", required: ["mesh", "wiggle"], properties: {
      mesh: { type: "string" }, wiggle: { type: "string" },
    } },
    run(ctx, { mesh, wiggle }) {
      const result = ctx.kernels.mesh_edit({ mesh: ctx.blobs.create(readMesh(mesh)),
        wiggle: ctx.blobs.create(readMesh(wiggle)) });
      return { mesh: bytesToBase64(ctx.blobs.read(result.blob)) };
    },
  },
} });
