// Comprehensive unit & contract test suite for the split `concept` (2D) + `lowpoly` (3D) workflow plugins.
// Runs with `node --test tests/plugins/test_core_workflows.test.mjs` (zero GPU, zero live state).

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

// Provide QuickJS-compatible ActionError global before importing plugins.
class MockActionError extends Error {
  constructor(message, opts = {}) {
    super(String(message));
    this.name = "ActionError";
    this.code = opts.code || "bad_request";
    this.status = opts.status || (this.code === "not_found" ? 404 : this.code === "conflict" ? 409 : 400);
    this.field = opts.field || null;
  }
}
globalThis.ActionError = MockActionError;
globalThis.definePlugin = (decl) => decl;

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..", "..");

import conceptPlugin from "../../plugins/concept/plugin.js";
import spritePlugin from "../../plugins/sprite/plugin.js";
import lowpolyPlugin from "../../plugins/lowpoly/plugin.js";
import animaPlugin from "../../plugins/anima/plugin.js";
import hunyuan3dPlugin from "../../plugins/hunyuan3d/plugin.js";
import skintokensPlugin from "../../plugins/skintokens/plugin.js";
import palettePlugin from "../../plugins/palette/plugin.js";
import { fitGarmentSpatialMatrix } from "../../plugins/lowpoly/lib/mesh.js";
const { initData: characterInitData, initVariant: characterInitVariant } = lowpolyPlugin.projectKinds.character;
const { initData: propInitData, initVariant: propInitVariant } = lowpolyPlugin.projectKinds.prop;
import {
  applyAutoPromptTags,
  canonTag,
  hasExplicitNonGreyBg,
  splitTopCommas,
  tagPresent,
  composeTposePrompt,
  withAutoNegatives,
} from "../../plugins/shared-2d/prompts.js";
import {
  defaultTexCfg,
  normalizeTexCfg,
  sceneDefaultSize,
  tposeSize,
  validateBakeCfg,
} from "../../plugins/shared-2d/presets.js";
import { applyStrengthScales } from "../../plugins/anima/lib/loras.js";
import { buildHy3dPayload, sanitizeCut } from "../../plugins/lowpoly/lib/mesh.js";
import { buildHunyuanPaintPayload, defaultBakeCfg, defaultRefineCfg, installedControlnet, mvPropSubject } from "../../plugins/lowpoly/lib/texture.js";
import { papifyPayload } from "../../plugins/shared-2d/palette.js";

// -------------------------------------------------------------------------------------------------
// Helpers: Minimal valid GLB & PNG fixtures + in-memory Studio Kernel ctx harness

function makeGlbBytes(jsonDoc = { asset: { version: "2.0" } }) {
  const enc = new TextEncoder();
  let jsonBytes = enc.encode(JSON.stringify(jsonDoc));
  const pad = (4 - (jsonBytes.length % 4)) % 4;
  if (pad > 0) {
    const padded = new Uint8Array(jsonBytes.length + pad);
    padded.set(jsonBytes);
    padded.fill(0x20, jsonBytes.length);
    jsonBytes = padded;
  }
  const totalLen = 12 + 8 + jsonBytes.length;
  const buf = new ArrayBuffer(totalLen);
  const view = new DataView(buf);
  const u8 = new Uint8Array(buf);
  view.setUint32(0, 0x46546c67, true); // "glTF"
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLen, true);
  view.setUint32(12, jsonBytes.length, true);
  view.setUint32(16, 0x4e4f534a, true); // "JSON"
  u8.set(jsonBytes, 20);
  return u8;
}

const PNG_BYTES = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0]);
const NPZ_BYTES = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 1, 2, 3, 4]);

async function makeMockCtx({
  owner = "lowpoly",
  kind = "character",
  title = "Test Hero",
  projectPath = "test-hero",
  installedModels = ["anima", "anima_adapters", "anima_ref", "anima_vace_depth", "hy3d_shape", "hy3d_paint", "skintokens"],
  gpuHandler = null,
  hookHandler = null,
  callHandler = null,
  cancelledFn = () => false,
  kernelOverrides = {},
  libraryAssets = new Map(),
} = {}) {
  const blobs = new Map();
  let blobSeq = 1;
  const createBlob = (bytes) => {
    const u8 = bytes instanceof Uint8Array ? new Uint8Array(bytes) : new Uint8Array(bytes);
    const id = `blob_${blobSeq++}`;
    blobs.set(id, u8);
    return { $blob: id };
  };
  const readBlobBytes = (handle) => {
    assert.ok(handle && typeof handle.$blob === "string", `Expected blob handle, got ${JSON.stringify(handle)}`);
    const data = blobs.get(handle.$blob);
    assert.ok(data, `Unknown blob handle '${handle.$blob}'`);
    return new Uint8Array(data);
  };

  const projectFiles = new Map();
  const variantFiles = new Map([["default", new Map()]]);
  const exportsStore = new Map();
  let activeVariant = "default";
  let projectTitle = title;
  let projectData = {};
  const invalidatedLog = [];
  const gpuCalls = [];
  const hookCalls = [];

  const allArtifacts = {
    ...(owner === "concept" ? conceptPlugin.artifacts : lowpolyPlugin.artifacts),
  };

  const makeBroker = (store) => ({
    read(name) {
      if (!store.has(name)) throw new MockActionError(`Missing file '${name}'`, { code: "not_found" });
      return new Uint8Array(store.get(name));
    },
    readText(name) {
      return new TextDecoder().decode(this.read(name));
    },
    readJson(name) {
      return JSON.parse(this.readText(name));
    },
    readBlob(name) {
      return createBlob(this.read(name));
    },
    write(name, bytes) {
      store.set(name, new Uint8Array(bytes));
    },
    writeText(name, text) {
      store.set(name, new TextEncoder().encode(String(text)));
    },
    writeJson(name, val) {
      this.writeText(name, JSON.stringify(val, null, 2));
    },
    writeBlob(name, handle) {
      store.set(name, readBlobBytes(handle));
    },
    remove(name) {
      store.delete(name);
    },
    exists(name) {
      return store.has(name);
    },
    list(prefix = "") {
      const p = prefix ? (prefix.endsWith("/") ? prefix : `${prefix}/`) : "";
      return Array.from(store.keys()).filter((k) => !p || k.startsWith(p));
    },
    stat(name) {
      return store.has(name) ? { size: store.get(name).length, mtime_ms: 1 } : null;
    },
  });

  const installedSet = new Set(installedModels);

  const VALID_PREVIEW_VIEWS = new Set([
    "front", "three_quarter", "side", "back", "right", "three_quarter_back", "top", "under",
  ]);
  const IDENTITY_MATRIX = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];

  // Mock kernels matching src-tauri/crates/studio-kernel/src/plugins/kernels_bridge.rs 100% EXACTLY.
  const defaultKernels = {
    image_info: () => ({ width: 512, height: 512, channels: 4, has_alpha: true }),
    image_probe: () => ({ width: 512, height: 512, has_alpha: true }),
    image_decode_rgba_nd: () => ({ $nd: { shape: [4, 4, 4] }, data: new Uint8Array(4 * 4 * 4).fill(255) }),
    image_encode_rgba_nd: () => ({ blob: createBlob(PNG_BYTES) }),
    image_has_transparency: () => ({ transparent: false }),
    image_remove_bg: ({ image }) => ({ blob: image }),
    image_to_white_rgb: ({ image }) => ({ blob: image }),
    image_decontaminate: ({ image }) => ({ blob: image }),
    image_resize: ({ image }) => ({ blob: image }),
    image_pixel_grid: ({ image, cutout }) => {
      assert.ok(
        cutout === undefined || cutout === null || (typeof cutout === "object" && typeof cutout.$blob === "string"),
        `image_pixel_grid 'cutout' must be null/blob, got ${typeof cutout}`,
      );
      return { blob: image, width: 512, height: 512 };
    },
    image_rgba_pixels: ({ image }) => ({ blob: image, data: new Uint8Array(4 * 4 * 4).fill(255), width: 4, height: 4 }),
    image_encode_rgba: () => ({ blob: createBlob(PNG_BYTES) }),
    image_render_white_rgb: ({ rgba, width, height, scale }) => ({ blob: rgba, width: width * scale, height: height * scale }),
    image_count_figures: () => ({ figures: 1 }),
    image_contact_sheet: ({ tiles }) => {
      assert.ok(Array.isArray(tiles) && tiles.every((t) => t && t.image && typeof t.image.$blob === "string"), "image_contact_sheet requires tiles: [{ label, image: blob }]");
      return { blob: createBlob(PNG_BYTES), width: 512, height: 512 };
    },
    palette_extract: () => ({
      colors: [[26, 28, 44], [93, 39, 93], [239, 125, 87], [255, 205, 117]],
      hex: ["#1a1c2c", "#5d275d", "#ef7d57", "#ffcd75"],
    }),
    palette_remap: ({ image }) => ({ blob: image }),
    palette_ramps: ({ colors }) => ({ ramps: [{ name: "Main", colors }] }),
    palette_tune: ({ image, preset, recipe }) => {
      assert.ok(
        preset === undefined || preset === null || Array.isArray(preset),
        `palette_tune 'preset' must be a color array or omitted, got ${typeof preset}`,
      );
      assert.ok(recipe === undefined || (recipe && typeof recipe === "object"), "palette_tune 'recipe' must be an object or omitted");
      return { blob: image || createBlob(PNG_BYTES), info: { colors: Array.isArray(preset) ? preset : ["#1a1c2c", "#ffcd75"] } };
    },
    mesh_info: ({ mesh }) => {
      const u8 = readBlobBytes(mesh);
      const doc = u8.length >= 20 && u8[0] === 0x67 ? JSON.parse(new TextDecoder().decode(u8.subarray(20, 20 + new DataView(u8.buffer, u8.byteOffset).getUint32(12, true)))) : {};
      const clips = Array.isArray(doc.animations)
        ? doc.animations.map((a, i) => ({ id: a.name || `clip_${i}`, name: a.name || `clip_${i}`, duration_s: a.extras?.duration_s || 1.2 }))
        : [];
      return { faces: 1200, vertices: 650, height_m: 1.8, width_m: 0.7, length_m: 0.4, size: [0.7, 1.8, 0.4], clips };
    },
    mesh_base_texture: () => ({ blob: createBlob(PNG_BYTES) }),
    mesh_build_low_poly: ({ mesh }) => ({ blob: mesh, vertices: 650, triangles: 1200, charts: [] }),
    geometry_surface_vectors: () => ({}),
    mesh_plain: ({ mesh }) => ({ blob: mesh }),
    mesh_positions: ({ mesh }) => ({ toBlob: () => mesh }),
    mesh_edit: ({ mesh }) => ({ blob: mesh }),
    mesh_layers_follow: ({ paint }) => paint ? { paint } : {},
    mesh_clean: ({ mesh }) => ({ blob: mesh, vertices: 650, triangles: 1200 }),
    mesh_decimate: ({ mesh }) => ({ blob: mesh, vertices: 650, triangles: 1200 }),
    mesh_retopo: ({ mesh }) => ({ blob: mesh, vertices: 650, triangles: 1200 }),
    mesh_compact: ({ mesh }) => ({ blob: mesh, stats: {} }),
    mesh_merge: ({ meshes }) => ({ blob: meshes[0] }),
    mesh_double_sided: ({ mesh }) => ({ blob: mesh }),
    mesh_outline_hull: ({ mesh }) => ({ blob: mesh }),
    mesh_transform: ({ mesh, matrix }) => {
      assert.ok(Array.isArray(matrix) && matrix.length === 16, "mesh_transform requires 16-element matrix");
      return { blob: mesh };
    },
    mesh_align_canonical: () => ({ matrix: IDENTITY_MATRIX, info: { height_m: 1.8 } }),
    mesh_align_object: () => ({ matrix: IDENTITY_MATRIX, info: { size: [0.5, 0.3, 1.0] } }),
    mesh_sdf_carve: ({ mesh }) => ({ blob: mesh, carved: true, bounds: 1.0 }),
    mesh_suggest_cuts: () => ({ cuts: [{ shape: "plane", center: [0, 0.5, 0], normal: [0, 1, 0] }] }),
    geometry_capture_displacement: () => ({ pos: [0, 0, 0], disp: [1, 0, 0], nrm: [0, 1, 0] }),
    geometry_sample_displacement: () => ({}),
    mesh_render_views: ({ views }) => ({
      views: (views || []).map((v) => {
        const label = typeof v === "string" ? v : v.label;
        assert.ok(VALID_PREVIEW_VIEWS.has(label), `Invalid preview3d view name '${label}'`);
        return { label, blob: createBlob(PNG_BYTES) };
      }),
      faces: 1200,
      textured: true,
    }),
    mesh_ray_pick: () => ({ hit: true, position: [0, 1.1, 0.2], normal: [0, 0, 1], face_index: 42, uv: [0.5, 0.5] }),
    mesh_unwrap_uv: ({ mesh }) => ({ blob: mesh, vertices: 650, uvs: 650 }),
    mesh_relayout_uv: ({ mesh, uv_layout }) => {
      assert.equal(typeof uv_layout, "string", "mesh_relayout_uv requires string 'uv_layout'");
      return { blob: mesh, stats: {} };
    },
    mesh_remap_bake: ({ new_mesh }) => ({ blob: new_mesh }),
    mesh_bake_views: ({ mesh, views }) => {
      assert.ok(Array.isArray(views) && views.length > 0 && views.every((v) => v && typeof v.$blob === "string"), "mesh_bake_views requires array of image blobs");
      return { blob: mesh, bake_seen: createBlob(PNG_BYTES) };
    },
    image_sample_rgb_alpha: () => ({ atlas: null }),
    mesh_camera_info: () => ({ camera_info: [21, 12, 15, 18, 43, 37] }),
    image_silhouette_rgb: ({ image }) => ({ blob: image }),
    mesh_active_views: () => ({ cameras: Array.from({ length: 6 }, (_, i) => [i * 60, 0]), weights: [1, 1, 1, 1, 1, 1] }),
    mesh_render_mv_layouts: () => ({
      pos_blobs: Array.from({ length: 6 }, () => createBlob(PNG_BYTES)),
      nrm_blobs: Array.from({ length: 6 }, () => createBlob(PNG_BYTES)),
      depth_blobs: Array.from({ length: 6 }, () => createBlob(PNG_BYTES)),
      views: 6,
    }),
    mesh_mv_guides: () => ({ guides: Array.from({ length: 6 }, () => createBlob(PNG_BYTES)) }),
    tex_post: ({ mesh }) => ({ blob: mesh }),
    geometry_project_texture: ({ image }) => {
      assert.ok(image && typeof image.$blob === "string", "geometry_project_texture requires an image blob");
      return { blob: image };
    },
    mesh_rig_prepare: ({ mesh }) => ({ blob: mesh }),
    mesh_rig_read: ({ mesh }) => {
      const u8 = readBlobBytes(mesh);
      const doc = u8.length >= 20 && u8[0] === 0x67 ? JSON.parse(new TextDecoder().decode(u8.subarray(20, 20 + new DataView(u8.buffer, u8.byteOffset).getUint32(12, true)))) : {};
      const hasSkins = Array.isArray(doc.skins) && doc.skins.length > 0;
      const bones = hasSkins ? ["Hips", "Spine", "Head"] : [];
      return {
        bones,
        joints: bones.map((name, i) => ({ name, head: [0, 0.9 + i * 0.3, 0] })),
        rest_pose: {},
        hips_y: 0.9,
      };
    },
    mesh_rig_wiggle: ({ mesh }) => ({ blob: mesh }),
    geometry_weight_structure: () => ({ names: ["Hips", "Spine"], parents: [-1, 0], vertex_count: 650, fixes: null }),
    geometry_edit_weight_rows: () => ({ edits: createBlob(NPZ_BYTES), changed: 12, carried: 1 }),
    geometry_relocate_weight_rows: ({ fixes }) => ({ edits: fixes, before: 1 }),
    geometry_apply_weight_edits: ({ mesh }) => ({ blob: mesh, report: { status: "ok", count: 1, applied: 1 } }),
    mesh_anim_retarget: () => ({ clips: [{ id: "walk_cycle", name: "Walk_Cycle", blob: createBlob(NPZ_BYTES) }] }),
    mesh_anim_embed: ({ mesh, clips, replace }) => {
      const u8 = readBlobBytes(mesh);
      const doc = JSON.parse(new TextDecoder().decode(u8.subarray(20, 20 + new DataView(u8.buffer, u8.byteOffset).getUint32(12, true))));
      const existing = replace ? [] : (Array.isArray(doc.animations) ? doc.animations : []);
      const nextAnims = [];
      const seen = new Set();
      for (const c of clips || []) {
        assert.ok(c && typeof c.id === "string" && c.blob && typeof c.blob.$blob === "string", "mesh_anim_embed clips must have { id, blob }");
        nextAnims.push({ name: c.id, extras: { duration_s: 1.5 } });
        seen.add(c.id);
      }
      for (const a of existing) {
        if (!seen.has(a.name)) nextAnims.push(a);
      }
      doc.animations = nextAnims;
      return { blob: createBlob(makeGlbBytes(doc)), clips: nextAnims.map((a) => a.name) };
    },
    mesh_parts_detect: () => ({
      parts: [
        { id: "body", name: "Body", role: "spin", axis: "y", pivot: [0, 0.2, 0], face_count: 400 },
        { id: "wheel", name: "Wheel", role: "spin", axis: "x", pivot: [0.3, 0.1, 0], face_count: 180 },
      ],
    }),
    mesh_split_uv_rect: ({ mesh, texture }) => {
      assert.ok(texture && typeof texture.$blob === "string", "mesh_split_uv_rect requires texture blob");
      return { blob: mesh };
    },
    mesh_render_icons: ({ sizes }) => {
      const icons = {};
      for (const sz of sizes) icons[String(sz)] = createBlob(PNG_BYTES);
      return { icons };
    },
    zip_create: ({ entries }) => {
      assert.ok(entries && typeof entries === "object" && !Array.isArray(entries), "zip_create requires plain entries object");
      const raw = new TextEncoder().encode(`ZIP:${Object.keys(entries).join(",")}`);
      return { blob: createBlob(raw), bytes: raw.length };
    },
    ...kernelOverrides,
  };

  // Real artifact invalidation simulator matching studio-kernel/src/artifacts.rs:
  // deletes each requested artifact + all transitive dependents scoped to activeVariant.
  const invalidate = (ids, { variant = activeVariant } = {}) => {
    const list = Array.isArray(ids) ? ids : [ids];
    const toRemove = new Set(list);
    let grew = true;
    while (grew) {
      grew = false;
      for (const [id, art] of Object.entries(allArtifacts)) {
        if (!toRemove.has(id) && Array.isArray(art.dependsOn) && art.dependsOn.some((d) => toRemove.has(d))) {
          toRemove.add(id);
          grew = true;
        }
      }
    }
    const deleted = [];
    for (const id of toRemove) {
      const art = allArtifacts[id];
      if (!art) continue;
      for (const rel of art.files || []) {
        if (art.scopedToVariant) {
          const store = variantFiles.get(variant);
          const prefix = `${owner}/`;
          if (store && rel.startsWith(prefix)) {
            const fname = rel.slice(prefix.length);
            if (store.delete(fname)) deleted.push(`variants/${variant}/${rel}`);
          }
        } else {
          const prefix = `data/${owner}/`;
          if (rel.startsWith(prefix)) {
            const fname = rel.slice(prefix.length);
            if (projectFiles.delete(fname)) deleted.push(rel);
          }
        }
      }
    }
    invalidatedLog.push({ ids: list, expanded: Array.from(toRemove), deleted, variant });
    return deleted;
  };

  const ndFn = Object.assign(
    (dtype, shape, data) => ({ $nd: { dtype, shape }, data }),
    {
      withTemporaryArrays: (run) => run(),
      array: (value) => value,
      fromBlob: (blob, dtype, shape) => ({
        $nd: { dtype, shape },
        blob,
        toImage: () => createBlob(PNG_BYTES),
      }),
      savezCompressed: () => createBlob(NPZ_BYTES),
    },
  );
  let extData = {};
  const ctx = {
    nd: ndFn,
    me: {
      id: `plugin:${owner}`,
      name: owner,
      title: owner,
      settings: () => ({
        uv_layout_character: "xatlas", uv_layout_prop: "xatlas",
        decimate_planar_character: 0.002, decimate_planar_prop: 0.002, bake_front_weight: 1,
        bake_fill: "flat", bake_leak_fix: "on", bake_seam_blend: 0, bake_view_falloff: 6,
        paint_backend: "anima_mvpaint",
      }),
      data: makeBroker(new Map()),
      modelHas: (id) => installedSet.has(id),
      modelList: () => [],
      modelMetadata: () => null,
      modelPath(id) {
        const installed = installedSet.has(id);
        return { installed, token: installed ? `$model:${id}` : null };
      },
    },
    project: {
      info: () => ({ kind, title: projectTitle, name: projectPath, path: projectPath }),
      data: () => ({ ...projectData }),
      setData(patch) {
        projectData = { ...projectData, ...patch };
      },
      ext: () => ({ ...extData }),
      setExt(patch) {
        extData = { ...extData, ...patch };
      },
      activeVariant: () => activeVariant,
      setActiveVariant(vid) {
        if (!variantFiles.has(vid)) throw new MockActionError(`Missing variant ${vid}`, { code: "not_found" });
        activeVariant = vid;
      },
      listVariants: () => Array.from(variantFiles.keys()),
      createVariant(vid) {
        if (!variantFiles.has(vid)) variantFiles.set(vid, new Map());
      },
      deleteVariant(vid) {
        variantFiles.delete(vid);
        if (activeVariant === vid) activeVariant = "default";
      },
      renameVariant(oldId, newId) {
        const cur = variantFiles.get(oldId) || new Map();
        variantFiles.delete(oldId);
        variantFiles.set(newId, cur);
        if (activeVariant === oldId) activeVariant = newId;
      },
      setTitle(t) {
        projectTitle = t;
      },
    },
    projectData: makeBroker(projectFiles),
    variantData: (vid) => {
      if (!variantFiles.has(vid)) variantFiles.set(vid, new Map());
      return makeBroker(variantFiles.get(vid));
    },
    blobs: {
      create: createBlob,
      read: readBlobBytes,
      size: (h) => readBlobBytes(h).length,
      drop: (h) => blobs.delete(h.$blob),
    },
    exports: {
      write(name, bytes) { exportsStore.set(name, new Uint8Array(bytes)); },
      writeText(name, text) { exportsStore.set(name, new TextEncoder().encode(text)); },
      writeBlob(name, handle) { exportsStore.set(name, readBlobBytes(handle)); },
      list: () => Array.from(exportsStore.keys()),
    },
    library: {
      readAssetBlob(pPath, assetId) {
        const key = `${pPath}::${assetId}`;
        if (libraryAssets.has(key)) return createBlob(libraryAssets.get(key));
        if (libraryAssets.has(assetId)) return createBlob(libraryAssets.get(assetId));
        throw new MockActionError(`Asset '${assetId}' not found`, { code: "not_found" });
      },
    },
    artifacts: {
      invalidate, evaluate: () => ({}),
      async write(id, { files, data }, { variant }) {
        const depends = Object.keys(allArtifacts).filter((key) => allArtifacts[key].dependsOn?.includes(id));
        if (depends.length) invalidate(depends, { variant });
        const broker = ctx.variantData(variant);
        for (const [name, handle] of Object.entries(files)) broker.writeBlob(name.slice(owner.length + 1), handle);
        const metadata = projectData.variants[variant] || {};
        projectData.variants[variant] = { ...metadata, ...data };
        return { invalidated: depends };
      },
    },
    async call(id, args = {}) {
      if (callHandler) {
        const res = await callHandler(id, args, ctx);
        if (res !== undefined) return res;
      }
      if (id === "studio.quality") {
        assert.deepEqual(args, {});
        return { quality: "standard" };
      }
      const capActions = {
        ...animaPlugin.actions,
        ...hunyuan3dPlugin.actions,
        ...skintokensPlugin.actions,
        ...palettePlugin.actions,
      };
      if (capActions[id]) return capActions[id].run(ctx, args);
      throw new MockActionError(`Unknown action '${id}'.`, { code: "not_found" });
    },
    progress() {},
    cancelled: cancelledFn,
    log() {},
    kernels: defaultKernels,
    gpu: {
      vram: () => ({ steam_deck: false, policy: { low_vram: false } }),
      lastRun: () => ({}),
      withTurn: async (fn) => fn(),
      async call(endpoint, body) {
        gpuCalls.push({ endpoint, body });
        if (gpuHandler) return gpuHandler(endpoint, body, { createBlob });
        if (endpoint === "/anima/generate") {
          assert.ok(body.models && body.models.dit_path && body.models.text_path && body.models.vae_path, "/anima/generate requires body.models");
          assert.ok(body.out_path && body.out_path.$out_file === ".png", "/anima/generate requires out_path.$out_file");
          return { ok: true, $out_blobs: { out_path: createBlob(PNG_BYTES) } };
        }
        if (endpoint === "/hy3d/generate") {
          assert.ok(body.model_dir && body.image_path && body.image_path.$blob_file, "/hy3d/generate requires model_dir and image_path.$blob_file");
          assert.ok(body.out_glb && body.out_glb.$out_file === ".glb", "/hy3d/generate requires out_glb.$out_file");
          return { ok: true, $out_blobs: { out_glb: createBlob(makeGlbBytes()) } };
        }
        if (endpoint === "/paint/hunyuan") {
          assert.ok(body.model_dir && Array.isArray(body.normal_paths) && Array.isArray(body.position_paths), "/paint/hunyuan requires model_dir, normal_paths, position_paths");
          assert.ok(Array.isArray(body.out_paths) && body.out_paths.length > 0, "/paint/hunyuan requires out_paths");
          const outBlobs = {};
          for (let i = 0; i < body.out_paths.length; i++) {
            const key = body.out_paths[i]?.$out_file?.key || `view_${i}`;
            outBlobs[key] = createBlob(PNG_BYTES);
          }
          return { ok: true, $out_blobs: outBlobs };
        }
        if (endpoint === "/anima/mvpaint") {
          assert.ok(body.models && body.adapter_path && Array.isArray(body.pos_paths) && Array.isArray(body.nrm_paths), "/anima/mvpaint requires models, adapter_path, pos_paths, nrm_paths");
          assert.ok(Array.isArray(body.out_paths) && body.out_paths.length > 0, "/anima/mvpaint requires out_paths");
          const outBlobs = {};
          for (let i = 0; i < body.out_paths.length; i++) {
            const key = body.out_paths[i]?.$out_file?.key || `view_${i}`;
            outBlobs[key] = createBlob(PNG_BYTES);
          }
          return { ok: true, $out_blobs: outBlobs };
        }
        if (endpoint === "/rig/generate") {
          const allowed = new Set(["model_dir", "mesh_path", "skeleton_path", "out_path", "humanoid", "beams"]);
          for (const k of Object.keys(body)) {
            assert.ok(allowed.has(k), `/rig/generate unexpected field '${k}' (deny_unknown_fields)`);
          }
          assert.match(body.model_dir, /\/F16$/);
          assert.ok(body.mesh_path && body.mesh_path.$blob_file, "/rig/generate requires mesh_path.$blob_file");
          assert.ok(body.out_path && body.out_path.$out_file === ".glb", "/rig/generate requires out_path.$out_file");
          return {
            ok: true,
            $out_blobs: { out_path: createBlob(makeGlbBytes({ asset: { version: "2.0" }, skins: [{ joints: [0, 1, 2] }] })) },
          };
        }
        throw new Error(`Unexpected GPU endpoint: ${endpoint}`);
      },
    },
    runHooks: hookHandler
      ? async (stage, payload) => {
          hookCalls.push({ stage, payload });
          return hookHandler(stage, payload, { createBlob });
        }
      : async (_stage, payload) => payload,
    log() {},
    _state: { projectFiles, variantFiles, exportsStore, invalidatedLog, gpuCalls, hookCalls, createBlob },
  };
  projectData = await (kind === "prop" ? propInitData(ctx) : characterInitData(ctx));
  return ctx;
}

// -------------------------------------------------------------------------------------------------
// 1. Manifest, Hygiene & definePlugin Contract Tests

test("manifests, model specs (GGUF direct download, zero .bin), and hygiene rules", () => {
  const conceptToml = fs.readFileSync(path.join(ROOT, "plugins", "concept", "plugin.toml"), "utf8");
  const lowpolyToml = fs.readFileSync(path.join(ROOT, "plugins", "lowpoly", "plugin.toml"), "utf8");
  const animaToml = fs.readFileSync(path.join(ROOT, "plugins", "anima", "plugin.toml"), "utf8");
  const hy3dToml = fs.readFileSync(path.join(ROOT, "plugins", "hunyuan3d", "plugin.toml"), "utf8");
  const skinToml = fs.readFileSync(path.join(ROOT, "plugins", "skintokens", "plugin.toml"), "utf8");
  const palToml = fs.readFileSync(path.join(ROOT, "plugins", "palette", "plugin.toml"), "utf8");

  for (const [name, text] of [
    ["concept", conceptToml], ["lowpoly", lowpolyToml], ["anima", animaToml],
    ["hunyuan3d", hy3dToml], ["skintokens", skinToml], ["palette", palToml],
  ]) {
    assert.match(text, /^api\s*=\s*"1"/m, `${name}: api must be "1"`);
    const root = text.split(/\r?\n\[/)[0];
    if (/^default\s*=/m.test(root)) {
      assert.match(root, /^default\s*=\s*"(on|off)"\s*$/m, `${name}: default must be on or off`);
    }
    assert.match(root, /^default\s*=\s*"on"$/m, `${name}: must start on`);
  }
  for (const [name, text] of [["lowpoly", lowpolyToml], ["hunyuan3d", hy3dToml], ["skintokens", skinToml]]) {
    assert.match(text, /extra_data_types\s*=\s*\[[^\]]*"\.glb"/, `${name}: must allow .glb`);
  }

  assert.match(conceptToml, /^requires\s*=\s*\["anima", "palette", "shared-2d"\]/m);
  assert.doesNotMatch(conceptToml, /^\[models\./m, "concept/plugin.toml must delegate models to capability plugins");
  assert.match(lowpolyToml, /^requires\s*=\s*\["anima", "palette", "hunyuan3d", "skintokens", "shared-2d"\]/m);
  assert.doesNotMatch(lowpolyToml, /^\[models\./m, "lowpoly/plugin.toml must delegate models to capability plugins");
  assert.match(animaToml, /\[models\.anima\][^\[]*dir = "anima"/);
  assert.match(skinToml, /\[models\.skintokens\][^\[]*dir = "skintokens"/);
  assert.match(skinToml, /path = "mesh-encoder\.gguf"/);

  // HunyuanPaint MUST use GGUF direct download and ZERO .bin references.
  assert.match(hy3dToml, /\[models\.hy3d_paint\]/);
  assert.match(hy3dToml, /diffusion_pytorch_model-q8_0\.gguf/);
  assert.doesNotMatch(hy3dToml, /\.bin\b/i, "hunyuan3d/plugin.toml must not reference legacy .bin files");

  // PixelAlphaTAE must be declared under anima_adapters.
  assert.match(animaToml, /pixel_alpha_tae\.safetensors/);

  // Scan every plugin file for banned phrasing, forbidden QuickJS globals, and personal paths.
  const scanDirs = ["concept", "lowpoly", "anima", "hunyuan3d", "skintokens", "palette"].map((p) => path.join(ROOT, "plugins", p));
  const files = [];
  for (const dir of scanDirs) {
    for (const ent of fs.readdirSync(dir, { recursive: true })) {
      const full = path.join(dir, ent);
      if (fs.statSync(full).isFile()) files.push(full);
    }
  }
  assert.ok(files.length >= 20);
  const bannedPhraseRe = new RegExp(`game${"-"}ready`, "i");
  const localPathRe = new RegExp(`C:${"\\\\"}Users${"\\\\"}|F:${"\\\\"}poly${"sprite"}`, "i");
  for (const full of files) {
    const content = fs.readFileSync(full, "utf8");
    const rel = path.relative(ROOT, full);
    const relPosix = rel.replace(/\\/g, "/");
    assert.doesNotMatch(content, bannedPhraseRe, `${rel} contains banned phrase`);
    if (!relPosix.includes("/ui/")) {
      assert.doesNotMatch(content, /\b(console\.|setTimeout|setInterval|structuredClone|SharedArrayBuffer)\b/, `${rel} uses forbidden QuickJS global`);
    }
    assert.doesNotMatch(content, localPathRe, `${rel} contains machine-local path`);
  }
});

test("definePlugin contracts: concept + lowpoly split, primaryScreens [], screens, slots, stages, artifacts, and actions", () => {
  for (const [name, plug] of [["concept", conceptPlugin], ["lowpoly", lowpolyPlugin]]) {
    assert.ok(plug.projectKinds.character, `${name}: missing character kind`);
    assert.ok(plug.projectKinds.prop, `${name}: missing prop kind`);
    assert.deepEqual(plug.projectKinds.character.primaryScreens, [], `${name}: character primaryScreens must be []`);
    assert.deepEqual(plug.projectKinds.prop.primaryScreens, [], `${name}: prop primaryScreens must be []`);
  }

  assert.equal(conceptPlugin.screens.concept.primary, true);
  assert.equal(conceptPlugin.screens.concept.order, 10);
  assert.equal(conceptPlugin.screens.portraits, undefined, "old portraits screen must be retired from concept");
  assert.equal(conceptPlugin.screens.scenes, undefined, "old scenes screen must be retired from concept");
  assert.equal(lowpolyPlugin.screens["3d"].primary, true);
  assert.equal(lowpolyPlugin.screens["3d"].order, 20);
  assert.equal(lowpolyPlugin.screens.concept, undefined);
  assert.equal(lowpolyPlugin.screens.portraits, undefined);
  assert.equal(lowpolyPlugin.screens.scenes, undefined);

  for (const sl of ["3d.rail", "3d.sidebar", "3d.panel"]) {
    assert.ok(lowpolyPlugin.slots[sl], `missing slot '${sl}'`);
  }
  for (const st of ["concept.post"]) {
    assert.ok(conceptPlugin.stages[st], `concept missing stage '${st}'`);
  }
  for (const st of ["export.outfit", "uv.charts", "outfit.warnings", "mesh.post", "texture.post"]) {
    assert.ok(lowpolyPlugin.stages[st], `lowpoly missing stage '${st}'`);
  }

  // Zero overlap between concept and lowpoly actions, artifacts, steps, routes, or stages.
  const overlap = (a, b) => Object.keys(a || {}).filter((k) => k in (b || {}));
  assert.deepEqual(overlap(conceptPlugin.actions, lowpolyPlugin.actions), []);
  assert.deepEqual(overlap(conceptPlugin.artifacts, lowpolyPlugin.artifacts), []);
  assert.deepEqual(overlap(conceptPlugin.steps, lowpolyPlugin.steps), []);
  assert.deepEqual(overlap(conceptPlugin.routes, lowpolyPlugin.routes), []);
  assert.deepEqual(overlap(conceptPlugin.stages, lowpolyPlugin.stages), []);

  for (const [pluginName, plug] of [["concept", conceptPlugin], ["lowpoly", lowpolyPlugin]]) {
    const allArtifacts = plug.artifacts || {};
    for (const [id, art] of Object.entries(allArtifacts)) {
      for (const dep of art.dependsOn || []) {
        assert.ok(allArtifacts[dep], `${pluginName}: artifact '${id}' depends on undeclared '${dep}'`);
      }
    }

    const allActions = plug.actions || {};
    for (const [id, a] of Object.entries(allActions)) {
      assert.ok(["read", "project", "global"].includes(a.effect), `${pluginName}: action '${id}' invalid effect '${a.effect}'`);
      assert.equal(typeof a.run, "function", `${pluginName}: action '${id}' missing run handler`);
      assert.ok(typeof a.doc === "string" && a.doc.length > 0, `${pluginName}: action '${id}' missing doc`);
      if (a.effect === "project") {
        assert.ok(["snapshot", "keep", "clear"].includes(a.undo), `${pluginName}: project action '${id}' missing valid undo policy`);
      } else {
        assert.ok(!a.writes || a.writes.length === 0, `${pluginName}: non-project action '${id}' must not declare writes`);
        assert.equal(a.versionLabel, undefined, `${pluginName}: non-project action '${id}' must not set versionLabel`);
      }
      for (const w of a.writes || []) {
        assert.ok(allArtifacts[w], `${pluginName}: action '${id}' writes undeclared artifact '${w}'`);
      }
      if (a.http) {
        const specs = Array.isArray(a.http) ? a.http : [a.http];
        for (const s of specs) {
          const routePath = s.split(" ")[1];
          assert.ok(!routePath.startsWith("/api/"), `${pluginName}: action '${id}' route must not start with /api/: ${s}`);
        }
      }
      assert.equal(a.asset, undefined, `${pluginName}: plugin action '${id}' must not set asset flag`);
    }
  }
});

// -------------------------------------------------------------------------------------------------
// 2. Project Initialization & Section 3.5 Generic summarize (Both ON, Concept-only, Lowpoly-only)

test("Make Default exchanges complete outfits and detaches a transferred skin", async () => {
  const ctx = await makeMockCtx();
  const swap = lowpolyPlugin.actions["outfits.make_default"];
  assert.equal(swap.undo, "snapshot");
  assert.equal(swap.agent, true);
  const base = ctx.variantData("default"), other = ctx.variantData("winter");
  base.writeText("rigged_mesh.glb", "original");
  other.writeText("rigged_mesh.glb", "transferred");
  other.writeText("views/refined/view_0.png", "front");
  base.writeText("weight_fixes.npz", "weights");
  ctx.project.createVariant("coat");
  const coat = { id: "coat", outfit_kind: "garment", skeleton_source: "default", rig_info: { base_skeleton_sig: "old" } };
  const original = { id: "default", name: "Summer", rig_info: { preset: "free" } };
  const winter = { id: "winter", name: "Snow", tpose_build: { height: 1 }, tpose_seed: 42,
    rig_mode: "base", skeleton_source: "default", rig_info: { preset: "free", skeleton_source: "default", base_skeleton_sig: "old" } };
  ctx.project.setData({ variants: { default: original, winter, coat } });
  assert.throws(() => swap.run(ctx, { variant: "coat" }), /full outfit/);
  assert.throws(() => swap.run(ctx, { variant: "default" }), /full outfit/);
  const state = await swap.run(ctx, { variant: "winter" });
  assert.equal(state.variants.find(row => row.id === "coat").base_skeleton_stale, true);
  assert.equal(ctx.project.activeVariant(), "winter");
  assert.deepEqual(ctx.project.data().variants, {
    default: { ...winter, id: "default", rig_mode: "free", skeleton_source: null, rig_info: { preset: "free" } },
    winter: { ...original, id: "winter" }, coat,
  });
  assert.equal(base.readText("rigged_mesh.glb"), "transferred");
  assert.equal(other.readText("rigged_mesh.glb"), "original");
  assert.equal(base.readText("views/refined/view_0.png"), "front");
  assert.equal(other.readText("weight_fixes.npz"), "weights");
  assert.ok(!base.exists("weight_fixes.npz") && !other.exists("views/refined/view_0.png"));

  let meshes;
  const hero = await makeMockCtx({ hookHandler: async (stage, files) => {
    if (stage === "export.files") meshes = Object.keys(files).filter(name => name.endsWith(".glb"));
    return files;
  } });
  hero.project.setData({ character: { character_name: "Hero" } });
  const actions = lowpolyPlugin.actions;
  const created = await actions["outfits.create"].run(hero, { name: "Variant 2" });
  const variant = created.active_variant;
  await actions["outfits.create"].run(hero, { name: "Coat", outfit_kind: "garment" });
  hero.project.setActiveVariant(variant);
  hero.project.listVariants = () => Array.from(hero._state.variantFiles.keys()).sort();
  const before = structuredClone(hero.project.data().variants);
  for (const id of ["default", variant]) hero.variantData(id).write("base_mesh.glb", makeGlbBytes());
  const bundle = () => lowpolyPlugin.routes["GET /export/bundle"].run(hero, {
    queryParams: { variants: ["default," + variant], engine: ["three"] },
  });
  await swap.run(hero, { variant });
  await bundle();
  assert.deepEqual(meshes, ["hero_default_outfit.glb", "hero_variant_2.glb"]);
  await swap.run(hero, { variant });
  assert.deepEqual(hero.project.data().variants, before);
  await actions["outfits.update"].run(hero, { variant: "default", name: "Winter Jacket" });
  await actions["outfits.update"].run(hero, { variant, name: "Winter-Jacket" });
  await swap.run(hero, { variant });
  await bundle();
  assert.deepEqual(meshes, ["hero_winter_jacket.glb", "hero_winter_jacket_variant_2.glb"]);
});

test("character & prop initData/initVariant and Section 3.5 summarize manifest", async () => {
  const ctx = await makeMockCtx({ owner: "lowpoly", kind: "character" });
  const charInit = ctx.project.data();
  assert.equal(charInit.character.gender_tag, "1other");
  assert.deepEqual(charInit.post_cfg.palette_swap, { source: "none" });
  assert.ok(charInit.variants.default);
  assert.equal(characterInitVariant(null, "summer").name, "summer");

  const pctx = await makeMockCtx({ owner: "lowpoly", kind: "prop", title: "Chest" });
  const propInit = pctx.project.data();
  assert.equal(propInit.character.category, "other");
  assert.equal(propInit.clips, undefined, "fresh prop must not seed character clips");
  assert.equal(propInitVariant(null, "damaged").name, "damaged");

  // Lowpoly-only summary with rigged mesh + clips
  ctx.projectData.write("thumb.png", PNG_BYTES);
  ctx.variantData("default").write("tpose.png", PNG_BYTES);
  ctx.variantData("default").write(
    "rigged_mesh.glb",
    makeGlbBytes({
      asset: { version: "2.0" },
      skins: [{ joints: [0, 1, 2] }],
      animations: [{ name: "Idle_Breathe", extras: { duration_s: 2.4 } }],
    }),
  );

  const summary = lowpolyPlugin.projectKinds.character.summarize(ctx, { kind: "character" });
  assert.equal(summary.stage, "Rigged");
  assert.equal(summary.thumb_asset_id, "thumb");
  const ids = summary.assets.map((a) => a.id);
  for (const id of ["thumb", "variant:default/mesh"]) {
    assert.ok(ids.includes(id), `lowpoly summary missing '${id}'`);
  }
  const meshAsset = summary.assets.find((a) => a.id === "variant:default/mesh");
  assert.equal(meshAsset.type, "mesh/glb");
  assert.equal(meshAsset.rel_path, "variants/default/lowpoly/rigged_mesh.glb");
  assert.equal(meshAsset.meta.height_m, null);
  assert.deepEqual(meshAsset.meta.bones, []);
  assert.deepEqual(meshAsset.meta.clips, [{ name: "Idle_Breathe", duration_s: 0 }]);

  // Prop summary with aligned mesh, parts, and icons
  pctx.variantData("default").write("base_mesh.glb", makeGlbBytes());
  pctx.variantData("default").write("icons/icon_64.png", PNG_BYTES);
  pctx.variantData("default").writeJson("icons/icons.json", { sizes: [64], entries: { 64: { size: 64 } } });
  const psummary = lowpolyPlugin.projectKinds.prop.summarize(pctx, { kind: "prop" });
  assert.equal(psummary.stage, "Mesh");
  const pMesh = psummary.assets.find((a) => a.id === "variant:default/mesh");
  assert.equal(pMesh.type, "mesh/glb");
  assert.equal(pMesh.meta.category, "other");
  assert.deepEqual(pMesh.meta.clips, []);
  assert.ok(psummary.assets.some((a) => a.id === "variant:default/icon:64" && a.type === "image/png"));

  // Concept-only summary (lowpoly disabled): still produces concept asset + fallback thumb!
  let summarizeHookStage = null;
  const cctx = await makeMockCtx({
    owner: "concept",
    kind: "character",
    hookHandler: async (stage, payload) => {
      summarizeHookStage = stage;
      const hk = conceptPlugin.hooks.find((h) => h.stage === "project.summarize");
      return hk.run(cctx, payload);
    },
  });
  cctx.projectData.write("concept.png", PNG_BYTES);
  const csummary = await conceptPlugin.projectKinds.character.summarize(cctx, { kind: "character" });
  assert.equal(summarizeHookStage, "project.summarize");
  assert.equal(csummary.stage, "Concept");
  assert.equal(csummary.thumb_asset_id, "concept");
  assert.ok(csummary.assets.some((a) => a.id === "concept" && a.rel_path === "data/concept/concept.png"));
});

// -------------------------------------------------------------------------------------------------
// 3. Artifact Dependency Invalidation (Scoped to Active Variant)

test("agent replies summarize editor snapshots and preserve the selected outfit", async () => {
  const ctx = await makeMockCtx();
  const actions = lowpolyPlugin.actions;
  const created = lowpolyPlugin.agentReply(await actions.create_outfit.run(ctx, { name: "Winter" }));
  assert.equal(created.outfit_id, "winter");
  assert.equal(created.variants, undefined);
  await actions["outfits.select"].run(ctx, { variant: "default" });
  const args = { variant: "winter", name: "Coat" };
  const renamed = await actions["outfits.update"].run(ctx, args);
  assert.equal(lowpolyPlugin.agentReply(renamed, args).name, "Coat");
  assert.equal(renamed.variants.find(row => row.id === "winter").name, "Coat");
  const selected = lowpolyPlugin.agentReply(await actions.select_outfit.run(ctx, { outfit_id: "winter" }));
  assert.equal(selected.name, "Coat");
  assert.equal(selected.status.has_rigged_mesh, false);
  assert.equal(selected.details, "project.data.variants.winter");
  assert.equal(selected.variants, undefined);
  const state = await actions["outfits.select"].run(ctx, { variant: "default" });
  assert.equal(state.variants.length, 2);
  const deleted = await actions["outfits.delete"].run(ctx, { variant: "winter" });
  assert.equal(deleted.active_variant, "default");
  assert.equal(deleted.variants.length, 1);
  const conceptCtx = await makeMockCtx({ owner: "concept" });
  const concept = conceptPlugin.agentReply(await conceptPlugin.actions.set_identity.run(conceptCtx, { notes: "Hero" }));
  assert.equal(concept.variants, undefined);
  assert.ok(concept.details.includes("project.data.character"));
  const full = await conceptPlugin.actions["character.meta"].run(conceptCtx, { notes: "Hero" });
  assert.ok(Array.isArray(full.variants));
});

test("replacing base_mesh invalidates downstream UV/bake/texture/rig BEFORE writing and scopes to active variant", async () => {
  const ctx = await makeMockCtx({ kind: "character" });
  ctx.variantData("default").write("tpose.png", PNG_BYTES);

  // Seed default variant with full downstream chain + second variant "alt" that must survive untouched.
  for (const f of ["base_mesh.glb", "uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb", "rigged_mesh.glb"]) {
    ctx.variantData("default").write(f, makeGlbBytes());
  }
  ctx.project.createVariant("alt");
  ctx.variantData("alt").write("textured_mesh.glb", makeGlbBytes());

  const res = await lowpolyPlugin.actions["mesh.generate"].run(ctx, { max_faces: 2000 });
  assert.equal(res.ok, true);
  assert.deepEqual(ctx._state.invalidatedLog[0].ids, ["base_mesh", "paint_views"]);

  // Fresh base_mesh.glb exists, stale downstream files on default were wiped!
  assert.equal(ctx.variantData("default").exists("base_mesh.glb"), true);
  assert.equal(ctx.variantData("default").exists("uv_mesh.glb"), true);
  assert.equal(ctx.variantData("default").exists("baked_raw.glb"), false);
  assert.equal(ctx.variantData("default").exists("textured_mesh.glb"), false);
  assert.equal(ctx.variantData("default").exists("rigged_mesh.glb"), false);
  // Other variant untouched!
  assert.equal(ctx.variantData("alt").exists("textured_mesh.glb"), true);
});

// -------------------------------------------------------------------------------------------------
// 4. Anima 2D Payloads, PixelAlphaTAE, Prompts & LoRA Triggers

// Worker payloads and decoder selection run through the CPU stand-in HTTP suites.
test("2D prompt helpers, LoRA strength, dimensions and PAPify", () => {
  // Prompt & tag helpers
  assert.deepEqual(splitTopCommas("(pixel art:1.2), knight, blue cloak"), ["(pixel art:1.2)", " knight", " blue cloak"]);
  assert.equal(canonTag("(Pixel_Art:1.3)"), "(pixel art:1.3)");
  assert.equal(tagPresent("pixel art", "(pixel art:1.2), knight"), true);
  assert.equal(hasExplicitNonGreyBg("knight, dark background"), true);
  assert.equal(hasExplicitNonGreyBg("knight, simple background"), false);
  assert.match(withAutoNegatives("blurry", true), /drop shadow/);
  assert.deepEqual(applyStrengthScales([["loras/a.safetensors", 0.8]], { "loras/a.safetensors": { strength: 0.5 } }), [["loras/a.safetensors", 0.4]]);
  assert.deepEqual(tposeSize("1:1", 0.5), [704, 704]);
  assert.deepEqual(sceneDefaultSize("16:9"), [1344, 768]);
  assert.doesNotMatch(composeTposePrompt("front view", "character", { appearance_tags: "silver hair" }, false, true).prompt, /dynamic pose|pixel art/i);
  const winter = composeTposePrompt("front view, brown boots", "character",
    { gender_tag: "1girl", appearance_tags: "cat ears, summer dress" }, true, true,
    { outfit_prompt: "green winter jacket, dark jeans, boots", outfit_negative: "dress, boots" });
  assert.equal(winter.prompt, "1girl, cat ears, front view\n\ngreen winter jacket, dark jeans, boots");
  const applied = applyAutoPromptTags("mage", [["loras/pixel_art.safetensors", 1]], true);
  assert.match(applied, /pixel art/);
  const pap = papifyPayload({ source: "saved", origin: { kind: "mine", id: "decafbad" }, ramps: [{ colors: ["#000000", "#ffffff"] }] });
  assert.deepEqual(pap.palette_rgb, [[0, 0, 0], [255, 255, 255]]);
  assert.equal(pap.block_size, 4);
});

test("From Concept removes avoided clothes from the pose and appearance before adding the outfit", () => {
  assert.match(composeTposePrompt("front view", "character", { appearance_tags: "brass goggles" }, true, true,
    { outfit_prompt: "long coat" }).prompt, /brass goggles/, "From Base describes the character without Avoid too");
  const { prompt } = composeTposePrompt("front view, brown boots", "character",
    { gender_tag: "1girl", appearance_tags: "red hair, blue tunic" }, false, true,
    { outfit_prompt: "yellow jacket, black shorts, brown boots", outfit_negative: "blue tunic, boots" });
  assert.equal(prompt, "1girl, red hair, front view, yellow jacket, black shorts, brown boots");
});

// -------------------------------------------------------------------------------------------------
// 5. Mesh, CSG Cut, Align, Sculpt & Inspect

test("mesh.import validates GLB header & respects keep_size/garment, mesh.cut validates CSG shapes, mesh.inspect ray picks", async () => {
  const ctx = await makeMockCtx({ kernelOverrides: {
    mesh_align_canonical: () => { throw new Error("Invalid binary glTF"); },
  } });
  // Reject non-GLB header and invalid base64 cleanly
  await assert.rejects(
    () => lowpolyPlugin.actions["mesh.import"].run(ctx, { data: btoa("NOT_A_GLB_FILE_HEADER_1234567890") }),
    /isn.t a mesh that can be imported/i,
  );
  await assert.rejects(
    () => lowpolyPlugin.actions["mesh.import"].run(ctx, { data: "not!valid!base64!" }),
    /Invalid base64/i,
  );

  // Import garment with keep_size: true skips canonical rescale
  let alignCalled = 0;
  const gctx = await makeMockCtx({
    kernelOverrides: {
      mesh_align_canonical: () => { alignCalled++; return { matrix: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], info: {} }; },
    },
  });
  gctx.project.createVariant("hat");
  const variants = gctx.project.data().variants;
  gctx.project.setData({ variants: { ...variants, hat: { id: "hat", name: "Hat", outfit_kind: "garment", keep_size: true } } });
  const imp = await lowpolyPlugin.actions["mesh.import"].run(gctx, {
    variant: "hat",
    data: gctx._state.createBlob(makeGlbBytes()),
  });
  assert.equal(imp.ok, true);
  assert.equal(alignCalled, 0, "garment with keep_size must skip auto canonical alignment");

  // HY3D payload check (worker.rs Hy3dGenJson)
  const hyPayload = await buildHy3dPayload(gctx, gctx._state.createBlob(PNG_BYTES), { seed: 11 });
  assert.equal(hyPayload.model_dir, "$model:hy3d_shape");
  assert.equal(hyPayload.steps, 5);
  assert.equal(hyPayload.seed, 11);
  assert.deepEqual(hyPayload.out_latent_bin, { $out_file: ".bin" });
  assert.ok(hyPayload.image_path && hyPayload.image_path.$blob_file);
  assert.deepEqual(hyPayload.out_glb, { $out_file: ".glb" });

  // CSG cut validation & undo/reset
  assert.throws(() => sanitizeCut({ shape: "plane", center: [0, 0, 0], normal: [0, 0, 0] }), /zero vector/i);
  assert.throws(() => sanitizeCut({ shape: "box", center: [0, 0, 0], size: [1, -1, 1] }), /positive size/i);
  assert.throws(() => sanitizeCut({ shape: "cylinder", center: [0, 0, 0], radius: 0, height: 1 }), /positive radius/i);
  const cleanCut = sanitizeCut({ shape: "box", center: [0, 1, 0], size: [0.5, 0.5, 0.5], mirror_x: true });
  assert.equal(cleanCut.mirror_x, true);

  const cutRes = lowpolyPlugin.actions["mesh.cut"].run(gctx, { variant: "hat", action: "cut", cut: cleanCut });
  assert.equal(cutRes.count, 1);
  const undoCut = lowpolyPlugin.actions["mesh.cut"].run(gctx, { variant: "hat", action: "undo" });
  assert.equal(undoCut.count, 0);

  // Inspect with views + ray pick + contact sheet
  const insp = lowpolyPlugin.actions["mesh.inspect"].run(gctx, {
    variant: "hat",
    pitch_deg: 15,
    focus: "head",
    unseen_overlay: true,
    contact_sheet: true,
    pick: { x: 120, y: 120, yaw_deg: 0, pitch_deg: 15 },
  });
  assert.equal(insp.ok, true);
  assert.equal(insp.view_count, 4);
  assert.ok(insp.contact_sheet_b64);
  assert.equal(insp.pick.hit, true);
});

// -------------------------------------------------------------------------------------------------
// 6. UV Repack, Texture Bake/Paint (Anima MV-Paint + HunyuanPaint GGUF) & Palette

test("bake_cfg/tex_cfg strict validation, uv.repack preserves islands & guards texture loss, HunyuanPaint uses GGUF", async () => {
  assert.throws(() => validateBakeCfg({ tex_size: 512 }), /tex_cfg/);
  assert.throws(() => normalizeTexCfg({ tex_size: 333 }, { strict: true }), /tex_size/);
  assert.throws(() => normalizeTexCfg({ outline_color: "red" }, { strict: true }), /#rrggbb/);
  assert.equal(defaultTexCfg().tex_size, 512);

  // uv.repack refuses losing texture without baked_raw.glb unless force: true
  const ctx = await makeMockCtx();
  ctx.variantData("default").write("uv_mesh.glb", makeGlbBytes());
  ctx.variantData("default").write("textured_mesh.glb", makeGlbBytes());
  await assert.rejects(
    () => lowpolyPlugin.actions["uv.repack"].run(ctx, { atlas_px: 256 }),
    /no cached bake views or raw bake/i,
  );

  // With baked_raw.glb, uv.repack preserves islands and remaps bake cleanly
  ctx.variantData("default").write("baked_raw.glb", makeGlbBytes());
  const repacked = await lowpolyPlugin.actions["uv.repack"].run(ctx, { atlas_px: 256 });
  assert.equal(repacked.ok, true);
  assert.equal(repacked.density.mode, "remap");
  assert.ok(ctx.variantData("default").exists("textured_mesh.glb"));

  // An existing cut already has its interior colors, even when the views are available.
  const files = ctx.variantData("default");
  files.writeJson("texel_stamps.json", { stamps: [[0, 0, 0, 1, 1, 1]] });
  files.write("hp_knife.npz", NPZ_BYTES);
  files.write("bake_seen.png", PNG_BYTES);
  files.write("views/painted/view_0.png", PNG_BYTES);
  files.writeJson("mv_views.json", [{ file: "views/painted/view_0.png" }]);
  ctx.nd.load = () => ({ cuts: "[{}]" });
  ctx.kernels.hash_sha256 = () => ({ sha256: "stamp" });
  ctx.kernels.mesh_surface_matches = () => ({ matches: true });
  ctx.kernels.geometry_uv_transfer_mask = ({ mask }) => ({ blob: mask });
  let filled = false;
  ctx.kernels.mesh_fill_knife_caps = ({ mesh }) => { filled = true; return { blob: mesh }; };
  const density = await lowpolyPlugin.actions["texture.apply_density"].run(ctx, {});
  assert.equal(density.density.mode, "remap");
  assert.equal(filled, false);

  // HunyuanPaint GGUF payload has canonical worker.rs Hy3dPaintJson fields, ZERO .bin
  ctx.projectData.write("concept.png", PNG_BYTES);
  const posBlobs = Array.from({ length: 6 }, () => ctx._state.createBlob(PNG_BYTES));
  const nrmBlobs = Array.from({ length: 6 }, () => ctx._state.createBlob(PNG_BYTES));
  const hpPayload = await buildHunyuanPaintPayload(ctx, {
    layout: { pos_blobs: posBlobs, nrm_blobs: nrmBlobs },
    cameras: Array.from({ length: 6 }, () => [0, 0]),
    ref: ctx._state.createBlob(PNG_BYTES), res: 1024, steps: 8, seed: 42,
  });
  assert.equal(hpPayload.model_dir, "$model:hy3d_paint");
  assert.equal(hpPayload.res, 1024);
  assert.equal(hpPayload.normal_paths.length, 6);
  assert.equal(hpPayload.position_paths.length, 6);
  assert.deepEqual(hpPayload.camera_info_gen, [21, 12, 15, 18, 43, 37]);
  assert.equal(hpPayload.out_paths.length, 6);
  assert.doesNotMatch(JSON.stringify(hpPayload), /\.bin\b/i);

  assert.equal(mvPropSubject("A cozy house, stone roof. Studio"), "cozy house, stone roof");
});

// -------------------------------------------------------------------------------------------------
// 7. Rigging, Single tryRerig & Unified Clips Across Rigged and Base Meshes

test("rig, weights, clips, props and export expose the kernel routes", async () => {
  const actions = lowpolyPlugin.actions;
  assert.equal(actions["rig.auto"].http, "POST /mesh/rig");
  assert.equal(actions["rig.accept"].undo, "snapshot");
  assert.equal(actions["rig.weights.save"].http, "POST /mesh/weights/save");
  assert.equal(actions["clips.replace"].http, "PUT /clips/{clip_id}");
  assert.equal(actions["clips.settings"].http, "POST /clips/{clip_id}/settings");
  assert.equal(actions["prop.parts_merge"].http, "POST /props/parts/merge");
  assert.equal(actions["prop.icons_render"].http, "POST /props/icons");
  assert.equal(actions["export.save"].http, "POST /export/save");
  const bundle = lowpolyPlugin.routes["GET /export/bundle"].run;
  let contents;
  const model = await makeMockCtx({ hookHandler: async (stage, files) => {
    if (stage === "export.files") contents = new TextDecoder().decode(model.blobs.read(files["CONTENTS.txt"]));
    return files;
  } });
  const mesh = model.variantData("default");
  mesh.write("base_mesh.glb", makeGlbBytes());
  await bundle(model, { queryParams: { engine: ["three"] } });
  assert.match(contents, /No jiggle painted yet/);
  assert.doesNotMatch(contents, /jiggle weights/i);
  mesh.write("base_mesh.glb", makeGlbBytes({ meshes: [{ primitives: [{ attributes: { _WIGGLE: 0 } }] }],
    accessors: [{ bufferView: 0, count: 1 }], bufferViews: [{ buffer: 0 }] }));
  await bundle(model, { queryParams: { engine: ["three"] } });
  assert.match(contents, /Jiggle weights in .*\.glb/);
  assert.equal(lowpolyPlugin.routes["GET /export/bundle"].effect, "read");
  const asset = lowpolyPlugin.routes["GET /asset/{kind}/{*name}"].run;
  const ctx = await makeMockCtx();
  assert.throws(() => asset(ctx, { params: { kind: "variant", name: "../bad" }, queryParams: {} }), /unsafe segment/i);
});

// -------------------------------------------------------------------------------------------------
// 8. Mesh and texture edits

test("mesh double-sided, rebuild, align and sculpt, UV unwrap, texture bake and patch", async () => {
  let uvHookRan = false;
  let texHookRan = false;
  const ctx = await makeMockCtx({
    hookHandler: async (stage, payload) => {
      if (stage === "uv.charts") uvHookRan = true;
      if (stage === "texture.post") texHookRan = true;
      return payload;
    },
  });
  ctx.variantData("default").write("base_mesh.glb", makeGlbBytes());

  ctx.variantData("default").write("hp_mesh.glb", makeGlbBytes());
  assert.equal(lowpolyPlugin.actions["mesh.double_sided"].run(ctx, { enabled: true }).double_sided, true);
  const fit = lowpolyPlugin.actions["mesh.align"].run(ctx, { target_height: 1.75 });
  assert.equal(fit.ok, true);
  assert.equal(fit.align_metrics.height_m, 1.8);

  const unwrap = lowpolyPlugin.actions["uv.unwrap"];
  assert.equal(unwrap.asksFirst(ctx, {}), null);
  const uvRes = await unwrap.run(ctx, { mode: "xatlas" });
  assert.equal(uvRes.ok, true);
  assert.equal(uvHookRan, true);

  const bakeRes = await lowpolyPlugin.actions["texture.bake"].run(ctx, {
    views: [ctx._state.createBlob(PNG_BYTES)],
    bake_cfg: { symfill: true },
  });
  assert.equal(bakeRes.ok, true);
  assert.equal(texHookRan, true);
  assert.match(unwrap.asksFirst(ctx, {}), /deleting the (baked|finished) texture\. Use uv\.repack/);
  ctx.variantData("default").write("rigged_mesh.glb", makeGlbBytes());
  assert.match(unwrap.asksFirst(ctx, {}), /texture.*rigged mesh.*uv.repack/);
  ctx.variantData("default").remove("rigged_mesh.glb");

  const variants = ctx.project.data().variants;
  ctx.project.setData({ variants: { ...variants, default: { ...variants.default, rig_info: { preset: "mixamo_22" } } } });
  const patchRes = await lowpolyPlugin.actions["texture.patch"].run(ctx, {
    layer_npz: ctx._state.createBlob(NPZ_BYTES),
  });
  assert.equal(patchRes.ok, true);
  assert.equal(patchRes.rerig.rerig_pending, true);

  const sculptRes = await lowpolyPlugin.actions["mesh.sculpt_apply"].run(ctx, {
    after_mesh: ctx._state.createBlob(makeGlbBytes()),
  });
  assert.equal(sculptRes.rerig.rerig_pending, true);

  const rebuilt = await lowpolyPlugin.actions["mesh.redecimate"].run(ctx, { max_faces: 1800 });
  assert.equal(rebuilt.max_faces, 1800);
  assert.equal(rebuilt.rerig.rerig_pending, true);
});

test("Character and prop share one sandboxed 3D workbench", () => {
  assert.equal(lowpolyPlugin.routes["GET /asset/{kind}/{*name}"].asset, "project");
  assert.equal(lowpolyPlugin.routes["GET /props/icons/{size_file}"].asset, "project");
  const pages = lowpolyPlugin.pages.filter(page => page.screen === "3d");
  assert.deepEqual(pages.map(({ id, slot, kit }) => ({ id, slot, kit })),
    [{ id: "editor3d", slot: "screen.workbench", kit: "3d" }]);
  assert.deepEqual(lowpolyPlugin.screens["3d"].kinds, ["character", "prop"]);
});

// -------------------------------------------------------------------------------------------------
test("concepts shrink 4x only with Pixel Art on, and edits never shrink them again", async () => {
  const grids = [];
  const ctx = await makeMockCtx({
    owner: "concept",
    kind: "character",
    // without the pixel decoder, pixel art is shrunk on the CPU
    callHandler: async (id, args, c) => {
      if (id !== "anima.info") return undefined;
      const info = await animaPlugin.actions["anima.info"].run(c, args);
      return { ...info, paths: { ...info.paths, pixel_tae: null } };
    },
    kernelOverrides: {
      image_info: () => ({ width: 704, height: 704, channels: 4, has_alpha: true }),
      image_probe: () => ({ width: 704, height: 704, has_alpha: true }),
      image_pixel_grid: ({ image, settings, grid }) => {
        grids.push({ enabled: settings.enabled !== false, div4: grid?.divide_by_four === true });
        return { blob: image };
      },
    },
  });
  const maskB64 = btoa(String.fromCharCode(...PNG_BYTES));
  const generate = (lora_file) => conceptPlugin.actions["concept.generate"].run(ctx, { prompt: "knight", seed: 1, lora_file });
  const inpaintAndApply = async (id) => {
    const prev = await conceptPlugin.actions["concept.inpaint_preview"].run(ctx, { result_id: id, prompt: "visor", mask_b64: maskB64 });
    assert.equal(prev.already1x, true);
    grids.length = 0;
    await conceptPlugin.actions["concept.inpaint_apply"].run(ctx, {
      result_id: id, image_b64: prev.image_b64, already1x: prev.already1x, as_copy: false,
    });
    return grids.slice();
  };

  grids.length = 0;
  const plain = await generate("");
  assert.deepEqual(grids, [{ enabled: false, div4: false }]);
  assert.deepEqual(await inpaintAndApply(plain.concept_result_id), [{ enabled: false, div4: false }]);

  grids.length = 0;
  const pixel = await generate("loras/pixel_art.safetensors");
  assert.deepEqual(grids, [{ enabled: true, div4: true }]);
  assert.deepEqual(await inpaintAndApply(pixel.concept_result_id), [{ enabled: true, div4: false }]);
});

test("a new concept records the diffusion model that ran, not the project's earlier one", async () => {
  const ctx = await makeMockCtx({ owner: "concept", kind: "character" });
  ctx.project.setData({ meta: { ...ctx.project.data().meta, unet_name: "anima-earlier.gguf" } });
  const { default_unet } = await animaPlugin.actions["anima.info"].run(ctx, {});
  const out = await conceptPlugin.actions["concept.generate"].run(ctx, { prompt: "knight", seed: 1 });
  const row = ctx.project.data().concepts.find((c) => c.id === out.concept_result_id);
  assert.ok(default_unet);
  assert.equal(row.meta.unet_name, default_unet);
});

// 9. Concept cross-plugin contract (concept.list, concept.read, concept.inpaint)

test("3D concept thumbnails distinguish projects with the same concept and revision", async () => {
  const concept = { id: "c1", revision: 1 };
  async function thumbnail(projectPath, kind) {
    const ctx = await makeMockCtx({
      projectPath, kind,
      callHandler: id => id === "concept.list" ? { items: [concept] } : undefined,
    });
    ctx.project.setData({ concepts: [concept] });
    const state = await lowpolyPlugin.actions["character.editor_state"].run(ctx, {});
    assert.ok(state.concept_url);
    assert.equal(state.concept_url, state.concepts[0].url);
    return state.concept_url;
  }
  assert.notEqual(await thumbnail("hero", "character"), await thumbnail("house", "prop"));
});

test("concept.list, concept.read, and concept.inpaint contract", async () => {
  const ctx = await makeMockCtx({
    owner: "concept",
    kind: "character",
    kernelOverrides: {
      image_info: () => ({ width: 176, height: 176, channels: 4, has_alpha: true }),
      image_probe: () => ({ width: 176, height: 176, has_alpha: true }),
    },
  });
  const emptyList = conceptPlugin.actions["concept.list"].run(ctx, {});
  assert.equal(emptyList.main_id, null);
  assert.deepEqual(emptyList.items, []);
  assert.throws(() => conceptPlugin.actions["concept.read"].run(ctx, {}), (e) => e.code === "not_found");

  // Upload/generate a concept, then read + list + inpaint it.
  const gen = await conceptPlugin.actions["concept.generate"].run(ctx, {
    prompt: "pixel knight",
    seed: 123,
    outline_tag: "black outline",
  });
  assert.ok(gen && (gen.result_id || gen.concepts?.length));
  const listed = conceptPlugin.actions["concept.list"].run(ctx, {});
  assert.equal(listed.items.length, 1);
  assert.equal(listed.main_id, listed.items[0].id);
  const read = conceptPlugin.actions["concept.read"].run(ctx, {});
  assert.equal(read.id, listed.main_id);
  assert.equal(read.is_main, true);
  assert.ok(read.image && read.image.$blob);

  // Inpaint produces a second concept try and forwards native-res init_image + mask + appended prompt to anima.generate.
  const inpainted = await conceptPlugin.actions["concept.inpaint"].run(ctx, {
    result_id: read.id,
    prompt: "golden visor",
    denoise: 0.65,
    mask_b64: btoa(String.fromCharCode(...PNG_BYTES)),
  });
  assert.ok(inpainted && !inpainted.interrupted);
  const listedAfter = conceptPlugin.actions["concept.list"].run(ctx, {});
  assert.equal(listedAfter.items.length, 2);
  const lastGpu = ctx._state.gpuCalls.at(-1);
  assert.equal(lastGpu.endpoint, "/anima/generate");
  assert.ok(lastGpu.body.width >= 512 && lastGpu.body.height >= 512, `expected native diffusion size >= 512, got ${lastGpu.body.width}x${lastGpu.body.height}`);
  assert.match(lastGpu.body.prompt, /pixel knight.*golden visor/);
  assert.ok(lastGpu.body.init_image_path && lastGpu.body.init_image_path.$blob_file);
  assert.ok(lastGpu.body.noise_mask_path && lastGpu.body.noise_mask_path.$blob_file);

  // Preview is read-only (does not add a gallery concept), respects custom base_prompt (suppressing old appearance_tags),
  // accepts stacked base_raw_b64, and inpaint_apply supports both in-place update and Save as Copy (with undo: "snapshot").
  assert.equal(conceptPlugin.actions["concept.inpaint_preview"].effect, "read");
  assert.equal(conceptPlugin.actions["concept.inpaint_apply"].undo, "snapshot");
  ctx.project.data.character = { ...(ctx.project.data.character || {}), appearance_tags: "clashing red hood" };
  const maskB64 = btoa(String.fromCharCode(...PNG_BYTES));
  const prev1 = await conceptPlugin.actions["concept.inpaint_preview"].run(ctx, {
    result_id: read.id,
    prompt: "silver crown",
    base_prompt: "pixel knight, bare head",
    denoise: 0.85,
    seed: 777,
    mask_b64: maskB64,
  });
  assert.equal(prev1.ok, true);
  assert.equal(prev1.interrupted, false);
  assert.ok(prev1.image_b64 && prev1.restore_b64);
  assert.equal(conceptPlugin.actions["concept.list"].run(ctx, {}).items.length, 2, "preview must not mutate gallery");
  const prevGpu = ctx._state.gpuCalls.at(-1);
  assert.match(prevGpu.body.prompt, /pixel knight, bare head.*silver crown/);
  assert.doesNotMatch(prevGpu.body.prompt, /clashing red hood/, "custom base_prompt must suppress old appearance_tags");

  const prev2 = await conceptPlugin.actions["concept.inpaint_preview"].run(ctx, {
    result_id: read.id,
    prompt: "emerald brooch",
    base_prompt: "pixel knight, bare head",
    base_image_b64: prev1.image_b64,
    denoise: 1.0,
    seed: 778,
    mask_b64: maskB64,
  });
  assert.equal(prev2.ok, true);
  assert.equal(ctx._state.gpuCalls.at(-1).body.denoise, 1.0);

  // Apply in-place updates the existing concept without adding a new gallery item.
  const appliedInPlace = await conceptPlugin.actions["concept.inpaint_apply"].run(ctx, {
    result_id: read.id,
    image_b64: prev2.image_b64,
    seed: 778,
    as_copy: false,
  });
  assert.ok(appliedInPlace && !appliedInPlace.interrupted);
  assert.equal(appliedInPlace.concept_result_id, read.id);
  assert.equal(conceptPlugin.actions["concept.list"].run(ctx, {}).items.length, 2);

  // Apply with as_copy: true creates a new concept while preserving the original.
  const appliedCopy = await conceptPlugin.actions["concept.inpaint_apply"].run(ctx, {
    result_id: read.id,
    image_b64: prev2.image_b64,
    seed: 778,
    as_copy: true,
  });
  assert.ok(appliedCopy && !appliedCopy.interrupted);
  assert.notEqual(appliedCopy.concept_result_id, read.id);
  assert.equal(conceptPlugin.actions["concept.list"].run(ctx, {}).items.length, 3);
  const editedRow = appliedInPlace.concepts.find((c) => c.id === read.id);
  assert.equal(editedRow.edited_pixels, true, "inpaint_apply must mark concept as edited_pixels");
  assert.equal(editedRow.seed, 123, "inpaint_apply must preserve original generation seed for decoupled restyle");

  await conceptPlugin.actions["concept.style_preview"].run(ctx, {
    result_id: read.id, use_img2img: false, outline_tag: "colored outline",
  });
  const fork = ctx._state.gpuCalls.at(-1).body;
  assert.match(fork.prompt, /colored outline/);
  assert.doesNotMatch(fork.prompt, /black outline/);
  assert.match(fork.base_prompt, /black outline/);
  assert.doesNotMatch(fork.base_prompt, /colored outline/);

  // Decoupled restyle on an edited concept (use_img2img: false) runs Seed restyle from original seed
  // with fresh alpha (no init_image, fork_steps=1) and resets edited_pixels/cutout_manual on Apply.
  const decoupledPrev = await conceptPlugin.actions["concept.style_preview"].run(ctx, {
    result_id: read.id,
    style_x: 1.5,
    style_y: -1.0,
    use_img2img: false,
  });
  assert.equal(decoupledPrev.ok, true);
  assert.equal(decoupledPrev.restyle_mode, "seed");
  assert.equal(decoupledPrev.seed, 123, "decoupled restyle must use original concept seed");
  const decGpu = ctx._state.gpuCalls.at(-1);
  assert.equal(decGpu.body.init_image_path, undefined, "decoupled seed restyle must not send init_image_path");
  assert.equal(decGpu.body.fork_steps, 1, "decoupled seed restyle must use fork_steps=1");
  const decAppliedCopy = await conceptPlugin.actions["concept.style_apply"].run(ctx, {
    result_id: read.id,
    style_x: 1.5,
    style_y: -1.0,
    use_img2img: false,
    image_b64: decoupledPrev.image_b64,
    already1x: decoupledPrev.already1x,
    seed: decoupledPrev.seed,
    as_copy: true,
  });
  const decRow = decAppliedCopy.concepts.find((c) => c.id === decAppliedCopy.concept_result_id);
  const decStored = ctx.project.data().concepts.find((c) => c.id === decAppliedCopy.concept_result_id);
  assert.equal(decRow.edited_pixels, false, "decoupled seed restyle copy must not stay marked edited_pixels");
  assert.equal(decStored.cutout_manual, false, "decoupled seed restyle must use fresh alpha (cutout_manual=false)");

  // Style & Palette on an edited concept restyles the picture as it is (img2img): the full prompt, no
  // reference adapter, word sliders as directions, and a painted area as the noise mask.
  const gpuCountBeforeStyle = ctx._state.gpuCalls.length;
  const stylePrev = await conceptPlugin.actions["concept.style_preview"].run(ctx, {
    result_id: read.id,
    style_x: -1.5,
    style_y: 1.0,
    style_sliders: [{ left: "Realistic", right: "Toy", words: ["realistic", "toy-like"], value: 2.5 },
      { left: "", right: "Rough", value: 1.25 }],
    mask_b64: maskB64,
    denoise: 0.6,
  });
  assert.equal(stylePrev.ok, true);
  assert.equal(stylePrev.restyle_mode, "img2img");
  assert.ok(stylePrev.image_b64, "style_preview must return image_b64 for fast apply");
  const styleGpu = ctx._state.gpuCalls.at(-1);
  assert.ok(styleGpu.body.init_image_path, "edited concept restyle must send init_image_path");
  assert.ok(Math.abs(styleGpu.body.denoise - 0.6) < 1e-6);
  assert.equal(styleGpu.body.steps, 5, "img2img restyle must run native turbo tail steps (round(8 * 0.6) = 5)");
  assert.equal(styleGpu.body.fork_steps, undefined, "img2img restyle must not send fork_steps");
  assert.ok(styleGpu.body.prompt.includes("pixel knight"), "img2img restyle keeps the concept's full prompt");
  assert.equal(styleGpu.body.ref_slots, undefined, "img2img restyle sends no reference adapter");
  assert.ok(styleGpu.body.noise_mask_path?.$blob_file, "a painted area goes to the worker as the noise mask");
  assert.deepEqual(styleGpu.body.directions, {
    start_percent: 0.125,
    blocks: [0, 27],
    items: [
      { words: "toy-like", strength: 1.5 }, { words: "realistic", strength: -1.5 },
      { words: "rough", strength: 0.75 },
    ],
  });
  assert.equal(ctx._state.gpuCalls.length, gpuCountBeforeStyle + 1);

  // Palette-only img2img swap on an edited concept: no directions, no reference adapter.
  const palOnlyPrev = await conceptPlugin.actions["concept.style_preview"].run(ctx, {
    result_id: read.id,
    style_x: 0,
    style_y: 0,
    denoise: 0.4,
    palette_swap: { source: "saved", origin: { kind: "classic", id: "pico-8-1x" }, name: "Test", ramps: [{ name: "R", colors: ["#1a1c2c", "#ffcd75"] }] },
  });
  assert.equal(palOnlyPrev.ok, true);
  assert.equal(palOnlyPrev.restyle_mode, "img2img");
  const palGpu = ctx._state.gpuCalls.at(-1);
  assert.ok(Math.abs(palGpu.body.denoise - 0.4) < 1e-6);
  assert.equal(palGpu.body.ref_slots, undefined);
  assert.equal(palGpu.body.directions, undefined);

  const gpuCountBeforeApply = ctx._state.gpuCalls.length;
  const styleApplied = await conceptPlugin.actions["concept.style_apply"].run(ctx, {
    result_id: read.id,
    style_x: -1.5,
    style_y: 1.0,
    denoise: 0.6,
    use_img2img: true,
    image_b64: stylePrev.image_b64,
    already1x: stylePrev.already1x,
    seed: stylePrev.seed,
    as_copy: false,
  });
  assert.equal(styleApplied.interrupted, false);
  assert.equal(ctx._state.gpuCalls.length, gpuCountBeforeApply, "cached style_apply must not invoke GPU a second time");

  // Uploaded PNG (seed: null) also supports img2img Style & Palette restyle.
  const uploaded = await conceptPlugin.actions["concept.upload"].run(ctx, { image_b64: maskB64 });
  const uploadId = uploaded.concept_result_id;
  const uploadStyle = await conceptPlugin.actions["concept.style_preview"].run(ctx, {
    result_id: uploadId,
    style_x: 1.0,
    style_y: -1.0,
    denoise: 0.5,
  });
  assert.equal(uploadStyle.ok, true);
  assert.equal(uploadStyle.restyle_mode, "img2img");
  assert.ok(ctx._state.gpuCalls.at(-1).body.init_image_path, "uploaded concept restyle must use img2img");

  // A picture another plugin keeps is restyled from its own pixels, and nothing is saved.
  const saved = JSON.stringify(ctx.project.data().concepts);
  const picture = await conceptPlugin.actions["concept.restyle_picture"].run(ctx, {
    concept_id: read.id, image_b64: maskB64, view: [90, 0], style_x: 0, style_y: 0, denoise: 0.6, seed: 7,
    style_sliders: [{ left: "", right: "Rough", value: 1.25 }],
  });
  assert.ok(picture.ok && picture.image_b64 && picture.restore_b64);
  assert.equal(picture.seed, 7);
  const pictureGpu = ctx._state.gpuCalls.at(-1).body;
  assert.ok(pictureGpu.init_image_path);
  assert.ok(pictureGpu.prompt.includes("pixel knight"), "drawn the way its concept was");
  assert.match(pictureGpu.prompt, /from above, top-down view/, "and from the picture's own camera");
  assert.deepEqual(pictureGpu.directions.items, [{ words: "rough", strength: 0.75 }]);
  assert.equal(JSON.stringify(ctx.project.data().concepts), saved);

  // Outline tool bakes 1px outline once and leaves post_cfg.outline = "none" so Paint/Inpaint never double-outline.
  assert.equal(conceptPlugin.actions["concept.outline_apply"].undo, "snapshot");
  const outlined = await conceptPlugin.actions["concept.outline_apply"].run(ctx, {
    result_id: uploadId,
    outline: "outer",
    outline_color: "darker",
    outline_darken: 0.5,
    as_copy: false,
  });
  const outlinedRow = outlined.concepts.find((c) => c.id === uploadId);
  assert.equal(outlinedRow.post_cfg.outline, "none", "outline_apply must keep post_cfg.outline='none' to prevent double-baking");
  assert.equal(outlinedRow.edited_pixels, true, "outline_apply must mark concept as edited_pixels");

  const outlinedCopy = await conceptPlugin.actions["concept.outline_apply"].run(ctx, {
    result_id: uploadId,
    outline: "inner",
    outline_color: "solid",
    outline_hex: "#141013",
    as_copy: true,
  });
  assert.notEqual(outlinedCopy.concept_result_id, uploadId);
  const outlinedCopyRow = outlinedCopy.concepts.find((c) => c.id === outlinedCopy.concept_result_id);
  assert.equal(outlinedCopyRow.post_cfg.outline, "none");
  assert.equal(outlinedCopyRow.edited_pixels, true);
});

// -------------------------------------------------------------------------------------------------
// 10. Lowpoly Independence from Concept + Stop Cancel + Painter Seed + Clear Refine + Garment Inpaint

test("lowpoly works cleanly when concept plugin is disabled (not_found)", async () => {
  const ctx = await makeMockCtx({
    owner: "lowpoly",
    kind: "character",
    callHandler: async (id) => {
      if (id === "concept.read" || id === "concept.list") {
        throw new MockActionError("Unknown action", { code: "not_found" });
      }
      return undefined;
    },
  });

  // Generating T-pose with no concept and no uploaded reference gives plain actionable message.
  await assert.rejects(
    () => lowpolyPlugin.actions["tpose.generate"].run(ctx, {}),
    /Upload a reference image on the T-Pose card, or enable the Concept plugin\./,
  );

  // Uploading a PNG directly via tpose.upload allows mesh generation with concept completely off!
  const up = await lowpolyPlugin.actions["tpose.upload"].run(ctx, {
    image_b64: btoa(String.fromCharCode(...PNG_BYTES)),
  });
  assert.ok(up);
  assert.equal(ctx.variantData("default").exists("tpose.png"), true);
  const meshRes = await lowpolyPlugin.actions["mesh.generate"].run(ctx, { max_faces: 1500 });
  assert.equal(meshRes.ok, true);
  assert.equal(ctx.variantData("default").exists("base_mesh.glb"), true);
});

test("missing concept style names the picker choice and recovery", async () => {
  const ctx = await makeMockCtx({ owner: "concept" });
  await assert.rejects(conceptPlugin.actions["concept.generate"].run(ctx, {
    extra_lora_file: "loras/azure_ink_fp16.safetensors",
  }), /Azure Ink.*another style or None/);
  assert.equal(ctx._state.gpuCalls.length, 0);
});

test("texture.paint cancels before worker on Stop, persists fixed seed, and texture.clear_refine rebakes from painted", async () => {
  // 1) Stop-before-painting cancellation: cancelled() === true aborts BEFORE gpu.call runs!
  const cancelCtx = await makeMockCtx({
    owner: "lowpoly",
    cancelledFn: () => true,
  });
  cancelCtx.variantData("default").write("uv_mesh.glb", makeGlbBytes());
  cancelCtx.variantData("default").write("tpose.png", PNG_BYTES);
  const stopped = await lowpolyPlugin.actions["texture.paint"].run(cancelCtx, { seed: 777 });
  assert.equal(stopped.interrupted, true);
  assert.equal(cancelCtx._state.gpuCalls.length, 0, "cancelled texture.paint must not invoke GPU worker");

  // 2) Fixed painter seed is forwarded & stored on variant meta, and Clear Refine drops views/refined/*!
  const ctx = await makeMockCtx({ owner: "lowpoly" });
  ctx.variantData("default").write("uv_mesh.glb", makeGlbBytes());
  ctx.variantData("default").write("tpose.png", PNG_BYTES);
  const outfit = ctx.project.data().variants.default;
  const clips = ["Walk_Cycle"];
  ctx.project.setData({ variants: { default: { ...outfit, selected_clips: clips, rig_info: { preset: "free", animations: clips } } } });
  ctx.variantData("default").write("rigged_mesh.glb", makeGlbBytes());
  Object.assign(ctx.kernels, {
    geometry_scene_arrays: () => ({}),
    hash_sha256: () => ({ sha256: "same" }),
    geometry_read_binding: () => ({}),
    mesh_rig_read: () => ({ joint_positions: [] }),
    geometry_bind_skeleton: ({ mesh, preset, selected_clips, include_test_anims }) => ({
      blob: mesh, info: { preset, animations: include_test_anims ? selected_clips : [] },
    }),
  });
  const painted = await lowpolyPlugin.actions["texture.paint"].run(ctx, { seed: 4242 });
  assert.equal(painted.post.rerig?.rerigged, true, painted.post.rerig?.error);
  assert.ok(ctx.variantData("default").exists("rigged_mesh.glb"));
  assert.deepEqual(ctx.project.data().variants.default.rig_info.animations, clips);
  assert.equal(painted.ok, true);
  assert.equal(ctx.project.data().variants.default.paint_seed, 4242);

  // Simulate refined views existing on disk, then clear refine.
  ctx.me.setSettings = () => {};
  const vfiles = ctx.variantData("default");
  vfiles.write("views/refined/view_0.png", PNG_BYTES);
  const meta = vfiles.readJson("mv_views.json");
  meta[0].refined = "views/refined/view_0.png";
  vfiles.writeJson("mv_views.json", meta);

  const cleared = await lowpolyPlugin.actions["texture.clear_refine"].run(ctx, {});
  assert.equal(cleared.ok, true);
  assert.equal(cleared.cleared, true);
  assert.equal(vfiles.exists("views/refined/view_0.png"), false);
  assert.equal(vfiles.readJson("mv_views.json")[0].refined, undefined);
  assert.equal(vfiles.exists("textured_mesh.glb"), true);
});

test("a full variant rerolls the default T-pose without hidden clothes", async () => {
  const requests = [];
  const ctx = await makeMockCtx({
    kernelOverrides: { image_crop: ({ image }) => ({ blob: image }) },
    callHandler(action, args, c) {
      if (action === "concept.read") {
        assert.equal(args.id, "original");
        return { image: c.blobs.create(PNG_BYTES) };
      }
      if (action === "anima.generate") {
        requests.push({ ...args, ref_slots: args.ref_slots.map(slot => ({ ...slot, image: c.blobs.read(slot.image) })) });
        return { image: c.blobs.create(PNG_BYTES) };
      }
    },
  });
  const actions = lowpolyPlugin.actions;
  const generate = args => actions["tpose.generate"].run(ctx, { seed: 8421, ...args });
  await generate({ concept_id: "original", prompt: "blue coat", negative: "hat", aspect: "1:1", megapixels: 1,
    use_pixel_lora: true, style_x: 0.5, build: 0.5, ref_strength: 0.8,
    build_sliders: [{ left: "slender", right: "muscular", value: -0.5 }] });
  const fresh = await actions["outfits.create"].run(ctx, { name: "Winter" });
  await generate({});
  assert.deepEqual(requests[1], requests[0]);
  assert.match(requests[0].prompt, /slender/);
  await actions["outfits.update"].run(ctx, { variant: fresh.active_variant, outfit_prompt: "armor", outfit_negative: "blue coat" });
  await generate({});
  assert.deepEqual(requests[2], requests[0]);
  const preview = await actions["lowpoly.prompt_preview"].run(ctx, { kind: "tpose" });
  assert.equal(preview.prompt, requests[0].prompt);
  await generate({ mode: "from_concept", outfit_prompt: "armor", outfit_negative: "blue coat" });
  assert.match(requests[3].prompt, /armor/);
  assert.doesNotMatch(requests[3].prompt, /blue coat/);
  const { variants } = ctx.project.data(), row = variants[fresh.active_variant];
  ctx.project.setData({ variants: { ...variants, [row.id]: { ...row, ref_meta: { ...row.ref_meta, steps: 99, cfg: 9, ref_adapter: "gone/adapter.safetensors", lora_file: "gone/lora.safetensors" } } } });
  await generate({});
  assert.deepEqual(requests[4], requests[0], "what the card doesn't show is not reused");
});

test("T-pose reference strength follows the outfit and source, with explicit and saved values first", async () => {
  let strength;
  const ctx = await makeMockCtx({
    kernelOverrides: { image_crop: ({ image }) => ({ blob: image }) },
    callHandler(action, args, c) {
      if (action === "anima.generate") {
        strength = args.ref_strength;
        return { image: c.blobs.create(PNG_BYTES) };
      }
    },
  });
  const actions = lowpolyPlugin.actions;
  ctx.variantData("default").write("tpose.png", PNG_BYTES);
  const variant = await actions["outfits.create"].run(ctx, { name: "Winter", tpose_mode: "auto" });
  assert.equal(variant.ref_meta.ref_strength, 0.5);
  const preview = async args => (await actions["lowpoly.prompt_preview"].run(ctx, { kind: "tpose", ...args })).ref_strength;
  assert.equal(await preview({}), 0.5);
  assert.equal(await preview({ mode: "from_concept" }), 1);
  const generate = async args => {
    await actions["tpose.generate"].run(ctx, args);
    return strength;
  };
  assert.equal(await generate({}), 0.5);
  assert.equal(await preview({ mode: "from_concept" }), 1);
  assert.equal(await generate({ ref_strength: 1 }), 1);
  assert.equal(await generate({}), 1);
  assert.equal(await preview({ ref_strength: 0 }), 0);
  const { variants, ref_meta } = ctx.project.data();
  const id = variant.active_variant;
  ctx.project.setData({
    variants: { ...variants, [id]: { ...variants[id], ref_strengths: undefined } },
    ref_meta: { ...ref_meta, ref_strength: 1 },
  });
  assert.equal(await preview({}), 1);
  const garment = await actions["outfits.create"].run(ctx, { name: "Coat", outfit_kind: "garment" });
  assert.equal(garment.ref_meta.ref_strength, 1);
});

test("tpose.garment_inpaint inpaints over base T-pose and strips unchanged base character pixels", async () => {
  const ctx = await makeMockCtx({
    owner: "lowpoly",
    installedModels: ["anima", "anima_adapters", "anima_ref", "anima_vace_depth", "anima_mvpaint", "hy3d_shape", "hy3d_paint", "skintokens"],
    kernelOverrides: {
      image_decode_rgba_nd: ({ image }) => {
        const bytes = ctx.blobs.read(image);
        const data = new Uint8Array(4 * 4 * 4);
        // Base image has tag 10, generated image has tag 200 in pixels 0..1 and tag 10 in pixel 2,
        // mask has 255 in pixel 0 (inside mask) and 0 in pixel 1 (outside mask, opaque black!).
        const tag = bytes[bytes.length - 1];
        for (let i = 0; i < 16; i++) {
          if (tag === 255) {
            data[i * 4] = i === 0 ? 255 : 0;
            data[i * 4 + 1] = i === 0 ? 255 : 0;
            data[i * 4 + 2] = i === 0 ? 255 : 0;
            data[i * 4 + 3] = 255;
          } else if (tag === 200) {
            data[i * 4] = i <= 1 ? 200 : 10;
            data[i * 4 + 1] = 10;
            data[i * 4 + 2] = 10;
            data[i * 4 + 3] = 255;
          } else {
            data[i * 4] = 10;
            data[i * 4 + 1] = 10;
            data[i * 4 + 2] = 10;
            data[i * 4 + 3] = 255;
          }
        }
        return { $nd: { shape: [4, 4, 4] }, data };
      },
      image_encode_rgba_nd: ({ tensor }) => {
        if (tensor && tensor.data && tensor.data[0] === 200 && tensor.data[4] === 200) {
          assert.equal(tensor.data[3], 255, "changed garment pixel inside mask must stay opaque");
          assert.equal(tensor.data[7], 0, "pixel outside opaque-black mask must be stripped");
          assert.equal(tensor.data[11], 0, "unchanged base body pixel must be stripped");
          return { blob: ctx._state.createBlob(new Uint8Array([...PNG_BYTES, 201])) };
        }
        return { blob: ctx._state.createBlob(new Uint8Array([...PNG_BYTES, tensor?.data?.[0] ?? 0])) };
      },
    },
    gpuHandler: async (endpoint) => {
      if (endpoint === "/anima/generate") {
        const out = new Uint8Array([...PNG_BYTES, 200]);
        return { ok: true, $out_blobs: { out_path: ctx._state.createBlob(out) } };
      }
      throw new Error(`Unexpected ${endpoint}`);
    },
  });
  // Base T-pose with tag 10
  ctx.variantData("default").write("tpose.png", new Uint8Array([...PNG_BYTES, 10]));
  ctx.project.createVariant("cloak");
  ctx.project.setData({
    variants: {
      ...ctx.project.data().variants,
      cloak: { id: "cloak", name: "Cloak", outfit_kind: "garment", tpose_mode: "garment" },
    },
  });
  const res = await lowpolyPlugin.actions["tpose.garment_inpaint"].run(ctx, {
    variant: "cloak",
    outfit_prompt: "red hooded cloak",
    denoise: 0.8,
    mask_b64: btoa(String.fromCharCode(...new Uint8Array([...PNG_BYTES, 255]))),
  });
  assert.ok(res && !res.interrupted);
  assert.equal(ctx.project.data().variants.cloak.outfit_kind, "garment");
  assert.equal(ctx.variantData("cloak").exists("tpose.png"), true);

  // Preview + cached Apply flow (used by Garment Inpaint Studio): preview works without a pre-created variant
  // (deferred creation on Apply) and commits cached bytes without a 2nd GPU pass.
  const gpuCountBefore = ctx._state.gpuCalls.length;
  const prev = await lowpolyPlugin.actions["tpose.garment_inpaint_preview"].run(ctx, {
    outfit_prompt: "blue scarf",
    denoise: 0.75,
    mask_b64: btoa(String.fromCharCode(...new Uint8Array([...PNG_BYTES, 255]))),
  });
  assert.equal(prev.ok, true);
  assert.equal(prev.interrupted, false);
  assert.ok(prev.preview_b64 && prev.composited_b64 && prev.raw_b64);
  assert.equal(ctx._state.gpuCalls.length, gpuCountBefore + 1);
  const lastGenBody = ctx._state.gpuCalls[ctx._state.gpuCalls.length - 1].body;
  assert.ok(lastGenBody.width >= 384 && lastGenBody.height >= 384, `Garment inpaint must upscale 1x T-pose to full diffusion res, got ${lastGenBody.width}x${lastGenBody.height}`);

  const applied = await lowpolyPlugin.actions["tpose.garment_inpaint_apply"].run(ctx, {
    variant: "cloak",
    stripped_b64: prev.preview_b64,
    outfit_prompt: "blue scarf",
    seed: prev.seed,
  });
  assert.equal(applied.interrupted, false);
  assert.equal(ctx._state.gpuCalls.length, gpuCountBefore + 1, "garment_inpaint_apply must commit cached bytes without a 2nd GPU run");
  assert.equal(ctx.project.data().variants.cloak.outfit_prompt, "blue scarf");
});

test("fitGarmentSpatialMatrix scales and places modular garments from aligned 2D T-poses and local base Z slice", async () => {
  // Base character: 1.80 m tall (Y in [0, 1.80]), torso X centered at 0.0, chest/neck Z in [-0.10, +0.10]
  const baseVerts = new Float32Array([
    -0.25, 0.00, -0.08,   0.25, 0.00,  0.08,
    -0.18, 0.90, -0.10,   0.18, 0.90,  0.10,
    -0.15, 1.35, -0.10,   0.15, 1.35,  0.10,
    -0.12, 1.45, -0.09,   0.12, 1.45,  0.09,
    -0.10, 1.80, -0.08,   0.10, 1.80,  0.08,
  ]);
  // Thin front necklace raw Hy3D mesh: unit width/height [-0.5..0.5], thin Z [-0.08..0.08]
  const necklaceVerts = new Float32Array([
    -0.5, -0.5, -0.08,   0.5, -0.5,  0.08,
    -0.5,  0.5, -0.08,   0.5,  0.5,  0.08,
  ]);
  // Thick wrap-around jacket raw Hy3D mesh: width 1.0, height 0.9, thick Z [-0.30..0.30]
  const jacketVerts = new Float32Array([
    -0.5, -0.45, -0.30,  0.5, -0.45,  0.30,
    -0.5,  0.45, -0.30,  0.5,  0.45,  0.30,
  ]);
  const baseMesh = { id: "base_mesh" };
  const neckMesh = { id: "neck_mesh" };
  const jackMesh = { id: "jack_mesh" };
  const baseImg = { id: "base_img" };
  const neckImg = { id: "neck_img" };
  const jackImg = { id: "jack_img" };
  const opaqueImg = { id: "opaque_img" };

  // Image frame 704x704: base char occupies y=100..700 (bh=600px => 1.80/600 = 0.003 m/px), centered at x=352.
  // Necklace occupies x=322..382 (gw=60px => 0.18m), y=200..260 (gh=60px => 0.18m, center y=230 => Y = (700-230)*0.003 = 1.41m).
  // Jacket occupies x=202..502 (gw=300px => 0.90m), y=200..470 (gh=270px => 0.81m, center y=335 => Y = (700-335)*0.003 = 1.095m).
  const mockCtx = {
    kernels: {
      image_rgba_pixels: ({ image }) => {
        if (image === baseImg) return { width: 704, height: 704, transparent: true, bounds: [102, 100, 500, 600] };
        if (image === neckImg) return { width: 704, height: 704, transparent: true, bounds: [322, 200, 60, 60] };
        if (image === jackImg) return { width: 704, height: 704, transparent: true, bounds: [202, 200, 300, 270] };
        return { width: 704, height: 704, transparent: false, bounds: null };
      },
      mesh_positions: ({ mesh }) => {
        if (mesh === baseMesh) return { data: baseVerts };
        if (mesh === neckMesh) return { data: necklaceVerts };
        if (mesh === jackMesh) return { data: jacketVerts };
        return { data: new Float32Array(0) };
      },
    },
  };

  // 1. Necklace -> ~0.18m scale (NOT 1.80m!), placed at chest/neck Y ~1.41m, front-worn Z in front of chest (+Z)
  const neckFit = fitGarmentSpatialMatrix(mockCtx, neckMesh, { base: baseMesh, baseImage: baseImg, garmentImage: neckImg });
  assert.ok(neckFit && neckFit.metrics.garment_spatial_align);
  assert.ok(Math.abs(neckFit.metrics.scale_factor - 0.18) < 1e-3, `Expected ~0.18m scale, got ${neckFit.metrics.scale_factor}`);
  assert.ok(Math.abs(neckFit.metrics.target_center[0] - 0.0) < 1e-3, `Expected X~0, got ${neckFit.metrics.target_center[0]}`);
  assert.ok(Math.abs(neckFit.metrics.target_center[1] - 1.41) < 1e-3, `Expected Y~1.41m, got ${neckFit.metrics.target_center[1]}`);
  assert.equal(neckFit.metrics.z_mode, "front");
  assert.ok(neckFit.metrics.target_center[2] > 0.09, `Front necklace Z should sit in front of chest surface, got ${neckFit.metrics.target_center[2]}`);

  // 2. Wrap-around jacket -> ~0.90m scale, placed at torso Y ~1.095m, wrap Z centered around 0
  const jackFit = fitGarmentSpatialMatrix(mockCtx, jackMesh, { base: baseMesh, baseImage: baseImg, garmentImage: jackImg });
  assert.ok(jackFit && jackFit.metrics.garment_spatial_align);
  assert.ok(Math.abs(jackFit.metrics.scale_factor - 0.90) < 1e-3, `Expected ~0.90m scale, got ${jackFit.metrics.scale_factor}`);
  assert.ok(Math.abs(jackFit.metrics.target_center[1] - 1.095) < 1e-3, `Expected Y~1.095m, got ${jackFit.metrics.target_center[1]}`);
  assert.equal(jackFit.metrics.z_mode, "wrap");
  assert.ok(Math.abs(jackFit.metrics.target_center[2] - 0.0) < 0.02, `Wrap jacket Z should center on torso, got ${jackFit.metrics.target_center[2]}`);

  // 3. Opaque / non-stripped garment image falls back cleanly to null (caller uses mesh_align_to_base)
  const fallback = fitGarmentSpatialMatrix(mockCtx, neckMesh, { base: baseMesh, baseImage: baseImg, garmentImage: opaqueImg });
  assert.equal(fallback, null);
});

test("all 4 enable/disable combinations of concept & lowpoly satisfy independence invariants", () => {
  const studioAlwaysOn = { stages: { "export.files": {}, "project.summarize": {} } };
  const combos = [
    { name: "both ON", plugins: [studioAlwaysOn, conceptPlugin, lowpolyPlugin], kinds: ["character", "prop"], screens: ["concept", "3d"] },
    { name: "concept-only (2D)", plugins: [studioAlwaysOn, conceptPlugin], kinds: ["character", "prop"], screens: ["concept"] },
    { name: "lowpoly-only (3D)", plugins: [studioAlwaysOn, lowpolyPlugin], kinds: ["character", "prop"], screens: ["3d"] },
    { name: "both OFF", plugins: [studioAlwaysOn], kinds: [], screens: [] },
  ];
  for (const combo of combos) {
    const kinds = new Set();
    const screens = [];
    const stages = new Set();
    const hooks = [];
    for (const p of combo.plugins) {
      for (const k of Object.keys(p.projectKinds || {})) kinds.add(k);
      for (const [id, s] of Object.entries(p.screens || {})) {
        if (s.primary) screens.push({ id, order: s.order });
      }
      for (const st of Object.keys(p.stages || {})) stages.add(st);
      for (const hk of (Array.isArray(p.hooks) ? p.hooks : [])) hooks.push(hk.stage);
    }
    screens.sort((a, b) => a.order - b.order);
    assert.deepEqual([...kinds].sort(), [...combo.kinds].sort(), `${combo.name}: kinds mismatch`);
    assert.deepEqual(screens.map((s) => s.id), combo.screens, `${combo.name}: primary screens mismatch`);
    for (const hk of hooks) {
      assert.ok(stages.has(hk), `${combo.name}: hook '${hk}' references missing stage!`);
    }
  }
});

test("concept.paint_save persists painted pixels as 1x raw/cutout and updates main concept", async () => {
  const paintedBytes = new Uint8Array([...PNG_BYTES, 77, 88, 99]);
  const ctx = await makeMockCtx({
    owner: "concept",
    kernelOverrides: {
      image_info: () => ({ width: 128, height: 128, channels: 4, has_alpha: true }),
      image_probe: () => ({ width: 128, height: 128, has_alpha: true }),
      image_decode_rgba_nd: () => {
        const data = new Uint8Array(4 * 4 * 4).fill(255);
        data[3] = 0; // transparent background pixel -> cutout_manual = true
        return { $nd: { shape: [4, 4, 4] }, data };
      },
      image_encode_rgba_nd: () => ({ blob: ctx._state.createBlob(paintedBytes) }),
    },
  });
  const initB64 = btoa(String.fromCharCode(...PNG_BYTES));
  const up = await conceptPlugin.actions["concept.upload"].run(ctx, { image_b64: initB64 });
  const cid = up.concept_result_id;
  assert.ok(cid);

  const paintB64 = btoa(String.fromCharCode(...paintedBytes));
  const saved = await conceptPlugin.actions["concept.paint_save"].run(ctx, {
    result_id: cid,
    image_b64: paintB64,
  });
  const row = saved.concepts.find((r) => r.id === cid);
  assert.ok(row, "painted concept row present");
  assert.equal(row.width, 128);
  assert.equal(row.height, 128);
  assert.equal(ctx.project.data().concepts.find((r) => r.id === cid).raw_is_1x, true);
  assert.equal(ctx.project.data().concepts.find((r) => r.id === cid).cutout_manual, true);
  assert.equal(ctx.projectData.exists(`concepts/${cid}/image.png`), true);
  assert.equal(ctx.projectData.exists(`concepts/${cid}/raw.png`), false);
  assert.equal(ctx.projectData.exists("concept.png"), true);
  assert.equal(ctx.projectData.exists("concept_raw.png"), false);
});

test("sprite.apply_edits supports paint_b64 in both normal and layers modes", async () => {
  const ctx = await makeMockCtx({
    owner: "concept",
    kernelOverrides: {
      image_info: () => ({ width: 64, height: 64, channels: 4, has_alpha: true }),
      image_probe: () => ({ width: 64, height: 64, has_alpha: true }),
      image_decode_rgba_nd: () => {
        const data = new Uint8Array(4 * 4 * 4).fill(255);
        data[3] = 0;
        return { $nd: { shape: [4, 4, 4] }, data };
      },
      image_resize: ({ image }) => ({ blob: image }),
    },
  });
  const origBytes = new Uint8Array([...PNG_BYTES, 11]);
  const paintBytes = new Uint8Array([...PNG_BYTES, 42]);
  const origB64 = btoa(String.fromCharCode(...origBytes));
  const paintB64 = btoa(String.fromCharCode(...paintBytes));

  // 1. Normal sprites mode: updates path, raw_path, cutout_path, and sets raw_is_1x = true
  const createdGroup = spritePlugin.actions["sprite.group_create"].run(ctx, { name: "Icons", mode: "sprites" });
  const addedSprite = await spritePlugin.actions["sprite.add"].run(ctx, {
    mode: "sprites",
    group_id: createdGroup.group.id,
    image_b64: origB64,
    label: "Potion",
  });
  const sprId = addedSprite.item.id;
  const sprOut = await spritePlugin.actions["sprite.apply_edits"].run(ctx, {
    item_id: sprId,
    paint_b64: paintB64,
  });
  assert.equal(sprOut.ok, true);
  assert.equal(sprOut.item.id, sprId);
  assert.equal(sprOut.item.has_raw, undefined);
  const stAfterSprite = ctx.project.ext();
  const sprRec = stAfterSprite.groups.find((g) => g.id === createdGroup.group.id).items.find((i) => i.id === sprId);
  assert.equal(sprRec.raw_is_1x, true);
  assert.equal(sprRec.cutout_manual, true);
  assert.deepEqual(ctx.projectData.read(sprRec.path), paintBytes);
  assert.equal(sprRec.raw_path, undefined);

  // 2. Layers mode: updates ONLY active layer path; uploaded base source stays completely untouched
  const baseBytes = new Uint8Array([...PNG_BYTES, 99]);
  const baseB64 = btoa(String.fromCharCode(...baseBytes));
  const layersGroup = spritePlugin.actions["sprite.group_create"].run(ctx, { name: "Paper Doll", mode: "layers" });
  const upBase = spritePlugin.actions["sprite.upload_source"].run(ctx, {
    image_b64: baseB64,
    label: "Base Hero",
    group_id: layersGroup.group.id,
  });
  const basePath = `sources/${upBase.source.id}.png`;
  const addedLayer = await spritePlugin.actions["sprite.add"].run(ctx, {
    mode: "layers",
    group_id: layersGroup.group.id,
    image_b64: origB64,
    label: "Hat Layer",
  });
  const layId = addedLayer.item.id;
  const layOut = await spritePlugin.actions["sprite.apply_edits"].run(ctx, {
    item_id: layId,
    paint_b64: paintB64,
  });
  assert.equal(layOut.ok, true);
  const stAfterLayer = ctx.project.ext();
  const layRec = stAfterLayer.groups.find((g) => g.id === layersGroup.group.id).items.find((i) => i.id === layId);
  assert.equal(layRec.raw_is_1x, true);
  assert.deepEqual(ctx.projectData.read(layRec.path), paintBytes);
  assert.deepEqual(ctx.projectData.read(basePath), baseBytes, "base image underneath must remain untouched");
});

test("texture.palette_swap runs diffusion with cached MV layouts, reverts cleanly to None, falls back to CPU without layouts, and refineViews skips hard CPU snap on init_image", async () => {
  const pico = {
    source: "saved",
    origin: { kind: "classic", id: "pico-8-1x" },
    name: "Pico 8",
    ramps: [
      { name: "Dark", colors: ["#000000", "#1d2b53", "#7e2553"], anchors: null },
      { name: "Light", colors: ["#fff1e8", "#ffec27", "#ff004d"], anchors: null },
    ],
    edited: false,
  };

  // 1) Diffusion palette swap path + texture.paint parameter persistence + refineViews without hard snap
  const mvPaintCalls = [];
  const generateCalls = [];
  let pixelSnapCalls = 0;
  const swappedViewTag = (i) => new Uint8Array([...PNG_BYTES, 0x70 + i]);
  const swappedGlbBytes = makeGlbBytes({ asset: { version: "2.0" }, extras: { source: "swapped" } });
  const rawGlbBytes = makeGlbBytes({ asset: { version: "2.0" }, extras: { source: "raw" } });
  const refineInputTags = [];
  const atlasSourceTags = [];
  let atlasTuneCalls = 0;
  let bakeIndex = 0;

  const ctx = await makeMockCtx({
    owner: "lowpoly",
    installedModels: ["anima", "anima_adapters", "anima_ref", "anima_vace_depth", "anima_mvpaint", "hy3d_shape", "hy3d_paint", "skintokens"],
    kernelOverrides: {
      mesh_bake_views: ({ views }) => {
        bakeIndex += 1;
        const firstBytes = ctx.blobs.read(views[0]);
        const isSwapped = firstBytes[firstBytes.length - 1] === 0x70;
        return {
          blob: ctx._state.createBlob(isSwapped ? swappedGlbBytes : rawGlbBytes),
          bake_seen: ctx._state.createBlob(PNG_BYTES),
        };
      },
      mesh_base_texture: ({ mesh }) => {
        const text = new TextDecoder().decode(ctx.blobs.read(mesh));
        const tag = text.includes('"swapped"') ? 0xaa : 0x55;
        return { blob: ctx._state.createBlob(new Uint8Array([...PNG_BYTES, tag])) };
      },
      image_sample_rgb_alpha: ({ image }) => {
        const bytes = ctx.blobs.read(image);
        atlasSourceTags.push(bytes[bytes.length - 1]);
        return { atlas: image, mask: null };
      },
      texture_atlas_tune: ({ atlas }) => {
        atlasTuneCalls += 1;
        return { blob: atlas, info: { ramps: [{ id: "m0", name: "Mat", key: { h: 0, c: 0, l: 50, neutral: true }, colors: ["#000000"], levels: 1, max_levels: 2, coverage: 1, target: null, target_auto: "p0" }], preset: { ramps: [] } }, labels_png: null };
      },
      image_pixel_grid: ({ image }) => {
        pixelSnapCalls += 1;
        const bytes = ctx.blobs.read(image);
        return { blob: ctx._state.createBlob(new Uint8Array([...bytes, 0xee])) };
      },
      image_sample_window: ({ image, depth }) => {
        const bytes = ctx.blobs.read(image);
        refineInputTags.push(bytes[bytes.length - 1]);
        return { init: image, base: image, crop: [0, 0, 512, 512], depth: depth ?? null, noise: null, control: null };
      },
      image_composite_window: ({ generated }) => ({ blob: generated }),
      mesh_edit: ({ mesh }) => ({ blob: mesh }),
      mesh_sort_json_keys: ({ mesh }) => ({ blob: mesh }),
    },
    callHandler: async (action, args) => {
      if (action === "anima.mvpaint") {
        mvPaintCalls.push(args);
        const isSwap = Boolean(args.papify);
        const views = Array.from({ length: 6 }, (_, i) =>
          ctx._state.createBlob(isSwap ? swappedViewTag(i) : new Uint8Array([...PNG_BYTES, 0x10 + i]))
        );
        return { ok: true, interrupted: false, views };
      }
      if (action === "anima.generate") {
        generateCalls.push(args);
        return { ok: true, interrupted: false, image: ctx._state.createBlob(new Uint8Array([...PNG_BYTES, 0x99])) };
      }
      return undefined;
    },
  });

  ctx.me.setSettings = () => {};
  const vfiles = ctx.variantData("default");
  vfiles.write("uv_mesh.glb", makeGlbBytes());
  vfiles.write("tpose.png", new Uint8Array([...PNG_BYTES, 0x01]));
  // Seed stale swapped artifacts to confirm texture.paint clears them
  vfiles.write("baked_swap.glb", makeGlbBytes());
  vfiles.write("views/swapped/view_0.png", PNG_BYTES);

  const painted = await lowpolyPlugin.actions["texture.paint"].run(ctx, {
    seed: 1337,
    paint_resolution: 768,
    paint_steps: 12,
    paint_source: "tpose",
    prompt: "crimson armor",
  });
  assert.equal(painted.ok, true);
  assert.equal(mvPaintCalls.length, 1);

  const metaAfterPaint = ctx.project.data().variants.default;
  assert.equal(metaAfterPaint.paint_seed, 1337);
  assert.equal(metaAfterPaint.paint_backend, "anima_mvpaint");
  assert.equal(metaAfterPaint.paint_resolution, 768);
  assert.equal(metaAfterPaint.paint_steps, 12);
  assert.equal(metaAfterPaint.paint_source, "tpose");
  assert.equal(metaAfterPaint.paint_pixel_lora, false);
  assert.equal(metaAfterPaint.paint_prompt, "crimson armor");
  assert.equal(metaAfterPaint.swap_palette_sig, null);
  assert.equal(vfiles.exists("baked_swap.glb"), false, "texture.paint must clear stale baked_swap.glb");
  assert.equal(vfiles.exists("views/swapped/view_0.png"), false, "texture.paint must clear stale views/swapped/*");

  const paintedView0Before = vfiles.read("views/painted/view_0.png");
  const bakedRawBefore = vfiles.read("baked_raw.glb");

  // Editor state exposes has_mv_layouts: true, swap_palette_sig: null, and empty swapped views before swap
  const stBeforeSwap = await lowpolyPlugin.actions["character.editor_state"].run(ctx, {});
  assert.equal(stBeforeSwap.variants[0].has_mv_layouts, true);
  assert.equal(stBeforeSwap.variants[0].swap_palette_sig, null);
  assert.equal(stBeforeSwap.swapped.length, 0);

  // Run diffusion palette swap
  const swapped = await lowpolyPlugin.actions["texture.palette_swap"].run(ctx, {
    variant: "default",
    palette: pico,
    tex_cfg: { tex_size: 512, palette_swap: pico, dither: "none" },
  });
  assert.equal(swapped.ok, true);
  assert.equal(swapped.interrupted, false);
  assert.equal(swapped.method, "diffusion");
  assert.equal(swapped.seed, 1337);
  assert.equal(mvPaintCalls.length, 2, "texture.palette_swap must invoke anima.mvpaint");
  const swapMvCall = mvPaintCalls[1];
  assert.equal(swapMvCall.seed, 1337, "must reuse saved paint_seed");
  assert.equal(swapMvCall.res, 768, "must reuse saved paint_resolution");
  assert.equal(swapMvCall.steps, 12, "must reuse saved paint_steps");
  assert.equal(swapMvCall.cfg, 1.0);
  assert.equal(swapMvCall.cfg_steps, 0);
  assert.ok(swapMvCall.papify && Array.isArray(swapMvCall.papify.palette_rgb), "must pass papify payload");
  assert.equal(swapMvCall.pos_images.length, 6);
  assert.equal(swapMvCall.nrm_images.length, 6);
  assert.ok(swapMvCall.prompt.includes("crimson armor"), "must reuse saved paint_prompt");

  assert.equal(vfiles.exists("baked_swap.glb"), true, "must write baked_swap.glb");
  for (let i = 0; i < 6; i++) {
    assert.equal(vfiles.exists(`views/swapped/view_${i}.png`), true);
  }
  assert.deepEqual(vfiles.read("views/painted/view_0.png"), paintedView0Before, "views/painted must stay untouched");
  assert.deepEqual(vfiles.read("baked_raw.glb"), bakedRawBefore, "baked_raw.glb must stay untouched");

  const metaAfterSwap = ctx.project.data().variants.default;
  assert.ok(metaAfterSwap.swap_palette_sig, "swap_palette_sig must be persisted");
  assert.equal(atlasSourceTags.at(-1), 0xaa, "applyTexturePost must read baked_swap.glb after diffusion swap");
  assert.equal(atlasTuneCalls, 0, "atlasPass must use clean snapPalette (not texture_atlas_tune) when swap_palette_sig matches with no dither/shading overrides");
  const stAfterSwap = await lowpolyPlugin.actions["character.editor_state"].run(ctx, {});
  assert.equal(stAfterSwap.variants[0].swap_palette_sig, metaAfterSwap.swap_palette_sig);
  assert.equal(stAfterSwap.swapped.length, 6, "editor_state must expose 6 swapped views when swap_palette_sig matches");
  assert.ok(stAfterSwap.swapped[0].includes("views/swapped/view_0.png") && stAfterSwap.swapped[0].includes("&revision="));

  // Preview reads baked_swap.glb too and still exposes materials for Shading UI
  const prevSwap = await lowpolyPlugin.actions["texture.preview"].run(ctx, { variant: "default" });
  assert.equal(atlasSourceTags.at(-1), 0xaa, "previewTexture must read baked_swap.glb when swap_palette_sig matches");
  assert.equal(prevSwap.materials.length, 1, "previewTexture must still return materials for Shading card");

  // Refine with active diffusion swap: uses views/swapped as base and does NOT hard-snap prep.init!
  const snapCountBeforeRefine = pixelSnapCalls;
  const refined = await lowpolyPlugin.actions["texture.refine"].run(ctx, {
    variant: "default",
    front_only: true,
    use_palette: true,
    palette: pico,
    bake: true,
  });
  assert.equal(refined.ok, true);
  assert.deepEqual(refineInputTags, [0x70, 0x71, 0x72, 0x73, 0x74, 0x75], "refineViews must use views/swapped/* as base views when diffusion swap is active");
  assert.equal(generateCalls.length, 1);
  assert.ok(generateCalls[0].papify, "refine must still pass papify");
  const initBytes = ctx.blobs.read(generateCalls[0].init_image);
  assert.notEqual(initBytes[initBytes.length - 1], 0xee, "refineViews must NOT hard-snap prep.init before img2img");
  assert.equal(pixelSnapCalls, snapCountBeforeRefine + 1, "only post-bake atlasPass snaps (not refineViews init_image)");

  // Clear Refine preserves baked_swap.glb and swap_palette_sig and restores from baked_swap.glb
  const cleared = await lowpolyPlugin.actions["texture.clear_refine"].run(ctx, { variant: "default" });
  assert.equal(cleared.ok, true);
  assert.equal(vfiles.exists("baked_swap.glb"), true, "clear_refine must keep baked_swap.glb intact");
  assert.equal(ctx.project.data().variants.default.swap_palette_sig, metaAfterSwap.swap_palette_sig);
  assert.equal(atlasSourceTags.at(-1), 0xaa, "clear_refine must restore from baked_swap.glb when swap_palette_sig matches");

  // Revert to None: instant restore of baked_raw.glb without calling GPU
  const mvCountBeforeRevert = mvPaintCalls.length;
  const reverted = await lowpolyPlugin.actions["texture.palette_swap"].run(ctx, {
    variant: "default",
    palette: { source: "none" },
    tex_cfg: { tex_size: 512, palette_swap: { source: "none" } },
  });
  assert.equal(reverted.ok, true);
  assert.equal(reverted.interrupted, false);
  assert.equal(mvPaintCalls.length, mvCountBeforeRevert, "reverting to None must not invoke GPU");
  assert.equal(vfiles.exists("baked_swap.glb"), false, "reverting to None removes baked_swap.glb");
  assert.equal(vfiles.exists("views/swapped/view_0.png"), false, "reverting to None removes views/swapped/*");
  assert.equal(ctx.project.data().variants.default.swap_palette_sig, null);
  assert.equal(ctx.project.data().variants.default.tex_cfg.palette_swap.source, "none");
  assert.equal(vfiles.exists("baked_raw.glb"), true);
  assert.equal(atlasSourceTags.at(-1), 0x55, "reverting to None must read baked_raw.glb");

  // 2) CPU fallback when cached MV layouts are missing (e.g. imported mesh)
  const importedCalls = [];
  const importedCtx = await makeMockCtx({
    owner: "lowpoly",
    callHandler: async (action, args) => {
      if (action === "anima.mvpaint") {
        importedCalls.push(args);
        throw new Error("Should not call anima.mvpaint without MV layouts");
      }
      return undefined;
    },
  });
  importedCtx.variantData("default").write("baked_raw.glb", makeGlbBytes());
  importedCtx.variantData("default").write("textured_mesh.glb", makeGlbBytes());
  const stImported = await lowpolyPlugin.actions["character.editor_state"].run(importedCtx, {});
  assert.equal(stImported.variants[0].has_mv_layouts, false);

  const cpuSwap = await lowpolyPlugin.actions["texture.palette_swap"].run(importedCtx, {
    variant: "default",
    palette: pico,
    tex_cfg: { tex_size: 512, palette_swap: pico },
  });
  assert.equal(cpuSwap.ok, true);
  assert.equal(cpuSwap.method, "cpu");
  assert.equal(importedCalls.length, 0, "CPU fallback must not call anima.mvpaint");
  assert.equal(importedCtx.project.data().variants.default.tex_cfg.palette_swap.name, "Pico 8");
});

test("texture defaults: paint_lowpoly defaults true with hp/lp fallbacks, refine auto-picks the depth guide", async () => {
  assert.equal(defaultBakeCfg().paint_lowpoly, true);
  assert.equal("controlnet_name" in defaultRefineCfg({}), false);
  assert.equal(installedControlnet({ choices: { controlnets: ["adapters/anima-vace-depth-q8_0.gguf"] } }), "adapters/anima-vace-depth-q8_0.gguf");
  assert.equal(installedControlnet({ choices: { controlnets: ["adapters/anima-vace-depth.safetensors"] } }), "adapters/anima-vace-depth.safetensors");
  assert.equal(installedControlnet({ choices: { controlnets: [] } }), null);

  const renderedMeshes = [];
  const generateCalls = [];
  let controlnets = ["adapters/anima-vace-depth-q8_0.gguf"];

  const lpBytes = makeGlbBytes({ asset: { version: "2.0", generator: "lp" } });
  const hpBytes = makeGlbBytes({ asset: { version: "2.0", generator: "hp" } });

  const ctx = await makeMockCtx({
    owner: "lowpoly",
    installedModels: ["anima", "anima_adapters", "anima_ref", "anima_vace_depth", "anima_mvpaint", "hy3d_shape", "hy3d_paint", "skintokens"],
    kernelOverrides: {
      mesh_render_mv_layouts: ({ mesh }) => {
        const text = new TextDecoder().decode(ctx.blobs.read(mesh));
        renderedMeshes.push(text.includes('"hp"') ? "hp" : "lp");
        const blobs = Array.from({ length: 6 }, () => ctx._state.createBlob(PNG_BYTES));
        return { pos_blobs: blobs, nrm_blobs: blobs, depth_blobs: blobs, frame: [0, 0, 1, 1] };
      },
      mesh_bake_views: () => ({
        blob: ctx._state.createBlob(lpBytes),
        bake_seen: ctx._state.createBlob(PNG_BYTES),
      }),
      image_sample_window: ({ image, depth, control }) => ({
        init: image,
        base: image,
        crop: [0, 0, 512, 512],
        depth: depth ?? null,
        noise: null,
        control: control ? ctx._state.createBlob(PNG_BYTES) : null,
      }),
      image_composite_window: ({ generated }) => ({ blob: generated }),
    },
    callHandler: async (action, args) => {
      if (action === "anima.info") {
        return {
          choices: { unets: ["anima.gguf"], loras: ["loras/pixel_art.safetensors"], ref_adapters: [], controlnets },
          default_unet: "anima.gguf",
          default_lora: "loras/pixel_art.safetensors",
          default_3d_lora: "adapters/front_tpose.safetensors",
          default_ref_adapter: "adapters/anima_ref_adapter_v2_r64.safetensors",
          default_controlnet: controlnets[0] ?? "adapters/anima-vace-depth-q8_0.gguf",
          installed: { anima: true, anima_adapters: true, anima_ref: true, anima_vace_depth: controlnets.length > 0, anima_mvpaint: true },
        };
      }
      if (action === "anima.mvpaint") {
        return { ok: true, interrupted: false, views: Array.from({ length: 6 }, () => ctx._state.createBlob(PNG_BYTES)) };
      }
      if (action === "anima.generate") {
        generateCalls.push(args);
        return { ok: true, interrupted: false, image: ctx._state.createBlob(PNG_BYTES) };
      }
      return undefined;
    },
  });
  ctx.me.setSettings = () => {};

  // image_options reflects whether a VACE depth model is installed
  assert.equal((await lowpolyPlugin.actions["lowpoly.image_options"].run(ctx, {})).has_depth_guide, true);
  controlnets = [];
  assert.equal((await lowpolyPlugin.actions["lowpoly.image_options"].run(ctx, {})).has_depth_guide, false);
  controlnets = ["adapters/anima-vace-depth-q8_0.gguf"];

  const vfiles = ctx.variantData("default");
  vfiles.write("base_mesh.glb", lpBytes);
  vfiles.write("hp_mesh.glb", hpBytes);
  vfiles.write("tpose.png", PNG_BYTES);

  // Default paints on low-poly shape
  await lowpolyPlugin.actions["texture.paint"].run(ctx, { paint_backend: "anima_mvpaint", refine: false });
  assert.equal(renderedMeshes.at(-1), "lp");
  assert.equal(ctx.project.data().variants.default.views_mesh, "lp");

  // Explicit paint_lowpoly: false paints on high-poly shape
  await lowpolyPlugin.actions["texture.paint"].run(ctx, { paint_backend: "anima_mvpaint", refine: false, bake_cfg: { paint_lowpoly: false } });
  assert.equal(renderedMeshes.at(-1), "hp");
  assert.equal(ctx.project.data().variants.default.views_mesh, "hp");

  // Falls back to low-poly when hp_mesh.glb is missing even with paint_lowpoly: false
  vfiles.remove("hp_mesh.glb");
  await lowpolyPlugin.actions["texture.paint"].run(ctx, { paint_backend: "anima_mvpaint", refine: false, bake_cfg: { paint_lowpoly: false } });
  assert.equal(renderedMeshes.at(-1), "lp");
  assert.equal(ctx.project.data().variants.default.views_mesh, "lp");

  // Falls back to high-poly when low-poly mesh is missing even with paint_lowpoly: true
  vfiles.remove("base_mesh.glb");
  vfiles.write("hp_mesh.glb", hpBytes);
  await lowpolyPlugin.actions["texture.paint"].run(ctx, { paint_backend: "anima_mvpaint", refine: false, bake_cfg: { paint_lowpoly: true } });
  assert.equal(renderedMeshes.at(-1), "hp");
  assert.equal(ctx.project.data().variants.default.views_mesh, "hp");

  // Restore low-poly mesh and test refine
  vfiles.write("base_mesh.glb", lpBytes);
  ctx.project.setData({ refine_cfg: { denoise: 0.22, control_strength: 0.22 } });
  vfiles.writeJson("views/cameras.json", {});
  const beforeRefine = generateCalls.length;
  await lowpolyPlugin.actions["texture.refine"].run(ctx, {});
  assert.equal(generateCalls.length - beforeRefine, ctx.kernels.mesh_active_views({}).cameras.length);
  assert.equal(generateCalls.at(-1).controlnet_name, "adapters/anima-vace-depth-q8_0.gguf");
  assert.ok(generateCalls.at(-1).control_image, "installed depth model must be used automatically");

  // When no depth model is installed, refine skips the guide cleanly
  controlnets = [];
  await lowpolyPlugin.actions["texture.refine"].run(ctx, { front_only: true, bake: false });
  assert.equal(generateCalls.at(-1).controlnet_name, undefined);
  assert.equal(generateCalls.at(-1).control_image, undefined);

  // use_depth: false disables depth guidance even when model is installed and preserves control_strength
  controlnets = ["adapters/anima-vace-depth-q8_0.gguf"];
  await lowpolyPlugin.actions["texture.refine"].run(ctx, {
    front_only: true,
    bake: false,
    use_depth: false,
    control_strength: 0.55,
  });
  assert.equal(generateCalls.at(-1).controlnet_name, undefined, "use_depth: false must skip depth controlnet");
  assert.equal(generateCalls.at(-1).control_image, undefined, "use_depth: false must skip depth control image");
  assert.equal(ctx.project.data().refine_cfg.use_depth, false);
  assert.ok(Math.abs(ctx.project.data().refine_cfg.control_strength - 0.55) < 1e-4, "control_strength must be preserved when use_depth is false");

  // Re-enabling use_depth: true restores depth guidance at the preserved strength
  await lowpolyPlugin.actions["texture.refine"].run(ctx, {
    front_only: true,
    bake: false,
    use_depth: true,
    control_strength: 0.55,
  });
  assert.equal(generateCalls.at(-1).controlnet_name, "adapters/anima-vace-depth-q8_0.gguf");
  assert.ok(generateCalls.at(-1).control_image);
  assert.equal(ctx.project.data().refine_cfg.use_depth, true);
});

test("texture.palette_swap_preview: non-mutating 6-view preview, texture.preview cache reuse, instant cached Apply, and CPU fallback", async () => {
  const pico = {
    source: "saved",
    origin: { kind: "classic", id: "pico-8-1x" },
    name: "Pico 8",
    ramps: [{ name: "Main", colors: ["#000000", "#1d2b53", "#ff004d", "#fff1e8"], anchors: null }],
  };
  const sweetie = {
    source: "saved",
    origin: { kind: "classic", id: "sweetie-16-1x" },
    name: "Sweetie 16",
    ramps: [{ name: "Main", colors: ["#1a1c2c", "#5d275d", "#ef7d57", "#ffcd75"], anchors: null }],
  };

  const mvPaintCalls = [];
  const atlasSourceTags = [];
  const swappedViewTag = (i) => new Uint8Array([...PNG_BYTES, 0x80 + i]);
  const swappedGlbBytes = makeGlbBytes({ asset: { version: "2.0" }, extras: { source: "swapped_preview" } });
  const rawGlbBytes = makeGlbBytes({ asset: { version: "2.0" }, extras: { source: "raw" } });

  const ctx = await makeMockCtx({
    owner: "lowpoly",
    installedModels: ["anima", "anima_adapters", "anima_ref", "anima_vace_depth", "anima_mvpaint", "hy3d_shape", "hy3d_paint", "skintokens"],
    kernelOverrides: {
      mesh_bake_views: ({ views }) => {
        const firstBytes = ctx.blobs.read(views[0]);
        const isSwapped = firstBytes[firstBytes.length - 1] === 0x80;
        return {
          blob: ctx._state.createBlob(isSwapped ? swappedGlbBytes : rawGlbBytes),
          bake_seen: ctx._state.createBlob(PNG_BYTES),
        };
      },
      mesh_base_texture: ({ mesh }) => {
        const text = new TextDecoder().decode(ctx.blobs.read(mesh));
        const tag = text.includes('"swapped_preview"') ? 0xbb : 0x55;
        return { blob: ctx._state.createBlob(new Uint8Array([...PNG_BYTES, tag])) };
      },
      image_sample_rgb_alpha: ({ image }) => {
        const bytes = ctx.blobs.read(image);
        atlasSourceTags.push(bytes[bytes.length - 1]);
        return { atlas: image, mask: null };
      },
      texture_atlas_tune: ({ atlas }) => ({
        blob: atlas,
        info: {
          ramps: [{ id: "m0", name: "Mat", key: { h: 0, c: 0, l: 50, neutral: true }, colors: ["#000000"], levels: 1, max_levels: 2, coverage: 1, target: null, target_auto: "p0" }],
          preset: { ramps: [{ name: "Main" }] },
        },
        labels_png: ctx._state.createBlob(PNG_BYTES),
      }),
      image_pixel_grid: ({ image }) => ({ blob: image }),
      mesh_edit: ({ mesh }) => ({ blob: mesh }),
      mesh_sort_json_keys: ({ mesh }) => ({ blob: mesh }),
    },
    callHandler: async (action, args) => {
      if (action === "anima.mvpaint") {
        mvPaintCalls.push(args);
        const isSwap = Boolean(args.papify);
        const views = Array.from({ length: 6 }, (_, i) =>
          ctx._state.createBlob(isSwap ? swappedViewTag(i) : new Uint8Array([...PNG_BYTES, 0x10 + i]))
        );
        return { ok: true, interrupted: false, views };
      }
      return undefined;
    },
  });
  ctx.me.setSettings = () => {};

  const vfiles = ctx.variantData("default");
  vfiles.write("uv_mesh.glb", makeGlbBytes());
  vfiles.write("tpose.png", new Uint8Array([...PNG_BYTES, 0x01]));
  await lowpolyPlugin.actions["texture.paint"].run(ctx, { seed: 77, paint_resolution: 768, paint_steps: 6 });
  assert.equal(mvPaintCalls.length, 1);

  const texturedBefore = vfiles.read("textured_mesh.glb");
  const metaBefore = JSON.parse(JSON.stringify(ctx.project.data().variants.default));

  // 1) Non-mutating 6-view diffusion palette swap preview
  const preview = await lowpolyPlugin.actions["texture.palette_swap_preview"].run(ctx, {
    variant: "default",
    palette: pico,
    tex_cfg: { tex_size: 512, palette_swap: pico, dither: "none" },
  });
  assert.equal(preview.ok, true);
  assert.equal(preview.interrupted, false);
  assert.equal(preview.method, "diffusion");
  assert.equal(preview.outfit_id, "default");
  assert.equal(preview.limited, true);
  assert.equal(preview.seed, 77);
  assert.ok(preview.swap_palette_sig);
  assert.ok(preview.atlas.startsWith("data:image/png;base64,"));
  assert.ok(preview.labels.startsWith("data:image/png;base64,"));
  assert.equal(preview.materials.length, 1);
  assert.equal(preview.choices.length, 1);
  assert.equal(mvPaintCalls.length, 2, "palette_swap_preview must run anima.mvpaint once");
  assert.equal(atlasSourceTags.at(-1), 0xbb, "palette_swap_preview must render atlas from swapped bake");

  // Zero disk writes to the project!
  assert.equal(vfiles.exists("baked_swap.glb"), false, "palette_swap_preview must not write baked_swap.glb");
  assert.equal(vfiles.exists("views/swapped/view_0.png"), false, "palette_swap_preview must not write views/swapped/*");
  assert.deepEqual(vfiles.read("textured_mesh.glb"), texturedBefore, "palette_swap_preview must not touch textured_mesh.glb");
  assert.equal(ctx.project.data().variants.default.swap_palette_sig, metaBefore.swap_palette_sig);

  // 2) Subsequent texture.preview with same palette (e.g. tweaking Size/Dither/Shading) reuses cached swapped bake
  const liveTweak = await lowpolyPlugin.actions["texture.preview"].run(ctx, {
    variant: "default",
    tex_cfg: { tex_size: 256, palette_swap: pico, dither: "bayer-4" },
  });
  assert.equal(atlasSourceTags.at(-1), 0xbb, "texture.preview must reuse cached swapped bake for matching palette");
  assert.equal(liveTweak.materials.length, 1);
  assert.equal(mvPaintCalls.length, 2, "texture.preview must not invoke GPU");

  // Different palette misses the preview cache and uses baked_raw.glb
  await lowpolyPlugin.actions["texture.preview"].run(ctx, {
    variant: "default",
    tex_cfg: { tex_size: 256, palette_swap: sweetie, dither: "none" },
  });
  assert.equal(atlasSourceTags.at(-1), 0x55, "texture.preview must fall back to baked_raw.glb for a different palette");

  // 3) Apply via texture.palette_swap hits the single-entry cache: ZERO second anima.mvpaint call!
  const committed = await lowpolyPlugin.actions["texture.palette_swap"].run(ctx, {
    variant: "default",
    palette: pico,
    tex_cfg: { tex_size: 256, palette_swap: pico, dither: "bayer-4" },
  });
  assert.equal(committed.ok, true);
  assert.equal(committed.method, "diffusion");
  assert.equal(committed.cached, true, "texture.palette_swap must report cached: true on preview cache hit");
  assert.equal(mvPaintCalls.length, 2, "Apply after Preview must NOT run anima.mvpaint a second time");
  assert.equal(vfiles.exists("baked_swap.glb"), true, "cached Apply must persist baked_swap.glb");
  for (let i = 0; i < 6; i++) {
    assert.equal(vfiles.exists(`views/swapped/view_${i}.png`), true);
    const viewBytes = vfiles.read(`views/swapped/view_${i}.png`);
    assert.equal(viewBytes[viewBytes.length - 1], 0x80 + i, `cached view_${i}.png bytes must match preview output`);
  }
  const stAfterCommit = await lowpolyPlugin.actions["character.editor_state"].run(ctx, {});
  assert.equal(stAfterCommit.swapped.length, 6);
  const rebaked = await lowpolyPlugin.actions["texture.bake"].run(ctx, {});
  assert.deepEqual(rebaked.post.tex_cfg, committed.tex_cfg);

  // 4) CPU fallback when MV layouts are unavailable
  const noLayoutCtx = await makeMockCtx({
    owner: "lowpoly",
    callHandler: async (action) => {
      if (action === "anima.mvpaint") throw new Error("Must not call anima.mvpaint without MV layouts");
      return undefined;
    },
  });
  noLayoutCtx.variantData("default").write("baked_raw.glb", rawGlbBytes);
  const cpuPrev = await lowpolyPlugin.actions["texture.palette_swap_preview"].run(noLayoutCtx, {
    variant: "default",
    palette: pico,
    tex_cfg: { tex_size: 512, palette_swap: pico },
  });
  assert.equal(cpuPrev.ok, true);
  assert.equal(cpuPrev.method, "cpu");
  assert.equal(cpuPrev.swap_palette_sig, null);
});

test("editorState reports paint_layer_texels and caches npz_read by (modified, size)", async () => {
  let npzCalls = 0;
  let paintBytes = new Uint8Array([0, 0, 0, 0, 255, 10, 20, 255]);
  const ctx = await makeMockCtx({
    projectPath: "paint-texels-test",
    kernelOverrides: {
      npz_read: () => {
        npzCalls += 1;
        return { paint: { $nd: { dtype: "u8", shape: [1, 2, 4] }, data: paintBytes } };
      },
    },
  });

  // Override stat on variantData to expose modified + size matching the Rust FileStat shape.
  const origVariantData = ctx.variantData;
  let modified = 100;
  ctx.variantData = (vid) => {
    const b = origVariantData(vid);
    const origWrite = b.write.bind(b);
    b.write = (name, bytes) => {
      modified += 1;
      return origWrite(name, bytes);
    };
    b.stat = (name) => (b.exists(name) ? { size: b.read(name).length, modified } : null);
    return b;
  };
  const vfiles = ctx.variantData("default");

  // Absent paint_layer.npz => 0 without calling npz_read
  const stEmpty = await lowpolyPlugin.actions["character.editor_state"].run(ctx, {});
  assert.equal(stEmpty.variants[0].paint_layer_texels, 0);
  assert.equal(npzCalls, 0);

  // Present paint_layer.npz => non-zero texels; repeated calls with same (modified, size) hit cache
  vfiles.write("paint_layer.npz", NPZ_BYTES);
  const stFirst = await lowpolyPlugin.actions["character.editor_state"].run(ctx, {});
  assert.ok(stFirst.variants[0].paint_layer_texels > 0, "expected paint_layer_texels > 0");
  assert.equal(npzCalls, 1);

  const stCached = await lowpolyPlugin.actions["character.editor_state"].run(ctx, {});
  assert.equal(stCached.variants[0].paint_layer_texels, stFirst.variants[0].paint_layer_texels);
  assert.equal(npzCalls, 1, "unchanged (modified, size) must use cached paint_layer_texels");

  // Updating paint_layer.npz invalidates cache
  paintBytes = new Uint8Array([1, 2, 3, 255, 4, 5, 6, 255]);
  vfiles.write("paint_layer.npz", new Uint8Array([...NPZ_BYTES, 9]));
  const stUpdated = await lowpolyPlugin.actions["character.editor_state"].run(ctx, {});
  assert.ok(stUpdated.variants[0].paint_layer_texels > stFirst.variants[0].paint_layer_texels);
  assert.equal(npzCalls, 2);

  // Removing paint_layer.npz drops count back to 0 without calling npz_read
  vfiles.remove("paint_layer.npz");
  const stCleared = await lowpolyPlugin.actions["character.editor_state"].run(ctx, {});
  assert.equal(stCleared.variants[0].paint_layer_texels, 0);
  assert.equal(npzCalls, 2);

  // Re-baking rewrites paint_base.png; the viewer keys its cached copy by this revision
  vfiles.write("paint_base.png", PNG_BYTES);
  const baseRev1 = (await lowpolyPlugin.actions["character.editor_state"].run(ctx, {})).variants[0].paint_base_rev;
  vfiles.write("paint_base.png", PNG_BYTES);
  const baseRev2 = (await lowpolyPlugin.actions["character.editor_state"].run(ctx, {})).variants[0].paint_base_rev;
  assert.ok(baseRev1 !== null && baseRev2 !== baseRev1, "rewriting paint_base.png must change paint_base_rev");
});

test("editorState survives a file that goes away between the check and the read", async () => {
  const ctx = await makeMockCtx({ projectPath: "vanishing-file-test" });
  const origVariantData = ctx.variantData;
  ctx.variantData = (vid) => {
    const b = origVariantData(vid);
    let checks = 0;
    const origExists = b.exists.bind(b);
    b.exists = (name) => (name === "views/cameras.json" ? checks++ === 0 : origExists(name));
    return b;
  };
  const st = await lowpolyPlugin.actions["character.editor_state"].run(ctx, {});
  assert.deepEqual(st.painted_cameras, []);
});

test("SnapRef hybrid wiring: concept style_refs, T-Pose char->cs blend, Concept-first MV-Paint & strict_palette, SnapRef Refine", async () => {
  const genCalls = [];
  const mvCalls = [];
  let snaprefInstalled = true;
  const conceptBytes = new Uint8Array([...PNG_BYTES, 0xaa]);
  const tposeBytes = new Uint8Array([...PNG_BYTES, 0xbb]);
  const pico = {
    source: "saved",
    origin: { kind: "classic", id: "pico-8-1x" },
    name: "Pico 8",
    ramps: [{ name: "Main", colors: ["#000000", "#1d2b53", "#ff004d", "#fff1e8"], anchors: null }],
  };

  const ctx = await makeMockCtx({
    owner: "lowpoly",
    installedModels: ["anima", "anima_adapters", "anima_ref", "anima_vace_depth", "anima_mvpaint", "hy3d_shape", "hy3d_paint", "skintokens"],
    kernelOverrides: {
      image_crop: ({ image }) => ({ blob: image }),
      image_sample_window: ({ image }) => ({ base: image, init: image, crop: null, depth: null, noise: null, control: null }),
      image_composite_window: ({ generated }) => ({ blob: generated }),
    },
    callHandler: async (action, args, c) => {
      if (action === "anima.info") {
        return {
          default_unet: "anima-turbo-v1.1-q8_0.gguf",
          default_lora: "loras/pixel_art.safetensors",
          default_3d_lora: "adapters/front_tpose.safetensors",
          default_ref_adapter: "adapters/anima_ref_adapter_v2_r64.safetensors",
          default_snapref_adapter: snaprefInstalled ? "adapters/snapref_v3_fp8.safetensors" : "",
          has_pixel_tae: true,
          has_pixel_alpha_tae: true,
          has_alpha_tae: true,
          has_alpha_adapter: true,
          has_vace_depth: true,
          has_mvpaint: true,
        };
      }
      if (action === "concept.read") {
        return { id: "c1", is_main: true, image: c.blobs.create(conceptBytes), palette: pico };
      }
      if (action === "anima.generate") {
        genCalls.push(args);
        return { image: c.blobs.create(PNG_BYTES), seed: 1, used_pixel_tae: false, used_alpha_tae: false, last_run: {} };
      }
      if (action === "anima.mvpaint") {
        mvCalls.push(args);
        return { views: Array.from({ length: 6 }, () => c.blobs.create(PNG_BYTES)), last_run: {} };
      }
      return undefined;
    },
  });

  // 1) Concept style refs: add, serve image route, generate with SnapRef mode="style", remove
  const stylePngB64 = Buffer.from(PNG_BYTES).toString("base64");
  const stAdded = await conceptPlugin.actions["concept.style_ref.add"].run(ctx, {
    image_b64: stylePngB64,
    label: "Hero Style",
    style_ref_strength: 0.25,
  });
  assert.equal(stAdded.style_refs.length, 1);
  assert.equal(stAdded.style_ref_strength, 0.25);
  const styleId = stAdded.style_refs[0].id;
  const imgReply = conceptPlugin.routes["GET /concept/style-refs/{id}/image"].run(ctx, { params: { id: styleId } });
  assert.equal(imgReply.status, 200);
  assert.equal(imgReply.content_type, "image/png");

  await conceptPlugin.actions["concept.generate"].run(ctx, { prompt: "1girl, rogue" });
  const conceptCall = genCalls.at(-1);
  assert.equal(conceptCall.ref_adapter, "adapters/snapref_v3_fp8.safetensors");
  assert.equal(conceptCall.ref_slots.length, 1);
  assert.equal(conceptCall.ref_slots[0].mode, "style");
  assert.equal(conceptCall.ref_slots[0].logit_bias, 0.25);

  const stRemoved = await conceptPlugin.actions["concept.style_ref.remove"].run(ctx, { id: styleId });
  assert.equal(stRemoved.style_refs.length, 0);

  // 2) T-Pose always uses SnapRef char->cs blend=0.30 (no silent ref_v2 fallback)
  ctx.projectData.write("concept.png", conceptBytes);
  const actions = lowpolyPlugin.actions;
  await actions["lowpoly.seed_lock"].run(ctx, { card: "tpose", seed: 8421 });
  await actions["tpose.generate"].run(ctx, { lock_base_seed: false, seed: 8421 });
  const fresh = await actions["outfits.create"].run(ctx, { name: "Winter" });
  assert.equal(fresh.ref_meta.lock_base_seed, true);
  assert.equal(fresh.seed_locks.tpose, -1);
  const restored = await actions["outfits.select"].run(ctx, { variant: "default" });
  assert.equal(restored.ref_meta.lock_base_seed, false);
  assert.equal(restored.ref_meta.ref_adapter, "", "Auto is saved as Auto, not as the adapter it picked");
  assert.equal(restored.seed_locks.tpose, 8421);
  const tposeSnapCall = genCalls.at(-1);
  assert.equal(tposeSnapCall.ref_adapter, "adapters/snapref_v3_fp8.safetensors");
  assert.equal(tposeSnapCall.ref_slots.length, 1);
  assert.equal(tposeSnapCall.ref_slots[0].mode, "char");
  assert.equal(tposeSnapCall.ref_slots[0].mode_blend_to, "cs");
  assert.ok(Math.abs(tposeSnapCall.ref_slots[0].mode_blend - 0.3) < 1e-6);

  // 3) MV-Paint: paints from the outfit T-pose by default, skips PAPify when strict_palette=false,
  //    enables late [5, 6] PAPify when strict_palette=true, and Refine uses SnapRef cs (+0.5, denoise 0.40)
  const vfiles = ctx.variantData("default");
  vfiles.write("tpose.png", tposeBytes);
  vfiles.write("uv_mesh.glb", makeGlbBytes());
  ctx.project.setData({
    mesh_source: "concept",
    meta: { ...(ctx.project.data().meta || {}), palette: pico },
    concepts: [{ id: "c1", meta: { palette: pico }, post_cfg: {} }],
    main_concept_id: "c1",
  });

  await lowpolyPlugin.actions["texture.paint"].run(ctx, {
    palette: pico,
    bake_cfg: { strict_palette: false },
  });
  const mvUnconstrained = mvCalls.at(-1);
  assert.equal(mvUnconstrained.papify, undefined, "strict_palette=false must leave MV-Paint unconstrained");
  const refUsedUnconstrained = ctx.blobs.read(mvUnconstrained.ref_image);
  assert.deepEqual([...refUsedUnconstrained], [...tposeBytes], "painting defaults to the T-pose when there is one");

  await lowpolyPlugin.actions["texture.paint"].run(ctx, {
    palette: pico,
    bake_cfg: { strict_palette: true },
    paint_source: "tpose",
  });
  const mvStrict = mvCalls.at(-1);
  assert.ok(mvStrict.papify, "strict_palette=true must enable PAPify on MV-Paint");
  assert.deepEqual(mvStrict.papify.project_steps, [mvStrict.steps - 3, mvStrict.steps - 2]);

  await lowpolyPlugin.actions["texture.refine"].run(ctx, {
    refine_cfg: { scope: "front", use_palette: false },
  });
  const refineCall = genCalls.at(-1);
  assert.equal(refineCall.ref_adapter, "adapters/snapref_v3_fp8.safetensors");
  assert.equal(refineCall.ref_slots.length, 1);
  assert.equal(refineCall.ref_slots[0].mode, "cs");
  assert.equal(refineCall.ref_slots[0].logit_bias, 0.5);
  assert.ok(Math.abs(refineCall.denoise - 0.4) < 1e-6);

  // 4) generate.2d + sprite.generate (Sprites & 2-ref Scenes) use unified SnapRef char->cs blend=0.30
  const refBlob = ctx.blobs.create(conceptBytes);
  await conceptPlugin.actions["generate.2d"].run(ctx, { prompt: "full body knight", ref_image: refBlob });
  const g2dCall = genCalls.at(-1);
  assert.equal(g2dCall.ref_adapter, "adapters/snapref_v3_fp8.safetensors");
  assert.equal(g2dCall.ref_slots.length, 1);
  assert.equal(g2dCall.ref_slots[0].mode, "char");
  assert.equal(g2dCall.ref_slots[0].mode_blend_to, "cs");
  assert.ok(Math.abs(g2dCall.ref_slots[0].mode_blend - 0.3) < 1e-6);

  const { presets: { framings } } = await spritePlugin.actions["sprite.state"].run(ctx, {});
  for (const { id: framing, tags } of framings) {
    const preview = await conceptPlugin.actions["prompt.preview"].run(ctx, { kind: "portrait", framing });
    await spritePlugin.actions["sprite.generate"].run(ctx, { group_id: "portraits", framing });
    assert.ok(preview.prompt.includes(tags) && genCalls.at(-1).prompt.includes(tags), framing);
    const portrait = genCalls.at(-1);
    assert.equal(portrait.ref_strength, 1);
    assert.equal(portrait.ref_slots[0].mode, "cs");
    assert.equal(portrait.ref_slots[0].mode_blend_to, undefined);
  }

  const sprGrp = await spritePlugin.actions["sprite.group_create"].run(ctx, { name: "Scenes", mode: "scenes" });
  const grpId = sprGrp.group?.id || sprGrp.groups?.at(-1)?.id;
  await spritePlugin.actions["sprite.generate"].run(ctx, {
    group_id: grpId,
    prompt: "sunset canyon road",
    extra_ref_b64: stylePngB64,
  });
  const scnCall = genCalls.at(-1);
  assert.equal(scnCall.ref_adapter, "adapters/snapref_v3_fp8.safetensors");
  assert.equal(scnCall.ref_slots.length, 2);
  assert.equal(scnCall.ref_slots[0].mode, "char");
  assert.equal(scnCall.ref_slots[0].mode_blend_to, "cs");
  assert.ok(Math.abs(scnCall.ref_slots[0].mode_blend - 0.3) < 1e-6);
  assert.equal(scnCall.ref_slots[1].mode, "style");

  // 5) Modular garment MV-Paint + Refine: crops/frames garment tpose ref and uses single-object prompt (no character prompt)
  ctx.project.createVariant("necklace");
  ctx.project.setData({
    variants: {
      ...ctx.project.data().variants,
      necklace: { id: "necklace", name: "Necklace", outfit_kind: "garment", outfit_prompt: "gold skull necklace" },
    },
  });
  const neckFiles = ctx.variantData("necklace");
  neckFiles.write("tpose.png", tposeBytes);
  neckFiles.write("uv_mesh.glb", makeGlbBytes());
  await lowpolyPlugin.actions["texture.paint"].run(ctx, { variant: "necklace" });
  const neckMv = mvCalls.at(-1);
  assert.match(neckMv.prompt, /single 3d object/i);
  assert.match(neckMv.prompt, /gold skull necklace/i);
  assert.doesNotMatch(neckMv.prompt, /single character|full body/i);

  await lowpolyPlugin.actions["texture.refine"].run(ctx, {
    variant: "necklace",
    refine_cfg: { scope: "front", use_palette: false },
  });
  const neckRefCall = genCalls.at(-1);
  assert.match(neckRefCall.prompt, /no humans, single object/i);
  assert.match(neckRefCall.prompt, /gold skull necklace/i);
  assert.doesNotMatch(neckRefCall.prompt, /standing a-pose|full body/i);
});

test("stale saved meta.unet_name falls back to default model on concept style preview and inpaint", async () => {
  const genCalls = [];
  const ctx = await makeMockCtx({
    owner: "concept",
    callHandler: (action, args, c) => {
      if (action === "anima.info") {
        return {
          choices: { models: ["anima-turbo-v1.1-q8_0.gguf"], loras: ["loras/pixel_art.safetensors"] },
          default_unet: "anima-turbo-v1.1-q8_0.gguf",
          default_lora: "loras/pixel_art.safetensors",
          paths: { alpha_adapter: "$model:anima/adapters/alpha.safetensors", pixel_tae: "$model:anima/vae/pixel_tae.safetensors" },
          installed: { anima: true },
          style_loras: [],
        };
      }
      if (action === "anima.generate") {
        genCalls.push(args);
        return { image: c.blobs.create(PNG_BYTES), seed: args.seed ?? 42, used_pixel_tae: true, used_alpha_tae: true };
      }
      return undefined;
    },
    kernelOverrides: {
      image_info: () => ({ width: 128, height: 128, channels: 4, has_alpha: true }),
      image_probe: () => ({ width: 128, height: 128, has_alpha: true }),
      image_resize: ({ image }) => ({ blob: image }),
      image_decode_rgba_nd: () => ({ $nd: { shape: [4, 4, 4] }, data: new Uint8Array(4 * 4 * 4).fill(255) }),
      image_encode_rgba_nd: () => ({ blob: ctx._state.createBlob(PNG_BYTES) }),
    },
  });
  // Seed a concept saved under an older fp16 checkpoint that is no longer installed
  const created = await conceptPlugin.actions["concept.generate"].run(ctx, {
    prompt: "catgirl",
    seed: 77,
    unet_name: "anima_turboV11_fp16.safetensors",
  });
  assert.equal(genCalls.at(-1).unet_name, "anima_turboV11_fp16.safetensors", "explicit concept.generate unet_name preserved");
  const cid = created.concept_result_id;

  // Style preview on that saved concept falls back to default (null) instead of failing on missing fp16 file
  await conceptPlugin.actions["concept.style_preview"].run(ctx, { result_id: cid, style_x: -1.0, style_y: 0.5 });
  assert.equal(genCalls.at(-1).unet_name, null, "style preview must fall back to default UNet when saved meta.unet_name is missing");

  // Concept inpaint preview also falls back to default (null)
  const maskB64 = btoa(String.fromCharCode(...PNG_BYTES));
  await conceptPlugin.actions["concept.inpaint_preview"].run(ctx, { result_id: cid, mask_b64: maskB64, prompt: "red scarf" });
  assert.equal(genCalls.at(-1).unet_name, null, "inpaint preview must fall back to default UNet when saved meta.unet_name is missing");
});
