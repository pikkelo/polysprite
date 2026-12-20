import { DEFAULT_FACES, knifeState, paintLayerTexels } from "./mesh.js";
import { PROP_CATEGORIES, PROP_SIZE_PRESETS } from "./prop_presets.js";
import { iconList } from "./prop_icons.js";
import { rigVariant } from "./rig_files.js";
import { meshAssetUrl, readBestMeshBlob, workerPolicy } from "./common.js";
import * as palette from "../shared-2d/palette.js";
import { savedPaintResolution } from "./texture.js";
import { currentQuality } from "../shared-2d/generate2d.js";
import { state2d } from "./state_2d.js";

const PAINT_TEXELS_CACHE_MAX = 32;
const paintTexelsCache = new Map(); // `${projectPath}\0${variantId}` -> { modified, size, texels }

function cachedPaintLayerTexels(ctx, projectPath, variantId, files) {
  const key = `${projectPath}\0${variantId}`;
  if (!files.exists("paint_layer.npz")) {
    paintTexelsCache.delete(key);
    return 0;
  }
  const st = typeof files.stat === "function" ? files.stat("paint_layer.npz") : null;
  const hit = st && st.modified != null && st.size != null ? paintTexelsCache.get(key) : null;
  if (hit && hit.modified === st.modified && hit.size === st.size) {
    paintTexelsCache.delete(key);
    paintTexelsCache.set(key, hit);
    return hit.texels;
  }
  const texels = paintLayerTexels(ctx, files);
  if (st && st.modified != null && st.size != null) {
    if (paintTexelsCache.has(key)) paintTexelsCache.delete(key);
    paintTexelsCache.set(key, { modified: st.modified, size: st.size, texels });
    if (paintTexelsCache.size > PAINT_TEXELS_CACHE_MAX) {
      paintTexelsCache.delete(paintTexelsCache.keys().next().value);
    }
  }
  return texels;
}

const STAGES = {
  hp: ["hp_mesh.glb"],
  lp: ["uv_mesh.glb", "base_mesh.glb"],
  final: ["textured_mesh.glb"],
  rigged: ["rigged_mesh.glb"],
  rig_preview: ["rig_preview.glb"],
};

// A file can go away between the check and the read; only an error with the file still there is real.
function readJsonIfPresent(files, name) {
  if (!files.exists(name)) return null;
  try {
    return files.readJson(name);
  } catch (err) {
    if (files.exists(name)) throw err;
    return null;
  }
}

function meshAssets(files, variant, projectPath) {
  const assets = {};
  for (const [stage, choices] of Object.entries(STAGES)) {
    const file = choices.find(name => files.exists(name));
    if (file) {
      const revision = files.stat(file)?.modified ?? "";
      assets[stage] = meshAssetUrl(variant, file) + "&revision=" + encodeURIComponent(projectPath + ":" + revision);
    }
  }
  return assets;
}

export function variantName(number) {
  return `Variant ${number}`;
}

export async function editorState(ctx) {
  const state = await state2d(ctx);
  const settings = ctx.me.settings();
  const quality = await currentQuality(ctx);
  state.paint_defaults = {
    paint_quality: quality,
    paint_backend: settings.paint_backend,
    paint_resolution: savedPaintResolution(settings, settings.paint_backend, quality === "fast", workerPolicy(ctx).tier),
  };
  state.next_variant_name = variantName(state.variants.length + 1);
  if (!state.project) {
    return {
      ...state,
      variants: state.variants.map(row => ({
        ...row, mesh_assets: {}, max_faces: row.max_faces ?? DEFAULT_FACES,
        has_views: false, has_baked_mesh: false, has_rigged_mesh: false, weight_fixes: null,
        knife_cuts: 0, has_paint_base: false, paint_base_rev: null, has_baked_seen: false, sculpt_layer: false,
        paint_layer_texels: 0,
      })),
      normals: [], painted: [], refined: [], swapped: [], has_refined: false, painted_cameras: [],
    };
  }
  const variants = state.variants.map(row => {
    const files = ctx.variantData(row.id);
    const mesh_assets = meshAssets(files, row.id, state.project.path);
    const max_faces = row.max_faces ?? (state.kind === "prop" ? 1500 : DEFAULT_FACES);
    return { ...row, mesh_assets, max_faces, has_views: files.exists("mv_views.json"),
      has_baked_mesh: files.exists("baked_raw.glb"),
      has_rigged_mesh: Boolean(mesh_assets.rigged),
      weight_fixes: row.rig_info?.weight_fixes ?? null,
      knife_cuts: knifeState(ctx, files).knife_applied,
      has_paint_base: files.exists("paint_base.png"),
      paint_base_rev: files.exists("paint_base.png") ? files.stat("paint_base.png")?.modified ?? null : null,
      has_baked_seen: files.exists("bake_seen.png"),
      sculpt_layer: files.exists("sculpt_layer.npz"),
      paint_layer_texels: cachedPaintLayerTexels(ctx, state.project.path, row.id, files),
    };
  });
  const files = ctx.variantData(state.active_variant);
  const rows = readJsonIfPresent(files, "mv_views.json") ?? [];
  const viewAssets = key => rows.map(row => {
    const file = row[key];
    if (!file || !files.exists(file)) return null;
    const revision = files.stat(file)?.modified ?? "";
    return meshAssetUrl(state.active_variant, file) + "&revision=" + encodeURIComponent(state.project.path + ":" + revision);
  });
  state.normals = viewAssets("normal");
  state.painted = viewAssets("file");
  state.refined = viewAssets("refined");
  state.has_refined = state.refined.some(Boolean);
  const activeRow = variants.find(row => row.id === state.active_variant) || null;
  const activeSwapPal = activeRow?.tex_cfg?.palette_swap;
  const swapMatches = Boolean(
    activeRow?.swap_palette_sig
    && palette.isLimited(activeSwapPal)
    && activeRow.swap_palette_sig === palette.sig(activeSwapPal)
  );
  const swapped = [];
  if (swapMatches) {
    let allExist = true;
    for (let i = 0; i < 6; i++) {
      const file = `views/swapped/view_${i}.png`;
      if (!files.exists(file)) {
        allExist = false;
        break;
      }
      const revision = files.stat(file)?.modified ?? "";
      swapped.push(meshAssetUrl(state.active_variant, file) + "&revision=" + encodeURIComponent(state.project.path + ":" + revision));
    }
    if (!allExist) swapped.length = 0;
  }
  state.swapped = swapped;
  state.painted_cameras = readJsonIfPresent(files, "views/cameras.json")?.views ?? [];
  if (state.kind === "prop") {
    const active = rigVariant(ctx, state.active_variant);
    const source = readBestMeshBlob(ctx, active.id, ["textured", "uv", "base", "hp"]);
    return { ...state, variants, prop: { ...state.prop, categories: PROP_CATEGORIES, size_presets: PROP_SIZE_PRESETS }, prop_icons: iconList(active, source) };
  }
  return { ...state, variants };
}
