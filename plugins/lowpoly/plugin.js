// 3D Low-Poly workflow plugin (pure ES module, api = "1").
// Registers idempotent ProjectKinds ("character", "prop"), primary "3d" screen (#20),
// 3D slots/stages/artifact DAG, workflow steps, and all T-pose/mesh/UV/texture/rig/clip/export actions.

import { currentSculptBase } from "./lib/layer_transform.js";
import {
  DEFAULT_PROMPT, DEFAULT_TPOSE_ASPECT, EXPRESSION_PRESETS, PROP_DEFAULT_PROMPT,
  QUALITY_PRESETS as QUALITY_2D, SCENE_ASPECTS, TPOSE_ASPECT_IDS, TPOSE_RESOLUTION,
  defaultTexCfg, tposeSize,
} from "./shared-2d/presets.js";
import { buildCharacterAgentActions } from "./lib/agent_actions.js";
import { character2dInitData } from "./shared-2d/defaults_2d.js";
import { animaInfo, currentQuality, presetFor } from "./shared-2d/generate2d.js";
import { HANDOFF_ACTIONS } from "./lib/handoff2d.js";
import { buildMeshActions, DEFAULT_FACES } from "./lib/mesh.js";
import { listOptionsAction } from "./lib/options.js";
import { buildOutfitActions, OUTFIT_ROUTES } from "./lib/outfits2d.js";
import { NONE } from "./shared-2d/palette.js";
import { paletteChoicesAction, paletteMineActions, paletteResolveAction } from "./shared-2d/palette_library.js";
import { agentProjectSummary, pipelineAction } from "./lib/pipeline.js";
import { tposeStrength } from "./lib/state_2d.js";
import { promptPreviewAction } from "./shared-2d/prompt_preview.js";
import { LIGHT_ACTIONS } from "./lib/light.js";
import { buildTextureActions, defaultBakeCfg, installedControlnet, refinePrompt, TEXTURE_ROUTES } from "./lib/texture.js";
import { TPOSE_ACTIONS, TPOSE_ROUTES } from "./lib/tpose2d.js";
import { buildRigActions, RIG_ARTIFACTS, RIG_ROUTES } from "./lib/rig.js";
import {
  assetRouteHandler,
  buildExportActions,
  exportBundleRoute,
  runUnifiedExport,
  summarizeCharacter,
} from "./lib/export.js";
import { editorEdits } from "./lib/editor_edits.js";
import { editorPipeline, editorReadiness } from "./lib/editor_pipeline.js";
import { editorState } from "./lib/editor_state.js";
import { CHARACTER_3D_PAGES } from "./lib/pages_3d.js";
import { QUALITY_PRESETS as QUALITY_3D, outfitWarnings, resolveVariant } from "./lib/common.js";
import { actionError, agentReply, defaultVariantName } from "./shared-2d/common.js";
import { buildPropActions, buildPropKind, PROP_ARTIFACTS, PROP_ROUTES, PROP_STEPS, summarizeProp } from "./lib/prop.js";
import { hydrateProjectData } from "./shared-2d/project_data.js";

function initialVariant(id, name, kind) {
  return {
    id, name, max_faces: kind === "prop" ? 1500 : DEFAULT_FACES,
    tex_cfg: defaultTexCfg(), paint_palette: NONE, rerig_pending: false,
  };
}

export async function lowpolyInitData(ctx, kind = "character", { name } = {}) {
  const data = character2dInitData(kind);
  const { concept, tpose } = presetFor(await currentQuality(ctx));
  const info = await animaInfo(ctx);
  const size = ctx.gpu.vram().steam_deck ? 512 : 704;
  return {
    ...data,
    character: { ...data.character, character_name: name?.trim() || "" },
    post_cfg: { ...data.post_cfg, remove_bg: concept.remove_bg },
    meta: {
      ...data.meta, lora_file: info.default_lora || "",
      lora_strength: 1, steps: concept.steps, width: size, height: size,
    },
    ref_meta: { ...data.ref_meta, steps: tpose.steps },
    bake_cfg: defaultBakeCfg(),
    variants: { default: initialVariant("default", defaultVariantName(kind), kind) },
  };
}

export function lowpolyInitVariant(ctx, vid = "default") {
  const kind = ctx?.project?.info()?.kind ?? "character";
  const name = vid === "default" ? defaultVariantName(kind) : vid;
  return initialVariant(vid, name, kind);
}

export function summarizeLowpoly(ctx, info) {
  const base = summarizeCharacter(ctx, info);
  const summary = (info?.kind ?? ctx.project.info()?.kind) === "prop" ? summarizeProp(ctx, base) : base;
  const files = {
    "hp_mesh.glb": "Shape",
    "base_mesh.glb": "Base Mesh",
    "uv_mesh.glb": "UV Mesh",
    "baked_raw.glb": "Baked Texture",
    "textured_mesh.glb": "Textured Mesh",
    "rigged_mesh.glb": "Rigged Mesh",
    "tpose.png": "T-Pose",
    "parts.json": "Parts",
    "bake_seen.png": "Bake Coverage",
    "views/cameras.json": "Cameras",
  };
  for (const vid of ctx.project.listVariants()) {
    const data = ctx.variantData(vid);
    const best = summary.assets.find((asset) => asset.id === `variant:${vid}/mesh`);
    if (best) best.meta.category = ctx.project.data().prop?.category ?? ctx.project.data().character?.category ?? "other";
    const views = ["painted", "refined"].flatMap((kind) => data.list(`views/${kind}`)
      .filter((file) => new RegExp(`^views/${kind}/view_\\d+\\.png$`).test(file))
      .map((file) => [file, kind === "painted" ? "Painted View" : "Refined View"]));
    for (const [file, label] of [...Object.entries(files), ...views]) {
      if (!data.exists(file)) continue;
      const type = file.endsWith(".png") ? "image/png" : file.endsWith(".json") ? "application/json" : "mesh/glb";
      summary.assets.push({
        id: `variant:${vid}/lowpoly/${file}`, type, label, variant: vid,
        rel_path: `variants/${vid}/lowpoly/${file}`, url: "", meta: {},
      });
    }
  }
  return summary;
}

const workflowActions = {
  ...buildPropActions(),
  ...buildOutfitActions(),
  ...TPOSE_ACTIONS,
  ...HANDOFF_ACTIONS,
  "lowpoly.palette_choices": paletteChoicesAction({ title: "List palettes for 3D texture", http: "GET /lowpoly/palettes/choices" }),
  "lowpoly.palette_resolve": paletteResolveAction({ title: "Resolve palette for 3D texture", http: "POST /lowpoly/palettes/resolve" }),
  ...paletteMineActions("lowpoly.palette_mine_", "/lowpoly/palettes/mine/"),
  ...buildMeshActions(),
  ...buildTextureActions(),
  ...LIGHT_ACTIONS,
  ...buildRigActions(),
  ...buildExportActions(),
  "lowpoly.prompt_preview": promptPreviewAction({
    http: "POST /lowpoly/prompt-preview",
    title: "Preview the T-pose or refine prompt", group: "tpose",
    doc: "Compose the T-pose prompt and automatic tags or the default refine prompt.",
  }, refinePrompt, tposeStrength),
  "lowpoly.image_options": {
    http: "GET /lowpoly/image-options",
    title: "Read the 3D image controls",
    group: "tpose",
    effect: "read",
    agent: false,
    doc: "List installed styles and available T-pose / texture image controls.",
    async run(ctx) {
      const [lorasInfo, info] = await Promise.all([
        ctx.call("anima.loras", {}),
        animaInfo(ctx),
      ]);
      return {
        default_lora: lorasInfo.default_lora || "",
        default_3d_lora: lorasInfo.default_3d_lora || "",
        loras: lorasInfo.all_loras || [],
        has_depth_guide: Boolean(installedControlnet(info)),
        defaults: { prompt: DEFAULT_PROMPT, prop_prompt: PROP_DEFAULT_PROMPT },
        expression_presets: EXPRESSION_PRESETS,
        scene_aspects: SCENE_ASPECTS,
        tpose_aspects: TPOSE_ASPECT_IDS.map(id => {
          const [width, height] = tposeSize(id, 1);
          return { id, width, height };
        }),
        default_tpose_aspect: DEFAULT_TPOSE_ASPECT,
        tpose_resolution: TPOSE_RESOLUTION,
      };
    },
  },
};

export const pluginDefinition = {
  agentReply,
  projectKinds: {
    ...buildPropKind(lowpolyInitData, lowpolyInitVariant, hydrateProjectData, summarizeLowpoly, runUnifiedExport),
    character: {
      label: "Character",
      plural: "Characters",
      newLabel: "New Character",
      primaryScreens: [],
      usesVariants: true,
      variantLabel: "Outfit",
      protectedVariants: { default: "Default Outfit" },
      initData: (ctx, kindOrOpts, maybeOpts) =>
        lowpolyInitData(ctx, "character", typeof kindOrOpts === "string" ? maybeOpts : kindOrOpts),
      initVariant: lowpolyInitVariant,
      hydrateData: hydrateProjectData,
      summarize: summarizeLowpoly,
      export: runUnifiedExport,
    },
  },

  screens: {
    "3d": {
      label: "3D",
      primary: true,
      order: 20,
      layout: "workbench",
      view: "script",
      kinds: ["character", "prop"],
      slots: ["screen.workbench", "step.body", "3d.rail", "3d.sidebar", "3d.panel"],
      doing: "Building mesh…",
      making: "low-poly 3D model",
    },
  },

  slots: {
    "screen.workbench": { screen: "3d", region: "viewport", capabilities: ["viewer"] },
    "step.body": { screen: "3d", region: "sidebar", capabilities: ["viewer"] },
    "3d.rail": { screen: "3d", region: "rail", capabilities: ["viewer"] },
    "3d.sidebar": { screen: "3d", region: "sidebar", capabilities: ["viewer"] },
    "3d.panel": { screen: "3d", region: "panel", capabilities: ["viewer"], doc: "Under the 3D view, for results to pick from. No height while the page is empty." },
  },

  stages: {
    "export.outfit": { doc: "Post-process an individual outfit GLB before bundling.", continueOnError: true },
    "uv.charts": { doc: "Inspect or modify UV chart layout after unwrapping." },
    "outfit.warnings": { doc: "Collect advisory checks for an outfit prior to export." },
    "mesh.post": { doc: "Post-process a newly generated 3D base mesh." },
    "texture.post": { doc: "Post-process a textured GLB after palette and shading passes." },
    "texture.layers": { doc: "Name an outfit's extra textures: add {id, texture} to `layers`, the texture a PNG laid out like its atlas.", continueOnError: true },
  },

  artifacts: {
    ...PROP_ARTIFACTS,
    ...RIG_ARTIFACTS,
    variants: {
      label: "Variants",
      scopedToVariant: false,
      dataKeys: ["variants"],
    },
    tpose: {
      label: "T-Pose",
      scopedToVariant: true,
      files: ["lowpoly/tpose.png"],
      dataKeys: [],
    },
    base_mesh: {
      label: "Base Mesh",
      scopedToVariant: true,
      files: ["lowpoly/hp_mesh.glb", "lowpoly/base_mesh.glb", "lowpoly/aligned_mesh.glb"],
    },
    mesh_edits: {
      label: "Mesh Edits",
      scopedToVariant: true,
      dependsOn: ["base_mesh"],
      files: [
        "lowpoly/hp_knife.npz",
        "lowpoly/cuts.json",
        "lowpoly/base_mesh_precut.glb",
        "lowpoly/paint_layer.npz",
        "lowpoly/paint_base.png",
        "lowpoly/sculpt_layer.npz",
        "lowpoly/removed_parts.npz",
        "lowpoly/weight_fixes.npz",
        "lowpoly/parts.json",
        "lowpoly/parts_mesh.glb",
      ],
    },
    density_stamps: {
      label: "Density Stamps",
      scopedToVariant: true,
      files: ["lowpoly/detail_stamps.json", "lowpoly/detail_applied.json", "lowpoly/texel_stamps.json"],
    },
    uv_mesh: {
      label: "UV Mesh",
      scopedToVariant: true,
      dependsOn: ["base_mesh"],
      files: ["lowpoly/uv_mesh.glb"],
      dataKeys: ["uv_charts"],
    },
    paint_views: {
      label: "Painted Views",
      scopedToVariant: true,
      files: ["lowpoly/mv_views.json", "lowpoly/views/**/*.png", "lowpoly/views/cameras.json"],
    },
    baked_texture: {
      label: "Baked Texture",
      scopedToVariant: true,
      dependsOn: ["uv_mesh", "paint_views"],
      files: [
        "lowpoly/baked_raw.glb",
        "lowpoly/baked_swap.glb",
        "lowpoly/bake_seen.png",
        "lowpoly/baked_raw_src.glb",
        "lowpoly/bake_seen_src.png",
      ],
    },
    textured_mesh: {
      label: "Textured Mesh",
      scopedToVariant: true,
      dependsOn: ["baked_texture"],
      files: ["lowpoly/textured_mesh.glb"],
    },
    rigged_mesh: {
      label: "Rigged Mesh",
      scopedToVariant: true,
      dependsOn: ["textured_mesh"],
      files: ["lowpoly/rigged_mesh.glb"],
    },
  },

  steps: {
    ...PROP_STEPS,
    tpose: {
      card: "T-Pose",
      produces: ["tpose"],
      after: "concept",
      mainAction: "tpose.generate",
      kinds: ["character", "prop"],
    },
    mesh: {
      card: "Mesh",
      produces: ["base_mesh", "uv_mesh"],
      done: (ctx, variant) => {
        const files = ctx.variantData(variant);
        return files.exists("uv_mesh.glb") || files.exists("base_mesh.glb");
      },
      after: "tpose",
      lock: async (ctx, args) => (await editorReadiness(ctx, args)).steps.find(step => step.id === "mesh").lock,
      mainAction: "generate_mesh",
      kinds: ["character", "prop"],
    },
    uv: {
      card: "UV",
      needs: ["base_mesh"],
      produces: ["uv_mesh"],
      after: "mesh",
      mainAction: "uv.unwrap",
      kinds: ["character", "prop"],
    },
    texture: {
      card: "Texture",
      needs: ["uv_mesh"],
      produces: ["paint_views", "baked_texture", "textured_mesh"],
      after: "uv",
      lock: async (ctx, args) => (await editorReadiness(ctx, args)).steps.find(step => step.id === "texture").lock,
      mainAction: "texture.paint",
      kinds: ["character", "prop"],
    },
    rig: {
      card: "Rig",
      needs: ["textured_mesh"],
      produces: ["rigged_mesh"],
      after: "texture",
      mainAction: "rig.auto",
      kinds: ["character"],
      optional: true,
    },
    export: {
      card: "Export",
      after: "rig",
      mainAction: "export.save",
      kinds: ["character", "prop"],
      lock: async (ctx, args) => (await editorReadiness(ctx, args)).steps.find(step => step.id === "export").lock,
    },
  },

  actions: {
    list_options: listOptionsAction,
    "pipeline.get": pipelineAction,
    "lowpoly.summarize": {
      title: "Summarize 3D low-poly project assets",
      doc: "Return the 3D stage, variants, mesh/rig/icon assets, and metadata for the active project.",
      effect: "read",
      agent: false,
      args: { type: "object", properties: { info: { type: "object" } }, additionalProperties: false },
      run(ctx, args = {}) {
        return summarizeLowpoly(ctx, args.info);
      },
    },
    "lowpoly.agent_summary": agentProjectSummary,
    "character.agent_summary": agentProjectSummary,
    "character.quality_presets": {
      title: "Character and prop quality presets",
      doc: "Return the stage presets for Studio's quality settings.",
      effect: "read",
      agent: false,
      pluginPerm: "gpu",
      run() {
        return Object.fromEntries(Object.entries(QUALITY_2D)
          .map(([quality, steps]) => [quality, { ...steps, ...QUALITY_3D[quality] }]));
      },
    },
    ...workflowActions,
    ...buildCharacterAgentActions(workflowActions),
    "character.editor_edits": editorEdits,
    "character.editor_pipeline": editorPipeline,
    "character.editor_state": {
      http: "GET /editor/state", title: "Read the 3D workspace",
      doc: "Read the selected project and its 3D workspace assets.", group: "project", effect: "read", agent: false,
      args: { type: "object", additionalProperties: false },
      run: editorState,
    },
    "outfits.warnings": {
      title: "What a change would lose", group: "variant", effect: "read", agent: false,
      doc: "Collect plugin warnings about rebuilding or exporting the selected outfit.",
      http: "GET /variants/warnings",
      args: {
        type: "object", additionalProperties: false,
        properties: { variant: { type: "string" }, change: { enum: ["mesh", "export"] } },
      },
      async run(ctx, args) {
        const variant = resolveVariant(ctx, args.variant);
        const change = args.change ?? "mesh";
        return { variant, change, ...await outfitWarnings(ctx, variant, change) };
      },
    },
  },

  routes: {
    ...OUTFIT_ROUTES,
    ...TPOSE_ROUTES,
    ...TEXTURE_ROUTES,
    "GET /export/bundle": { effect: "read", run: exportBundleRoute },
    ...PROP_ROUTES,
    ...RIG_ROUTES,
    "GET /asset/{kind}/{*name}": {
      effect: "read",
      asset: "project",
      run: assetRouteHandler,
    },
    "GET /mesh/sculpt-base": {
      effect: "read", asset: "project",
      run(ctx, req) {
        const variant = resolveVariant(ctx, req.queryParams.variant?.[0]);
        const files = ctx.variantData(variant);
        const layer = files.exists("sculpt_layer.npz") ? files.readBlob("sculpt_layer.npz") : null;
        const blob = layer ? currentSculptBase(ctx, layer) : null;
        return {
          status: blob ? 200 : 204, content_type: "application/octet-stream",
          headers: { "cache-control": "no-store" }, body: blob ? ctx.blobs.read(blob) : new Uint8Array(),
        };
      },
    },
    "GET /mesh/paint-base": {
      effect: "read",
      asset: "project",
      run(ctx, req) {
        const vid = resolveVariant(ctx, (req.queryParams ?? req.query)?.variant);
        const data = ctx.variantData(vid);
        if (!data.exists("paint_base.png")) throw actionError("No paint base yet. Re-bake the texture first.", "not_found");
        return {
          status: 200, content_type: "image/png", headers: { "cache-control": "no-store" },
          body: data.read("paint_base.png"),
        };
      },
    },
  },

  pages: CHARACTER_3D_PAGES,
};

if (typeof definePlugin === "function") {
  definePlugin(pluginDefinition);
}

export default pluginDefinition;
