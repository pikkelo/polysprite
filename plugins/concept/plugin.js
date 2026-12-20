// Concept workflow plugin (pure ES module, api = "1").
// Owns 2D visual & style exploration for characters and props: Anima generation,
// masked inpainting, pixel grid tuning, palette swap, cutout editing, and cross-plugin concept reads.

import { agentReply, defaultVariantName } from "./shared-2d/common.js";
import { buildConceptAgentActions } from "./lib/agent_actions.js";
import { buildConceptActions, CONCEPT_ROUTES } from "./lib/concept2d.js";
import { conceptAssets } from "./lib/concept_gallery.js";
import { character2dInitData } from "./shared-2d/defaults_2d.js";
import { animaInfo, currentQuality, presetFor } from "./shared-2d/generate2d.js";
import { HANDOFF_ACTIONS } from "./lib/handoff2d.js";
import { buildIdentityActions } from "./lib/identity.js";
import { NONE } from "./shared-2d/palette.js";
import { paletteChoicesAction, paletteMineActions, paletteResolveAction } from "./shared-2d/palette_library.js";
import {
  DEFAULT_PROMPT, DEFAULT_TPOSE_ASPECT, EXPRESSION_PRESETS, PROP_DEFAULT_PROMPT,
  SCENE_ASPECTS, TPOSE_ASPECT_IDS, TPOSE_RESOLUTION, defaultTexCfg, tposeSize,
} from "./shared-2d/presets.js";
import { hydrateProjectData } from "./shared-2d/project_data.js";
import { ITEM_KEYS } from "./lib/item_cfg.js";
import { promptPreviewAction } from "./shared-2d/prompt_preview.js";

const hydrateConceptData = ctx => hydrateProjectData(ctx, {
  portrait_post_cfg: ITEM_KEYS.portrait, scene_post_cfg: ITEM_KEYS.scene,
});

const DEFAULT_FACES = 3000;

function initialVariant(id, name, kind) {
  return {
    id, name, max_faces: kind === "prop" ? 1500 : DEFAULT_FACES,
    tex_cfg: defaultTexCfg(), paint_palette: NONE, rerig_pending: false,
  };
}

export async function conceptInitData(ctx, kind = "character", { name } = {}) {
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
    bake_cfg: { symfill: true, paint_lowpoly: true, paint_pixel_lora: false, strict_palette: false, paint_lora_file: "", paint_lora_strength: 1.0 },
    variants: { default: initialVariant("default", defaultVariantName(kind), kind) },
  };
}

export function conceptInitVariant(ctx, vid = "default") {
  const kind = ctx?.project?.info()?.kind ?? "character";
  const name = vid === "default" ? defaultVariantName(kind) : vid;
  return initialVariant(vid, name, kind);
}

function contributeConceptSummary(ctx, summary) {
  const out = summary && typeof summary === "object" ? { ...summary } : {};
  const assets = Array.isArray(out.assets) ? out.assets.slice() : [];
  const have = new Set(assets.map(a => a.id));
  const pushAsset = (asset) => {
    if (!have.has(asset.id)) {
      assets.push(asset);
      have.add(asset.id);
    }
  };
  if (ctx.projectData.exists("concept.png")) {
    pushAsset({
      id: "concept", type: "image/png", label: "Concept", variant: null,
      rel_path: "data/concept/concept.png", url: "", meta: {},
    });
  }
  for (const asset of conceptAssets(ctx)) pushAsset(asset);
  const hasConcept = have.has("concept") || assets.some(a => a.id.startsWith("concept:"));
  let thumb = out.thumb_asset_id ?? null;
  if (!thumb) {
    if (have.has("concept")) thumb = "concept";
    else {
      const first = assets.find(a => a.id.startsWith("concept:"));
      if (first) thumb = first.id;
    }
  }
  const stage = (!out.stage || out.stage === "Empty") && hasConcept ? "Concept" : (out.stage || "Empty");
  const data = ctx.project.data() || {};
  return {
    ...out,
    stage,
    thumb_asset_id: thumb,
    variants: Array.isArray(out.variants) ? out.variants : [],
    assets,
    meta: {
      character_name: data.character?.character_name ?? "",
      ...(out.meta || {}),
      has_concept: hasConcept || Boolean(out.meta?.has_concept),
    },
  };
}

async function summarizeProject(ctx, info) {
  let base = {};
  try {
    const res = await ctx.call("lowpoly.summarize", { info });
    if (res && typeof res === "object") base = res;
  } catch (err) {
    if (!["not_found", "unavailable"].includes(err?.code)) throw err;
  }
  const merged = contributeConceptSummary(ctx, base);
  const hooked = await ctx.runHooks("project.summarize", merged);
  return hooked && typeof hooked === "object" ? hooked : merged;
}

const workflowActions = {
  ...buildConceptActions(),
  ...buildIdentityActions(),
  "palette.choices": paletteChoicesAction({
    title: "List the palettes to pick from", http: "GET /palette/choices",
    doc: "List the project's concept palette, saved palettes, and the built-in classic palettes.", agent: true,
  }),
  "palette.resolve": paletteResolveAction({ title: "Preview a palette pick", http: "POST /palette/resolve" }),
  ...paletteMineActions("palette.mine_", "/palette/mine/"),
  ...HANDOFF_ACTIONS,
  "prompt.preview": promptPreviewAction({
    title: "Preview the final prompt", group: "concept", http: "GET /prompt/preview",
    doc: "Compose the prompt and automatic tags from unsaved image controls.",
  }),
  "character.image_options": {
    title: "Read the image controls",
    group: "concept",
    http: "GET /image-options",
    effect: "read",
    agent: false,
    doc: "List installed styles and the available image generation controls.",
    async run(ctx) {
      const lorasInfo = await ctx.call("anima.loras", {});
      return {
        default_lora: lorasInfo.default_lora || "",
        default_3d_lora: lorasInfo.default_3d_lora || "",
        loras: lorasInfo.all_loras || [],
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
    character: {
      label: "Character",
      plural: "Characters",
      newLabel: "New Character",
      primaryScreens: [],
      usesVariants: true,
      variantLabel: "Outfit",
      protectedVariants: { default: "Default Outfit" },
      initData: (ctx, kindOrOpts, maybeOpts) =>
        conceptInitData(ctx, "character", typeof kindOrOpts === "string" ? maybeOpts : kindOrOpts),
      initVariant: conceptInitVariant,
      hydrateData: hydrateConceptData,
      summarize: summarizeProject,
    },
    prop: {
      label: "Prop",
      plural: "Props",
      newLabel: "New Prop or Vehicle",
      primaryScreens: [],
      usesVariants: true,
      variantLabel: "Variant",
      protectedVariants: { default: "Default Variant" },
      initData: (ctx, kindOrOpts, maybeOpts) =>
        conceptInitData(ctx, "prop", typeof kindOrOpts === "string" ? maybeOpts : kindOrOpts),
      initVariant: conceptInitVariant,
      hydrateData: hydrateConceptData,
      summarize: summarizeProject,
    },
  },

  screens: {
    concept: {
      label: "Concept",
      primary: true,
      order: 10,
      layout: "workbench",
      view: "script",
      kinds: ["character", "prop"],
      slots: ["screen.workbench"],
      doing: "Generating concept…",
      making: "concept sprite",
    },
  },

  stages: {
    "concept.post": { doc: "Post-process concept art after pixel grid and outline processing." },
  },

  hooks: [
    {
      stage: "project.summarize",
      run: (ctx, summary) => contributeConceptSummary(ctx, summary),
    },
  ],

  artifacts: {
    identity: {
      label: "Identity",
      scopedToVariant: false,
      dataKeys: ["character"],
    },
    concept: {
      label: "Concept",
      scopedToVariant: false,
      files: ["data/concept/concept.png"],
    },
  },

  steps: {
    concept: {
      card: "Concept",
      produces: ["concept"],
      mainAction: "concept.generate",
      kinds: ["character", "prop"],
    },
  },

  actions: {
    ...workflowActions,
    ...buildConceptAgentActions(workflowActions),
  },

  routes: {
    ...CONCEPT_ROUTES,
  },

  pages: [
    {
      id: "concept",
      title: "Concept",
      slot: "screen.workbench",
      screen: "concept",
      kit: "core",
      scripts: [
        "shared-2d/card_rows.js",
        "concept_markup.js",
        "shared-2d/extra_screens.js",
        "image_controls.js",
        "shared-2d/style_options.js",
        "shared-2d/style_sliders.js",
        "shared-2d/palette_panel.js",
        "shared-2d/image_outline.js",
        "shared-2d/image_inpaint.js",
        "shared-2d/image_style.js",
        "image_page.js",
        "concept.js",
        "shared-2d/image_cutout.js",
        "shared-2d/image_paint.js",
        "concept_page.js",
      ],
      styles: ["shared-2d/image_paint.css", "shared-2d/image_style.css", "concept.css"],
    },
  ],
};

if (typeof definePlugin === "function") {
  definePlugin(pluginDefinition);
}

export default pluginDefinition;
