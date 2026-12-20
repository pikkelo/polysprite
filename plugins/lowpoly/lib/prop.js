import { getVariantMeta, readProjectData } from "./common.js";
import { actionError } from "../shared-2d/common.js";
import { buildAlignActions } from "./prop_align.js";
import { buildIconsActions, iconRoute } from "./prop_icons.js";
import { buildPartsActions, loadParts, partsTextRoute } from "./prop_parts.js";
import { PROP_CATEGORIES, PROP_ICON_SIZES, PROP_VIEWS } from "./prop_presets.js";

export function summarizeProp(ctx, base) {
  const data = readProjectData(ctx);
  const category = data.character?.category || "other";
  const assets = base.assets.map(asset => asset.type === "mesh/glb"
    ? { ...asset, meta: { ...asset.meta, category } }
    : asset);
  const variants = base.variants.map(entry => {
    const files = ctx.variantData(entry.id);
    const meta = getVariantMeta(ctx, entry.id);
    const doc = loadParts(ctx, files);
    const sizes = PROP_ICON_SIZES.filter(size => files.exists(`icons/icon_${size}.png`));
    const part_count = doc?.parts.length ?? 0;
    const export_mode = doc?.export_mode ?? "static";
    const prefix = `variants/${entry.id}/lowpoly/`;
    if (doc) {
      assets.push({
        id: `variant:${entry.id}/parts`, type: "application/json", label: `${entry.name} Parts`, variant: entry.id,
        rel_path: prefix + "parts.json", url: "", meta: { count: part_count, export_mode },
      });
    }
    for (const size of sizes) {
      assets.push({
        id: `variant:${entry.id}/icon:${size}`, type: "image/png", label: `${entry.name} Icon ${size}px`,
        variant: entry.id, rel_path: prefix + `icons/icon_${size}.png`, url: "", meta: { size },
      });
    }
    return { ...entry, meta: { ...entry.meta, part_count, icon_sizes: sizes, export_mode, dims_m: meta.align_metrics?.dims_m ?? null } };
  });
  return {
    ...base, assets, variants,
    meta: { ...base.meta, category },
    thumb_asset_id: base.thumb_asset_id ?? assets.find(asset => asset.id.includes("/icon:"))?.id ?? null,
  };
}

export function buildPropKind(initData, initVariant, hydrateData, summarize, runExport) {
  return {
    prop: {
      label: "Prop", plural: "Props", newLabel: "New Prop or Vehicle",
      primaryScreens: [], usesVariants: true, variantLabel: "Variant",
      protectedVariants: { default: "Default Variant" },
      async initData(ctx, kind = "prop", options) {
        return { ...await initData(ctx, kind, options), prop: { size_dim: "height", size_m: 1 } };
      },
      initVariant,
      hydrateData,
      summarize: (ctx, info) => summarizeProp(ctx, summarize(ctx, info)),
      export: runExport,
    },
  };
}

export const PROP_ARTIFACTS = {
  parts: { label: "Prop Parts", scopedToVariant: true, kinds: ["prop"], files: ["lowpoly/parts.json"] },
  icons: {
    label: "Prop Icons", scopedToVariant: true, kinds: ["prop"], dataKeys: ["icon_sizes"],
    files: ["lowpoly/icons/icons.json", "lowpoly/icons/icon_*.png"],
  },
};

export const PROP_STEPS = {
  prop_align: { card: "Front & Size", needs: ["base_mesh"], after: "mesh", mainAction: "prop.align", kinds: ["prop"], optional: true },
  prop_parts: {
    card: "Parts", needs: ["base_mesh"], produces: ["parts"], after: "texture",
    mainAction: "prop.parts_detect", kinds: ["prop"], optional: true,
  },
  prop_icons: {
    card: "Icons", needs: ["base_mesh"], produces: ["icons"], after: "prop_parts",
    mainAction: "prop.icons_render", kinds: ["prop"], optional: true,
  },
};

export const PROP_ROUTES = {
  "GET /props/icons/{size_file}": { effect: "read", asset: "project", run: iconRoute },
  "GET /props/parts/txt": { effect: "read", run: partsTextRoute },
};

export function buildPropActions() {
  return {
    ...buildPartsActions(),
    ...buildIconsActions(),
    ...buildAlignActions(),
    "prop.settings": {
      title: "Set prop category and view", doc: "Set the prop's category and preferred concept view.",
      group: "prop", kinds: ["prop"], effect: "project", undo: "keep", http: "POST /props/settings",
      args: { type: "object", properties: {
        category: { type: "string", enum: Object.keys(PROP_CATEGORIES) },
        view: { type: "string", enum: ["auto", ...Object.keys(PROP_VIEWS)] },
      }, required: ["category", "view"] },
      run(ctx, { category, view }) {
        if (ctx.project.info()?.kind !== "prop") throw actionError("These settings are for prop projects.");
        const data = readProjectData(ctx);
        const { size_dim, size_m } = PROP_CATEGORIES[category];
        const prop = category === data.character?.category ? data.prop : { ...data.prop, size_dim, size_m };
        const character = { ...data.character, category, view };
        ctx.project.setData({ character, prop });
        return { character, prop };
      },
    },
  };
}
