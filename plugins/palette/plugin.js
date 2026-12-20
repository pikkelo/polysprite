// Headless Palette capability plugin: exposes reusable cross-plugin palette listing
// (57 classic strips + custom palettes, including ramps), resolution, quantization, and formatting.

import { buildMineActions, PALETTE_ROUTES } from "./lib/library.js";
import {
  LIST_FIX,
  NONE,
  actionError,
  asSaved,
  classic,
  classicList,
  effectiveConceptPalette,
  flatColors,
  formatGpl,
  formatHex,
  formatPal,
  hexOf,
  listMine,
  mineGet,
  normalize,
  parseHex,
  rows,
  sig,
} from "./lib/model.js";

const paletteSchema = { type: ["object", "null"], properties: { fit: { type: "string" } } };
const blobSchema = { type: "object", properties: { $blob: { type: "string" } }, required: ["$blob"] };

function isObj(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

function originError() {
  return actionError("Say which palette: origin {kind, id} from palette_choices.", "bad_request", {
    field: "origin",
    fix: LIST_FIX,
  });
}

function resolvePalette(ctx, raw) {
  if (raw == null) {
    if (!ctx.project.info()) return { ...NONE };
    const data = ctx.project.data() || {};
    return effectiveConceptPalette(data.meta, data.post_cfg);
  }
  if (!isObj(raw) || raw.source === "none" || raw.ramps?.length) return normalize(raw);
  const withFit = (p) => typeof raw.fit === "string" ? { ...p, fit: raw.fit } : p;
  if (raw.source === "saved") {
    const o = raw.origin;
    if (!isObj(o) || !["classic", "mine"].includes(o.kind) || typeof o.id !== "string") throw originError();
    return withFit(o.kind === "classic" ? classic(ctx, o.id) : asSaved(mineGet(ctx, o.id), "mine"));
  }
  if (raw.source === "concept") {
    if (ctx.project.info()) {
      const data = ctx.project.data() || {};
      const cur = effectiveConceptPalette(data.meta, data.post_cfg);
      if (cur.source === "concept" && cur.ramps?.length) return withFit(cur);
    }
    throw actionError("There's no concept palette yet: generate or upload a concept first.", "bad_request");
  }
  return normalize(raw);
}

function describePalette(pal) {
  const normalized = normalize(pal);
  const r = rows(normalized);
  return {
    source: normalized.source,
    name: normalized.name || "No limit",
    colors: flatColors(normalized),
    rgb: r.colors,
    ramps: normalized.ramps || [],
    anchors: r.anchors,
    signature: sig(normalized),
    palette: normalized,
  };
}

function rgbListFromArgs(ctx, args) {
  if (Array.isArray(args.colors) && args.colors.length) {
    return args.colors.map((c) => {
      if (Array.isArray(c) && c.length === 3 && c.every((v) => Number.isInteger(v) && v >= 0 && v <= 255)) return c;
      if (typeof c === "string") {
        const parsed = parseHex(c);
        if (parsed) return parsed;
      }
      throw actionError(`'${c}' isn't a valid color like #a1b2c3 or [r, g, b].`, "bad_request", { field: "colors" });
    });
  }
  const pal = resolvePalette(ctx, args.palette ?? null);
  return rows(pal).colors;
}

export const pluginDefinition = {
  actions: {
    "palette.list": {
      title: "List available palettes with ramps",
      doc: "Return the 57 built-in classic palettes and custom palettes, each with colors and grouped ramps.",
      effect: "read",
      agent: false,
      args: { type: "object", additionalProperties: false, properties: {} },
      run(ctx) {
        return {
          none: { ...NONE },
          classic: classicList(ctx),
          mine: listMine(ctx),
        };
      },
    },

    "palette.get": {
      title: "Resolve a palette or the project main palette",
      doc: "Resolve a palette reference (classic, custom, or inline ramps) or the open project's active palette, returning colors, ramps, anchors, and signature.",
      effect: "read",
      agent: false,
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          palette: paletteSchema,
          id: { type: ["string", "null"] },
          kind: { enum: ["classic", "mine", null] },
        },
      },
      run(ctx, args = {}) {
        let ref = args.palette ?? null;
        if (ref == null && typeof args.id === "string" && args.id.trim()) {
          ref = { source: "saved", origin: { kind: args.kind || "classic", id: args.id.trim() } };
        }
        return describePalette(resolvePalette(ctx, ref));
      },
    },

    "palette.quantize": {
      title: "Quantize an image to a palette",
      doc: "Remap an image blob to a specified palette (or the open project's active palette) with optional Bayer dithering.",
      effect: "read",
      agent: false,
      args: {
        type: "object",
        additionalProperties: false,
        required: ["image"],
        properties: {
          image: blobSchema,
          palette: paletteSchema,
          colors: { type: "array" },
          dither: { enum: ["none", "bayer-2", "bayer-4", "bayer-8"] },
          dither_amount: { type: "number", minimum: 0, maximum: 1 },
          dither_band: { type: "integer", minimum: 1, maximum: 64 },
        },
      },
      run(ctx, args) {
        let palInfo = null;
        let paletteRgb;
        let outPaletteRgb = null;
        if (Array.isArray(args.colors) && args.colors.length) {
          paletteRgb = rgbListFromArgs(ctx, args);
        } else {
          const pal = resolvePalette(ctx, args.palette ?? null);
          palInfo = describePalette(pal);
          if (!palInfo.rgb.length) {
            return { image: args.image, colors: [], signature: palInfo.signature };
          }
          paletteRgb = palInfo.anchors ?? palInfo.rgb;
          outPaletteRgb = palInfo.anchors ? palInfo.rgb : null;
        }
        const remapped = ctx.kernels.palette_remap({
          image: args.image,
          palette: paletteRgb,
          out_palette: outPaletteRgb,
          dither: args.dither ?? "none",
          dither_amount: args.dither_amount ?? 0.5,
          dither_band: args.dither_band ?? 1,
        });
        return {
          image: remapped.blob,
          colors: palInfo ? palInfo.colors : paletteRgb.map(([r, g, b]) =>
            "#" + [r, g, b].map((v) => v.toString(16).padStart(2, "0")).join("")),
          signature: palInfo ? palInfo.signature : "custom",
        };
      },
    },

    "palette.extract": {
      title: "Extract a palette from an image",
      doc: "Extract up to 48 representative colors from an image blob and return a normalized palette object.",
      effect: "read",
      agent: false,
      args: {
        type: "object",
        additionalProperties: false,
        required: ["image"],
        properties: {
          image: blobSchema,
          colors: { type: "integer", minimum: 2, maximum: 48 },
          opaque_only: { type: "boolean" },
          name: { type: "string" },
        },
      },
      run(ctx, args) {
        const count = Math.max(2, Math.min(48, Math.round(Number(args.colors) || 16)));
        const extracted = ctx.kernels.palette_extract({
          image: args.image,
          colors: count,
          opaque_only: args.opaque_only !== false,
        });
        const rgb = Array.isArray(extracted?.colors) ? extracted.colors : [];
        if (!rgb.length) {
          return describePalette(NONE);
        }
        const hexes = rgb.map((c) => hexOf(c));
        const name = (args.name || "").trim() || `Extracted (${hexes.length})`;
        return describePalette({
          source: "concept",
          name,
          colors: Math.max(8, Math.min(48, hexes.length)),
          ramps: [{ name: "Extracted", colors: hexes }],
          edited: false,
        });
      },
    },

    "palette.export_gpl": {
      title: "Format a palette as .gpl, .pal, or .hex",
      doc: "Serialize a palette (or the open project's active palette) as GIMP .gpl, JASC .pal, or .hex text.",
      effect: "read",
      agent: false,
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          palette: paletteSchema,
          colors: { type: "array" },
          name: { type: "string" },
          format: { enum: ["gpl", "pal", "hex"] },
        },
      },
      run(ctx, args = {}) {
        const format = args.format ?? "gpl";
        const rgbList = rgbListFromArgs(ctx, args);
        if (!rgbList.length) {
          throw actionError("No palette colors to export.", "bad_request");
        }
        const name = (args.name || "").trim() || "Polysprite palette";
        const text = format === "pal" ? formatPal(rgbList)
          : format === "hex" ? formatHex(rgbList)
            : formatGpl(rgbList, name);
        return {
          format,
          filename: `palette.${format}`,
          text,
          colors: rgbList.length,
        };
      },
    },
    ...buildMineActions(),
  },
  routes: {
    ...PALETTE_ROUTES,
  },
};

if (typeof definePlugin === "function") {
  definePlugin(pluginDefinition);
}

export default pluginDefinition;
