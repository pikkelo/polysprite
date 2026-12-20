import { patchVariantMeta, randHex, readProjectData, slugify } from "./common.js";
import { actionError } from "../shared-2d/common.js";
import { isLimited, mainConceptPalette, rows } from "../shared-2d/palette.js";
import { PROP_ICON_SIZES } from "./prop_presets.js";
import { loadParts, propSource } from "./prop_parts.js";
import { partsContext, propVariant, variantArgs } from "./rig_files.js";

const OUTLINES = ["outer", "inner", "none"];
const SHADINGS = ["soft", "toon", "none"];
const SETTINGS = "icons/icons.json";
const NO_CACHE = { "cache-control": "no-store, no-cache, must-revalidate, max-age=0", pragma: "no-cache", expires: "0" };

function iconPath(size) {
  return `icons/icon_${size}.png`;
}

function iconSettings(files) {
  if (!files.exists(SETTINGS)) return {};
  try {
    const settings = files.readJson(SETTINGS);
    if (!settings || typeof settings !== "object" || Array.isArray(settings)) return {};
    for (const key of ["outline", "shading", "source"]) {
      if (settings[key] != null && typeof settings[key] !== "string") return {};
    }
    for (const key of ["yaw", "pitch"]) {
      if (settings[key] != null && !Number.isFinite(settings[key])) return {};
    }
    return settings;
  } catch {
    return {};
  }
}

export function iconList(rig, source) {
  const settings = iconSettings(rig.files);
  const sourceStat = source ? rig.files.stat(source.file) : null;
  const iconStat = rig.files.exists(SETTINGS) ? rig.files.stat(SETTINGS) : null;
  const stale = Boolean(sourceStat && iconStat && sourceStat.modified > iconStat.modified + 0.5);
  const tag = randHex(3);
  return PROP_ICON_SIZES.filter(size => rig.files.exists(iconPath(size))).map(size => ({
    size, stale, yaw: settings.yaw ?? null, pitch: settings.pitch ?? null,
    url: `/api/plugins/lowpoly/props/icons/${size}.png?variant=${encodeURIComponent(rig.id)}&t=${tag}`,
  }));
}

function paletteColors(ctx, meta) {
  const swap = meta.tex_cfg?.palette_swap;
  const texture = isLimited(swap) ? swap : meta.paint_palette;
  const { colors } = rows(isLimited(texture) ? texture : mainConceptPalette(ctx));
  return colors.length ? colors : null;
}

function getSizes(sizes) {
  if (sizes && (!sizes.length || sizes.some(size => !PROP_ICON_SIZES.includes(size)))) {
    throw actionError("Icon sizes are 16, 32, 64 and 128.", "bad_request", { field: "sizes" });
  }
  return [...new Set(sizes ?? PROP_ICON_SIZES)].sort((a, b) => a - b);
}

function sourceDigest(ctx, source) {
  return ctx.kernels.hash_sha256({ data: source.blob }).sha256;
}

export function renderPropIcons(ctx, rig, source, args = {}) {
  const requested = getSizes(args.sizes);
  if (args.outline != null && !OUTLINES.includes(args.outline)) throw actionError("Outline is outer, inner or none.", "bad_request", { field: "outline" });
  if (args.shading != null && !SHADINGS.includes(args.shading)) throw actionError("Shading is soft, toon or none.", "bad_request", { field: "shading" });
  if (args.yaw != null && !Number.isFinite(args.yaw)) throw actionError("yaw must be a number of degrees.", "bad_request", { field: "yaw" });
  if (args.pitch != null && !(args.pitch >= -90 && args.pitch <= 90)) {
    throw actionError("pitch must be between -90 and 90 degrees.", "bad_request", { field: "pitch" });
  }
  const previous = iconSettings(rig.files);
  const sizes = [...new Set([...requested, ...iconList(rig, source).map(icon => icon.size)])].sort((a, b) => a - b);
  const outline = args.outline ?? (OUTLINES.includes(previous.outline) ? previous.outline : "outer");
  const shading = args.shading ?? previous.shading ?? "soft";
  const yaw = args.yaw ?? previous.yaw ?? 45;
  const pitch = args.pitch ?? previous.pitch ?? 30;
  const data = readProjectData(ctx);
  const post = data.post_cfg ?? {};
  const palette = args.palette !== false ? paletteColors(ctx, rig.meta) : null;
  const { icons } = ctx.kernels.mesh_render_icons({
    mesh: source.blob, sizes, yaw_deg: yaw, pitch_deg: pitch, shading, palette, outline,
    outline_color: typeof post.outline_color === "string" ? post.outline_color : "darker",
    outline_darken: Number.isFinite(post.outline_darken) ? post.outline_darken : 0.5,
    outline_hex: typeof post.outline_hex === "string" ? post.outline_hex : "#141013",
  });
  return { icons, requested, settings: { outline, palette_colors: palette?.length ?? 0, pitch, shading, sizes,
    source: source.file, source_sha256: sourceDigest(ctx, source), yaw } };
}

export function savePropIcons(files, rendered) {
  for (const [size, blob] of Object.entries(rendered.icons)) files.writeBlob(iconPath(size), blob);
  files.writeJson(SETTINGS, rendered.settings);
}

export function exportPropIcons(ctx, rig, source, persist) {
  const existing = iconList(rig, source);
  if (existing.length && !existing.some(icon => icon.stale)) {
    // Undo and Redo restore the mesh and icon settings together, so their timestamps can tie.
    const previous = iconSettings(rig.files).source_sha256;
    if (!previous || previous === sourceDigest(ctx, source)) {
      return Object.fromEntries(existing.map(({ size }) => [size, rig.files.readBlob(iconPath(size))]));
    }
  }
  const rendered = renderPropIcons(ctx, rig, source);
  if (persist) savePropIcons(rig.files, rendered);
  return rendered.icons;
}

function render(ctx, args) {
  const rig = propVariant(ctx, args.variant);
  const source = propSource(rig.files);
  if (!source) throw actionError("Make the 3D mesh first.", "bad_request",
    { fix: { tool: "generate_mesh", args: {}, needs_user_ok: true } });
  const rendered = renderPropIcons(ctx, rig, source, args);
  savePropIcons(rig.files, rendered);
  patchVariantMeta(ctx, rig.id, { icon_sizes: rendered.settings.sizes });
  const icons = iconList(rig, source);
  let parts_visible = null;
  const doc = loadParts(ctx, rig.files);
  if (doc?.parts.length >= 2) {
    try {
      const { pixels } = ctx.kernels.mesh_parts_icon_pixels({
        ...partsContext(ctx, source.blob), doc, size: Math.max(...rendered.settings.sizes),
        yaw_deg: rendered.settings.yaw, pitch_deg: rendered.settings.pitch,
      });
      if (pixels) parts_visible = doc.parts.map(({ id, name, role }, i) => ({
        id, name, role, pixels: Math.floor(pixels[i] * 10 + 0.5) / 10,
      }));
    } catch {
      // Icons can still be used when their mesh has no matching part anchors.
    }
  }
  return {
    variant: rig.id, prop_icons: icons, icons, icons_source: source.file, icons_requested: rendered.requested, parts_visible,
  };
}

export function iconRoute(ctx, req) {
  const input = req.params.size_file;
  if (!input.endsWith(".png")) throw actionError("Icon must end with .png.", "not_found");
  const raw = input.slice(0, -4);
  const size = Number(raw);
  if (!/^\d+$/.test(raw) || !PROP_ICON_SIZES.includes(size)) {
    throw actionError("Icon sizes are 16, 32, 64 and 128.", "bad_request", { field: "size_file" });
  }
  const rig = propVariant(ctx, req.queryParams.variant?.[0]);
  const path = iconPath(size);
  if (!rig.files.exists(path)) {
    throw actionError(`No ${size}px icon yet. Render the icons first.`, "not_found",
      { fix: { tool: "prop_icons_render", args: {}, needs_user_ok: false } });
  }
  const downloadable = Boolean(Number(req.queryParams.download?.[0]));
  const name = slugify(readProjectData(ctx).character?.character_name, "prop", 40);
  const variant = slugify(rig.meta.name, rig.id, 32);
  return { status: 200, content_type: "image/png", headers: NO_CACHE, body: rig.files.read(path),
    ...(downloadable && { filename: `${name}_${variant}_icon_${size}.png` }) };
}

export function buildIconsActions() {
  return {
    "prop.icons_render": {
      doc: "Render the prop at 16, 32, 64 and 128 pixels or refresh selected sizes.",
      title: "Render the icons", group: "prop", kinds: ["prop"], http: "POST /props/icons",
      effect: "project", undo: "snapshot", pluginPerm: "projects",
      args: variantArgs({
        sizes: { type: "array", items: { type: "integer" } }, outline: { type: "string" }, shading: { type: "string" },
        palette: { type: "boolean" }, yaw: { type: "number" }, pitch: { type: "number" },
      }),
      run: render,
    },
  };
}
