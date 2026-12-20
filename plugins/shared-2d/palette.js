// Per-asset palette model.
import { actionError } from "./common.js";
import { readConceptSafe } from "./concept_bridge.js";
import { decodeRgba, hasTransparency, processConcept, removeBgIfOpaque } from "./generate2d.js";
import { paletteSignature } from "./palette_signature.js";

export const NONE = Object.freeze({ source: "none" });
export const MAX_COLORS = 256;
const FIT_SHIFTS = Object.freeze({ subtle: 3, balanced: 5.5, bold: 8 });
export const GENERATION_FIT = "bold";
export const PICTURE_FIT = "subtle";
export const FIT_ARG = { type: "string", enum: Object.keys(FIT_SHIFTS) };
export const PALETTE_ARG = { type: "object", properties: { fit: FIT_ARG } };
const SOURCES = ["none", "concept", "saved"];
const ORIGIN_ID = /^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$/;
const CONCEPT_FIELDS = ["enabled", "remove_bg", "alpha_threshold", "grid_mode", "target_px", "outline",
  "outline_color", "outline_darken", "outline_hex"];
export const RAMPS_NOTE = "polysprite_ramps";
export const ANCHORS_NOTE = "polysprite_anchors";

const object = value => value !== null && typeof value === "object" && !Array.isArray(value);
export const trim = value => value.replace(/^\p{White_Space}+|\p{White_Space}+$/gu, "");
const clipped = (value, n) => Array.from(value).slice(0, n).join("");
export const cleanName = raw => typeof raw === "string"
  ? clipped(trim(raw).replace(/\p{White_Space}+/gu, " "), 60)
  : "";

export function parseHex(raw) {
  const value = trim(raw).replace(/^#+/, "");
  return /^[a-f0-9]{6}$/i.test(value) ? value.match(/../g).map(c => parseInt(c, 16)) : null;
}

const hexOf = rgb => "#" + rgb.map(c => c.toString(16).padStart(2, "0")).join("");
const bad = message => actionError(message, "bad_request", { field: "palette" });

function checkedHex(value, what) {
  const rgb = typeof value === "string" && parseHex(value);
  if (!rgb) throw bad("'" + value + "' isn't a " + what + " like #a1b2c3.");
  return hexOf(rgb);
}

export function cleanRamps(raw) {
  const seen = new Set();
  const ramps = [];
  for (const r of Array.isArray(raw) ? raw : []) {
    if (!object(r)) continue;
    const colors = [];
    const anchors = [];
    (Array.isArray(r.colors) ? r.colors : []).forEach((value, i) => {
      const color = checkedHex(value, "color");
      const anchor = Array.isArray(r.anchors) ? r.anchors[i] : null;
      const match = anchor == null ? color : checkedHex(anchor, "color to match as");
      if (seen.has(color)) return;
      seen.add(color);
      colors.push(color);
      anchors.push(match);
    });
    if (colors.length) {
      ramps.push({
        name: typeof r.name === "string" ? clipped(trim(r.name), 40) : "",
        colors,
        anchors: anchors.some((a, i) => a !== colors[i]) ? anchors : null,
      });
    }
  }
  if (seen.size > MAX_COLORS) throw bad("A palette can hold at most 256 colors.");
  return ramps;
}

export function normalizeFit(raw, fallback = PICTURE_FIT) {
  const v = typeof raw === "string" ? raw.trim().toLowerCase() : "";
  return Object.hasOwn(FIT_SHIFTS, v) ? v : fallback;
}

export function withPaletteFit(pal, fallback) {
  return isLimited(pal) ? { ...pal, fit: normalizeFit(pal.fit, fallback) } : pal;
}

export function paletteFlowShift(pal, defaultFit = PICTURE_FIT) {
  if (!isLimited(pal)) return null;
  const fit = normalizeFit(pal.fit, defaultFit);
  return fit === PICTURE_FIT ? null : FIT_SHIFTS[fit];
}

export function conceptColors(n) {
  return Number.isInteger(n) ? Math.max(8, Math.min(48, n)) : 24;
}

export function normalize(raw) {
  if (raw == null) return { ...NONE };
  if (!object(raw)) throw bad("A palette is an object with a source.");
  const { source } = raw;
  if (!SOURCES.includes(source)) throw bad("A palette's source is one of none, concept, saved.");
  if (source === "none") return { ...NONE };
  const ramps = cleanRamps(raw.ramps);
  if (!ramps.length) throw bad("A palette needs at least one color.");
  const result = { source };
  if (source === "concept") {
    result.colors = conceptColors(raw.colors);
  } else {
    const origin = raw.origin;
    if (!object(origin) || !["classic", "mine"].includes(origin.kind)
        || typeof origin.id !== "string" || !ORIGIN_ID.test(origin.id)) {
      throw bad('A saved palette needs its origin: {kind: "classic" or "mine", id}.');
    }
    result.origin = { kind: origin.kind, id: origin.id };
  }
  result.name = cleanName(raw.name) || (source === "concept" ? "From the concept" : "Palette");
  result.ramps = ramps;
  result.edited = raw.edited === true;
  const fit = normalizeFit(raw.fit, null);
  if (fit) result.fit = fit;
  if (source === "concept") {
    result.concept_sig = typeof raw.concept_sig === "string" ? clipped(raw.concept_sig, 64) : "";
  }
  return result;
}

export function flatColors(pal) {
  return (pal?.ramps || []).flatMap(r => r.colors);
}

export function isLimited(pal) {
  return object(pal) && (pal.source ?? "none") !== "none" && flatColors(pal).length > 0;
}

export function isLimitedTag(pal, { isScene = false, maxSide = 704 } = {}) {
  return isLimited(pal) && flatColors(pal).length <= (isScene || Math.trunc(maxSide) > 640 ? 24 : 16);
}

export function paletteTagFor(pal, tag = null, options = {}) {
  const raw = String(tag || "").trim().toLowerCase();
  if (raw === "limited palette" || raw === "rich palette") return raw;
  return isLimitedTag(pal, options) ? "limited palette" : "rich palette";
}

function roundEven(n) {
  const lower = Math.floor(n);
  return n === lower + 0.5 ? lower + lower % 2 : Math.round(n);
}

export function papifySteps(steps) {
  const n = Math.max(1, Math.trunc(steps));
  if (n === 8) return [3, 5, 6];
  if (n <= 2) return [n - 1];
  return [...new Set([3 / 8, 5 / 8, 6 / 8].map(f => Math.max(1, Math.min(n - 1, roundEven(n * f)))))];
}

export function papifyPayload(pal, { blockSize = 4, blendGamma = 1, steps = 8, usePotts = true } = {}) {
  const colors = rows(pal).colors;
  if (!colors.length) return null;
  return {
    palette_rgb: colors,
    block_size: Math.max(1, Math.trunc(blockSize)),
    project_steps: papifySteps(steps),
    blend_gamma: Number(blendGamma),
    use_potts: Boolean(usePotts),
  };
}

export function summary(pal) {
  const p = normalize(pal);
  const colors = flatColors(p);
  return { source: p.source, name: p.name || "No limit", colors, count: colors.length, edited: Boolean(p.edited) };
}

export function effectiveConceptPalette(meta, postCfg) {
  const swap = normalize(postCfg?.palette_swap);
  return swap.source !== "none" ? swap : normalize(meta?.palette);
}

export function mainConceptPalette(ctx) {
  const { meta, post_cfg } = ctx.project.data();
  return effectiveConceptPalette(meta, post_cfg);
}

export function rows(pal) {
  const colors = [], anchors = [], ramps = [], names = [];
  let anchored = false;
  for (const r of normalize(pal).ramps || []) {
    ramps.push(r.colors.map((_, i) => colors.length + i));
    names.push(r.name);
    colors.push(...r.colors.map(parseHex));
    anchors.push(...(r.anchors || r.colors).map(parseHex));
    anchored ||= r.anchors !== null;
  }
  return { colors, anchors: anchored ? anchors : null, ramps, names };
}

function fingerprint(ctx, bytes) {
  return ctx.kernels.hash_sha256({ data: bytes }).sha256.slice(0, 16);
}

export function sig(pal) {
  const p = normalize(pal);
  if (p.source === "none") return "none";
  return paletteSignature(new TextEncoder().encode(JSON.stringify(p.ramps.map(r => [r.colors, r.anchors]))));
}

export function group(ctx, colors, rampsMeta = null, anchors = null) {
  const out = ctx.kernels.palette_ramps({ colors, ramps_meta: rampsMeta, anchors });
  return cleanRamps(out.ramps.map(r => {
    const matched = r.anchors?.length ? r.anchors : r.colors;
    return out.authored
      ? { name: r.name, colors: r.colors, anchors: matched }
      : { name: r.name, colors: r.colors.slice().reverse(), anchors: matched.slice().reverse() };
  }));
}

export function anchorsFromNote(colors, note) {
  if (!note) return null;
  let map;
  try { map = JSON.parse(note); } catch (_) { return null; }
  if (!object(map) || Object.values(map).some(value => typeof value !== "string")) return null;
  let changed = false;
  const anchors = colors.map(color => {
    const raw = map[hexOf(color)];
    const rgb = typeof raw === "string" && /^#?[0-9a-f]{6}$/i.test(trim(raw)) && parseHex(raw);
    changed ||= Boolean(rgb);
    return rgb || color;
  });
  return changed ? anchors : null;
}

function title(id) {
  return id.replace(/-1x$/, "").replace(/[_-]+/g, " ").replace(/\b[a-z]/g, c => c.toUpperCase());
}

export function sortEntries(entries) {
  return entries.sort((a, b) => {
    const an = a.name.toLowerCase(), bn = b.name.toLowerCase();
    if (an !== bn) return an < bn ? -1 : 1;
    return a.id < b.id ? -1 : Number(a.id !== b.id);
  });
}

export const LIST_FIX = { tool: "palette_choices", args: {}, needs_user_ok: false };

export function asSaved(entry, kind) {
  return normalize({ ...entry, source: "saved", origin: { kind, id: entry.id } });
}

export function originError() {
  return actionError("Say which palette: origin {kind, id} from palette_choices.", "bad_request",
    { field: "origin", fix: LIST_FIX });
}

function blobFingerprint(ctx, blob) {
  return blob ? ctx.kernels.hash_sha256({ data: blob }).sha256 : "-";
}

export function inputsSig(ctx, raw, cut, cfg, { id, manualCutout, already1x }) {
  const fields = CONCEPT_FIELDS.map(key => cfg[key] ?? null);
  const key = [id ?? null, manualCutout === true, already1x === true, fields,
    blobFingerprint(ctx, raw), blobFingerprint(ctx, cut)];
  return fingerprint(ctx, new TextEncoder().encode(JSON.stringify(key)));
}

export function derive(ctx, n, raw, cut, cfg, opts) {
  n = conceptColors(n);
  const mask = cut || (cfg.remove_bg !== false ? removeBgIfOpaque(ctx, raw) : null);
  const img = processConcept(ctx, raw, mask, cfg, opts);
  const colors = ctx.kernels.palette_extract({
    image: img, colors: n, opaque_only: ctx.kernels.image_info({ image: img }).has_alpha,
  }).colors;
  return normalize({ source: "concept", colors: n, ramps: group(ctx, colors),
    concept_sig: inputsSig(ctx, raw, cut, cfg, opts) });
}

export async function deriveFromConcept(ctx, n) {
  const c = await readConceptSafe(ctx, null);
  if (!c || !c.image) return null;
  const d = ctx.project.data();
  return derive(ctx, n, c.image, hasTransparency(ctx, c.image) ? c.image : null, c.post_cfg || d.post_cfg || {},
    { id: c.id ?? d.main_concept_id, manualCutout: d.cutout_manual === true, already1x: c.raw_is_1x === true });
}

export function uniqueOpaqueColors(ctx, image, limit) {
  const { data } = decodeRgba(ctx, image);
  const found = new Map();
  for (let p = 0; p < data.length; p += 4) {
    if (data[p + 3] < 128) continue;
    const key = (data[p] << 16) | (data[p + 1] << 8) | data[p + 2];
    if (!found.has(key)) found.set(key, [data[p], data[p + 1], data[p + 2]]);
    if (found.size > limit) return ctx.kernels.palette_extract({ image, colors: limit, opaque_only: true }).colors;
  }
  return [...found.values()];
}

export async function resolveRef(ctx, raw) {
  if (!object(raw) || raw.source === "none" || raw.ramps?.length) return normalize(raw);
  const fit = normalizeFit(raw.fit, null);
  const withFit = (p) => (fit ? { ...p, fit } : p);
  if (raw.source === "concept") {
    const pal = await deriveFromConcept(ctx, raw.colors);
    if (pal) return withFit(pal);
    throw actionError("There's no concept yet: generate or upload one first.", "bad_request",
      { fix: { tool: "generate_concept", args: {}, needs_user_ok: true } });
  }
  if (raw.source === "saved") {
    const o = raw.origin;
    if (!object(o) || !["classic", "mine"].includes(o.kind) || typeof o.id !== "string") throw originError();
    const got = (await ctx.call("palette.get", { palette: { source: "saved", origin: o } })).palette;
    return withFit(got);
  }
  return normalize(raw);
}
