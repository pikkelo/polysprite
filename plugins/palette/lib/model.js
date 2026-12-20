// Reusable palette model, built-in strips, ramp grouping, and palette file formatters.

import { CLASSIC_STRIPS } from "./strips.js";
import { paletteSignature } from "./signature.js";

export const NONE = Object.freeze({ source: "none" });
export const MAX_COLORS = 256;
export const RAMPS_NOTE = "polysprite_ramps";
export const ANCHORS_NOTE = "polysprite_anchors";
export const LIST_FIX = { tool: "palette_choices", args: {}, needs_user_ok: false };

const SOURCES = ["none", "concept", "saved"];
const ORIGIN_ID = /^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$/;
const MINE_ID = /^[0-9a-f]{8}$/;

export function actionError(message, code = "bad_request", extra = null) {
  const opts = typeof code === "object" && code !== null ? code : { code, ...(extra || {}) };
  return new ActionError(message, opts);
}

const isObj = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
export const trim = (value) => value.replace(/^\p{White_Space}+|\p{White_Space}+$/gu, "");
const clipped = (value, n) => Array.from(value).slice(0, n).join("");
export const cleanName = (raw) => (typeof raw === "string"
  ? clipped(trim(raw).replace(/\p{White_Space}+/gu, " "), 60)
  : "");

export function parseHex(raw) {
  const value = trim(raw).replace(/^#+/, "");
  return /^[a-f0-9]{6}$/i.test(value) ? value.match(/../g).map((c) => parseInt(c, 16)) : null;
}

export const hexOf = (rgb) => "#" + rgb.map((c) => c.toString(16).padStart(2, "0")).join("");
const bad = (message) => actionError(message, "bad_request", { field: "palette" });

function checkedHex(value, what) {
  const rgb = typeof value === "string" && parseHex(value);
  if (!rgb) throw bad("'" + value + "' isn't a " + what + " like #a1b2c3.");
  return hexOf(rgb);
}

export function cleanRamps(raw) {
  const seen = new Set();
  const ramps = [];
  for (const r of Array.isArray(raw) ? raw : []) {
    if (!isObj(r)) continue;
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

export function conceptColors(n) {
  return Number.isInteger(n) ? Math.max(8, Math.min(48, n)) : 24;
}

export function normalize(raw) {
  if (raw == null) return { ...NONE };
  if (!isObj(raw)) throw bad("A palette is an object with a source.");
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
    if (!isObj(origin) || !["classic", "mine"].includes(origin.kind)
        || typeof origin.id !== "string" || !ORIGIN_ID.test(origin.id)) {
      throw bad('A saved palette needs its origin: {kind: "classic" or "mine", id}.');
    }
    result.origin = { kind: origin.kind, id: origin.id };
  }
  result.name = cleanName(raw.name) || (source === "concept" ? "From the concept" : "Palette");
  result.ramps = ramps;
  result.edited = raw.edited === true;
  if (typeof raw.fit === "string") result.fit = raw.fit;
  if (source === "concept") {
    result.concept_sig = typeof raw.concept_sig === "string" ? clipped(raw.concept_sig, 64) : "";
  }
  return result;
}

export function flatColors(pal) {
  return (pal?.ramps || []).flatMap((r) => r.colors);
}

export function rows(pal) {
  const colors = [];
  const anchors = [];
  const ramps = [];
  const names = [];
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

export function sig(pal) {
  const p = normalize(pal);
  if (p.source === "none") return "none";
  return paletteSignature(new TextEncoder().encode(JSON.stringify(p.ramps.map((r) => [r.colors, r.anchors]))));
}

export function effectiveConceptPalette(meta, postCfg) {
  const swap = normalize(postCfg?.palette_swap);
  return swap.source !== "none" ? swap : normalize(meta?.palette);
}

export function group(ctx, colors, rampsMeta = null, anchors = null) {
  const out = ctx.kernels.palette_ramps({ colors, ramps_meta: rampsMeta, anchors });
  return cleanRamps(out.ramps.map((r) => {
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
  if (!isObj(map) || Object.values(map).some((value) => typeof value !== "string")) return null;
  let changed = false;
  const anchors = colors.map((color) => {
    const raw = map[hexOf(color)];
    const rgb = typeof raw === "string" && /^#?[0-9a-f]{6}$/i.test(trim(raw)) && parseHex(raw);
    changed ||= Boolean(rgb);
    return rgb || color;
  });
  return changed ? anchors : null;
}

function title(id) {
  return id.replace(/-1x$/, "").replace(/[_-]+/g, " ").replace(/\b[a-z]/g, (c) => c.toUpperCase());
}

export function sortEntries(entries) {
  return entries.sort((a, b) => {
    const an = a.name.toLowerCase();
    const bn = b.name.toLowerCase();
    if (an !== bn) return an < bn ? -1 : 1;
    return a.id < b.id ? -1 : Number(a.id !== b.id);
  });
}

export function asSaved(entry, kind) {
  return normalize({ ...entry, source: "saved", origin: { kind, id: entry.id } });
}

export function classicEntry(ctx, id) {
  const [hex, rampsMeta, anchorsMeta] = CLASSIC_STRIPS[id];
  const colors = hex.match(/.{6}/g).map(parseHex);
  const ramps = group(ctx, colors, rampsMeta, anchorsFromNote(colors, anchorsMeta));
  return { id, name: title(id), colors: flatColors({ ramps }), ramps };
}

export function classic(ctx, id) {
  if (typeof id !== "string" || !ORIGIN_ID.test(id) || !Object.hasOwn(CLASSIC_STRIPS, id)) {
    throw actionError("There's no classic palette '" + id + "'.", "not_found", { fix: LIST_FIX });
  }
  return asSaved(classicEntry(ctx, id), "classic");
}

export function classicList(ctx) {
  return sortEntries(Object.keys(CLASSIC_STRIPS).map((id) => classicEntry(ctx, id)));
}

export function minePath(id) {
  return "palettes/" + id + ".png";
}

export function mineGet(ctx, id) {
  const data = ctx.me.data;
  if (typeof id === "string" && MINE_ID.test(id) && data.exists(minePath(id))) {
    const { colors, meta } = ctx.kernels.palette_read_strip({ image: data.readBlob(minePath(id)) });
    if (colors.length && colors.length <= MAX_COLORS) {
      const ramps = group(ctx, colors, meta[RAMPS_NOTE], anchorsFromNote(colors, meta[ANCHORS_NOTE]));
      return { id, name: cleanName(meta.polysprite_name) || id, colors: flatColors({ ramps }), ramps };
    }
  }
  throw actionError("There's no saved palette '" + id + "'.", "not_found", { fix: LIST_FIX });
}

export function listMine(ctx) {
  const ids = ctx.me.data.list("palettes")
    .map((name) => /(?:^|\/)([0-9a-f]{8})\.png$/.exec(name)?.[1])
    .filter(Boolean);
  const entries = [];
  for (const id of ids) {
    try { entries.push(mineGet(ctx, id)); } catch (error) {
      if (error.code !== "not_found" && error.code !== "bad_request") throw error;
    }
  }
  return sortEntries(entries);
}

const pad3 = (v) => String(v).padStart(3, " ");

export function formatGpl(rgbList, name = "Polysprite palette") {
  const lines = ["GIMP Palette", `Name: ${name}`, "Columns: 8", "#"];
  for (const [r, g, b] of rgbList) {
    lines.push(`${pad3(r)} ${pad3(g)} ${pad3(b)}\t${hexOf([r, g, b])}`);
  }
  return lines.join("\n") + "\n";
}

export function formatPal(rgbList) {
  const lines = ["JASC-PAL", "0100", String(rgbList.length)];
  for (const [r, g, b] of rgbList) lines.push(`${r} ${g} ${b}`);
  return lines.join("\n") + "\n";
}

export function formatHex(rgbList) {
  return rgbList.map((rgb) => hexOf(rgb).slice(1)).join("\n") + "\n";
}
