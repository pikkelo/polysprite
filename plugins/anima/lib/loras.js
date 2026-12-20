// Style LoRA discovery and trigger/strength metadata resolution for models/anima/loras/.

import { actionError } from "./models.js";
import { isInternalPixelLora } from "../shared-2d/prompts.js";

export const FOLDER_LABEL = "models/anima/loras/";
export const GAMECG_STYLE_LORA = "loras/gamecg.safetensors";
export const BUILTIN_DEFAULTS = { [GAMECG_STYLE_LORA]: { triggers: "gamecg_style, game cg", strength: 1.0 } };
export const STRENGTH_MIN = 0.0;
export const STRENGTH_MAX = 2.0;
export const DEFAULT_STRENGTH = 1.0;

const LABEL_NOISE = new Set(["anima", "lora", "rgb", "rgba", "sdxl", "qwen", "fp16", "fp8", "bf16", "q4", "q8"]);
const LABEL_WORDS = {
  pixel: "Pixel Art",
  pixelart: "Pixel Art", gamecg: "Game CG", tpose: "T-Pose", apose: "A-Pose", "2d": "2D", "3d": "3D",
  psx: "PSX", ps1: "PS1", cg: "CG", hd: "HD", rpg: "RPG",
};

export function normalizeRel(rel) {
  let n = String(rel || "").trim().replace(/\\/g, "/");
  while (n.startsWith("./")) n = n.slice(2);
  return n;
}

export function isExcludedLora(rel) {
  const n = normalizeRel(rel);
  if (!n) return true;
  return isInternalPixelLora(n);
}

export function isStyleLoraRel(rel) {
  const n = normalizeRel(rel);
  if (!n || !n.includes("/")) return false;
  return n.toLowerCase().startsWith("loras/") && !isExcludedLora(n);
}

export function validateStyleLoraRel(raw) {
  const norm = normalizeRel(raw);
  if (!norm.toLowerCase().startsWith("loras/")) {
    throw actionError("Choose a style LoRA inside models/anima/loras/.", "bad_request", { field: "file" });
  }
  const sub = norm.slice("loras/".length);
  if (!sub || sub.includes(":") || sub.startsWith("/") || sub.split("/").includes("..")) {
    throw actionError("Choose a model inside the models folder.", "bad_request");
  }
  if (!sub.toLowerCase().endsWith(".safetensors")) {
    throw actionError("Choose a .safetensors LoRA.", "bad_request", { field: "file" });
  }
  const rel = `loras/${sub}`;
  if (isExcludedLora(rel)) {
    throw actionError("Pixel Art has its own switch; it isn't a style LoRA.", "bad_request", { field: "file" });
  }
  return rel;
}

export function displayNameFor(rel) {
  const n = normalizeRel(rel);
  const base = n.split("/").pop();
  const stem = base.toLowerCase().endsWith(".safetensors") ? base.slice(0, -".safetensors".length) : base;
  if (base.toLowerCase() === "gamecg.safetensors") return "Game CG";
  const raw = stem.replace(/-/g, "_").split("_").filter(Boolean);
  const filtered = raw.filter((tok) => {
    const low = tok.toLowerCase();
    if (LABEL_NOISE.has(low)) return false;
    if (low.length >= 2 && low[0] === "r" && /^\d+$/.test(low.slice(1))) return false;
    if (low.length >= 2 && low[0] === "v" && (/^\d+$/.test(low.slice(1)) || /^\d+[a-z]$/.test(low.slice(1)))) return false;
    return true;
  });
  const tokens = filtered.length ? filtered : raw;
  const words = tokens.map((tok) => {
    const low = tok.toLowerCase();
    if (LABEL_WORDS[low]) return LABEL_WORDS[low];
    if (low.endsWith("px") && /^\d+$/.test(low.slice(0, -2))) return low;
    return tok.slice(0, 1).toUpperCase() + tok.slice(1).toLowerCase();
  });
  // "pixel_art" reads "Pixel Art Art" once "pixel" becomes "Pixel Art".
  const unique = words.filter((w, i) => w !== words[i - 1]);
  return unique.join(" ") || stem || n;
}

export function splitTriggerTags(text) {
  const raw = String(text || "");
  const out = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if ("([{".includes(ch)) depth++;
    else if (")]}".includes(ch)) depth = Math.max(0, depth - 1);
    else if ((ch === "," || ch === "\n") && depth === 0) {
      const part = raw.slice(start, i).trim();
      if (part) out.push(part);
      start = i + 1;
    }
  }
  const tail = raw.slice(start).trim();
  if (tail) out.push(tail);
  return out;
}

export function normalizeTriggers(text) {
  return splitTriggerTags(text).join(", ");
}

export function clampStrength(value) {
  if (value === null || value === undefined || typeof value === "boolean") return DEFAULT_STRENGTH;
  const v = typeof value === "string" ? Number(value.trim()) : Number(value);
  if (!Number.isFinite(v) || (typeof value === "string" && !value.trim())) return DEFAULT_STRENGTH;
  return Math.round(Math.max(STRENGTH_MIN, Math.min(STRENGTH_MAX, v)) * 100) / 100;
}

export function savedMap(raw) {
  const out = {};
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return out;
  for (const [k, v] of Object.entries(raw)) {
    const rel = normalizeRel(k);
    if (!isStyleLoraRel(rel)) continue;
    const entry = {};
    if (typeof v === "string") entry.triggers = normalizeTriggers(v);
    else if (v && typeof v === "object") {
      if (typeof v.triggers === "string") entry.triggers = normalizeTriggers(v.triggers);
      if (v.strength !== undefined && v.strength !== null) entry.strength = clampStrength(v.strength);
    }
    if (Object.keys(entry).length) out[rel] = entry;
  }
  return out;
}

function findCi(map, rel) {
  if (!map) return null;
  if (map[rel]) return map[rel];
  const low = rel.toLowerCase();
  const k = Object.keys(map).find((key) => key.toLowerCase() === low);
  return k ? map[k] : null;
}

function metadataTags(value) {
  if (Array.isArray(value)) {
    return value.filter((item) => typeof item === "string").flatMap(splitTriggerTags).join(", ");
  }
  if (typeof value !== "string") return "";
  const text = value.trim();
  if ((text.startsWith("[") && text.endsWith("]")) || (text.startsWith('"') && text.endsWith('"'))) {
    try {
      const parsed = JSON.parse(text);
      if (parsed !== null) return metadataTags(parsed);
    } catch (_) {
      // Plain comma-separated list.
    }
  }
  return normalizeTriggers(text);
}

export function fileTriggers(ctx, rel) {
  const model = ctx.me.modelMetadata("anima", rel);
  if (!model) return ["", "none"];
  const sidecar = normalizeTriggers(model.text)
    || metadataTags(model.sidecar?.trainedWords) || metadataTags(model.sidecar?.trigger_words);
  if (sidecar) return [sidecar, "sidecar"];
  for (const key of ["trigger_words", "ss_trigger_words", "modelspec.trigger_phrase"]) {
    const tags = metadataTags(model.header?.[key]);
    if (tags) return [tags, "metadata"];
  }
  return ["", "none"];
}

export function resolveEntry(ctx, rel, saved = {}) {
  const norm = normalizeRel(rel);
  const user = findCi(saved, norm) || {};
  const builtin = findCi(BUILTIN_DEFAULTS, norm);
  const [defaultTriggers, defaultSource] = builtin
    ? [normalizeTriggers(builtin.triggers), "builtin"]
    : fileTriggers(ctx, norm);
  const defaultStrength = clampStrength(builtin?.strength);
  const triggers = "triggers" in user ? user.triggers : defaultTriggers;
  const strength = "strength" in user ? clampStrength(user.strength) : defaultStrength;
  const customized = triggers !== defaultTriggers || Math.abs(strength - defaultStrength) > 1e-6;
  return {
    file: norm,
    name: displayNameFor(norm),
    triggers,
    strength: Math.round(strength * 100) / 100,
    default_triggers: defaultTriggers,
    default_strength: Math.round(defaultStrength * 100) / 100,
    source: customized ? "custom" : defaultSource,
    customized,
  };
}

export function strengthScaleFor(rel, saved = {}) {
  const norm = normalizeRel(rel);
  if (!isStyleLoraRel(norm)) return DEFAULT_STRENGTH;
  const user = findCi(saved, norm);
  if (user && "strength" in user) return clampStrength(user.strength);
  const builtin = findCi(BUILTIN_DEFAULTS, norm);
  return builtin ? clampStrength(builtin.strength ?? DEFAULT_STRENGTH) : DEFAULT_STRENGTH;
}

export function applyStrengthScales(loras, saved = {}) {
  return loras.map(([rel, w]) => [rel, Math.round(Number(w) * strengthScaleFor(rel, saved) * 1e6) / 1e6]);
}

export function installedLoras(ctx) {
  return ctx.me.modelList("anima", "loras").filter(e => e.rel.toLowerCase().endsWith(".safetensors"));
}

export function listStyleLoras(ctx, saved, pixel, installed = installedLoras(ctx)) {
  const cleanSaved = savedMap(saved);
  const files = installed.filter(e => !isExcludedLora(e.rel) && e.rel !== pixel);
  files.sort((a, b) => {
    const ga = a.rel.toLowerCase() === GAMECG_STYLE_LORA ? 0 : 1;
    const gb = b.rel.toLowerCase() === GAMECG_STYLE_LORA ? 0 : 1;
    if (ga !== gb) return ga - gb;
    const la = a.rel.toLowerCase();
    const lb = b.rel.toLowerCase();
    return la < lb ? -1 : la > lb ? 1 : (a.rel < b.rel ? -1 : a.rel > b.rel ? 1 : 0);
  });
  return files.map((e) => ({
    ...resolveEntry(ctx, e.rel, cleanSaved),
    size_mb: Math.round((e.size || 0) / (1024 * 1024) * 10) / 10,
  }));
}
