// State, presets, concept/source resolution, and image encoding helpers for `plugins/sprite`.

import { isInternalPixelLora } from "../shared-2d/prompts.js";

export const MODES = ["sprites", "portraits", "layers", "scenes"];
export const ITEM_ID_RE = /^[a-z0-9][a-z0-9_-]{0,120}$/;
export const GROUP_ID_RE = /^[a-z0-9][a-z0-9_-]{0,80}$/;

export const WHITE_BG_TAGS = "solid white background, simple background, flat background, no shadow";
export const GREY_BG_TAGS = "grey background, simple background, flat background, no shadow";

export { EXPRESSION_PRESETS, FRAMING_PRESETS } from "../shared-2d/presets.js";

export const ASPECT_PRESETS = {
  "1:1": { id: "1:1", label: "1:1", w: 1, h: 1 },
  "4:3": { id: "4:3", label: "4:3", w: 4, h: 3 },
  "3:4": { id: "3:4", label: "3:4", w: 3, h: 4 },
  "16:9": { id: "16:9", label: "16:9", w: 16, h: 9 },
  "9:16": { id: "9:16", label: "9:16", w: 9, h: 16 },
};

export const SCENE_ASPECT_IDS = ["16:9", "4:3", "1:1", "9:16"];
export const SPRITE_ASPECT_IDS = ["1:1", "4:3", "3:4", "16:9", "9:16"];
export const MEGAPIXEL_CHOICES = [0.25, 0.5, 0.75, 1.0, 1.5];

const MAX_BYTES = 64 * 1024 * 1024;
const B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

export function actionError(message, code = "bad_request", opts = {}) {
  return new ActionError(message, { code, ...opts });
}

export function isObj(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

export function nowStamp() {
  return new Date().toISOString();
}

// The same short text for the same value (FNV-1a).
export function contentKey(value) {
  let h = 0x811c9dc5;
  for (const c of JSON.stringify(value)) h = Math.imul(h ^ c.charCodeAt(0), 0x01000193) >>> 0;
  return h.toString(16);
}

export function randHex(len = 6) {
  let s = "";
  for (let i = 0; i < len; i++) s += Math.floor(Math.random() * 16).toString(16);
  return s;
}

export function randomSeed() {
  return Math.floor(Math.random() * 0x80000000);
}

export function slugify(text, fallback = "sprite", limit = 48) {
  return (
    String(text || "")
      .replace(/[^a-z0-9]+/gi, "_")
      .toLowerCase()
      .replace(/^_+|_+$/g, "")
      .slice(0, limit)
      .replace(/_+$/, "") || fallback
  );
}

export function clamp(v, lo, hi) {
  const n = Number(v);
  if (!Number.isFinite(n)) return lo;
  return Math.max(lo, Math.min(hi, n));
}

const B64_CODES = new Uint8Array(64);
for (let i = 0; i < 64; i++) B64_CODES[i] = B64_CHARS.charCodeAt(i);

export function bytesToBase64(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const len = u8.length;
  if (len === 0) return "";
  if (typeof u8.toBase64 === "function") return u8.toBase64();
  const IN_CHUNK = 3072;
  const outBuf = new Uint8Array(4096);
  const parts = [];
  for (let i = 0; i < len; i += IN_CHUNK) {
    const end = i + IN_CHUNK < len ? i + IN_CHUNK : len;
    const fullEnd = end - ((end - i) % 3);
    let o = 0;
    let j = i;
    for (; j < fullEnd; j += 3) {
      const tri = (u8[j] << 16) | (u8[j + 1] << 8) | u8[j + 2];
      outBuf[o] = B64_CODES[(tri >>> 18) & 63];
      outBuf[o + 1] = B64_CODES[(tri >>> 12) & 63];
      outBuf[o + 2] = B64_CODES[(tri >>> 6) & 63];
      outBuf[o + 3] = B64_CODES[tri & 63];
      o += 4;
    }
    if (j < end) {
      const a = u8[j];
      const hasB = j + 1 < end;
      const b = hasB ? u8[j + 1] : 0;
      const tri = (a << 16) | (b << 8);
      outBuf[o] = B64_CODES[(tri >>> 18) & 63];
      outBuf[o + 1] = B64_CODES[(tri >>> 12) & 63];
      outBuf[o + 2] = hasB ? B64_CODES[(tri >>> 6) & 63] : 61;
      outBuf[o + 3] = 61;
      o += 4;
    }
    parts.push(String.fromCharCode.apply(null, o === 4096 ? outBuf : outBuf.subarray(0, o)));
  }
  return parts.join("");
}

export function decodeBase64Bytes(text, what = "image") {
  const raw = String(text || "").trim();
  const payload = raw.includes(",") ? raw.split(",").pop().trim() : raw;
  if (!payload) throw actionError(`No ${what} data provided.`, "bad_request");
  if (payload.length > Math.floor((MAX_BYTES * 4) / 3) + 4) {
    throw actionError(`The ${what} is over 64 MB.`, "bad_request");
  }
  if (payload.length % 4 !== 0 || /[^A-Za-z0-9+/=]/.test(payload)) {
    throw actionError(`The ${what} isn't valid base64.`, "bad_request");
  }
  const pad = payload.endsWith("==") ? 2 : payload.endsWith("=") ? 1 : 0;
  const out = new Uint8Array((payload.length / 4) * 3 - pad);
  let p = 0;
  for (let i = 0; i < payload.length; i += 4) {
    const a = B64_CHARS.indexOf(payload[i]);
    const b = B64_CHARS.indexOf(payload[i + 1]);
    const c = payload[i + 2] === "=" ? 0 : B64_CHARS.indexOf(payload[i + 2]);
    const d = payload[i + 3] === "=" ? 0 : B64_CHARS.indexOf(payload[i + 3]);
    const tri = (a << 18) | (b << 12) | (c << 6) | d;
    out[p++] = (tri >>> 16) & 255;
    if (p < out.length) out[p++] = (tri >>> 8) & 255;
    if (p < out.length) out[p++] = tri & 255;
  }
  return out;
}

export function decodeImageBase64(ctx, text, what = "image") {
  const bytes = decodeBase64Bytes(text, what);
  const blob = ctx.blobs.create(bytes);
  let info;
  try {
    info = ctx.kernels.image_probe({ image: blob });
  } catch (_) {
    throw actionError(`The ${what} isn't a valid PNG, JPEG, or WebP image.`, "bad_request");
  }
  if (!info || info.width < 1 || info.height < 1 || Math.max(info.width, info.height) > 8192) {
    throw actionError(`The ${what} size is invalid (1..8192 px).`, "bad_request");
  }
  return { blob, width: info.width, height: info.height, has_alpha: !!info.has_alpha };
}

export function imageSize(ctx, blob) {
  const info = ctx.kernels.image_info ? ctx.kernels.image_info({ image: blob }) : ctx.kernels.image_probe({ image: blob });
  return [info.width, info.height];
}

export function readBlob(files, name) {
  if (typeof name !== "string" || !name.trim()) return null;
  try {
    return files.exists(name) ? files.readBlob(name) : null;
  } catch (_) {
    return null;
  }
}

export function imageReply(ctx, blob, filename) {
  return {
    status: 200,
    content_type: "image/png",
    body: ctx.blobs.read(blob),
    ...(filename ? { filename } : {}),
    headers: { "cache-control": "no-store" },
  };
}

export function sizeForAspectAndMp(aspectId = "1:1", megapixels = 0.5) {
  const preset = ASPECT_PRESETS[aspectId] || ASPECT_PRESETS["1:1"];
  const mp = clamp(megapixels ?? 0.5, 0.25, 2.0);
  const targetArea = mp * 1_000_000;
  const ratio = preset.w / preset.h;
  const align = preset.w === preset.h ? 64 : 32;
  const rawW = Math.sqrt(targetArea * ratio);
  const rawH = rawW / ratio;
  const width = Math.max(64, Math.min(2048, Math.round(rawW / align) * align));
  const height = Math.max(64, Math.min(2048, Math.round(rawH / align) * align));
  return [width, height];
}

export function defaultPostCfg(mode = "sprites") {
  const isScene = mode === "scenes";
  return {
    enabled: true,
    remove_bg: !isScene,
    alpha_threshold: 0.6,
    grid_mode: "div4",
    target_px: 256,
    outline: "none",
    outline_color: "darker",
    outline_darken: 0.5,
    outline_hex: "#141013",
    dither: "none",
    dither_amount: 0.1,
    dither_band: 1,
    extra_colors: 0,
  };
}

export function defaultGroupSettings(mode = "sprites") {
  const base = {
    megapixels: mode === "scenes" ? 1.0 : 0.5,
    aspect: mode === "scenes" ? "16:9" : "1:1",
    remove_bg: mode !== "scenes",
    transparent_mode: mode === "scenes" ? "solid_white" : "anima_rgba",
    framing: "bust",
    extra_colors: 0,
    denoise: mode === "layers" ? 0.72 : 0.7,
    steps: mode === "scenes" ? 10 : 8,
    cfg: 1.0,
    seed: -1,
    lora_name: "",
    lora_strength: 1.0,
    use_pixel_lora: true,
    negative: "",
    post_cfg: defaultPostCfg(mode),
    palette: null,
    base_prompt: null, // null: what its source says
    outline: null, // an outfit's, drawn around all of it
  };
  return base;
}

export function createGroupRecord({ id, name, mode, source_concept_id = null, base_source = null, settings = null }) {
  const cleanMode = MODES.includes(mode) ? mode : "sprites";
  const label = String(name || "").trim().slice(0, 60) || "Sprites";
  const gid = id && GROUP_ID_RE.test(id) ? id : `${slugify(label, cleanMode, 32)}_${randHex(4)}`;
  return {
    id: gid,
    name: label,
    mode: cleanMode,
    source_concept_id: source_concept_id || null,
    base_source: isObj(base_source) ? { ...base_source } : null,
    settings: {
      ...defaultGroupSettings(cleanMode),
      ...(isObj(settings) ? settings : {}),
      post_cfg: {
        ...defaultPostCfg(cleanMode),
        ...(isObj(settings?.post_cfg) ? settings.post_cfg : {}),
      },
    },
    items: [],
    crowned: {},
    custom_expressions: [],
    created_at: nowStamp(),
  };
}

const FIRST_GROUP_NAMES = { sprites: "Sprites 1", portraits: "Portraits 1", layers: "Outfit 1", scenes: "Scenes 1" };

export const firstGroup = (mode, id = mode) => createGroupRecord({ id, name: FIRST_GROUP_NAMES[mode], mode });

export function defaultGroupsForKind(kind) {
  if (kind === "prop") return [firstGroup("sprites"), firstGroup("layers", "states_layers"), firstGroup("scenes")];
  return [firstGroup("sprites"), firstGroup("portraits"), firstGroup("layers", "outfits"), firstGroup("scenes")];
}

export function loadSpriteState(ctx) {
  const ext = isObj(ctx.project.ext()) ? ctx.project.ext() : {};
  const kind = ctx.project.info()?.kind === "prop" ? "prop" : "character";
  const rawGroups = Array.isArray(ext.groups) && ext.groups.length ? ext.groups : defaultGroupsForKind(kind);
  const groups = rawGroups.filter(isObj).map((g) => {
    const settings = { ...g.settings, ...ext.group_settings?.[g.id] };
    const mode = MODES.includes(g.mode) ? g.mode : "sprites";
    return {
      id: String(g.id || slugify(g.name, mode, 32)),
      name: String(g.name || "Sprites"),
      mode,
      source_concept_id: g.source_concept_id ?? null,
      base_source: isObj(g.base_source) ? { ...g.base_source } : null,
      settings: {
        ...defaultGroupSettings(mode),
        ...settings,
        post_cfg: {
          ...defaultPostCfg(mode),
          ...settings.post_cfg,
        },
      },
      items: Array.isArray(g.items) ? g.items.filter(isObj).map((it) => ({ ...it })) : [],
      crowned: isObj(g.crowned) ? { ...g.crowned } : {},
      custom_expressions: Array.isArray(g.custom_expressions) ? g.custom_expressions.filter(isObj).map((e) => ({ ...e })) : [],
      created_at: g.created_at || nowStamp(),
    };
  });
  const sources = Array.isArray(ext.sources) ? ext.sources.filter(isObj).map((s) => ({ ...s })) : [];
  const nextSeq = Number.isInteger(ext.next_seq) && ext.next_seq > 0 ? ext.next_seq : 1;
  return { groups, sources, next_seq: nextSeq, kind };
}

export function saveSpriteState(ctx, state) {
  for (const group of state.groups) {
    if (group.mode !== "layers" || sourceIdOf(group)) continue;
    const id = group.items[0]?.source_concept_id;
    if (id) group.base_source = { id };
  }
  // Undo merges object fields independently, but a change inside the groups array affects the whole list.
  const group_settings = {};
  const groups = state.groups.map(({ settings: { outline, ...defaults }, ...group }) => {
    group_settings[group.id] = defaults;
    return { ...group, settings: { outline } };
  });
  ctx.project.setExt({
    groups,
    group_settings,
    sources: state.sources,
    next_seq: state.next_seq,
  });
}

export function findGroup(state, groupId) {
  const g = state.groups.find((row) => row.id === groupId);
  if (!g) throw actionError(`Sprite group '${groupId}' not found.`, "not_found", { field: "group_id" });
  return g;
}

export function findItem(state, itemId) {
  for (const g of state.groups) {
    const idx = g.items.findIndex((it) => it.id === itemId);
    if (idx >= 0) return { group: g, item: g.items[idx], index: idx };
  }
  throw actionError(`Sprite item '${itemId}' not found.`, "not_found", { field: "item_id" });
}

export function itemFiles(id, solid = false) {
  const base = `items/${id}`;
  return {
    path: `${base}.png`,
    cutout_path: solid ? null : `${base}_cutout.png`,
  };
}

// Same discrimination as lowpoly's concept bridge: only a missing or disabled action falls back.
export function isActionMissingError(err) {
  return !!err && ["not_found", "unavailable"].includes(err.code);
}

// Graceful concept discovery: tries `concept.list` first, falls back to library assets if `concept` is disabled.
export async function listConcepts(ctx) {
  try {
    const res = await ctx.call("concept.list", {});
    if (isObj(res) && Array.isArray(res.items)) {
      return {
        concept_enabled: true,
        main_id: res.main_id ?? null,
        items: res.items.map((c) => ({
          id: String(c.id),
          label: String(c.label || c.id),
          is_main: !!c.is_main,
          revision: c.revision,
          width: Number(c.width) || 0,
          height: Number(c.height) || 0,
          has_cutout: !!c.has_cutout,
          palette: c.picture_palette || null,
          seed: c.seed ?? null,
          meta: c.meta,
          character: c.character,
        })),
      };
    }
  } catch (err) {
    if (!isActionMissingError(err)) throw err;
  }
  const info = ctx.project.info();
  if (info?.path && ctx.library && typeof ctx.library.info === "function") {
    try {
      const lib = await ctx.library.info(info.path);
      const assets = Array.isArray(lib?.assets) ? lib.assets : [];
      const concepts = assets
        .filter((a) => isObj(a) && (a.id === "concept" || String(a.id || "").startsWith("concept:")))
        .map((a, idx) => ({
          id: a.id === "concept" ? "main" : String(a.id).slice("concept:".length),
          asset_id: a.id,
          label: a.label || (a.id === "concept" ? "Main Concept" : `Concept ${idx + 1}`),
          is_main: a.id === "concept" || idx === 0,
          width: Number(a.meta?.width) || 0,
          height: Number(a.meta?.height) || 0,
          has_cutout: true,
          palette: null,
          url: a.url || "",
        }));
      if (concepts.length) {
        const main = concepts.find((c) => c.is_main) || concepts[0];
        return { concept_enabled: false, main_id: main.id, items: concepts };
      }
    } catch (_) {
      // Ignore library fallback errors when project is unsaved or library unavailable.
    }
  }
  return { concept_enabled: false, main_id: null, items: [] };
}

// Graceful concept read: tries `concept.read` first, falls back to library asset blob if `concept` is disabled.
export async function readConcept(ctx, conceptId = null) {
  try {
    const args = conceptId ? { id: String(conceptId) } : {};
    const res = await ctx.call("concept.read", args);
    if (isObj(res) && (res.image || res.cutout)) {
      return res;
    }
  } catch (err) {
    if (!isActionMissingError(err)) throw err;
  }
  const info = ctx.project.info();
  if (info?.path && ctx.library && typeof ctx.library.readAssetBlob === "function") {
    const candidates = conceptId && conceptId !== "main"
      ? [`concept:${conceptId}`, "concept"]
      : ["concept"];
    for (const assetId of candidates) {
      try {
        const blob = await ctx.library.readAssetBlob(info.path, assetId);
        if (blob) {
          return {
            id: conceptId || "main",
            label: "Main Concept",
            is_main: true,
            image: blob,
            cutout: blob,
            subject_prompt: "",
            character: (ctx.project.data() || {}).character || {},
            style: {},
            post_cfg: (ctx.project.data() || {}).post_cfg || {},
            palette: null,
            raw_is_1x: false,
          };
        }
      } catch (_) {
        // Try next candidate.
      }
    }
  }
  return null;
}

// The words about the character or prop itself.
export function describe(character, kind) {
  const gender = String(character?.gender_tag || "").trim();
  const said = [kind !== "prop" && gender.toLowerCase() !== "none" && gender, String(character?.appearance_tags || "").trim()];
  return said.filter(Boolean).join(", ");
}

// What a group is made from: the id of a concept, "upload:<id>", "sprite:<item id>" or "outfit:<group id>", null for the
// main concept. An outfit is a base with its pieces, so it can't be the base of another.
export function sourceIdOf(group) {
  const id = (group.mode === "layers" && group.base_source?.id) || group.source_concept_id || null;
  if (group.mode === "layers" && String(id).startsWith("outfit:")) {
    throw actionError("An outfit can't be the base of another outfit. Duplicate it instead.", "bad_request", { field: "base_source" });
  }
  return id;
}

export const wornItems = (group) => group.items.filter((it) => it.visible !== false);

// Everything a group can be made from. A source that is gone is the main concept, else the first upload, as in
// resolveSource.
export function listSources(state, concepts) {
  const rows = [
    ...concepts.items.map((c) => ({
      use_pixel_lora: c.seed != null && isInternalPixelLora(c.meta?.lora_file) && Number(c.meta.lora_strength ?? 1) !== 0,
      id: c.id, kind: "concept", label: c.label, palette: c.palette, base_prompt: describe(c.character, state.kind),
      url: `/api/plugins/sprite/concept/${encodeURIComponent(c.id)}/image?rev=${c.revision || 1}`,
    })),
    ...state.groups.filter((g) => g.mode !== "layers").flatMap((g) => g.items.map((it) => ({
      id: `sprite:${it.id}`, kind: g.mode, label: it.label, palette: it.palette, base_prompt: it.base_prompt || "", url: publicItem(g, it).url,
    }))),
    ...state.sources.map((s) => ({ id: `upload:${s.id}`, kind: "upload", label: s.label, palette: null, base_prompt: "", url: publicSource(s).url })),
  ];
  const find = (id) => rows.find((r) => r.id === id);
  const sourceOf = (g) => find(sourceIdOf(g)) || find(concepts.main_id) || rows.find((r) => r.kind === "upload") || null;
  for (const g of state.groups.filter((row) => row.mode === "layers" && sourceOf(row))) {
    const { palette, base_prompt, url, use_pixel_lora } = sourceOf(g);
    const rev = contentKey([url, g.settings.outline, wornItems(g).map((it) => [it.id, it.updated_at])]);
    rows.push({ id: `outfit:${g.id}`, kind: "layers", label: g.name, palette, base_prompt, use_pixel_lora, url: `/api/plugins/sprite/group/${encodeURIComponent(g.id)}/worn?rev=${rev}` });
  }
  const pixelOf = (g) => sourceOf(g)?.use_pixel_lora ?? g.settings.use_pixel_lora;
  return { rows, sourceOf, pixelOf };
}

// What an item is crowned as: a portrait for its expression.
export const crownKey = (group, it) => (group.mode === "portraits" ? (it.expr || it.id) : "_main");

// Adds a copy of an item, with its own files, to a group of the same kind.
export function copyItem(ctx, state, item, group) {
  const id = `${item.id.split("_")[0]}_${state.next_seq++}_${randHex(4)}`;
  const files = {
    ...itemFiles(id, !item.cutout_path),
    ...("erase_path" in item && { erase_path: item.erase_path ? `items/${id}/erase.png` : null }),
  };
  for (const [key, path] of Object.entries(files)) {
    const blob = readBlob(ctx.projectData, item[key]);
    if (blob) ctx.projectData.writeBlob(path, blob);
  }
  const copy = { ...item, ...files, id, group_id: group.id, order: group.items.length, created_at: nowStamp(), updated_at: nowStamp() };
  group.items.push(copy);
  return copy;
}

export function publicItem(group, it) {
  const isCrowned = group.crowned?.[crownKey(group, it)] === it.id;
  const rev = encodeURIComponent(it.updated_at || it.created_at || "1");
  return {
    ...it,
    group_id: group.id,
    crowned: isCrowned,
    url: `/api/plugins/sprite/item/${encodeURIComponent(it.id)}/image?rev=${rev}`,
    restore_url: `/api/plugins/sprite/item/${encodeURIComponent(it.id)}/image?which=restore&rev=${rev}`,
    erase_url: it.erase_path ? `/api/plugins/sprite/item/${encodeURIComponent(it.id)}/image?which=erase&rev=${rev}` : null,
    has_erase: !!it.erase_path,
  };
}

export function publicGroup(g, hasFallbackBase = true) {
  const items = g.items.map((it) => publicItem(g, it));
  const hasBase = Boolean(g.base_source || g.source_concept_id || hasFallbackBase);
  return {
    ...g,
    items,
    base_url: g.mode === "layers" && hasBase ? `/api/plugins/sprite/group/${encodeURIComponent(g.id)}/base` : null,
  };
}

export function publicSource(s) {
  return {
    ...s,
    url: `/api/plugins/sprite/source/${encodeURIComponent(s.id)}/image`,
  };
}
