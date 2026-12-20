// Prompt building for the Anima generators: the identity tags, the background tags, the cutout negatives
// and the automatic tags. Case folding is ASCII only.

import {
  DEFAULT_PROMPT,
  PIXEL_ART_LORA,
} from "./presets.js";

export const CUTOUT_NEGATIVE_TAGS = "drop shadow, cast shadow, sticker border, white outline";
export const DEFAULT_PROMPT_SAMPLE = "Stylish catgirl wearing streetwear";
export const PROP_DEFAULT_DESCRIPTION = "wooden treasure chest with iron bands";
export const PROP_VIEW_TAG_WORDS = [
  "front view", "side view", "from side", "three-quarter view", "three quarter view",
  "from above", "from below", "from behind", "back view", "isometric", "top-down", "top down",
];
export const PROP_CATEGORY_TAGS = { vehicle: "vehicle focus", weapon: "weapon focus" };
export const PROP_CATEGORY_VIEWS = {
  vehicle: "three_quarter", weapon: "side", item: "three_quarter",
  pickup: "top_three_quarter", furniture: "three_quarter", other: "three_quarter",
};
export const PROP_VIEWS = {
  three_quarter: "three-quarter view", side: "from side, side view",
  top_three_quarter: "three-quarter view, from above", front: "front view",
};
export const GENDER_TAGS = [
  "1girl", "1boy", "1other", "2girls", "2boys", "2others", "3girls", "3boys", "multiple girls",
  "multiple boys", "multiple others", "6+girls", "6+boys", "no humans",
];
const WHITE_BG_CANON = ["white background", "solid white background", "plain white background", "pure white background"];
const OPEN = "([{";
const CLOSE = ")]}";
const BRACKETS = "()[]{} ";
// What Rust's f32 parse takes: a decimal (".5", "1.", "1e5"), inf/infinity or nan, with an optional sign.
const RUST_FLOAT = /^[+-]?(?:(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|inf|infinity|nan)$/i;

export const PIXEL_STYLE_MAX = 3;
export const PIXEL_STYLE_MIN = -PIXEL_STYLE_MAX;
export const PIXEL_STYLE_AXIS = { type: "number", minimum: PIXEL_STYLE_MIN, maximum: PIXEL_STYLE_MAX };
export const PIXEL_VISUAL_TAGS = ["game asset look", "illustration look"];
export const PIXEL_RENDERING_TAGS = ["simplified rendering", "layered rendering"];
export const PIXEL_STYLE_TAGS = new Set([...PIXEL_VISUAL_TAGS, ...PIXEL_RENDERING_TAGS]);
export const PIXEL_OUTLINE_TAGS = new Set(["black outline", "colored outline"]);
export const PIXEL_PALETTE_TAGS = new Set(["limited palette", "rich palette"]);

/** Rust's to_ascii_lowercase. */
export function lower(s) {
  return String(s).replace(/[A-Z]/g, (c) => c.toLowerCase());
}

function wsJoin(s) {
  return String(s).split(/\s+/).filter(Boolean).join(" ");
}

function rustFloat(s) {
  return RUST_FLOAT.test(s) ? Number(s.toLowerCase().replace(/^([+-]?)inf(inity)?$/, "$1Infinity")) : null;
}

function stripChars(s, chars) {
  let a = 0;
  let b = s.length;
  while (a < b && chars.includes(s[a])) a++;
  while (b > a && chars.includes(s[b - 1])) b--;
  return s.slice(a, b);
}

function utf8Len(s) {
  let n = 0;
  for (const ch of s) {
    const c = ch.codePointAt(0);
    n += c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;
  }
  return n;
}

// The pixel LoRA is the one file Anima ships for it, never a style LoRA that happens to share its name.
export function isInternalPixelLora(loraRel) {
  return lower(String(loraRel ?? "").trim().replace(/\\/g, "/").replace(/^(\.\/)+/, "")) === PIXEL_ART_LORA;
}

/** round(x, 2) (ties away from zero) for the values the style axes take. */
function round2(v) {
  return Math.round(v * 100 + (v >= 0 ? 1e-9 : -1e-9)) / 100;
}

/** Clamp one 2D pixel style axis, rounded to 2 decimal places. */
export function clampPixelStyle(value) {
  if (value === null || value === undefined) return 0.0;
  const v = Number(value);
  if (!Number.isFinite(v)) return 0.0;
  return round2(Math.max(PIXEL_STYLE_MIN, Math.min(PIXEL_STYLE_MAX, v)));
}

const buildAxis = { type: "number", minimum: -1, maximum: 1 };
const endpoint = { type: "string", minLength: 1, maxLength: 40, pattern: ".*\\S.*" };
export const TPOSE_BUILD_ARGS = {
  build: { ...buildAxis, description: "Long legs (-1) to chibi (+1). Zero adds no tag." },
  build_sliders: {
    type: "array", description: "Word pairs weighted toward left (-1) or right (+1). Zero saves the pair without a tag.",
    items: { type: "object", required: ["left", "right", "value"], additionalProperties: false,
      properties: { left: endpoint, right: endpoint, value: buildAxis } },
  },
};

function weightedTag(level, tags) {
  return `(${tags[level > 0 ? 1 : 0]}:${Math.abs(level).toFixed(2)})`;
}

export function tposeBuildPrompt(prompt, { build, build_sliders = [] }) {
  const tags = [prompt];
  if (build) tags.push(weightedTag(build, ["long legs", "chibi"]));
  for (const { left, right, value } of build_sliders) {
    if (value) tags.push(weightedTag(value, [left.trim(), right.trim()]));
  }
  return tags.filter(Boolean).join(", ");
}

/** Weighted style tags for (style_x: Game asset <-> Illustration, style_y: Simplified <-> Layered). */
export function pixelStyleTags(styleX = null, styleY = null) {
  const out = [];
  for (const [level, tags] of [[clampPixelStyle(styleX), PIXEL_VISUAL_TAGS], [clampPixelStyle(styleY), PIXEL_RENDERING_TAGS]]) {
    if (level) out.push(weightedTag(level, tags));
  }
  return out;
}

/** `[[loraFile, strength]]` when enabled, else `[]`. */
export function singleLoraList(loraFile, strength) {
  const rel = String(loraFile || "").trim();
  if (!rel || strength === 0.0) return [];
  return [[rel, Number(strength)]];
}

export function splitTopCommas(line) {
  const parts = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (OPEN.includes(ch)) depth++;
    else if (CLOSE.includes(ch)) depth = Math.max(0, depth - 1);
    else if (ch === "," && depth === 0) {
      parts.push(line.slice(start, i));
      start = i + 1;
    }
  }
  parts.push(line.slice(start));
  return parts;
}

export function canonTag(tok) {
  return wsJoin(lower(String(tok).trim()).replace(/_/g, " "));
}

export function normTagStripped(raw) {
  let t = stripChars(lower(String(raw).trim()).replace(/_/g, " "), BRACKETS);
  const colon = t.lastIndexOf(":");
  if (colon >= 0) {
    const after = t.slice(colon + 1).trim();
    if (after && rustFloat(after) !== null) t = stripChars(t.slice(0, colon), BRACKETS);
  }
  return wsJoin(t);
}

/** Top-level comma / newline separated tags as [start, end, normalized]. */
export function splitTagsSpans(text) {
  const out = [];
  let depth = 0;
  let start = 0;
  const push = (s, e) => {
    const seg = text.slice(s, e);
    const body = seg.trim();
    if (body) {
      const lead = seg.length - seg.replace(/^\s+/, "").length;
      out.push([s + lead, s + lead + body.length, normTagStripped(body)]);
    }
  };
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (OPEN.includes(ch)) depth++;
    else if (CLOSE.includes(ch)) depth = Math.max(0, depth - 1);
    else if ((ch === "," || ch === "\n") && depth === 0) {
      push(start, i);
      start = i + 1;
    }
  }
  push(start, text.length);
  return out;
}

function isWord(c) {
  return /^[A-Za-z0-9_]$/.test(c);
}

/** `tagNorm` appears in `text` as whole words. */
export function tagPresent(tagNorm, text) {
  if (!tagNorm) return true;
  const hay = wsJoin(lower(text).replace(/_/g, " "));
  if (utf8Len(tagNorm) > utf8Len(hay)) return false;
  let pos = 0;
  for (;;) {
    const i = hay.indexOf(tagNorm, pos);
    if (i < 0) return false;
    const end = i + tagNorm.length;
    if ((i === 0 || !isWord(hay[i - 1])) && (end === hay.length || !isWord(hay[end]))) return true;
    pos = i + 1;
  }
}

export function hasExplicitNonGreyBg(text) {
  return [
    "white", "black", "blue", "green", "red", "pink", "purple", "yellow", "orange", "brown", "beige", "cream",
    "dark", "light", "solid", "plain", "colored", "colour",
  ].some((c) => tagPresent(`${c} background`, text));
}

function negativeWeighted(tok) {
  const t = tok.trim().replace(/[)\]}]+$/, "");
  const colon = t.lastIndexOf(":");
  if (colon >= 0) {
    const v = rustFloat(t.slice(colon + 1).trim());
    if (v !== null) return v < 0.0;
  }
  return false;
}

export function hasPositivePixelArt(text) {
  for (const line of text.split("\n")) {
    for (const raw of splitTopCommas(line)) {
      const tok = raw.trim();
      if (tok && !negativeWeighted(tok) && tagPresent("pixel art", tok)) return true;
    }
  }
  return false;
}

function resolvePaletteTag(paletteTag, limitedPalette) {
  const eff = typeof paletteTag === "string" ? canonTag(paletteTag) : "";
  if (PIXEL_PALETTE_TAGS.has(eff)) return eff;
  return limitedPalette ? "limited palette" : "";
}

function hasPixel(loras) {
  return loras.some(([r, w]) => isInternalPixelLora(r) && w !== 0.0);
}

function effOutline(outlineTag) {
  const eff = typeof outlineTag === "string" ? canonTag(outlineTag) : "";
  return PIXEL_OUTLINE_TAGS.has(eff) ? eff : "";
}

/** The list of automatic prompt tags (background, pixel art, style, outline, palette, LoRA triggers). */
export function computeAutoTags(prompt, loras, wantRgba, extraTriggers = null, {
  styleX = null, styleY = null, outlineTag = null, limitedPalette = false, paletteTag = null, whiteBgPrefix = null,
} = {}) {
  const head = prompt.trim().split("\n\n")[0].trim();
  const pixel = hasPixel(loras);
  const styleTags = pixel ? pixelStyleTags(styleX, styleY) : [];
  const outline = effOutline(outlineTag);
  const palette = resolvePaletteTag(paletteTag, limitedPalette);
  const tags = [];
  if (wantRgba) {
    if (hasExplicitNonGreyBg(head)) tags.push("simple background", "flat background", "no shadow");
    else tags.push("grey background", "simple background", "flat background", "no shadow");
  } else if (whiteBgPrefix) {
    for (const rawT of splitTopCommas(whiteBgPrefix)) {
      const t = rawT.trim();
      if (t && !tagPresent(normTagStripped(t), head)) tags.push(t);
    }
  }
  if (pixel) {
    if (wantRgba || styleTags.length || !hasPositivePixelArt(head)) tags.push("pixel art");
    tags.push(...styleTags);
    if (outline && !tagPresent(outline, head)) tags.push(outline);
    if (palette && !tagPresent(palette, head)) tags.push(palette);
  }
  if (extraTriggers && extraTriggers.length) {
    const seen = new Set(tags.map(normTagStripped));
    for (const rawTag of extraTriggers) {
      const tag = String(rawTag || "").trim();
      const norm = normTagStripped(tag);
      if (!norm || seen.has(norm) || tagPresent(norm, head)) continue;
      seen.add(norm);
      tags.push(tag);
    }
  }
  return tags;
}

function splitSwap(prompt) {
  const raw = prompt.trim();
  const i = raw.indexOf("\n\n");
  if (i >= 0) return [raw.slice(0, i).trim(), raw.slice(i + 2)];
  return [raw, null];
}

function keptLines(head, keep) {
  const lines = [];
  for (const line of head.split("\n")) {
    if (!line.trim()) {
      lines.push("");
      continue;
    }
    const kept = splitTopCommas(line).map((t) => t.trim()).filter((t) => t && keep(t));
    if (kept.length) lines.push(kept.join(", "));
  }
  return lines.join("\n").trim();
}

/** The flat-background tags for an RGBA run, the pixel-art trigger, 2D style tags, outline/palette tags and
 * style LoRA triggers. When `autoTags` is not null, prepends that exact string instead. */
export function applyAutoPromptTags(prompt, loras, wantRgba, extraTriggers = null, {
  styleX = null, styleY = null, outlineTag = null, limitedPalette = false, paletteTag = null, autoTags = null,
} = {}) {
  const [head, swapTail] = splitSwap(prompt);
  const drop = new Set(["rgba transparent", "transparent background", "cutout"]);
  if (autoTags !== null && autoTags !== undefined) {
    const body = keptLines(head, (t) => !drop.has(canonTag(t)));
    const custom = String(autoTags).trim();
    const headOut = !body ? custom : (!custom ? body : `${custom}, ${body}`);
    if (swapTail !== null) return !headOut ? swapTail : `${headOut}\n\n${swapTail}`;
    return headOut;
  }
  const pixel = hasPixel(loras);
  const styleTags = pixel ? pixelStyleTags(styleX, styleY) : [];
  const outline = effOutline(outlineTag);
  const palette = resolvePaletteTag(paletteTag, limitedPalette);
  if (pixel && outline) for (const t of PIXEL_OUTLINE_TAGS) drop.add(t);
  if (pixel && palette) for (const t of PIXEL_PALETTE_TAGS) drop.add(t);
  let prefix;
  if (wantRgba) {
    if (hasExplicitNonGreyBg(head)) {
      prefix = ["simple background", "flat background", "no shadow"];
    } else {
      drop.add("gray background");
      prefix = ["grey background", "simple background", "flat background", "no shadow"];
    }
  } else {
    prefix = [];
  }
  for (const t of prefix) drop.add(canonTag(t));
  if (pixel && (wantRgba || styleTags.length)) drop.add("pixel art");
  const body = keptLines(head, (t) => !drop.has(canonTag(t))
    && (!styleTags.length || !PIXEL_STYLE_TAGS.has(normTagStripped(t))));
  let headOut;
  if (wantRgba) {
    const pstr = [...prefix, ...(pixel ? ["pixel art", ...styleTags] : [])].join(", ");
    headOut = !body ? pstr : `${pstr}, ${body}`;
  } else if (pixel) {
    if (styleTags.length) {
      const pstr = ["pixel art", ...styleTags].join(", ");
      headOut = !body ? pstr : `${pstr}, ${body}`;
    } else {
      headOut = hasPositivePixelArt(body) ? body : (!body ? "pixel art" : `pixel art, ${body}`);
    }
  } else {
    headOut = body;
  }
  if (pixel) {
    const extras = [];
    if (outline && !tagPresent(outline, headOut)) extras.push(outline);
    if (palette && !tagPresent(palette, headOut)) extras.push(palette);
    if (extras.length) {
      const pStr = extras.join(", ");
      headOut = !headOut ? pStr : `${headOut}, ${pStr}`;
    }
  }
  if (extraTriggers && extraTriggers.length) {
    const added = [];
    const seen = new Set();
    for (const rawTag of extraTriggers) {
      const tag = String(rawTag || "").trim();
      const norm = normTagStripped(tag);
      if (!norm || seen.has(norm) || tagPresent(norm, headOut)) continue;
      seen.add(norm);
      added.push(tag);
    }
    if (added.length) {
      const extraStr = added.join(", ");
      headOut = !headOut ? extraStr : `${headOut}, ${extraStr}`;
    }
  }
  if (swapTail !== null) return !headOut ? swapTail : `${headOut}\n\n${swapTail}`;
  return headOut;
}

/** The tags a cutout avoids that `neg` does not name yet: the default of the Auto avoid field. */
export function autoNegativeTags(neg, cutout) {
  const low = lower(String(neg || ""));
  return cutout ? CUTOUT_NEGATIVE_TAGS.split(", ").filter((t) => !low.includes(t)).join(", ") : "";
}

/** What a picture avoids: the user's tags, then the automatic ones, or `autoNegative` in their place. */
export function withAutoNegatives(neg, cutout, autoNegative = null) {
  return [String(neg || ""), String(autoNegative ?? autoNegativeTags(neg, cutout))].map((t) => t.trim()).filter(Boolean).join(", ");
}

const negativeTerms = (neg) => String(neg || "").split(/[,\n]+/).map((t) => t.trim()).filter(Boolean);

/** The tags of `base`, then those of `extra` it does not name yet. */
export function joinNegatives(base, extra) {
  const low = lower(String(base || ""));
  return [String(base || "").trim(), ...negativeTerms(extra).filter((t) => !low.includes(lower(t)))].filter(Boolean).join(", ");
}

/** A prompt without the tags that name what `neg` avoids. */
export function stripNegativeTags(text, neg) {
  const terms = negativeTerms(neg).map(normTagStripped).filter((t) => t.length >= 2);
  return keptLines(String(text || ""), (tag) => !terms.some((t) => tagPresent(t, tag)));
}

export function ensureWhiteBgFallback(prompt) {
  const head = prompt.split("\n\n")[0];
  if (splitTagsSpans(head).some(([, , norm]) => WHITE_BG_CANON.includes(norm))) return prompt;
  const t = prompt.trim();
  return !t ? "solid white background" : `solid white background, ${t}`;
}

function str(character, key, dflt) {
  const v = character[key];
  return typeof v === "string" ? v : dflt;
}

function gender(character) {
  const raw = str(character, "gender_tag", "").trim();
  return lower(raw) === "none" ? "" : raw;
}

function appearance(character) {
  const v = typeof character.appearance_tags === "string" ? character.appearance_tags : "";
  return v.split(",").map((t) => t.trim()).filter(Boolean);
}

function removePhraseCi(text, phrase) {
  const pos = lower(text).indexOf(lower(phrase));
  if (pos < 0) return null;
  const before = text.slice(0, pos).replace(/\s+$/, "").replace(/,+$/, "").replace(/\s+$/, "");
  const after = text.slice(pos + phrase.length).replace(/^\s+/, "").replace(/^,+/, "").replace(/^\s+/, "");
  if (before && after) return `${before}, ${after}`;
  return before || after;
}

function propViewKey(character) {
  const v = lower(str(character, "view", "auto").trim());
  if (v !== "auto" && Object.prototype.hasOwnProperty.call(PROP_VIEWS, v)) return v;
  const cat = lower(str(character, "category", "other").trim());
  return PROP_CATEGORY_VIEWS[cat] || "three_quarter";
}

/** The prompt with the character's (or prop's) identity tags added: {prompt, added, conflict, dropped}. */
export function composeIdentityPrompt(prompt, kind, character, includeAppearance) {
  character = character && typeof character === "object" && !Array.isArray(character) ? character : {};
  let text = String(prompt).trim();
  const added = [];
  let conflict = null;
  let dropped = null;
  if (kind === "prop") {
    let tags = splitTagsSpans(text);
    const hit = tags.find((t) => t[2] !== "no humans" && GENDER_TAGS.includes(t[2]));
    if (hit) conflict = text.slice(hit[0], hit[1]);
    if (includeAppearance) {
      const descriptors = appearance(character);
      if (!descriptors.length) {
        const name = lower(wsJoin(str(character, "character_name", "").replace(/_/g, " ")));
        if (name && name !== "unnamed") descriptors.push(name);
      }
      if (descriptors.length) {
        const cleaned = removePhraseCi(text, PROP_DEFAULT_DESCRIPTION);
        if (cleaned !== null) {
          text = cleaned;
          dropped = PROP_DEFAULT_DESCRIPTION;
          tags = splitTagsSpans(text);
        }
      }
      const missing = [];
      const seen = new Set();
      for (const tag of descriptors) {
        const n = normTagStripped(tag);
        if (n && !seen.has(n)) {
          seen.add(n);
          if (!tagPresent(n, text)) missing.push(tag);
        }
      }
      if (missing.length) {
        const ins = missing.join(", ");
        const nh = tags.find((t) => t[2] === "no humans");
        if (nh) text = `${text.slice(0, nh[1])}, ${ins}${text.slice(nh[1])}`;
        else text = !text ? ins : `${ins}, ${text}`;
        added.push(...missing);
      }
    }
    const tail = [];
    const catTag = PROP_CATEGORY_TAGS[str(character, "category", "other")];
    if (catTag && !tagPresent(normTagStripped(catTag), text)) tail.push(catTag);
    if (!PROP_VIEW_TAG_WORDS.some((w) => tagPresent(w, text))) {
      tail.push(...PROP_VIEWS[propViewKey(character)].split(",").map((s) => s.trim()).filter(Boolean));
    }
    if (tail.length) {
      text = !text ? tail.join(", ") : `${text}, ${tail.join(", ")}`;
      added.push(...tail);
    }
    return { prompt: text, added, conflict, dropped };
  }

  const g = gender(character);
  const app = appearance(character);
  if (includeAppearance && app.length) {
    const cleaned = removePhraseCi(text, DEFAULT_PROMPT_SAMPLE);
    if (cleaned !== null) {
      text = cleaned;
      dropped = DEFAULT_PROMPT_SAMPLE;
    }
  }
  const tags = splitTagsSpans(text);
  const tok = tags.find((t) => GENDER_TAGS.includes(t[2]));
  let genderEnd;
  if (g && !tok) {
    text = !text ? g : `${g}, ${text}`;
    added.push(g);
    genderEnd = g.length;
  } else if (tok) {
    if (g && tok[2] !== normTagStripped(g)) conflict = text.slice(tok[0], tok[1]);
    genderEnd = tok[1];
  } else {
    genderEnd = null;
  }
  if (includeAppearance && app.length) {
    const missing = [];
    const seen = new Set();
    for (const tag of app) {
      const n = normTagStripped(tag);
      if (n && !seen.has(n)) {
        seen.add(n);
        if (!tagPresent(n, text)) missing.push(tag);
      }
    }
    if (missing.length) {
      const ins = missing.join(", ");
      if (genderEnd !== null) text = `${text.slice(0, genderEnd)}, ${ins}${text.slice(genderEnd)}`;
      else text = !text ? ins : `${ins}, ${text}`;
      added.push(...missing);
    }
  }
  return { prompt: text, added, conflict, dropped };
}

export function conceptFinalPrompt(prompt, kind, character, useIdentity) {
  if (!useIdentity) return prompt;
  const r = composeIdentityPrompt(prompt, kind, character, true);
  return r.added.length || r.dropped !== null ? r.prompt : prompt;
}

// ---------------------------------------------------------------------------------------------
// T-pose, portraits and scenes

export const TPOSE_PIXEL_CONFLICT_NEGATIVES = new Set(["pixel art", "2d", "lines", "cel shading"]);
export const TPOSE_3D_CLAY_TAGS = new Set(["3d render", "clay render"]);

/** Remove comma/newline tags whose normalized form is in `dropNorm`, keeping any `\n\n` swap tail. */
export function stripTags(text, dropNorm) {
  const [head, swapTail] = splitSwap(text);
  const body = keptLines(head, (t) => !dropNorm.has(normTagStripped(t)));
  if (swapTail !== null) return !body ? swapTail : `${body}\n\n${swapTail}`;
  return body;
}

export function composeTposePrompt(base, kind, character, swap, useIdentity, outfit = {}) {
  const clothes = outfit.outfit_prompt?.trim();
  const remove = swap && outfit.outfit_negative?.trim();
  if (remove) {
    base = stripNegativeTags(base, remove);
    character = { ...character, appearance_tags: stripNegativeTags(character?.appearance_tags, remove) };
  }
  base = base.trim();
  const prompt = !clothes ? base : swap ? base + "\n\n" + clothes : [base, clothes].filter(Boolean).join(", ");
  // A swap keeps the base picture's own look, unless the removed clothes were stripped from it above.
  return useIdentity ? composeIdentityPrompt(prompt, kind, character, !swap || Boolean(remove))
    : { prompt: prompt.trim(), added: [], conflict: null };
}

/** Portrait / scene prompt: the base tags, the character's missing identity tags, then the extra tags. */
export function composeCharacterPrompt(baseTags, extraTags, character) {
  character = character && typeof character === "object" && !Array.isArray(character) ? character : {};
  const parts = [];
  if (baseTags.trim()) parts.push(baseTags.trim());
  const allText = `${baseTags}, ${extraTags}`;
  const g = gender(character);
  const app = appearance(character);
  const hasGender = splitTagsSpans(allText).some(([, , n]) => GENDER_TAGS.includes(n));
  if (g && !hasGender) parts.push(g);
  const missing = app.filter((t) => !tagPresent(normTagStripped(t), allText));
  if (missing.length) {
    const rawApp = str(character, "appearance_tags", "").trim();
    parts.push(missing.length === app.length && rawApp ? rawApp : missing.join(", "));
  }
  if (extraTags.trim()) parts.push(extraTags.trim());
  return parts.join(", ");
}

export { DEFAULT_PROMPT };

// ---------------------------------------------------------------------------------------------
// 3D (MV-Paint / Hunyuan) prompt entries: B3 owns this section (CONTRACTS.md §5).

function dedupeKey(raw) {
  let s = String(raw || "").trim();
  while ((s.startsWith("(") && s.endsWith(")")) || (s.startsWith("[") && s.endsWith("]"))) {
    s = s.slice(1, -1).trim();
  }
  const weightMatch = s.match(/^(.*):\s*-?\d+(?:\.\d+)?$/);
  if (weightMatch) s = weightMatch[1].trim();
  return s.toLowerCase().replace(/[_-]+/g, " ").replace(/\s+/g, " ").trim();
}

function splitTopTags(text) {
  return splitTopCommas(String(text || "")).map((t) => t.trim()).filter(Boolean);
}

function appendUniqueTags(base, tags) {
  const parts = splitTopTags(base);
  const seen = new Set(parts.map(dedupeKey));
  for (const t of tags || []) {
    const clean = String(t || "").trim();
    const key = dedupeKey(clean);
    if (!clean || !key || seen.has(key)) continue;
    seen.add(key);
    parts.push(clean);
  }
  return parts.join(", ");
}

function prependUniqueTags(tags, base) {
  const out = [];
  const seen = new Set();
  for (const t of [...(tags || []), ...splitTopTags(base)]) {
    const clean = String(t || "").trim();
    const key = dedupeKey(clean);
    if (!clean || !key || seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
  }
  return out.join(", ");
}

/** A prompt for a camera [elevation, azimuth] in degrees: it names the view, unless it names another one already. */
export function promptForView(rawPrompt, [elevation, azimuth]) {
  const prompt = rawPrompt.trim();
  const angle = (Math.fround(azimuth) % 360 + 360) % 360;
  let tag;
  if (elevation >= 60) tag = "from above, top-down view";
  else if (elevation <= -60) tag = "from below, bottom view";
  else if (angle <= 25 || angle >= 335) tag = "front view";
  else if (angle < 75 || angle > 285) tag = "three-quarter front view";
  else if (angle <= 105 || angle >= 255) tag = "side view, profile";
  else if (angle < 155 || angle > 205) tag = "back three-quarter view";
  else tag = "back view, from behind";
  if (/front view/i.test(prompt)) return prompt.replace(/front view/i, tag);
  if (/side view|back view|from behind|from above|from below/i.test(prompt)) return prompt;
  return prompt ? `${prompt}, ${tag}` : tag;
}

/** A prompt that described a picture, for another camera's picture of the same thing. */
export const promptSeenFrom = (prompt, camera) => promptForView(stripTags(prompt, new Set(PROP_VIEW_TAG_WORDS)), camera);
