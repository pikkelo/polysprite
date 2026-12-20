// A portrait's or scene's own pixel settings: the Portraits and
// Scenes tabs' settings are the defaults of new ones; the colors come from the item's palette.

import { defaultPortraitPostCfg, defaultScenePostCfg } from "../shared-2d/presets.js";

export const EXTRA_COLORS = [0, 8, 16];

function defaults(kind) {
  return kind === "portrait" ? defaultPortraitPostCfg() : defaultScenePostCfg();
}

export const ITEM_KEYS = { portrait: Object.keys(defaultPortraitPostCfg()), scene: Object.keys(defaultScenePostCfg()) };

function itemValue(key, v, dflt) {
  if ((typeof v === "boolean") !== (typeof dflt === "boolean")) return null;
  if (key === "extra_colors") return Number.isInteger(v) && EXTRA_COLORS.includes(v) ? v : null;
  if (typeof dflt === "number" && !Number.isInteger(dflt)) return typeof v === "number" && Number.isFinite(v) ? v : null;
  if (typeof dflt === "number") return Number.isInteger(v) ? v : null;
  return typeof v === typeof dflt && v !== null ? v : null;
}

/** The defaults of `kind` ("portrait" or "scene") with each layer over them; only the item's own keys, each
 * with a value of the default's type. */
export function itemCfg(kind, ...layers) {
  const out = defaults(kind);
  for (const layer of layers) {
    if (!layer || typeof layer !== "object" || Array.isArray(layer)) continue;
    for (const key of ITEM_KEYS[kind]) {
      if (!(key in layer)) continue;
      const v = itemValue(key, layer[key], out[key]);
      if (v !== null) out[key] = v;
    }
  }
  return out;
}
