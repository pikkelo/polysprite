import { actionError } from "./common.js";
import { NONE, normalize } from "./palette.js";
import { defaultPostCfg } from "./presets.js";

const isRecord = value => value !== null && typeof value === "object" && !Array.isArray(value);
// `savedKeys` lists, per saved settings table, the keys it may keep; post_cfg's are always checked.
export function hydrateProjectData(ctx, savedKeys = {}) {
  const savedPixelKeys = { post_cfg: Object.keys(defaultPostCfg()), ...savedKeys };
  const data = { ...ctx.project.data() };
  const title = ctx.project.info().title;
  const damaged = detail => actionError(`Couldn't open the project '${title}': ${detail} Its project.json is damaged.`);
  delete data.palette;
  delete data.tex_post_cfg;
  for (const [key, allowed] of Object.entries(savedPixelKeys)) {
    if (isRecord(data[key])) {
      data[key] = Object.fromEntries(Object.entries(data[key]).filter(([name]) => allowed.includes(name)));
    }
  }
  if (isRecord(data.post_cfg) && Object.hasOwn(data.post_cfg, "palette_swap")) {
    try {
      data.post_cfg.palette_swap = normalize(data.post_cfg.palette_swap);
    } catch (error) {
      throw damaged(`its concept palette isn't valid (${error.message}).`);
    }
  }
  if (isRecord(data.meta) && Object.hasOwn(data.meta, "palette")) {
    let palette;
    try {
      palette = normalize(data.meta.palette);
    } catch {
      palette = { ...NONE };
    }
    data.meta = { ...data.meta, palette };
  }
  if (Object.hasOwn(data, "variants")) {
    if (!isRecord(data.variants)) throw damaged("its variants aren't a table of variants.");
    data.variants = Object.fromEntries(Object.entries(data.variants).map(([id, row]) => {
      if (!isRecord(row)) throw damaged(`the variant '${id}' isn't a table.`);
      if (Object.hasOwn(row, "max_faces") && (!Number.isInteger(row.max_faces) || row.max_faces < 0)) {
        throw damaged(`the variant '${id}' has an invalid max_faces value.`);
      }
      const hydrated = { ...row };
      delete hydrated.view_palette_sig;
      try {
        hydrated.paint_palette = normalize(row.paint_palette);
      } catch (error) {
        throw damaged(`variant '${id}' paint_palette isn't valid (${error.message}).`);
      }
      return [id, hydrated];
    }));
  }
  return data;
}
