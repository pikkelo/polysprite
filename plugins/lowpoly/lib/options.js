import { getVariantMeta, workerPolicy } from "./common.js";
import { character2dInitData, data2d } from "../shared-2d/defaults_2d.js";
import { animaInfo, currentQuality } from "../shared-2d/generate2d.js";
import { DEFAULT_PROMPT, PROP_DEFAULT_PROMPT } from "../shared-2d/presets.js";
import { PROP_CLIPS, ROLES } from "./prop_parts.js";
import { PROP_CATEGORIES, PROP_SIZE_PRESETS, PROP_VIEWS } from "./prop_presets.js";
import { ANIM_LIBRARY } from "./rig_anims.js";
import { defaultBakeCfg, defaultPaintResolution, defaultRefineCfg, PAINT_RESOLUTIONS, refinePrompt, savedPaintResolution, textureCfg } from "./texture.js";

const PROP_CLIP_LABELS = ["Idle", "Drive", "Turret Sweep", "Fire", "Open / Close", "Spin", "Wave"];

async function listOptions(ctx) {
  const project = ctx.project.info();
  const data = project ? data2d(ctx) : character2dInitData();
  const variant = project ? getVariantMeta(ctx, ctx.project.activeVariant()) : {};
  const [info, hy] = await Promise.all([
    animaInfo(ctx),
    ctx.call("hunyuan3d.models", {}),
  ]);
  const { prompt: _prompt, ...refine } = data.refine_cfg ?? defaultRefineCfg(info);
  const settings = ctx.me.settings();
  const fast = await currentQuality(ctx) === "fast";
  const tier = String(workerPolicy(ctx).tier || "24");
  const paint_backend = settings.paint_backend;
  const paint_backends = [
    { id: "hunyuan", label: "Hunyuan3D-2 Paint Turbo", license_note: "Tencent Community",
      vram_slot: "paint", installed: hy.hy3d_paint.installed },
    { id: "anima_mvpaint", label: "Anima MV-Paint", license_note: "Self-Owned",
      vram_slot: "anima", installed: info.installed.anima_mvpaint },
  ].map(entry => ({ ...entry, default_res: defaultPaintResolution(entry.id, false, tier), resolutions: PAINT_RESOLUTIONS, default_steps: 8, min_vram_gb: 8,
    vram_ok: Number(tier) >= 8, current_res: savedPaintResolution(settings, entry.id, fast, tier) }));

  return {
    ...info.choices,
    default_model: info.default_unet,
    default_lora: info.default_lora || "",
    default_3d_lora: info.default_3d_lora || "",
    default_ref_adapter: info.default_ref_adapter || "",
    hy3d_allowed: true,
    shape_model: "hy3d",
    paint_backend,
    paint_resolution: savedPaintResolution(settings, paint_backend, fast, tier),
    shape_backends: [{ id: "hy3d", label: "Hunyuan3D-2mini Turbo", license_note: "Tencent Community",
      installed: hy.hy3d_shape.installed }],
    paint_backends,
    prop_categories: PROP_CATEGORIES,
    prop_views: PROP_VIEWS,
    prop_size_presets: PROP_SIZE_PRESETS,
    anim_library: ANIM_LIBRARY,
    prop_clips: PROP_CLIPS.map((id, i) => ({ id, label: PROP_CLIP_LABELS[i] })),
    prop_part_roles: ROLES,
    defaults: {
      concept_prompt: data.meta.prompt?.trim() ? data.meta.prompt
        : project?.kind === "prop" ? PROP_DEFAULT_PROMPT : DEFAULT_PROMPT,
      negative: data.meta.negative ?? null,
      tpose_prompt: (variant.ref_meta ?? data.ref_meta).prompt ?? null,
      refine,
      default_refine_prompt: refinePrompt(ctx, variant),
      post_cfg: data.post_cfg,
      bake_cfg: data.bake_cfg ?? defaultBakeCfg(),
      tex_cfg: textureCfg(ctx, variant.tex_cfg),
    },
  };
}

export const listOptionsAction = {
  title: "Available models & presets",
  doc: "Choices the other tools accept: diffusion models, style LoRAs, ref adapters, controlnets, shape and paint " +
    "backends, prop categories, views and size presets, character and prop clips, and the default prompts and settings.",
  group: "agent",
  effect: "read",
  args: { type: "object", properties: {}, additionalProperties: false },
  run: listOptions,
};
