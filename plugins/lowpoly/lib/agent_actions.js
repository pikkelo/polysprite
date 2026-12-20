import { getVariantMeta } from "./common.js";
import { actionError } from "../shared-2d/common.js";
import { PIXEL_STYLE_MIN, PIXEL_STYLE_MAX } from "../shared-2d/prompts.js";
import { base64 } from "../shared-2d/images_2d.js";
import { refinePrompt } from "./texture.js";

const CURATED = {
  create_outfit: "outfits.create",
  select_outfit: "outfits.select",
  generate_tpose: "tpose.generate",
  generate_mesh: "mesh.generate",
  import_mesh: "mesh.import",
  redecimate_mesh: "mesh.redecimate",
  set_detail_regions: "set_detail_regions",
  prop_front_size: "prop.align",
  apply_suggested_cuts: "apply_suggested_cuts",
  apply_cuts: "apply_cuts",
  undo_cut: "mesh.knife.undo",
  reset_cuts: "mesh.knife.reset",
  texture_model: "texture.paint",
  refine_texture: "texture.refine",
  clear_refine: "texture.clear_refine",
  rebake_texture: "texture.bake",
  set_texture_shading: "texture.set_cfg",
  recolor_hidden_areas: "recolor_hidden_areas",
  auto_rig: "rig.auto",
  apply_rig: "rig.accept",
  set_clips: "anims.update",
  smooth_weights: "rig.weights.edit",
  assign_weights: "rig.weights.edit",
  detect_parts: "prop.parts_detect",
  edit_parts: "prop.parts_edit",
  merge_parts: "prop.parts_merge",
  split_part: "prop.parts_split",
  bake_part_clips: "prop.parts_bake",
  render_icons: "prop.icons_render",
  get_texture_shading: "texture.preview",
  suggest_cuts: "suggest_cuts",
  get_parts: "prop.parts_get",
};

const FIELD_HELP = {
  outfit_id: "Outfit ID. Omit to use the active outfit.",
  variant: "Outfit ID. Omit to use the active outfit.",
  character_name: "Name shown for the character or prop.",
  gender_tag: "Identity tag used in the image prompt.",
  appearance_tags: "Comma-separated tags that describe the subject's appearance.",
  notes: "Notes saved with the project.",
  category: "Asset category used for defaults.",
  view: "Reference view or auto to use the project default.",
  name: "Name of the new outfit.",
  outfit_prompt: "Clothing tags for Base. Pass explicitly to generate_tpose to include them from Concept.",
  outfit_negative: "Clothing and accessory tags to avoid.",
  tpose_mode: "Full variants start from_concept with the default outfit's settings and a fresh seed. Choose cloth_swap for clothing changes. Garments use Base.",
  outfit_kind: "Whether this outfit replaces the clothing or adds a layer.",
  source_concept_id: "Saved Concept result ID to use as a reference.",
  double_sided: "Keep both sides of the outfit's surfaces visible.",
  keep_size: "Preserve the imported model's dimensions.",
  prompt: "What the generated result should show.",
  negative: "What the generated result should avoid.",
  unet_name: "Installed diffusion model file.",
  ref_adapter: "Installed image reference adapter.",
  lora_file: "Installed style weight file.",
  extra_lora_file: "Optional second style weight file.",
  lora_strength: "Strength of the selected style weights.",
  extra_lora_strength: "Strength of the second style weights.",
  style_x: `Pixel Art look, from game asset (${PIXEL_STYLE_MIN}) to illustration (${PIXEL_STYLE_MAX}). Pixel Art only.`,
  style_y: `Pixel Art rendering, from simplified (${PIXEL_STYLE_MIN}) to layered (${PIXEL_STYLE_MAX}). Pixel Art only.`,
  palette: "Palette reference from get_palette.",
  outline_tag: "Outline style passed to the image model.",
  palette_tag: "Palette style passed to the image model.",
  width: "Output width in pixels.",
  height: "Output height in pixels.",
  steps: "Number of inference steps.",
  cfg: "Classifier-free guidance scale.",
  seed: "Random seed for a reproducible result.",
  sampler: "Sampler, such as euler, euler_ancestral, heun, dpmpp_2m, res_multistep or er_sde. An unknown name is an error.",
  scheduler: "Noise schedule, such as sgm_uniform, simple, normal, beta, karras or bong_tangent. An unknown name is an error.",
  use_identity: "Include the saved identity in the image prompt.",
  auto_tags: "Replaces the prompt tags added from the settings.",
  auto_negative: "Replaces the avoid tags added for a transparent background.",
  post_cfg: "Pixel-art post-processing options.",
  image_b64: "Base64-encoded PNG, JPEG or WebP image.",
  ref_source: "Source image for the reference.",
  mode: "Operation mode for this step.",
  concept_id: "Concept result ID to use as the reference.",
  use_tpose_lora: "Apply the T-pose model's style weights.",
  use_pixel_lora: "Apply the pixel-art style weights.",
  remove_bg: "Make the subject's background transparent.",
  lock_base_seed: "Reuse the base outfit's seed for this outfit.",
  use_3d_lora_on_swap: "Use the 3D style weights when swapping clothing.",
  ref_strength: "From Base, lower strength lets clothes change more. Higher strength keeps the result closer to the base body and clothes.",
  ref_guidance: "Guidance scale for the image reference.",
  ref_end: "Fraction of inference that uses the image reference.",
  ref_megapixels: "Size of the image reference in megapixels.",
  swap_lora_3d_strength: "Strength of the 3D style weights for clothing swaps.",
  aspect: "Output aspect ratio.",
  megapixels: "Requested output area in megapixels.",
  mesh_source: "Reference image for building the mesh.",
  max_faces: "Target triangle budget for the game mesh.",
  target_height: "Target model height in metres.",
  shape_model: "Installed model for 3D mesh generation.",
  data: "Base64-encoded GLB or a checked binary input.",
  filename: "Filename of the uploaded GLB.",
  decimate: "Build a low-poly mesh after importing.",
  target: "The layer or selection to change.",
  regions: "Detail regions and their density settings.",
  named: "Named regions and their density settings.",
  rebuild: "Rebuild the current mesh after updating its regions.",
  apply: "Apply the supplied change to the current mesh.",
  rotate_quarter: "Number of quarter-turns about the vertical axis.",
  flip: "Flip the model to correct its front direction.",
  size_dim: "Dimension used to scale the prop.",
  size_m: "Selected dimension in metres.",
  preset: "Rig or alignment preset.",
  ids: "IDs of the selected cuts or parts.",
  min_confidence: "Minimum confidence for a suggested cut.",
  detect_parts: "Detect parts after applying the cuts.",
  cuts: "Cut planes to apply to the mesh.",
  gap: "Space to leave between cut surfaces.",
  paint_steps: "Number of texture painting inference steps.",
  paint_backend: "Texture painter to use.",
  paint_quality: "Quality preset for texture painting.",
  paint_resolution: "Painted view width and height in pixels.",
  paint_source: "Paint from tpose or concept. Omit to prefer the outfit's T-Pose (Clean View for props), then Concept or an uploaded reference.",
  bake_cfg: "Projection and atlas settings for baking views. paint_lowpoly (default true) paints on the low-poly shape; false paints on the high-poly shape.",
  refine: "Refine the painted views before baking them.",
  refine_cfg: "Settings for the texture refinement pass.",
  persist_refine_cfg: "Keep these refinement settings for the next run.",
  denoise: "Denoising strength for image refinement.",
  control_strength: "Strength of the refinement control model.",
  cn_type: "Type of constraint supplied by the control model.",
  resolution: "Refinement view width and height in pixels.",
  front_only: "Refine the front view only.",
  edge_hold: "Preserve established texture boundaries.",
  bake: "Bake the prepared result into the model.",
  use_palette: "Limit the output colors to the supplied palette.",
  views: "Saved or supplied view images to bake.",
  tex_cfg: "Texture atlas and material shading settings.",
  redraw: "Recompute the atlas with the new shading settings.",
  color: "Color to apply to the selected texture area.",
  include_mirrored: "Include invisible areas of mirrored UVs.",
  weight_method: "Method for finding skin weights.",
  selected_clips: "IDs of the clips to bake into the rig.",
  rigid_loose_parts: "Keep disconnected parts rigid while rigging.",
  include_test_anims: "Include the preset's test animations.",
  candidate_id: "Candidate ID returned by the rig preview.",
  bone: "Bone whose influence is changed.",
  center: "Center of the edit sphere in model coordinates.",
  radius: "Radius of the edit sphere in metres.",
  region: "Edit sphere with center and radius.",
  whole_parts: "Apply the edit to all connected vertices of the selected part.",
  iterations: "Number of smoothing passes.",
  strength: "Blend strength for each smoothing pass.",
  keep_edits: "Preserve existing part overrides when detecting parts again.",
  guess_roles: "Infer roles for newly detected parts.",
  band_frac: "Fraction of the model used for the boundary band.",
  tiny_frac: "Minimum fraction of the model to treat as a separate part.",
  clips: "Selected animation clips and their settings.",
  toon: "Settings for stylized part animations.",
  root: "Part used as the motion root.",
  export_mode: "How parts are packaged into the exported model.",
  parts: "Part names, roles, constraints and visibility settings.",
  into: "ID of the part that receives the merged geometry.",
  id: "ID of the part to split.",
  sizes: "Requested icon dimensions in pixels.",
  outline: "Include an outline in the rendered icons.",
  shading: "Shading mode for rendering the model.",
  yaw: "Icon camera yaw in degrees.",
  pitch: "Icon camera pitch in degrees.",
  n: "Number of colors to derive from the Concept.",
  kind: "Whether to preview a Concept or a T-pose prompt.",
  transparent_mode: "How the generated image handles transparency.",
  framing: "How the subject is framed in the image.",
  limited_palette: "Add tags for limited colors to the model prompt.",
};

function argumentSchema(name, schema) {
  const typed = schema.type || schema.enum || schema.anyOf ? schema
    : name === "data" ? { anyOf: [{ type: "string" }, { type: "object" }] } : { type: "object" };
  return { ...typed, description: schema.description ?? FIELD_HELP[name] };
}

function variantArgs({ outfit_id, ...args } = {}) {
  if (outfit_id != null) args.variant = outfit_id;
  return args;
}

function imageReply(ctx, blob, file, label) {
  return blob ? [{ file, label, png: { $b64: base64(ctx, blob) } }] : [];
}

function variantImage(ctx, variant, path, file, label) {
  const data = ctx.variantData(variant);
  return imageReply(ctx, data.exists(path) ? data.readBlob(path) : null, file, label);
}

async function paintReply(ctx, action, args) {
  const { refine_all_views, ...settings } = args;
  if (settings.refine !== true) return action.run(ctx, settings);
  const variant = settings.variant ?? ctx.project.activeVariant();
  const frontOnly = refine_all_views == null ? ctx.project.info().kind !== "prop" : !refine_all_views;
  const prompt = settings.prompt?.trim();
  const refineCfg = { front_only: frontOnly, scope: frontOnly ? "front" : "all", ...settings.refine_cfg,
    ...(prompt ? { prompt } : {}) };
  const refine_prompt = refinePrompt(ctx, getVariantMeta(ctx, variant), refineCfg.prompt);
  const result = await action.run(ctx, { ...settings, refine_cfg: refineCfg,
    persist_refine_cfg: settings.persist_refine_cfg ?? false });
  return result.interrupted ? result : { ...result, refine_prompt };
}

export function buildCharacterAgentActions(actions) {
  const entries = {};
  for (const [name, id] of Object.entries(CURATED)) {
    const action = actions[id];
    const schema = action.args ?? {};
    const properties = Object.fromEntries(Object.entries(schema.properties ?? {}).map(([key, value]) => [
      key === "variant" && name !== id ? "outfit_id" : key, argumentSchema(key, value),
    ]));
    const required = (schema.required ?? []).map(key => key === "variant" && name !== id ? "outfit_id" : key);
    if (name === "generate_mesh") properties.variant = argumentSchema("variant", schema.properties.variant);
    const importLocal = name === "import_mesh";
    if (importLocal) {
      delete properties.data;
      delete properties.filename;
      delete properties.keep_size;
      properties.path = {
        type: "string", description: "The .glb file's whole path on this PC.", "x-local-file-extension": ".glb",
      };
      properties.max_faces = { ...properties.max_faces, default: 3000 };
      properties.decimate = { ...properties.decimate, default: true };
      required.push("path");
    }
    if (name === "generate_concept") properties.extra_tags = { type: "string", description: "Tags added to this prompt only." };
    if (name === "texture_model") properties.refine_all_views = { type: "boolean", description: "Refine all six views when enabled." };
    const weightEdit = name === "smooth_weights" || name === "assign_weights";
    if (weightEdit) {
      delete properties.op;
      properties.region = { type: "object", description: FIELD_HELP.region, properties: {
        center: { type: "array", items: { type: "number" } }, radius: { type: "number" },
      }, required: ["center", "radius"] };
    }
    entries[name] = {
      ...action,
      http: name === id ? action.http : undefined,
      group: "agent",
      agent: true,
      asksFirst: action.asksFirst && ((ctx, supplied) => {
        const args = variantArgs(supplied);
        if (importLocal) args.data = true;
        return action.asksFirst(ctx, args);
      }),
      args: { ...schema, type: "object", properties, required },
      async run(ctx, supplied) {
        const args = variantArgs(supplied);
        if (importLocal) {
          args.data = args.path;
          delete args.path;
        }
        if (name === "texture_model") return paintReply(ctx, action, args);
        if (weightEdit) {
          args.op = name === "smooth_weights" ? "smooth" : "assign";
          if (args.region) {
            const { center, radius } = args.region;
            if (center.length !== 3 || radius <= 0) {
              throw actionError("Give an edit sphere with three center coordinates and a positive radius.");
            }
            args.center = center;
            args.radius = radius;
            delete args.region;
          }
        }
        const answer = await action.run(ctx, args);
        if (name === "get_texture_shading") {
          const { atlas, labels, ...settings } = answer;
          return settings;
        }
        if (name === "get_parts") {
          return { ...answer, parts: answer.parts.map(({ stats, ...part }) => ({
            bbox: stats?.bbox, center: stats?.center, faces: stats?.faces, ...part,
          })) };
        }
        if (name === "create_outfit") {
          return { ...answer, variant: answer.active_variant };
        }
        if (name === "generate_tpose" && !answer.interrupted) {
          const id = args.variant ?? ctx.project.activeVariant();
          return { ...answer, images: variantImage(ctx, id, "tpose.png", "tpose.png", "T-pose") };
        }
        if (name === "refine_texture" && !answer.interrupted) {
          return { ...answer, images: variantImage(ctx, answer.variant, "views/refined/view_0.png",
            "refined_front.png", "refined front view") };
        }
        return answer;
      },
    };
  }
  return entries;
}
