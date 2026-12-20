import { conceptImages } from "./concept_gallery.js";
import { generateAgentConcept } from "./concept_generate.js";
import { base64 } from "../shared-2d/images_2d.js";
import { mainConceptPalette, normalize } from "../shared-2d/palette.js";

const CURATED = {
  set_identity: "character.meta",
  generate_concept: "concept.generate",
  upload_concept: "concept.upload",
  get_palette: "palette.choices",
  preview_prompt: "prompt.preview",
};

const FIELD_HELP = {
  character_name: "Name shown for the character or prop.",
  gender_tag: "Identity tag used in the image prompt.",
  appearance_tags: "Comma-separated tags that describe the subject's appearance. They replace the current ones.",
  notes: "Notes saved with the project.",
  category: "Asset category used for defaults.",
  view: "Reference view or auto to use the project default.",
  prompt: "What the generated result should show.",
  negative: "What the generated result should avoid.",
  unet_name: "Installed diffusion model file.",
  lora_file: "Installed style weight file.",
  extra_lora_file: "Optional second style weight file.",
  lora_strength: "Strength of the selected style weights.",
  extra_lora_strength: "Strength of the second style weights.",
  style_x: "Horizontal art-style setting.",
  style_y: "Vertical art-style setting.",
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
  n: "Number of colors to derive from the Concept.",
  kind: "Whether to preview a Concept or a T-pose prompt.",
  limited_palette: "Add tags for limited colors to the model prompt.",
};

function argumentSchema(name, schema) {
  const typed = schema.type || schema.enum || schema.anyOf ? schema : { type: "object" };
  return { ...typed, description: schema.description ?? FIELD_HELP[name] };
}

function imageReply(ctx, blob, file, label) {
  return blob ? [{ file, label, png: { $b64: base64(ctx, blob) } }] : [];
}

async function conceptReply(ctx, args) {
  const result = await generateAgentConcept(ctx, args);
  if (result.interrupted) return { interrupted: true };
  const { concept_result_id, seed, size, final_prompt, kind, character, active_variant, main_concept_id } = result;
  const concepts = result.concepts.map(({ id, width, height, url }) => ({ id, size: [width, height], url }));
  const images = imageReply(ctx, conceptImages(ctx, concept_result_id).image, "concept.png", "concept");
  const state = { kind, character, active_variant, main_concept_id, concepts };
  const answer = { concept_result_id, seed, size, final_prompt, images, state };
  if (args.auto_tags != null && [args.style_x, args.style_y, args.outline_tag, args.palette_tag].some(value => value != null)) {
    answer.warning = "auto_tags overrides all automatic tags; style_x, style_y, outline_tag and palette_tag "
      + "were not injected. Leave auto_tags unset to use those style controls.";
  }
  return answer;
}

export function buildConceptAgentActions(actions) {
  const entries = {};
  for (const [name, id] of Object.entries(CURATED)) {
    const action = actions[id];
    const schema = action.args ?? {};
    const properties = Object.fromEntries(
      Object.entries(schema.properties ?? {}).map(([key, value]) => [key, argumentSchema(key, value)]),
    );
    const required = [...(schema.required ?? [])];
    if (name === "generate_concept") {
      properties.extra_tags = { type: "string", description: "Tags added to this prompt only." };
    }
    entries[name] = {
      ...action,
      http: name === id ? action.http : undefined,
      group: "agent",
      agent: true,
      args: { ...schema, type: "object", properties, required },
      async run(ctx, args = {}) {
        if (name === "generate_concept") return conceptReply(ctx, args);
        const answer = await action.run(ctx, args);
        if (name === "get_palette") {
          const current = ctx.project.info();
          const active = current ? ctx.project.data()?.variants?.[current.active_variant] : null;
          return {
            choices: {
              ...answer,
              classic: answer.classic.map(({ id, name }) => ({ id, name })),
              mine: answer.mine.map(({ id, name }) => ({ id, name })),
            },
            hint: "Use call_action with name palette.get and args {kind, id} for colors and ramps. kind is classic or mine.",
            concept_palette: current ? mainConceptPalette(ctx) : normalize(null),
            outfit_palette: normalize(active?.tex_cfg?.palette_swap),
          };
        }
        return answer;
      },
    };
  }
  return entries;
}
