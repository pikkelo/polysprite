// The lighting preview: what the 3D view draws with, and the rule that splits light from shadow.

import { resolveVariant } from "./common.js";
import { base64 } from "../shared-2d/images_2d.js";
import { GODOT_JIGGLE, UNITY_WIGGLE } from "./rig_shaders.js";

// One text for the view and for shaders plugins export: it only uses what GLSL and Godot's language share, and its
// parameters stay clear of the names those shaders give their settings (Godot refuses a second `mode`).
const LIGHT_CODE = `// How much of the light texture a pixel shows; the rest is its shadow texture.
// facing: dot(normal, direction to the light) * 0.5 + 0.5. pixel: the screen position in whole pixels.
// shading: 0 dither, 1 cel, 2 soft.
float polysprite_lit(float facing, vec2 pixel, int shading) {
    if (shading == 0) {
        float checker = mod(pixel.x + pixel.y, 2.0);
        return mix(step(0.7, facing), step(0.5, facing), checker);
    }
    if (shading == 1) {
        return step(0.6, facing);
    }
    return smoothstep(0.42, 0.78, facing);
}
`;

// What a model without a shadow texture is multiplied by.
const DARKEN = [0.55, 0.55, 0.55];

const variantArgs = { type: "object", additionalProperties: false, properties: { variant: { type: "string" } } };

async function lighting(ctx, args) {
  const variant = resolveVariant(ctx, args.variant, (id) => `Outfit '${id}' not found.`);
  const { layers } = await ctx.runHooks("texture.layers", { variant, layers: [] });
  const shadow = layers.find((layer) => layer.id === "shadow");
  const atlas = shadow && await ctx.call("texture.read_atlas", { variant });
  return {
    code: LIGHT_CODE, darken: DARKEN,
    shadow: shadow ? { light_b64: base64(ctx, atlas), dark_b64: base64(ctx, shadow.texture) } : null,
  };
}

export const LIGHT_ACTIONS = {
  "texture.light_code": {
    title: "Read the shader text exported shaders are built from",
    doc: "`text`: the function polysprite_lit(facing, pixel, shading) as shader text that compiles as GLSL and as Godot shader "
      + "code: how much of the light texture a pixel shows with dither, cel or soft shading. `jiggle`: the code that "
      + "moves a model's jiggle, for `godot` (uniforms and vertex()) and `unity` (ApplyPolyspriteWiggleWorld in HLSL).",
    effect: "read", agent: false, args: { type: "object", additionalProperties: false, properties: {} },
    run: () => ({ text: LIGHT_CODE, jiggle: { godot: GODOT_JIGGLE, unity: UNITY_WIGGLE } }),
  },
  "texture.lighting": {
    http: "GET /texture/lighting",
    title: "Read what the lighting preview draws",
    doc: "The light rule's shader text, `darken` (what an outfit without a shadow texture is multiplied by) and "
      + "`shadow`: the outfit's shadow texture with the atlas it was made for, or null.",
    effect: "read", agent: false, args: variantArgs, run: lighting,
  },
};
