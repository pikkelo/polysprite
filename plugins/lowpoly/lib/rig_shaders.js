import { parseGlbJson } from "./common.js";

// The game-engine jiggle shaders, as text, and the UV sets a model needs for them.

// How far a point moves, the same in every engine and in the app's own preview (attachPs1WiggleShader in
// app/ui/js/viewer/kit.js): `wig` (flex, sway, phase) and `pos` (world position) in, `disp` out. `motion` is the drag of
// the moving body, `time` and `sway` the engine's names for them.
const jiggleMotion = ({ vec3 = "vec3", mix = "mix", time, sway, motion }) => `float flex = clamp(wig.x, 0.0, 1.0);
float curve = ${mix}(flex, flex * flex, 0.30);
float phase = wig.z * 6.2831853 + pos.y * 5.0 + pos.x * 3.5;
${vec3} breeze = ${vec3}(
    sin(${time} * 2.4 + phase) * 0.006,
    cos(${time} * 1.8 + phase * 0.8) * 0.0028,
    cos(${time} * 2.1 + phase * 1.15) * 0.005
) * (max(wig.y, flex * 0.65) * ${sway});
${vec3} disp = (${motion}) * curve + breeze;
disp *= 0.16 / max(length(disp), 0.16);`;

const indent = (text, by) => text.replace(/^(?=.)/gm, " ".repeat(by));

// The uniforms and vertex() of the Godot jiggle, for every Godot material that moves with it.
export const GODOT_JIGGLE = `uniform vec3 wiggle_inertia = vec3(0.0);
uniform vec3 wiggle_rot_inertia = vec3(0.0);
uniform vec3 wiggle_pivot = vec3(0.0, 1.4, 0.0);
uniform float wiggle_sway : hint_range(0.0, 3.0) = 1.0;

void vertex() {
    vec3 wig = vec3(UV2, CUSTOM0.y);
    if (wig.x > 0.001) {
        vec3 pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
${indent(jiggleMotion({
    time: "TIME", sway: "wiggle_sway", motion: "wiggle_inertia + cross(wiggle_rot_inertia, pos - wiggle_pivot)",
  }), 8)}
        // Apply world-space offset back into local/skinned space
        VERTEX += (inverse(MODEL_MATRIX) * vec4(disp, 0.0)).xyz;
    }
}

`;

export const GODOT_WIGGLE = `// Polysprite Companion Wiggle Vertex Shader for Godot 4.x
// Reads the jiggle weights Polysprite exports as the second and third UV sets (UV2 and CUSTOM0):
//   R = flexibility / inertia drag (0 = rigid, 1 = loose tip)
//   G = ambient breeze sway amplitude
//   B = phase offset (0..1)
//
// Drive \`wiggle_inertia\` from a 6-line script on the MeshInstance3D:
//   var prev_pos := global_position
//   var inertia := Vector3.ZERO
//   func _process(dt: float) -> void:
//       var vel := (global_position - prev_pos) / max(dt, 0.001)
//       prev_pos = global_position
//       inertia = inertia.lerp((-vel * 0.045).limit_length(0.16), clamp(dt * 10.0, 0.0, 1.0))
//       material_override.set_shader_parameter("wiggle_inertia", inertia)

shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform sampler2D albedo_tex : source_color, filter_nearest;
${GODOT_JIGGLE}void fragment() {
    vec4 col = texture(albedo_tex, UV);
    ALBEDO = col.rgb;
    ROUGHNESS = 0.9;
}
`;

export const THREE_WIGGLE = `// Polysprite Companion Wiggle Hook for Three.js (GLTFLoader reads \`_WIGGLE\` as \`geometry.attributes._wiggle\`)
export function attachPolyspriteWiggle(material, uniforms) {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uWiggleTime = uniforms.time;       // { value: 0 }
    shader.uniforms.uWiggleInertia = uniforms.inertia; // { value: new THREE.Vector3() }, damped -velocity * 0.045
    shader.uniforms.uWiggleSway = uniforms.sway;       // { value: 1.0 }
    shader.vertexShader =
      "attribute vec3 _wiggle;\\nuniform float uWiggleTime;\\nuniform float uWiggleSway;\\nuniform vec3 uWiggleInertia;\\n" +
      shader.vertexShader.replace(
        "#include <project_vertex>",
        \`vec4 wigWorld = modelMatrix * vec4(transformed, 1.0);
         if (_wiggle.x > 0.001) {
           vec3 wig = _wiggle;
           vec3 pos = wigWorld.xyz;
${indent(jiggleMotion({ time: "uWiggleTime", sway: "uWiggleSway", motion: "uWiggleInertia" }), 11)}
           wigWorld.xyz += disp;
         }
         vec4 mvPosition = viewMatrix * wigWorld;
         gl_Position = projectionMatrix * mvPosition;\`
      );
  };
  material.needsUpdate = true;
}
`;

export const UNITY_WIGGLE = `// Polysprite Companion Wiggle Vertex Function for Unity (URP / HLSL)
// Pass it PolyspriteWiggle(TEXCOORD1, TEXCOORD2): the jiggle weights are the model's second and third UV sets.
// Feed \`_WiggleInertia\` (world-space damped -velocity * 0.045) from a MonoBehaviour.

float3 _WiggleInertia;
float _WiggleSway;

// Unity's glTF importers flip the second number of every UV set; this flips it back.
float3 PolyspriteWiggle(float2 uv1, float2 uv2)
{
    return float3(uv1.x, 1 - uv1.y, 1 - uv2.y);
}

float3 ApplyPolyspriteWiggleWorld(float3 pos, float3 wig, float timeSec)
{
    if (wig.x <= 0.001) return pos;
${indent(jiggleMotion({ vec3: "float3", mix: "lerp", time: "timeSec", sway: "_WiggleSway", motion: "_WiggleInertia" }), 4)}
    return pos + disp;
}
`;

/** A model's bytes for a game engine: its jiggle weights (flex, sway, phase) also as the UV sets TEXCOORD_1 = (flex, sway)
 *  and TEXCOORD_2 = (sway, phase), because Godot's and Unity's importers drop attributes they don't know. Both sets read
 *  the weights' own bytes. A model without weights comes back as it is. */
export function wiggleUvSets(bytes) {
  const doc = parseGlbJson(bytes);
  const primitives = (doc?.meshes ?? []).flatMap((mesh) => mesh.primitives ?? [])
    .filter((primitive) => primitive.attributes?._WIGGLE != null);
  if (!primitives.length) return bytes;
  for (const { attributes } of primitives) {
    const source = doc.accessors[attributes._WIGGLE];
    const view = doc.bufferViews[source.bufferView];
    const byteStride = view.byteStride ?? 12;
    const bufferView = doc.bufferViews.push({
      buffer: view.buffer, byteOffset: (view.byteOffset ?? 0) + (source.byteOffset ?? 0),
      byteLength: byteStride * (source.count - 1) + 12, byteStride,
    }) - 1;
    for (const [name, byteOffset] of [["TEXCOORD_1", 0], ["TEXCOORD_2", 4]]) {
      attributes[name] = doc.accessors.push({ bufferView, byteOffset, componentType: 5126, count: source.count, type: "VEC2" }) - 1;
    }
  }
  let text = JSON.stringify(doc);
  const encoder = new TextEncoder();
  text += " ".repeat((4 - (encoder.encode(text).length % 4)) % 4);
  const json = encoder.encode(text);
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const rest = u8.subarray(20 + new DataView(u8.buffer, u8.byteOffset).getUint32(12, true));
  const out = new Uint8Array(20 + json.length + rest.length);
  out.set(u8.subarray(0, 20));
  const header = new DataView(out.buffer);
  header.setUint32(8, out.length, true);
  header.setUint32(12, json.length, true);
  out.set(json, 20);
  out.set(rest, 20 + json.length);
  return out;
}
