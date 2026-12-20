// ==== CODE-SPLIT: LIGHT-PREVIEW (wrapped so its helpers can't collide with app globals) ====
const {
  lightPatchShader, lightPatchRefMaterial, lightCacheTag, lightWithout, lightSyncSampling, setLight, setLightData, getLightInView, setLightInView,
} = (() => {
  /* ==== LIGHT-PREVIEW ====
     One movable light over the Unlit view: a pixel shows the texture or its shadow texture, by the rule
     lowpoly's lib/light.js hands out (dither, cel or soft). It only changes what the material draws: the
     paint canvas, pending edits and saved files never see it. The shader is left alone until the rule has
     been read, so a session that never turns it on compiles nothing new. */
  const MODES = { dither: 0, cel: 1, soft: 2 };
  const CELL_PX = 3; // a dither square at full resolution; Pixelated draws it one of its own pixels big
  let code = "";

  const uMode = { value: -1 };
  const uCell = { value: CELL_PX };
  // To the light, in the world: the model turns under it, the camera moves around it.
  const uDir = { value: new THREE.Vector3(0.71, 0.57, 0.41).normalize() };
  const uHasDark = { value: 0 };
  const uBase = { value: null };
  const uDark = { value: null };
  const uRatio = { value: new THREE.Vector3(1, 1, 1) };
  // Outfits worn over the model have no shadow texture here.
  const refs = { uLightHasDark: { value: 0 }, uLightRatio: { value: new THREE.Vector3(1, 1, 1) } };

  function lightPatchShader(shader, own) {
    Object.assign(shader.uniforms, {
      uLightMode: uMode, uLightCell: uCell, uLightDir: uDir, uLightHasDark: uHasDark, uLightBase: uBase, uLightDark: uDark,
      uLightRatio: uRatio,
    }, own);
    const decode = "texelColor = mapTexelToLinear( texelColor );";
    if (!code || shader.fragmentShader.includes("uLightMode") || shader.vertexShader.includes("#define STANDARD")) return;
    if (!shader.fragmentShader.includes(decode)) {
      shader.fragmentShader = shader.fragmentShader.replace("#include <map_fragment>", THREE.ShaderChunk.map_fragment);
    }
    shader.vertexShader = "varying vec3 vLightNormal;\n" + shader.vertexShader.replace(
      "#include <begin_vertex>",
      "vec3 lightNormal = normal;\n" +
        "#ifdef USE_SKINNING\n" +
        "  lightNormal = ( bindMatrixInverse * ( skinWeight.x * boneMatX + skinWeight.y * boneMatY + skinWeight.z * boneMatZ +\n" +
        "    skinWeight.w * boneMatW ) * bindMatrix * vec4( lightNormal, 0.0 ) ).xyz;\n" +
        "#endif\n" +
        "vLightNormal = mat3( modelMatrix ) * lightNormal;\n" +
        "#include <begin_vertex>"
    );
    // A texel that isn't the one the shadow texture was made for (a stroke, a shading preview, a picture
    // over the texture) is darkened as much as the shadow texture darkens the rest.
    shader.fragmentShader =
      "uniform int uLightMode;\nuniform float uLightCell;\nuniform vec3 uLightDir;\nuniform float uLightHasDark;\n" +
      "uniform sampler2D uLightBase;\nuniform sampler2D uLightDark;\nuniform vec3 uLightRatio;\nvarying vec3 vLightNormal;\n" +
      code +
      shader.fragmentShader.replace(
        decode,
        "vec4 lightDark = vec4( texelColor.rgb * uLightRatio, texelColor.a );\n" +
          "if ( uLightHasDark > 0.5 && all( lessThan( abs( texelColor.rgb - texture2D( uLightBase, vUv ).rgb ), vec3( 0.5 / 255.0 ) ) ) )\n" +
          "  lightDark.rgb = texture2D( uLightDark, vUv ).rgb;\n" +
          decode + "\n" +
          "if ( uLightMode >= 0 ) {\n" +
          "  vec3 lightN = normalize( vLightNormal ) * ( gl_FrontFacing ? 1.0 : -1.0 );\n" +
          "  float lit = polysprite_lit( dot( lightN, uLightDir ) * 0.5 + 0.5, floor( gl_FragCoord.xy / uLightCell ), uLightMode );\n" +
          "  texelColor.rgb = mix( mapTexelToLinear( lightDark ).rgb, texelColor.rgb, lit );\n" +
          "}"
      );
  }

  const lightCacheTag = (tag) => (code ? tag + "_light" : tag);

  // Base Outfit and worn outfits: their materials have no other patch.
  function lightPatchRefMaterial(mat) {
    if (!code) return;
    mat.customProgramCacheKey = () => "light_ref";
    mat.onBeforeCompile = (shader) => lightPatchShader(shader, refs);
  }

  function texture(canvas) {
    const tex = new THREE.CanvasTexture(canvas);
    const ref = editModel?.paintTexture;
    tex.flipY = !!ref?.flipY;
    if (ref?.encoding) tex.encoding = ref.encoding;
    return tex;
  }

  // The shadow texture is read like the model's own, and the dither squares follow the view's resolution.
  function lightSyncSampling() {
    uCell.value = state.ps1 || !renderer ? 1 : Math.round(CELL_PX * renderer.getPixelRatio());
    for (const { value } of [uBase, uDark]) applyTextureFilterTo(value, !!(state.nearestFilter || state.ps1));
  }

  async function pixels(b64) {
    const img = new Image();
    img.src = "data:image/png;base64," + b64;
    await img.decode();
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    return { canvas, data: ctx.getImageData(0, 0, canvas.width, canvas.height).data };
  }

  function totals(data) {
    const sum = [0, 0, 0];
    for (let i = 0; i < data.length; i += 4) for (let c = 0; c < 3; c++) sum[c] += data[i + c];
    return sum;
  }

  // What texture.lighting answers. `current` says whether it is still the newest answer once its pictures are read.
  async function setLightData({ code: text, darken, shadow }, current = () => true) {
    const [light, dark] = shadow ? await Promise.all([pixels(shadow.light_b64), pixels(shadow.dark_b64)]) : [];
    if (!current()) return;
    for (const uniform of [uBase, uDark]) {
      if (uniform.value) uniform.value.dispose();
      uniform.value = null;
    }
    uHasDark.value = shadow ? 1 : 0;
    refs.uLightRatio.value.fromArray(darken);
    uRatio.value.fromArray(darken);
    if (shadow) {
      uBase.value = texture(light.canvas);
      uDark.value = texture(dark.canvas);
      const lit = totals(light.data);
      uRatio.value.fromArray(totals(dark.data).map((sum, c) => sum / Math.max(1, lit[c])));
    }
    code = text;
    applyMaterialState();
  }

  // "dither" | "cel" | "soft" | "" (off). Draws while the view is Unlit.
  function setLight(mode) {
    state.light = Object.hasOwn(MODES, mode) ? mode : "";
    uMode.value = state.light ? MODES[state.light] : -1;
    applyMaterialState();
    return state.light;
  }

  // Runs `draw` with the light off: pictures taken of the model show its texture as it is.
  function lightWithout(draw) {
    const mode = uMode.value;
    uMode.value = -1;
    try {
      return draw();
    } finally {
      uMode.value = mode;
    }
  }

  // The light's direction as the camera sees it: x right, y up, z towards the viewer.
  function getLightInView() {
    return camera ? uDir.value.clone().transformDirection(camera.matrixWorldInverse) : null;
  }

  function setLightInView(x, y, z) {
    if (camera) uDir.value.set(x, y, z).transformDirection(camera.matrixWorld);
  }
  /* ==== /LIGHT-PREVIEW ==== */

  return {
    lightPatchShader, lightPatchRefMaterial, lightCacheTag, lightWithout, lightSyncSampling,
    setLight, setLightData, getLightInView, setLightInView,
  };
})(); // ==== /CODE-SPLIT ====
