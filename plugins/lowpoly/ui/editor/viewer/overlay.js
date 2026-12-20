// ==== CODE-SPLIT: TEXTURE-OVERLAY (wrapped so its helpers can't collide with app globals) ====
const { overlayPatchShader, overlayAttachModel, setTextureOverlay, getTextureOverlays } = (() => {
  /* ==== TEXTURE-OVERLAY ====
     Pictures drawn over the shown texture inside a UV rect ([u0, v0, u1, v1], glTF UV space, top-left
     origin, the same as TEXCOORD_0), nearest. They live in their own atlas-sized canvas that the material
     shader mixes over the map, so the paint canvas, paint undo, pending edits and saved files never see
     them; paint strokes keep showing under them. Several keys at once, drawn in the order they were
     first set. A model reload clears them all. */
  const entries = new Map(); // key -> { rect, img }
  let gen = 0; // bumped on reload: an image still loading for the old model is dropped
  let canvas = null;
  let ctx = null;
  let tex = null;
  const uOn = { value: 0.0 };
  const uMap = { value: null };

  function cleanRect(rect) {
    if (!Array.isArray(rect) || rect.length < 4) return null;
    const r = rect.slice(0, 4).map(Number);
    if (!r.every(Number.isFinite) || r[2] <= r[0] || r[3] <= r[1]) return null;
    return r;
  }

  function redraw() {
    const m = editModel;
    if (!m || !m.texWidth || !m.texHeight || !entries.size) {
      uOn.value = 0.0;
      return;
    }
    const W = m.texWidth;
    const H = m.texHeight;
    if (!canvas || canvas.width !== W || canvas.height !== H) {
      canvas = document.createElement("canvas");
      canvas.width = W;
      canvas.height = H;
      ctx = canvas.getContext("2d");
      if (tex) tex.dispose();
      tex = null;
    }
    ctx.clearRect(0, 0, W, H);
    ctx.imageSmoothingEnabled = false;
    entries.forEach(({ rect, img }) => {
      if (!img) return;
      const x0 = Math.round(rect[0] * W);
      const y0 = Math.round(rect[1] * H);
      const x1 = Math.round(rect[2] * W);
      const y1 = Math.round(rect[3] * H);
      if (x1 > x0 && y1 > y0) ctx.drawImage(img, x0, y0, x1 - x0, y1 - y0);
    });
    if (!tex) {
      tex = new THREE.CanvasTexture(canvas);
      tex.magFilter = THREE.NearestFilter;
      tex.minFilter = THREE.NearestFilter;
      tex.generateMipmaps = false;
    }
    // the same row order and color space as the paint canvas the map shows
    const ref = m.paintTexture;
    tex.flipY = !!(ref && ref.flipY);
    if (ref && ref.encoding) tex.encoding = ref.encoding;
    tex.needsUpdate = true;
    uMap.value = tex;
    uOn.value = 1.0;
  }

  function loadImage(src) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = src;
    });
  }

  // key -> { rect, src: url | ImageBitmap | canvas | image } or null to remove. Resolves true once drawn.
  async function setTextureOverlay(key, spec) {
    const k = String(key || "");
    if (!k) return false;
    if (!spec) {
      const had = entries.delete(k);
      if (had) redraw();
      return had;
    }
    const rect = cleanRect(spec.rect);
    if (!rect || !spec.src) throw new Error("overlay: { rect: [u0, v0, u1, v1], src } is required");
    const myGen = gen;
    const img = typeof spec.src === "string" ? await loadImage(spec.src) : spec.src;
    if (myGen !== gen) return false; // the model was reloaded meanwhile
    if (!img) return false;
    const cur = entries.get(k);
    if (cur) Object.assign(cur, { rect, img });
    else entries.set(k, { rect, img });
    redraw();
    return true;
  }

  function getTextureOverlays() {
    return Array.from(entries, ([key, e]) => ({ key, rect: e.rect.slice() }));
  }

  // A new model: the overlays belonged to the old one.
  function overlayAttachModel() {
    gen += 1;
    entries.clear();
    uOn.value = 0.0;
  }

  // Mixed over the map's texel before it is decoded, as if drawn into the texture.
  function overlayPatchShader(shader) {
    shader.uniforms.uOverlayOn = uOn;
    shader.uniforms.uOverlayMap = uMap;
    if (shader.fragmentShader.includes("uOverlayMap")) return;
    const chunk = THREE.ShaderChunk.map_fragment || "";
    const at = "texelColor = mapTexelToLinear( texelColor );";
    if (!chunk.includes(at) || !shader.fragmentShader.includes("#include <map_fragment>")) return;
    shader.fragmentShader =
      "uniform float uOverlayOn;\nuniform sampler2D uOverlayMap;\n" +
      shader.fragmentShader.replace(
        "#include <map_fragment>",
        chunk.replace(
          at,
          "if (uOverlayOn > 0.5) {\n" +
            "  vec4 ovTexel = texture2D( uOverlayMap, vUv );\n" +
            "  texelColor.rgb = mix( texelColor.rgb, ovTexel.rgb, ovTexel.a );\n" +
            "}\n" +
            at
        )
      );
  }
  /* ==== /TEXTURE-OVERLAY ==== */

  return { overlayPatchShader, overlayAttachModel, setTextureOverlay, getTextureOverlays };
})(); // ==== /CODE-SPLIT ====
