// Runs once inside the sandboxed 3D frame; tests/e2e/cef_frame_check.py reads window.fcResult.
export function mount(mountRoot, ps) {
  const here = import.meta.url;
  const box = document.createElement("div");
  const text = document.createElement("p");
  text.className = "fc-text";
  text.textContent = "Frame check 0123";
  const img = document.createElement("img");
  img.width = 4;
  img.height = 4;
  const canvas = document.createElement("canvas");
  canvas.width = 8;
  canvas.height = 8;
  box.append(text, img, canvas);
  const handle = ps.mount("step.card", box);

  const loaded = new Promise((resolve) => {
    img.onload = () => resolve(img.naturalWidth);
    img.onerror = () => resolve(0);
  });
  img.src = new URL("dot.png", here).href;

  function webgl() {
    const gl = canvas.getContext("webgl");
    if (!gl) return { ok: false, why: "no webgl context" };
    gl.clearColor(0, 1, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const px = new Uint8Array(4);
    gl.readPixels(0, 1 - 1, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    const renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    const lose = gl.getExtension("WEBGL_lose_context");
    if (lose) lose.loseContext();
    return { ok: px[1] === 255 && px[0] === 0, pixel: Array.from(px), renderer: String(renderer) };
  }

  // Register the extension's @font-face in the host document's FontFaceSet (Shadow DOM @font-face
  // rules don't register on document.fonts in Chromium).
  const fontFace = new FontFace("FrameCheck", `url(${new URL("check.woff2", here).href})`);
  document.fonts.add(fontFace);

  window.fcResult = (async () => {
    const width = await loaded;
    let font = "not loaded";
    try {
      await fontFace.load();
      const faces = await document.fonts.load('16px "FrameCheck"');
      font = faces.length ? "loaded" : "no face";
    } catch (e) {
      font = `error: ${e}`;
    }
    return {
      script: true,
      get style() { return getComputedStyle(text).color === "rgb(1, 2, 3)"; },
      image: width === 4,
      font: font === "loaded" && document.fonts.check('16px "FrameCheck"'),
      fontWords: font,
      webgl: webgl(),
      origin: String(self.origin),
    };
  })();

  return () => {
    document.fonts.delete(fontFace);
    handle?.unmount?.();
  };
}
