// The Probe rail tool: its options row, a stamp brush, a surface brush, overlays, the camera (ES module in Shadow DOM).
export function mount(root, ps) {
  const log = [];
  const seg = ps.ui.segmented([{ id: "mark", label: "Mark" }, { id: "erase", label: "Erase" }], { value: "mark", label: "Mode" });
  const row = ps.ui.optionsRow(seg);
  const tool = ps.mount("3d.rail", row, {
    presentation: { group: "texture", icon: "ps-icon-face" },
    onSelect: () => log.push("select"),
    onDeselect: () => log.push("deselect"),
  });

  const api = {
    ps,
    log,
    tool,
    brush: null,
    strokes: [],
    surf: null,
    dabs: [],
    surfStrokes: [],
    views: [],
    stamp() {
      api.strokes = [];
      api.brush = ps.viewer.stampBrush({
        id: "mask",
        label: "Mask",
        color: "#ec4899",
        onStroke: (before, after) => api.strokes.push([before.length, after.length]),
      });
      return api.brush.id;
    },
    surface() {
      api.dabs = [];
      api.surfStrokes = [];
      api.surf = ps.viewer.surfaceBrush({
        id: "surf",
        label: "Surf",
        modes: [{ id: "erase", color: "#ef4444" }, { id: "restore", color: "#22c55e" }],
        modeKeys: { ctrl: { erase: "restore", restore: "erase" } },
        onDab: (d) => api.dabs.push({ mode: d.mode, n: d.texels.length, typed: d.texels instanceof Int32Array }),
        onStroke: (s) => api.surfStrokes.push({ mode: s.mode, n: s.texels.length, dabs: s.dabs }),
      });
      return api.surf.id;
    },
    async overlay(key, color) {
      if (!color) return ps.viewer.overlay(key, null);
      const c = new OffscreenCanvas(8, 8);
      const g = c.getContext("2d");
      g.fillStyle = color;
      g.fillRect(0, 0, 8, 8);
      return ps.viewer.overlay(key, { rect: [0, 0, 0.5, 0.5], src: await createImageBitmap(c) });
    },
  };
  const offViewer = ps.on("viewer", (v) => api.views.push(v));
  root.__probe = api;
  window.__probeTool = api;

  return () => {
    offViewer?.();
    api.brush?.remove?.();
    api.surf?.remove?.();
    tool?.unmount?.();
    if (window.__probeTool === api) window.__probeTool = null;
  };
}
