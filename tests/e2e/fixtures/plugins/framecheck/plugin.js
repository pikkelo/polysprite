// One step card page that checks, in the real window's browser, what a plugin page relies on: its own
// script, stylesheet, image and font load under the frame's CSP, and WebGL works (tests/e2e/cef_frame_check.py).
export default definePlugin({
  actions: {
    "framecheck.noop": {
      title: "Nothing",
      http: "POST /noop",
      effect: "read",
      args: { type: "object", properties: {} },
      run: async () => ({ ok: true }),
    },
  },
  steps: {
    "framecheck.step": { card: "Frame check", optional: true, needs: [], mainAction: "framecheck.noop" },
  },
  pages: [{ id: "framecheck.0", title: "Frame check", slot: "step.card", step: "framecheck.step", scripts: ["check.js"], styles: ["check.css"] }],
});
