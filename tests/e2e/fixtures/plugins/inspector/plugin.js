// A page whose button disables itself, a page that fails to open and a 3D sidebar page (tests/e2e/test_plugin_frames.py).

export default definePlugin({
  actions: {
    "inspector.work": {
      title: "Work",
      http: "POST /work",
      effect: "read",
      run: async () => ({ done: true }),
    },
    "inspector.slow": {
      title: "Slow work",
      http: "POST /slow",
      effect: "read",
      run: async () => {
        for (const end = Date.now() + 1500; Date.now() < end;);
        return { done: true };
      },
    },
  },
  screens: {
    inspector_ok: { label: "Inspector", layout: "workbench", view: "script" },
    inspector_broken: { label: "Broken", layout: "workbench", view: "script" },
  },
  pages: [
    { id: "inspector.0", title: "Inspector", slot: "screen.workbench", screen: "inspector_ok", scripts: ["page.js"] },
    { id: "inspector.1", title: "Broken", slot: "screen.workbench", screen: "inspector_broken", scripts: ["broken.js"] },
    { id: "inspector.2", title: "Side", slot: "3d.sidebar", screen: "3d", scripts: ["side.js"] },
  ],
});
