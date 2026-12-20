// An action that prints and a page that throws at mount (tests/e2e/test_plugin_frames.py).

export default definePlugin({
  actions: {
    "thrower.say": {
      title: "Say",
      http: "POST /say",
      effect: "read",
      run: async () => {
        console.log("said hello");
        return { ok: true };
      },
    },
  },
  screens: {
    thrower_view: { label: "Thrower", layout: "gallery", view: "script" },
  },
  pages: [
    { id: "thrower.0", title: "Thrower", slot: "screen.view", screen: "thrower_view", scripts: ["page.js"] },
  ],
});
