// A test plugin with one page in every slot, each in its own sandboxed frame (tests/e2e/test_plugin_frames.py).

export default definePlugin({
  actions: {
    "probe.echo": {
      title: "Echo",
      http: "POST /echo",
      effect: "read",
      args: { type: "object", properties: { text: { type: "string", default: "" }, size: { type: "integer", default: 0 } } },
      run: async (ctx, args) => ({ echo: args.text, size: args.size }),
    },
    "probe.flip": {
      title: "Flip",
      http: "POST /flip",
      effect: "read",
      args: { type: "object", properties: { data: { format: "binary" }, more: { type: "array", default: [] } } },
      run: async (ctx, args) => {
        const u = new Uint8Array(args.data);
        const back = new Uint8Array(u.length);
        for (let i = 0; i < u.length; i++) back[i] = u[u.length - 1 - i];
        return { n: u.length, back: back.buffer, view: back.subarray(0, 1), more: args.more.map((x) => (x instanceof ArrayBuffer ? x.byteLength : x)) };
      },
    },
    "probe.slow": {
      title: "Slow probe",
      http: "POST /slow",
      effect: "read",
      long: true,
      run: async (ctx, args) => {
        ctx.progress(0.5, "Halfway");
        return { long: true };
      },
    },
    "probe.note": {
      title: "Note",
      http: "POST /note",
      effect: "project",
      undo: "snapshot",
      args: { type: "object", properties: { value: { type: "integer", default: 0 }, outfit_id: { type: "string" } } },
      run: async (ctx, args) => {
        ctx.project.setExt({ note: args.value });
        return { value: args.value };
      },
    },
  },

  steps: {
    "probe.step": { card: "Probe", optional: true, needs: [], mainAction: "probe.echo" },
  },

  screens: {
    probe_view: { label: "Probe view", layout: "gallery", view: "script" },
    probe_bench: { label: "Probe bench", layout: "workbench", view: "script" },
  },

  pages: [
    { id: "probe.0", title: "Probe card", slot: "step.card", step: "probe.step", scripts: ["card.js"], styles: ["probe.css"] },
    { id: "probe.1", title: "Probe body", slot: "step.body", step: "texture", scripts: ["body.js"] },
    { id: "probe.2", title: "Probe", slot: "3d.rail", screen: "3d", tool: "probe.tool", scripts: ["tool.js"] },
    { id: "probe.3", title: "Probe opts", slot: "tool.options", tool: "paint", scripts: ["opts.js"] },
    { id: "probe.4", title: "Probe view", slot: "screen.view", screen: "probe_view", scripts: ["view.js"] },
    { id: "probe.5", title: "Probe bench", slot: "screen.workbench", screen: "probe_bench", kit: "3d", scripts: ["bench.js"] },
    { id: "probe.6", title: "Probe panel", slot: "3d.panel", screen: "3d", scripts: ["panel.js"] },
  ],
});
