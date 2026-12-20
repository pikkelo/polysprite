function read(ctx, variant) {
  const files = ctx.variantData(variant ?? ctx.project.activeVariant());
  return files.exists("lod_probe.json") ? files.readJson("lod_probe.json") : {levels: [], picked: null, rig_runs: 0};
}
function store(ctx, variant, value) {
  ctx.variantData(variant ?? ctx.project.activeVariant()).writeJson("lod_probe.json", value);
  return value;
}
function hasMesh(ctx) {
  return ctx.artifacts.evaluate().artifacts.base_mesh?.present === true;
}
definePlugin({
  artifacts: {
    lod: {label: "LOD", dependsOn: ["base_mesh"], scopedToVariant: true, files: ["lod/lod_probe.json"]},
  },
  steps: {
    lod: {
      card: "LOD", produces: ["lod"], needs: ["base_mesh"], after: "rig", before: "export",
      mainAction: "lod.generate", lock(ctx) { return hasMesh(ctx) ? "" : "needs a 3D mesh"; },
    },
  },
  methods: [{
    step: "rig", id: "probe_rigger", label: "Probe rigger",
    run(ctx) {
      const data = read(ctx);
      ++data.rig_runs;
      return {ok: true, rig_runs: store(ctx, null, data).rig_runs};
    },
  }],
  actions: {
    "lod.generate": {
      http: "POST /generate", title: "Generate LOD levels", effect: "project", undo: "snapshot",
      writes: ["lod"], reads: ["base_mesh"],
      run(ctx, {levels = 3}) {
        if (!hasMesh(ctx)) throw new ActionError("LOD needs a 3D mesh first.", {code: "bad_request"});
        const variant = ctx.project.activeVariant();
        const faces = ctx.project.data().variants?.[variant]?.mesh_stats?.faces || 1000;
        const values = Array.from({length: Math.max(1, Math.min(levels, 6))}, (_, i) => Math.max(12, faces >> i));
        return store(ctx, variant, {levels: values, picked: null, rig_runs: read(ctx, variant).rig_runs});
      },
    },
    "lod.get": {
      http: "GET /lod", title: "Read the LOD levels", effect: "read",
      run(ctx) { return read(ctx); },
    },
    "lod.clear": {
      http: "POST /clear", title: "Forget the LOD levels", effect: "project", undo: "keep",
      run(ctx) { return store(ctx, null, {levels: [], picked: null, rig_runs: 0}); },
    },
    "lod.pick": {
      http: "POST /pick", title: "Pick the LOD level to export", effect: "project",
      undo: "snapshot", reads: ["lod"], writes: ["base_mesh"],
      run(ctx, {index, variant}) {
        const active = variant ?? ctx.project.activeVariant();
        if (!ctx.project.listVariants().includes(active)) throw new ActionError("Outfit not found.", {code: "not_found"});
        const data = read(ctx, active);
        if (!data.levels.length) throw new ActionError("Make the LOD levels first.", {code: "bad_request"});
        if (index !== null && (index < 0 || index >= data.levels.length)) {
          throw new ActionError("There are " + data.levels.length + " levels.", {code: "bad_request"});
        }
        return store(ctx, active, {...data, picked: index});
      },
    },
  },
  pages: [{id: "lod", slot: "step.card", step: "lod", scripts: ["ui.js"]}],
});
