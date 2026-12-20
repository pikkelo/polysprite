function setFaces(ctx, value) {
  patchVariant(ctx, { max_faces: value });
}

function patchVariant(ctx, patch) {
  const vid = ctx.project.activeVariant();
  const variants = ctx.project.data().variants;
  ctx.project.setData({ variants: { ...variants, [vid]: { ...variants?.[vid], ...patch } } });
}

function action(path, undo, run, properties = {}) {
  return {
    title: path[1].toUpperCase() + path.slice(2),
    http: "POST " + path,
    effect: "project",
    undo,
    args: { type: "object", properties },
    run,
  };
}

function recordApplyCall(ctx, name) {
  const journal = "apply-calls.json";
  const calls = ctx.me.data.exists(journal) ? ctx.me.data.readJson(journal) : [];
  ctx.me.data.writeJson(journal, [...calls, name]);
}

export default definePlugin({
  actions: {
    "probe_history.surface": action("/surface", "snapshot", ctx => {
      recordApplyCall(ctx, "mesh.save_edits");
      ctx.variantData(ctx.project.activeVariant()).writeText("marker.txt", "changed");
      setFaces(ctx, 777);
      return { ok: true };
    }),
    "probe_history.joints": action("/joints", "snapshot", ctx => {
      recordApplyCall(ctx, "rig.joints.apply");
      return { ok: true };
    }),
    "probe_history.fail_joints": action("/fail-joints", "snapshot", () => {
      throw new ActionError("rig failed", { code: "bad_request" });
    }),
    "probe_history.refine": action("/refine", "snapshot", ctx => {
      setFaces(ctx, 50);
      return { ok: true };
    }),
    "probe_history.paint_fail": action("/paint-fail", "snapshot", ctx => {
      setFaces(ctx, 100);
      ctx.variantData(ctx.project.activeVariant()).writeText("views/painted/view_0.png", "new");
      throw new ActionError("Failed after a write.", { code: "bad_request" });
    }),
    "probe_history.boom": action("/boom", "snapshot", ctx => {
      setFaces(ctx, 50);
      throw new ActionError("boom", { code: "internal" });
    }),
    "probe_history.dropper": action("/dropper", "snapshot", async ctx => {
      setFaces(ctx, 50);
      await ctx.call("probe_history.change", {});
      return { ok: true };
    }),
    "probe_history.texture": action("/texture", "snapshot", ctx => {
      setFaces(ctx, 50);
      throw new ActionError("Stopped.", { code: "cancelled" });
    }),
    "probe_history.texture_cfg": action("/texture-cfg", "snapshot", (ctx, { config }) => {
      patchVariant(ctx, { tex_cfg: config });
      return { ok: true };
    }, { config: { type: "object" } }),
    "probe_history.write_meta": action("/write-meta", "keep", (ctx, { meta }) => {
      ctx.project.setData({ meta });
      return { ok: true };
    }, { meta: { type: "object" } }),
    "probe_history.mark": action("/mark", "snapshot", (ctx, { v, variant }) => {
      recordApplyCall(ctx, { v, variant: variant ?? ctx.project.activeVariant() });
      return { ok: true };
    }, { v: { type: "integer" }, variant: { type: "string" } }),
    "probe_history.modular_edit": action("/modular-edit", "snapshot", (ctx, { operation, refuse }) => {
      if (refuse) throw new ActionError("base mesh missing", { code: "bad_request" });
      recordApplyCall(ctx, operation);
      ctx.variantData(ctx.project.activeVariant()).writeText("marker.txt", operation);
      return { ok: true };
    }, {
      operation: { enum: ["mesh.save_edits", "mesh.clear_body", "mesh.repack_uvs"] },
      positions_b64: { type: "string" }, clearance_m: { type: "number" }, refuse: { type: "boolean" },
    }),
    "probe_history.rewrite_mesh": action("/rewrite-mesh", "snapshot", (ctx, { faces, text }) => {
      ctx.variantData(ctx.project.activeVariant()).writeText("model.txt", text);
      setFaces(ctx, faces);
      return { ok: true };
    }, { faces: { type: "integer" }, text: { type: "string" } }),
    "probe_history.setting": action("/setting", "keep", () => ({ ok: true })),
    "probe_history.change": action("/change", "clear", () => ({ ok: true })),
    "probe_history.hold": {
      ...action("/hold", "keep", ctx => {
        ctx.progress(0.25, "holding project");
        const deadline = Date.now() + 10000;
        while (Date.now() < deadline && !ctx.cancelled()) {
          if (ctx.projectData.exists("release.txt")) return { ok: true };
        }
        return { interrupted: ctx.cancelled() };
      }),
      title: "Generate 3D Mesh",
      long: true,
    },
    "probe_history.hold_apply": action("/hold-apply", "snapshot", ctx => {
      const deadline = Date.now() + 10000;
      ctx.me.data.writeText("apply-entered.txt", "entered");
      while (Date.now() < deadline && !ctx.cancelled()) {
        if (ctx.me.data.exists("apply-release.txt")) return { ok: true };
      }
      throw new ActionError("The test did not release Apply.", { code: "bad_request" });
    }),
    "probe_history.carve": action("/carve", "clear", ctx => {
      ctx.project.setData({ prompt: "new" });
      return { ok: true };
    }),
    "probe_history.partial": action("/partial", "clear", ctx => {
      ctx.project.setData({ prompt: "retained" });
      throw new ActionError("Failed after the first output.", { code: "bad_request" });
    }),
    "probe_history.abort_faces": action("/abort-faces", "clear", ctx => {
      setFaces(ctx, 10);
      throw new ActionError("Failed after a write.", { code: "bad_request" });
    }),
    "probe_history.wrapper": action("/wrapper", "keep", async ctx =>
      await ctx.call("probe_history.partial", {})),
    "probe_history.catch": action("/catch", "keep", async ctx => {
      try {
        await ctx.call("probe_history.partial_faces", {});
      } catch (error) {
        if (!error.message.includes("Partial write")) throw error;
      }
      return { ok: true };
    }),
    "probe_history.partial_faces": action("/partial-faces", "clear", ctx => {
      setFaces(ctx, 321);
      throw new ActionError("Partial write", { code: "bad_request" });
    }),
    "probe_history.stop": action("/stop", "clear", (ctx, { changed }) => {
      if (changed) ctx.project.setData({ prompt: "retained" });
      return { interrupted: true };
    }, { changed: { type: "boolean" } }),
    "probe_history.paint": action("/paint", "snapshot", async ctx => {
      await ctx.call("probe_history.bake", {});
      return { ok: true };
    }),
    "probe_history.bake": action("/bake", "snapshot", ctx => {
      setFaces(ctx, 50);
      return { ok: true };
    }),
  },
  routes: {
    "GET /apply-calls": {
      effect: "read",
      run(ctx) {
        return { calls: ctx.me.data.exists("apply-calls.json") ? ctx.me.data.readJson("apply-calls.json") : [] };
      },
    },
    "POST /raw": {
      effect: "project",
      undo: "keep",
      run(ctx) {
        ctx.project.setData({ raw_seen: true });
        return { ok: true };
      },
    },
    "POST /answer": {
      effect: "project",
      undo: "clear",
      run(ctx, req) {
        if (req.queryParams.changed?.[0] === "1") setFaces(ctx, 321);
        return { status: 409, content_type: "application/json", body: '{"detail":"Partial write"}' };
      },
    },
  },
});
