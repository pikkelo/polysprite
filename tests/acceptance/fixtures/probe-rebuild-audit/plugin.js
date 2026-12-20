const JOURNAL = "texture-post.json";

export default definePlugin({
  hooks: [{
    stage: "texture.post",
    run(ctx, value) {
      const files = ctx.me.data;
      const current = files.exists(JOURNAL) ? files.readJson(JOURNAL) : [];
      files.writeJson(JOURNAL, [...current, { variant: value.variant, tex_size: value.tex_cfg.tex_size }]);
      if (files.exists("fail-texture-post.txt")) {
        throw new Error("post failed");
      }
      return value;
    },
  }],
  routes: {
    "GET /texture-post": {
      effect: "read",
      run(ctx) {
        const files = ctx.me.data;
        return { calls: files.exists(JOURNAL) ? files.readJson(JOURNAL) : [] };
      },
    },
  },
});
