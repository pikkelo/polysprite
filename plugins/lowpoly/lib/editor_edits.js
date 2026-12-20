const object = { type: "object" };
const rows = { type: "array" };

export const editorEdits = {
  http: "POST /editor/edits",
  title: "Apply 3D edits",
  doc: "Apply the pending edits for one variant in the project history.", group: "mesh", agent: false, effect: "project", undo: "snapshot",
  pluginPerm: "projects",
  args: { type: "object", additionalProperties: false, required: ["variant"], properties: {
    variant: { type: "string" }, weights: object, surface: object, joints: object,
    pivots: rows, detail: rows, texel: rows, cuts: rows,
    max_faces: { type: "integer" }, tex_cfg: object,
  } },
  async run(ctx, args) {
    const { variant, weights, surface, joints, pivots, detail, texel, cuts, max_faces, tex_cfg } = args;
    if (weights) await ctx.call("rig.weights.save", { variant, ...weights });
    if (surface) await ctx.call("mesh.save_edits", { variant, ...surface });
    if (joints) await ctx.call("rig.joints.apply", { variant, ...joints });
    if (pivots) await ctx.call("prop.parts_edit", { variant, parts: pivots, bake: false });
    if (detail) await ctx.call("texture.set_detail_stamps", { variant, stamps: detail });
    if (texel) await ctx.call("texture.set_texel_stamps", { variant, stamps: texel });
    const rebuild = cuts ? await ctx.call("mesh.knife.set", { variant, cuts, max_faces })
      : detail ? await ctx.call("mesh.redecimate", { variant, max_faces }) : null;
    if (rebuild?.partial) return rebuild;
    if (texel) await ctx.call("texture.apply_density", { variant });
    if (tex_cfg) await ctx.call("texture.set_cfg", { variant, tex_cfg });
    return { variant };
  },
};
