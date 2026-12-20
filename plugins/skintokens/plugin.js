// Headless SkinTokens capability plugin: owns SkinTokens weights and wraps /rig/generate.

const blobSchema = { type: "object", properties: { $blob: { type: "string" } }, required: ["$blob"] };
const nullableBlob = { anyOf: [blobSchema, { type: "null" }] };

function actionError(message, code = "bad_request", extra = null) {
  const opts = typeof code === "object" && code !== null ? code : { code, ...(extra || {}) };
  return new ActionError(message, opts);
}

function isBlobHandle(v) {
  return v !== null && typeof v === "object" && typeof v.$blob === "string" && v.$blob.length > 0;
}

function outBlob(resp, key) {
  const outs = resp && typeof resp === "object" ? resp.$out_blobs : null;
  const v = outs && typeof outs === "object" ? outs[key] : null;
  return isBlobHandle(v) ? v : null;
}

async function runRig(ctx, args) {
  const model = ctx.me.modelPath("skintokens");
  if (!model.installed) {
    throw actionError("Model not found: skintokens", "unavailable", { field: "models" });
  }
  const beams = Number.isInteger(args.beam_width) ? args.beam_width : (Number.isInteger(args.beams) ? args.beams : 1);
  const response = await ctx.gpu.call("/rig/generate", {
    model_dir: model.token,
    mesh_path: { $blob_file: args.mesh, ext: ".glb" },
    out_path: { $out_file: ".glb" },
    skeleton_path: isBlobHandle(args.skeleton) ? { $blob_file: args.skeleton, ext: ".glb" } : null,
    humanoid: args.humanoid !== false,
    beams: Math.max(1, beams),
  });
  if (ctx.cancelled() || response.interrupted) {
    throw actionError("Rigging stopped.", "cancelled", { status: 409 });
  }
  const raw = outBlob(response, "out_path");
  if (!raw) throw actionError("Rigging did not return a model.", "internal");
  return { mesh: raw, interrupted: false };
}

export const pluginDefinition = {
  actions: {
    "skintokens.models": {
      title: "Check SkinTokens models",
      doc: "Report installation status and model token for SkinTokens auto-rigging.",
      effect: "read",
      agent: false,
      pluginPerm: "gpu",
      args: { type: "object", additionalProperties: false, properties: {} },
      run(ctx) {
        const model = ctx.me.modelPath("skintokens");
        return { skintokens: { installed: Boolean(model.installed), token: model.token } };
      },
    },

    "skintokens.rig": {
      title: "Auto-rig a 3D mesh with SkinTokens",
      doc: "Predict skeleton joints and skin weights on a GLB mesh via /rig/generate (humanoid or free skeleton).",
      effect: "read",
      agent: false,
      gpu: true,
      long: true,
      pluginPerm: "gpu",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["mesh"],
        properties: {
          mesh: blobSchema,
          skeleton: nullableBlob,
          humanoid: { type: "boolean" },
          beam_width: { type: "integer", minimum: 1, maximum: 8 },
          beams: { type: "integer", minimum: 1, maximum: 8 },
        },
      },
      run: runRig,
    },
  },
};

if (typeof definePlugin === "function") {
  definePlugin(pluginDefinition);
}

export default pluginDefinition;
