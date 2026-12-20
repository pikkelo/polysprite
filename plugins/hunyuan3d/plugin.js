// Headless Hunyuan3D capability plugin: owns Hunyuan3D shape and paint models,
// wrapping /hy3d/generate, /hy3d/remesh, and /paint/hunyuan.

const PREVIEW_TAE = "preview_tae.safetensors";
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

function randomSeed() {
  return Math.floor(Math.random() * 0x7fffffff);
}

function workerPolicy(ctx) {
  const info = ctx.gpu.vram();
  const pol = info && typeof info === "object" ? info.policy : null;
  return pol && typeof pol === "object" ? pol : {};
}

function pngFile(blob) {
  return { $blob_file: blob, ext: ".png" };
}

async function runShape(ctx, args) {
  const model = ctx.me.modelPath("hy3d_shape");
  if (!model.installed) {
    throw actionError("Model not found: hy3d_shape", "unavailable", { status: 400 });
  }
  const keepLoaded = args.keep_loaded !== undefined ? Boolean(args.keep_loaded) : !workerPolicy(ctx).low_vram;

  if (args.mode === "remesh" || isBlobHandle(args.latents)) {
    if (!isBlobHandle(args.latents)) {
      throw actionError("hunyuan3d.shape remesh requires a latents blob.", "bad_request", { field: "latents" });
    }
    const resp = await ctx.gpu.call("/hy3d/remesh", {
      model_dir: model.token,
      latent_bin: { $blob_file: args.latents, ext: ".bin" },
      out_glb: { $out_file: ".glb" },
      octree: args.octree ?? 256,
      cuts_raw: args.cuts_raw ?? [],
      keep_loaded: keepLoaded,
    });
    if (resp.interrupted === true || ctx.cancelled()) {
      return { mesh: null, carved: 0, interrupted: true };
    }
    const mesh = outBlob(resp, "out_glb");
    if (!mesh) throw actionError("The cut didn't return a mesh.", "gpu_error");
    return { mesh, carved: resp.carved ?? resp.carved_voxels, interrupted: false };
  }

  if (!isBlobHandle(args.image)) {
    throw actionError("hunyuan3d.shape generate requires an image blob.", "bad_request", { field: "image" });
  }
  const seed = Number.isInteger(args.seed) && args.seed >= 0 ? args.seed : randomSeed();
  const resp = await ctx.gpu.call("/hy3d/generate", {
    model_dir: model.token,
    image_path: pngFile(args.image),
    out_glb: { $out_file: ".glb" },
    out_latent_bin: { $out_file: ".bin" },
    octree: args.octree ?? 256,
    steps: Math.max(1, args.steps ?? 5),
    seed,
    keep_loaded: keepLoaded,
  });
  if (resp.interrupted === true || ctx.cancelled()) {
    return { mesh: null, latents: null, seed, interrupted: true };
  }
  const mesh = outBlob(resp, "out_glb");
  if (!mesh) throw actionError("The 3D shape model didn't return a mesh.", "gpu_error", { status: 502 });
  return { mesh, latents: outBlob(resp, "out_latent_bin"), seed, interrupted: false };
}

async function runPaint(ctx, args) {
  const model = ctx.me.modelPath("hy3d_paint");
  if (!model.installed) {
    throw actionError("Model not found: hy3d_paint");
  }
  if (!isBlobHandle(args.ref_image)) {
    throw actionError("hunyuan3d.paint requires ref_image.", "bad_request", { field: "ref_image" });
  }
  const normals = Array.isArray(args.normal_images) ? args.normal_images : [];
  const positions = Array.isArray(args.position_images) ? args.position_images : [];
  const count = Math.min(normals.length, positions.length);
  if (!count) throw actionError("hunyuan3d.paint requires normal_images and position_images.", "bad_request");

  const seed = Number.isInteger(args.seed) && args.seed >= 0 ? args.seed : 42;
  const lowVram = args.low_vram !== undefined ? Boolean(args.low_vram) : Boolean(workerPolicy(ctx).low_vram);
  const body = {
    model_dir: model.token,
    res: args.res ?? 1024,
    steps: Math.max(1, args.steps ?? 8),
    guidance_scale: args.guidance_scale ?? 1.0,
    seed,
    low_vram: lowVram,
    preview_tae_path: ctx.me.modelHas("hy3d_paint", PREVIEW_TAE) ? `${model.token}/${PREVIEW_TAE}` : "",
    ref_image_path: pngFile(args.ref_image),
    normal_paths: normals.slice(0, count).map(pngFile),
    position_paths: positions.slice(0, count).map(pngFile),
    camera_info_gen: args.camera_info,
    out_paths: Array.from({ length: count }, (_, i) => ({ $out_file: { ext: ".png", key: `view_${i}` } })),
  };
  const resp = await ctx.gpu.call("/paint/hunyuan", body);
  if (resp.interrupted === true || ctx.cancelled()) return { views: [], interrupted: true, seed };
  const views = Array.from({ length: count }, (_, i) => outBlob(resp, `view_${i}`));
  if (views.some((v) => !v)) throw actionError("The painter didn't return every view.", "internal_error");
  return { views, interrupted: false, seed };
}

export const pluginDefinition = {
  actions: {
    "hunyuan3d.models": {
      title: "Check Hunyuan3D models",
      doc: "Report installation status and model tokens for Hunyuan3D shape and paint models.",
      effect: "read",
      agent: false,
      pluginPerm: "gpu",
      args: { type: "object", additionalProperties: false, properties: {} },
      run(ctx) {
        const shape = ctx.me.modelPath("hy3d_shape");
        const paint = ctx.me.modelPath("hy3d_paint");
        const hasPreviewTae = ctx.me.modelHas("hy3d_paint", PREVIEW_TAE);
        return {
          hy3d_shape: { installed: Boolean(shape.installed), token: shape.token },
          hy3d_paint: {
            installed: Boolean(paint.installed),
            token: paint.token,
            has_preview_tae: Boolean(hasPreviewTae),
            preview_tae_path: hasPreviewTae ? `${paint.token}/${PREVIEW_TAE}` : "",
          },
        };
      },
    },

    "hunyuan3d.shape": {
      title: "Generate or remesh a 3D shape with Hunyuan3D",
      doc: "Generate a high-poly 3D GLB mesh and latent archive from an image (/hy3d/generate), or carve/remesh saved latents (/hy3d/remesh).",
      effect: "read",
      agent: false,
      gpu: true,
      long: true,
      pluginPerm: "gpu",
      args: {
        type: "object",
        additionalProperties: false,
        properties: {
          mode: { enum: ["generate", "remesh"] },
          image: nullableBlob,
          latents: nullableBlob,
          octree: { type: "integer", minimum: 64 },
          steps: { type: "integer", minimum: 1 },
          seed: { type: "integer" },
          cuts_raw: { type: "array" },
          keep_loaded: { type: "boolean" },
        },
      },
      run: runShape,
    },

    "hunyuan3d.paint": {
      title: "Paint multi-view textures with Hunyuan3D",
      doc: "Run Hunyuan3D-2 Paint Turbo (/paint/hunyuan) from a reference image and rendered normal/position views.",
      effect: "read",
      agent: false,
      gpu: true,
      long: true,
      pluginPerm: "gpu",
      args: {
        type: "object",
        additionalProperties: false,
        required: ["ref_image", "normal_images", "position_images", "camera_info"],
        properties: {
          ref_image: blobSchema,
          normal_images: { type: "array", items: blobSchema },
          position_images: { type: "array", items: blobSchema },
          camera_info: { type: "array" },
          res: { type: "integer", minimum: 256, maximum: 1024 },
          steps: { type: "integer", minimum: 1 },
          guidance_scale: { type: "number" },
          seed: { type: "integer" },
          low_vram: { type: "boolean" },
        },
      },
      run: runPaint,
    },
  },
};

if (typeof definePlugin === "function") {
  definePlugin(pluginDefinition);
}

export default pluginDefinition;
