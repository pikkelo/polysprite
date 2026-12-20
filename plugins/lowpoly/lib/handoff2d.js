import { data2d } from "../shared-2d/defaults_2d.js";
import { actionError, isBlobHandle, toBytes } from "../shared-2d/common.js";
import { png } from "../shared-2d/images_2d.js";
import { createOutfit, saveTpose, updateVariant } from "./outfits2d.js";
import { state2d } from "./state_2d.js";

function checkedBlob(ctx, value, field, image = true) {
  if (!isBlobHandle(value)) throw actionError(field + ": provide a blob handle.", "bad_request", { field });
  if (!image) {
    const bytes = toBytes(ctx.blobs.read(value));
    if (bytes.length < 12 || String.fromCharCode(...bytes.subarray(0, 4)) !== "glTF") {
      throw actionError(field + ": not a valid binary .glb file.", "bad_request", { field });
    }
    return value;
  }
  try { return png(ctx, value); } catch (_) {
    throw actionError(field + ": couldn't decode image.", "bad_request", { field });
  }
}

async function handoffOutfit(ctx, args) {
  const ids = ctx.project.listVariants(), data = data2d(ctx);
  const name = Array.from(args.name?.trim() || "").slice(0, 120).join("");
  let id = args.variant?.trim() || ids.find(vid => data.variants?.[vid]?.name?.trim().toLowerCase() === name.toLowerCase());
  if (!ids.includes(id)) id = name ? createOutfit(ctx, { ...args, name }) : ids[0] || "default";
  const patch = {};
  if (name) patch.name = name;
  if (args.outfit_prompt != null) patch.outfit_prompt = args.outfit_prompt.trim();
  if (args.outfit_negative != null) patch.outfit_negative = args.outfit_negative.trim();
  if (Object.keys(patch).length) updateVariant(ctx, id, patch);
  if (args.tpose_image != null) {
    await saveTpose(ctx, id, checkedBlob(ctx, args.tpose_image, "tpose_image"));
  }
  if (args.mesh_glb != null) {
    const blob = checkedBlob(ctx, args.mesh_glb, "mesh_glb", false);
    await ctx.artifacts.write("uv_mesh", { files: { "lowpoly/uv_mesh.glb": blob } }, { variant: id });
  }
  if (args.select !== false) ctx.project.setActiveVariant(id);
  return state2d(ctx);
}

const string = { type: "string" }, bool = { type: "boolean" };
const blob = { type: "object", properties: { $blob: string }, required: ["$blob"] };

export const HANDOFF_ACTIONS = {
  "handoff.outfit": {
    title: "Set the outfit",
    doc: "Create or update an outfit variant with an optional T-pose image or mesh.",
    effect: "project",
    undo: "snapshot",
    group: "handoff",
    pluginPerm: "projects",
    args: {
      type: "object",
      properties: {
        variant: string, name: string, outfit_prompt: string, outfit_negative: string,
        tpose_image: blob, mesh_glb: blob, select: bool,
      },
      additionalProperties: false,
    },
    run: handoffOutfit,
  },
};
