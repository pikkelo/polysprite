import { patchVariantMeta } from "./common.js";
import { actionError } from "../shared-2d/common.js";
import { FIXES_FILE, meshUrl, readFirst, rigVariant, variantArgs } from "./rig_files.js";
import { applyWeightArchive, readWeights } from "./weight_archive.js";

const RIG_FIX = { tool: "rig_auto", args: {}, needs_user_ok: false };

function rigged(ctx, variant) {
  const rig = rigVariant(ctx, variant);
  const mesh = readFirst(rig.files, ["rigged_mesh.glb"]);
  if (!mesh) throw actionError("Rig the character first.", "bad_request", { fix: RIG_FIX });
  if (rig.preset === "prop_parts") throw actionError("Weight painting is for character rigs. Props move by their parts.");
  return { ...rig, mesh, fixes: readFirst(rig.files, [FIXES_FILE]) };
}

function fixSummary(fixes, report) {
  if (!fixes) return null;
  const applied = Number.isInteger(report?.applied) && report.applied >= 0 ? report.applied : null;
  if (fixes.error) return { count: 0, status: "error", applied };
  return { count: fixes.count, status: typeof report?.status === "string" ? report.status : fixes.status, applied };
}

function readRows(field, value) {
  const input = value.trim();
  const payload = input.slice(input.indexOf(",") + 1);
  if (!/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(payload)) {
    throw actionError(`Invalid weight rows: ${field} isn't base64.`, "bad_request", { field });
  }
  const raw = atob(payload);
  return Uint8Array.from(raw, ch => ch.charCodeAt(0));
}

function weightRows(args) {
  const vidx = readRows("vidx_b64", args.vidx_b64);
  const joints = readRows("joints_b64", args.joints_b64);
  const weights = readRows("weights_b64", args.weights_b64);
  if (vidx.length % 4 || joints.length % 8 || weights.length % 16) {
    throw actionError("Invalid weight rows: misaligned binary buffers.");
  }
  const count = vidx.length / 4;
  if (!count || joints.length / 8 !== count || weights.length / 16 !== count) throw actionError("No weight rows to save.");
  const indices = new DataView(vidx.buffer);
  const values = new DataView(weights.buffer);
  for (let i = 0; i < count; i++) {
    if (indices.getInt32(i * 4, true) < 0) throw actionError("Weight rows out of range.");
  }
  for (let i = 0; i < weights.length; i += 4) {
    if (!Number.isFinite(values.getFloat32(i, true))) throw actionError("Weight rows out of range.");
  }
  if (!args.bones.length) {
    throw actionError("bones: name the bones the joint indices refer to.", "bad_request", { field: "bones" });
  }
  return { vidx, joints, weights };
}

function written(ctx, rig, result, extra) {
  rig.files.writeBlob(FIXES_FILE, result.fixes);
  rig.files.writeBlob("rigged_mesh.glb", result.blob);
  if (rig.meta.rig_info) patchVariantMeta(ctx, rig.id, { rig_info: { ...rig.info, weight_fixes: result.report } });
  return { variant: rig.id, active_kind: "rigged", weight_fixes: result.report, mesh_url: meshUrl(rig.id), ...extra };
}

function reapply(ctx, rig) {
  if (!rig.fixes) throw actionError("This outfit has no saved weight fixes.");
  const plan = ctx.kernels.geometry_relocate_weight_rows({ mesh: rig.mesh, fixes: rig.fixes });
  const result = applyWeightArchive(ctx, rig.mesh, plan);
  return written(ctx, rig, result, { transferred_from: result.before });
}

export function buildWeightActions(rebake) {
  const read = { effect: "read", group: "rig", kinds: ["character"] };
  const edit = { effect: "project", undo: "snapshot", group: "rig", kinds: ["character"] };
  const string = { type: "string" };
  return {
    "rig.weights.get": {
      doc: "Read bones, vertex count and the status of saved skin weight fixes.",
      ...read, title: "Skin weights: bones and fixes", http: "GET /mesh/weights", args: variantArgs(),
      run(ctx, args) {
        const rig = rigged(ctx, args.variant);
        const { bones, vertex_count, fixes } = readWeights(ctx, rig.mesh, rig.fixes);
        return { variant: rig.id, bones, vertex_count, weight_fixes: fixSummary(fixes, rig.info.weight_fixes) };
      },
    },
    "rig.weights.save": {
      doc: "Commit the sparse skin weight rows painted in the viewport.",
      ...edit, title: "Save painted skin weights", http: "POST /mesh/weights/save",
      args: variantArgs({
        vertex_count: { type: "integer", minimum: 0 }, bones: { type: "array", items: string },
        vidx_b64: string, joints_b64: string, weights_b64: string,
      }, ["vertex_count", "bones", "vidx_b64", "joints_b64", "weights_b64"]),
      run(ctx, args) {
        const rig = rigged(ctx, args.variant);
        const plan = ctx.kernels.geometry_prepare_weight_rows({
          mesh: rig.mesh, fixes: rig.fixes, vertex_count: args.vertex_count, bones: args.bones, ...weightRows(args),
        });
        const result = applyWeightArchive(ctx, rig.mesh, plan);
        return written(ctx, rig, result, { carried: result.carried });
      },
    },
    "rig.weights.edit": {
      doc: "Smooth weights or assign the vertices in a region to a bone.",
      ...edit, title: "Smooth or assign skin weights", http: "POST /mesh/weights/edit",
      args: variantArgs({
        op: { type: "string", enum: ["smooth", "assign"] }, bone: string,
        center: { type: "array", minItems: 3, maxItems: 3, items: { type: "number" } },
        radius: { type: "number" }, whole_parts: { type: "boolean" },
        iterations: { type: "integer", minimum: 1, maximum: 20 }, strength: { type: "number", minimum: 0.05, maximum: 1 },
      }),
      run(ctx, args) {
        const { op = "smooth", bone = null, center = null, radius = null,
          whole_parts = false, iterations = 4, strength = 0.5 } = args;
        if ((center == null) !== (radius == null)) {
          throw actionError("A region needs both center [x, y, z] and radius.", "bad_request",
            { field: center == null ? "center" : "radius" });
        }
        if (center && !center.every(Number.isFinite)) throw actionError("center: three finite numbers.", "bad_request", { field: "center" });
        if (radius != null && !(radius > 0 && Number.isFinite(radius))) throw actionError("radius must be greater than 0.", "bad_request", { field: "radius" });
        const hasBone = Boolean(bone?.trim());
        if (op === "smooth" && !hasBone && !center) throw actionError("smooth needs a bone, a region or both.");
        if (op === "assign" && !(hasBone && center)) throw actionError("assign needs a bone and a region (center, radius).");
        const rig = rigged(ctx, args.variant);
        const plan = ctx.kernels.geometry_edit_weight_rows({
          mesh: rig.mesh, fixes: rig.fixes, op, bone, center, radius, whole_parts, iterations, strength,
        });
        const result = applyWeightArchive(ctx, rig.mesh, plan);
        if (!result.blob) return { variant: rig.id, changed_vertices: 0, weight_fixes: rig.info.weight_fixes ?? null };
        return written(ctx, rig, result, { carried: result.carried, changed_vertices: result.changed });
      },
    },
    "rig.weights.reapply": {
      doc: "Remap saved weight fixes by position and apply them to the rebuilt mesh.",
      ...edit, title: "Re-apply the weight fixes", http: "POST /mesh/weights/reapply", args: variantArgs(),
      run: (ctx, args) => reapply(ctx, rigged(ctx, args.variant)),
    },
    "rig.weights.resolve": {
      doc: "Reapply or discard stale fixes before saving fresh painted rows.",
      ...edit, title: "Resolve old weight fixes", http: "POST /mesh/weights/resolve",
      args: variantArgs({ resolution: { type: "string", enum: ["reapply", "discard"] } }, ["resolution"]),
      run(ctx, args) {
        const rig = rigged(ctx, args.variant);
        if (!rig.fixes) throw actionError("There are no old weight fixes to resolve.");
        const { fixes } = readWeights(ctx, rig.mesh, rig.fixes);
        if (fixes.error) throw actionError(fixes.error);
        if (fixes.status !== "stale") throw actionError("The saved weight fixes already match this mesh.", "conflict", { status: 409 });
        if (args.resolution === "reapply") return reapply(ctx, rig);
        rig.files.remove(FIXES_FILE);
        patchVariantMeta(ctx, rig.id, { rig_info: { ...rig.info, weight_fixes: null } });
        return { variant: rig.id, weight_fixes: null };
      },
    },
    "rig.weights.clear": {
      doc: "Discard the saved fixes and rebuild the rig with its automatic weights.",
      ...edit, undo: "clear", title: "Discard the weight fixes", http: "POST /mesh/weights/clear", args: variantArgs(),
      asksFirst(ctx, args) {
        const rig = rigged(ctx, args.variant);
        return rig.fixes ? `discard the skin weight fixes of ${rig.meta.name || rig.id} and re-rig it` : null;
      },
      async run(ctx, args) {
        const rig = rigged(ctx, args.variant);
        const result = await rebake(ctx, rig.id, { includeAnims: rig.bakesAnims, selectedClips: rig.clips, keepFixes: false });
        if (rig.fixes) rig.files.remove(FIXES_FILE);
        return { ...result, active_kind: "rigged" };
      },
    },
  };
}
