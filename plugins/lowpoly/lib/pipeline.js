import { getVariantMeta, readProjectData } from "./common.js";
import { listConceptsSafe } from "../shared-2d/concept_bridge.js";
import { knifeState } from "./mesh.js";
import { rigVariant } from "./rig_files.js";

// The production pipeline starts after Concept. UV work is part of preparing the mesh.
const STEPS = [
  { id: "tpose", card: "T-Pose", produces: ["tpose"], needs: [], main_action: "tpose.generate", optional: true },
  { id: "mesh", card: "Mesh", produces: ["mesh"], needs: [], main_action: "generate_mesh" },
  { id: "texture", card: "Texture", produces: ["texture"], needs: ["mesh"], main_action: "texture.paint" },
  { id: "rig", card: "Rig", produces: ["rig"], needs: ["mesh"], main_action: "rig.auto" },
  { id: "export", card: "Export", produces: [], needs: ["mesh"], main_action: "export.save" },
];

export function resolvePaintSource(choice, tpose, reference) {
  if (choice === "concept" && reference) return "concept";
  return tpose ? "tpose" : reference ? "concept" : null;
}

export const paintSourceArg = {
  type: "string", enum: ["tpose", "concept"],
  description: "Paint from tpose (Clean View for props) or concept (including an uploaded reference). Omit to prefer this outfit's T-Pose, then Concept.",
};

export function pipelineSources(ctx, args, { prop, isDefault, name, outfit, conceptList, tpose }) {
  const { available, items, main_id } = conceptList;
  const concept = !!(items.length || main_id);
  const reference = concept || !!(ctx.project.info() && ctx.projectData.exists("custom_ref.png"));
  const needRefMsg = available ? "needs a concept (Concept tab)" : "upload a reference image or T-pose";

  function sourceLock(source) {
    if (source === "tpose" && !tpose) return prop ? "needs a Clean View" : isDefault ? "needs a T-pose" : "needs this outfit's T-pose";
    if (source === "concept" && !concept) return needRefMsg;
    if (prop) return reference || tpose ? "" : needRefMsg;
    if (source === "auto" && !isDefault && !tpose) return `needs ${name}'s T-pose`;
    if (source === "auto" && !tpose && !reference) return available ? "needs a concept or T-pose" : "upload a reference or T-pose";
    return "";
  }

  const paintSource = resolvePaintSource(args.paint_source, tpose, reference);
  let tposeLock = reference ? "" : needRefMsg;
  if (outfit.outfit_kind === "garment") {
    tposeLock = ctx.variantData("default").exists("tpose.png") ? "" : "needs the Default Outfit's T-pose first";
  }
  return { reference, tposeLock, sourceLock, paintSource, paintLock: paintSource ? "" : sourceLock("auto") };
}

async function pipeline(ctx, args) {
  const project = ctx.project.info();
  const kind = project?.kind ?? "character";
  const prop = kind === "prop";
  const variant = project ? ctx.project.activeVariant() || "default" : "default";
  const isDefault = variant === "default";
  const meta = project ? getVariantMeta(ctx, variant) : {};
  const name = meta.name || variant;
  const files = project ? ctx.variantData(variant) : null;
  const conceptList = project ? await listConceptsSafe(ctx) : { available: false, main_id: null, items: [] };
  const tpose = !!files?.exists("tpose.png");
  const texture = !!files?.exists("textured_mesh.glb");
  const rig = !!files?.exists("rigged_mesh.glb");
  const lowpoly = !!(files?.exists("uv_mesh.glb") || files?.exists("base_mesh.glb") || texture);
  const mesh = !!(lowpoly || rig || files?.exists("hp_mesh.glb"));
  const { reference, tposeLock, sourceLock, paintLock } = pipelineSources(ctx, args, {
    prop, isDefault, name, outfit: meta, conceptList, tpose,
  });
  const done = { tpose, mesh, texture, rig, export: false };
  const locks = {
    tpose: tposeLock,
    mesh: sourceLock(args.mesh_source ?? (project ? readProjectData(ctx).mesh_source : null) ?? "auto"),
    texture: lowpoly ? paintLock : "needs a 3D mesh",
    rig: lowpoly ? "" : "needs a 3D mesh",
    export: mesh ? "" : "needs a 3D mesh",
  };
  const steps = STEPS.map((step, index) => {
    const builtin = index < 4;
    return { optional: false, ...step, owner: "core", done: done[step.id], lock: locks[step.id], stale: [],
      methods: builtin ? [{ id: "builtin", label: "Built-in", default: true }] : [], method: builtin ? "builtin" : null,
      settled: done[step.id] || (step.optional === true && (prop || step.id !== "tpose")) ||
        STEPS.slice(index + 1).some(later => done[later.id]) };
  });
  let next = steps.find(step => !step.settled)?.id ?? "export";
  if (conceptList.available && ((next === "tpose" && isDefault && !reference) || (prop && !reference && !mesh))) next = "concept";
  return { kind, version: project?.version ?? 0, next, steps,
    context: { outfit_id: variant, is_default: isDefault, has_mesh: mesh, outfit_name: name, has_tpose: tpose,
      needs_refine: false, has_reference: reference } };
}

const source = { type: ["string", "null"], enum: ["auto", "tpose", "concept", null] };
export const pipelineAction = {
  http: "GET /pipeline", title: "Pipeline steps", group: "agent", effect: "read",
  doc: "List the ordered pipeline steps, what each needs, and the next task. Preview mesh and paint source choices without saving them.",
  args: { type: "object", properties: {
    mesh_source: { ...source, description: "Reference image for building the mesh." },
    paint_source: paintSourceArg,
    paint_backend: { type: ["string", "null"], description: "Texture painter to check." },
  } },
  result: { type: "object", properties: {
    kind: { type: "string" }, next: { type: "string" }, steps: { type: "array", items: { type: "object" } },
  } },
  run: pipeline,
};

export const agentProjectSummary = {
  title: "Summarize the active model", doc: "Report current model edits, selected clips and workflow readiness.",
  effect: "read", agent: false, pluginPerm: "agent", kinds: ["character", "prop"],
  async run(ctx) {
    const project = ctx.project.info();
    if (!project) return {};
    const variant = rigVariant(ctx, project.active_variant);
    const knifeCuts = Math.max(0, knifeState(ctx, variant.files).knife_applied);
    const mesh = { knife_cuts: knifeCuts };
    const steps = Object.fromEntries((await pipeline(ctx, {})).steps.map(row => [row.id, row]));
    steps.cuts = { done: knifeCuts > 0 };
    if (knifeCuts > 0 && project.kind === "character") steps.cuts.note = `Mesh carved with ${knifeCuts} cuts.`;
    if (project.kind === "character") mesh.selected_clips = variant.clips;
    return { mesh, steps };
  },
};
