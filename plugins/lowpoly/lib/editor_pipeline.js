import { paintSourceArg, pipelineSources } from "./pipeline.js";
import { data2d } from "../shared-2d/defaults_2d.js";
import { listConceptsSafe } from "../shared-2d/concept_bridge.js";

export async function editorReadiness(ctx, args) {
    const info = ctx.project.info();
    const state = data2d(ctx);
    const kind = info?.kind || "character";
    const variant = args.variant || (info ? ctx.project.activeVariant() : null) || "default";
    const outfit = state.variants[variant] ?? {};
    const isDefault = variant === "default";
    const isProp = kind === "prop";
    const conceptList = await listConceptsSafe(ctx);
    if (!info) {
      const needRefMsg = conceptList.available ? "needs a concept (Concept tab)" : "upload a reference image or T-pose";
      const steps = [
        { id: "tpose", done: false, lock: needRefMsg, optional: isProp },
        { id: "mesh", done: false, lock: needRefMsg },
        { id: "texture", done: false, lock: "needs a 3D mesh" },
        { id: "rig", done: false, lock: "needs a 3D mesh", optional: isProp },
        { id: "export", done: false, lock: "needs a 3D mesh" },
      ];
      return {
        kind, steps,
        context: { variant, has_tpose: false, is_default: isDefault, has_mesh: false, outfit_name: outfit.name || variant, needs_refine: false, has_reference: false, concept_available: conceptList.available },
      };
    }
    const files = ctx.variantData(variant);
    const tpose = files.exists("tpose.png");
    const textured = files.exists("textured_mesh.glb");
    const lowpoly = textured || files.exists("uv_mesh.glb") || files.exists("base_mesh.glb");
    const rig = files.exists("rigged_mesh.glb");
    const mesh = lowpoly || rig || files.exists("hp_mesh.glb");
    const name = outfit.name || variant;
    const { reference, tposeLock, sourceLock, paintLock, paintSource } = pipelineSources(ctx, args, {
      prop: isProp, isDefault, name, outfit, conceptList, tpose,
    });
    const steps = [
      { id: "tpose", done: tpose, lock: tposeLock, optional: isProp },
      { id: "mesh", done: mesh, lock: sourceLock(args.mesh_source || state.mesh_source || "auto") },
      { id: "texture", done: textured, lock: lowpoly ? paintLock : "needs a 3D mesh" },
      { id: "rig", done: rig, lock: lowpoly ? "" : "needs a 3D mesh", optional: isProp },
      { id: "export", done: false, lock: mesh ? "" : "needs a 3D mesh" },
    ];
    return {
      kind, steps,
      context: { variant, paint_source: paintSource, has_tpose: tpose, is_default: isDefault, has_mesh: mesh, outfit_name: name, needs_refine: false, has_reference: reference, concept_available: conceptList.available },
    };
}

export const editorPipeline = {
  http: "GET /editor/steps", title: "Read the 3D steps",
  doc: "Read readiness and progression for the selected image sources.", group: "project", effect: "read", agent: false,
  args: { type: "object", additionalProperties: false, properties: {
    mesh_source: { enum: ["auto", "tpose", "concept"] }, paint_source: paintSourceArg,
  } },
  async run(ctx, args) {
    const { kind, steps, context } = await editorReadiness(ctx, args);
    const extensions = await ctx.call("kernel.steps.extensions", { ...args, variant: context.variant });
    const builtIn = new Set([...steps.map(step => step.id), "concept"]);
    for (const step of extensions) {
      if (builtIn.has(step.id)) continue;
      const before = steps.findIndex(row => row.id === step.before);
      const after = steps.findIndex(row => row.id === step.after);
      let at = before >= 0 ? before : steps.findIndex(row => row.id === "export");
      if (before < 0 && after >= 0) {
        at = after + 1;
        while (steps[at]?.after === step.after) at++;
      }
      steps.splice(at, 0, step);
    }
    steps.forEach((step, i) => {
      step.settled = Boolean(step.done || step.optional || steps.slice(i + 1).some(later => later.done));
    });
    let next = steps.find(step => !step.settled)?.id || "export";
    if (context.concept_available && ((next === "tpose" && context.is_default && !context.has_reference)
      || (kind === "prop" && !context.has_reference && !context.has_mesh))) next = "concept";
    return { kind, next, steps, context };
  },
};
