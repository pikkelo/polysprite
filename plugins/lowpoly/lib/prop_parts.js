import { suggestPartNames } from "./part_names.js";
import { patchVariantMeta, readProjectData } from "./common.js";
import { actionError } from "../shared-2d/common.js";
import { knifeArchiveState } from "./knife_archive.js";
import { AXES, MODES, PROP_CLIPS, ROLES, availableClips, choices, encodePartsDocument, partsPayload, readPartsDocument,
  setPartsRoot, updatePartsDocument } from "./parts_metadata.js";
import { renderPartsText } from "./parts_text.js";
import { exportClips, renameClipJoints } from "./rig_clips.js";
import { LOW_POLY_FILES, meshUrl, partsContext, propVariant, readFirst, restoreClips, variantArgs } from "./rig_files.js";

export { MODES, PROP_CLIPS, ROLES };
const NO_MESH = "Make the 3D mesh first, then find parts.";
const MESH_FIX = { tool: "generate_mesh", args: {}, needs_user_ok: true };
const GET_FIX = { tool: "prop_parts_get", args: {}, needs_user_ok: false };
const CARVE_NOTE = "This mesh can't be carved: it was imported (or made before the Cut tool existed), so there is "
  + "no shape-model data to cut. Make the mesh with Generate (2 Mesh) to use cuts.";

export function propSource(files) {
  const file = ["textured_mesh.glb", ...LOW_POLY_FILES].find(name => files.exists(name));
  return file ? { file, blob: files.readBlob(file) } : null;
}

export function loadParts(ctx, files) {
  const data = readFirst(files, ["parts.json"]);
  return readPartsDocument(ctx, data);
}

export function saveParts(ctx, files, doc) {
  files.writeBlob("parts.json", encodePartsDocument(ctx, doc));
}

function oneOf(value, values, label, field) {
  if (!values.includes(value)) throw actionError(
    `Unknown ${label} '${value}'. It is one of ${values.join(", ")}.`, "bad_request", { field });
}

function reconcileParts(ctx, params, saved) {
  if (!saved) return ctx.kernels.mesh_parts_detect({ ...params, prev: null, guess_roles: null });
  return ctx.kernels.mesh_parts_reconcile({ ...params, doc: saved });
}

function current(ctx, rig) {
  const source = propSource(rig.files);
  let doc = loadParts(ctx, rig.files);
  const params = source ? partsContext(ctx, source.blob) : null;
  let changed = false;
  if (params && doc) ({ doc, changed } = ctx.kernels.mesh_parts_reconcile({ ...params, doc }));
  return { source, params, doc, changed };
}

function needCurrent(ctx, rig) {
  const parts = current(ctx, rig);
  if (!parts.source) throw actionError(NO_MESH, "bad_request", { fix: MESH_FIX });
  if (!parts.doc) throw actionError("Detect parts first.");
  return parts;
}

function payload(ctx, rig, parts, extras = {}) {
  const { params, doc } = parts;
  const baked = rig.files.exists("rigged_mesh.glb") && rig.info.preset === "prop_parts";
  const info = {
    variant: rig.id, has_mesh: !!params, has_parts: Boolean(doc?.parts.length), parts: [],
    baked, rig_info: baked ? rig.info : null,
    ...choices,
  };
  if (doc && params) {
    const layout = ctx.kernels.geometry_component_layout({ ...params, doc });
    Object.assign(info, partsPayload(doc, layout));
    try {
      info.suggested_names = suggestPartNames(ctx, params, doc);
    } catch {
      info.suggested_names = {};
    }
  }
  return { ...info, ...extras };
}

function bake(ctx, params, doc, mode) {
  return ctx.kernels.mesh_parts_bake({ ...params, doc, mode, clips: null, toon: null });
}

function savePreview(ctx, rig, params, result) {
  const stats = ctx.kernels.mesh_info({ mesh: params.mesh });
  rig.files.writeBlob("rigged_mesh.glb", result.blob);
  patchVariantMeta(ctx, rig.id, {
    rig_info: result.info, rerig_pending: null, mesh_stats: { vertices: stats.vertices, faces: stats.triangles },
  });
  return { variant: rig.id, mesh_url: meshUrl(rig.id), rig_info: result.info };
}

function respond(ctx, rig, parts, preview, extras = {}) {
  const result = preview ? bake(ctx, parts.params, parts.doc, "skinned") : null;
  saveParts(ctx, rig.files, parts.doc);
  let output = {};
  if (result) {
    output = savePreview(ctx, rig, parts.params, result);
    extras = { ...extras, notes: result.info.notes ?? [], mesh_url: output.mesh_url };
  }
  return { ...output, parts_state: payload(ctx, { ...rig, info: output.rig_info ?? rig.info }, parts, extras) };
}

export function rebakeProp(ctx, rig, mesh) {
  const params = partsContext(ctx, mesh);
  const { doc } = reconcileParts(ctx, params, loadParts(ctx, rig.files));
  const result = bake(ctx, params, doc, "skinned");
  saveParts(ctx, rig.files, doc);
  return savePreview(ctx, rig, params, result);
}

export function exportParts(ctx, rig, mesh, mode, animations) {
  const params = partsContext(ctx, mesh);
  const { doc } = reconcileParts(ctx, params, loadParts(ctx, rig.files));
  const result = bake(ctx, params, doc, mode);
  const layout = ctx.kernels.geometry_component_layout({ ...params, doc, ungrouped: true });
  const { blob, clips } = exportClips(ctx, rig.id, result.blob, animations);
  const text = renderPartsText(doc, layout, mode, { ...result.info, animations: clips }, params.name);
  return { blob, text, info: result.info };
}

function updateParts(ctx, rig, args) {
  const updates = args.parts ?? [];
  for (const update of updates) {
    if (!update.id) throw actionError("Each part change needs the part's id.", "bad_request", { field: "parts", fix: GET_FIX });
    if (update.role != null) oneOf(update.role, ROLES, "role", "parts");
    if (update.axis_preset != null) oneOf(update.axis_preset, AXES, "axis preset", "parts");
  }
  for (const clip of args.clips ?? []) oneOf(clip, PROP_CLIPS, "clip", "clips");
  restoreClips(rig.files, choices.clip_library.filter(({ id }) => args.clips?.includes(id)).flatMap(({ names }) => names));
  if (args.export_mode != null) oneOf(args.export_mode, MODES, "export mode", "export_mode");

  const parts = needCurrent(ctx, rig);
  let { doc } = parts;
  const { params } = parts;
  const oldNames = new Map(doc.parts.map(part => [part.id, part.name]));
  const hadClips = availableClips(doc);
  if (args.root) {
    setPartsRoot(doc, args.root);
    for (const part of doc.parts) {
      ({ doc } = ctx.kernels.mesh_parts_recompute({ ...params, doc, id: part.id, only_pivot_axis: true }));
    }
  }
  const result = updatePartsDocument(doc, updates);
  doc = result.doc;
  for (const id of new Set(result.touched)) {
    ({ doc } = ctx.kernels.mesh_parts_recompute({ ...params, doc, id, only_pivot_axis: false }));
  }
  const renames = Object.fromEntries(doc.parts
    .filter(part => oldNames.get(part.id) && part.name && oldNames.get(part.id) !== part.name)
    .map(part => [oldNames.get(part.id), part.name]));
  if (Object.keys(renames).length) renameClipJoints(ctx, rig.id, renames);
  // A role adds the clips it makes possible; one the parts could play before stays as the user left it.
  const hasClips = availableClips(doc);
  doc.clips = PROP_CLIPS.filter(clip => args.clips?.includes(clip)
    ?? (doc.clips.includes(clip) || (hasClips[clip] && !hadClips[clip])));
  if (args.toon != null) doc.toon = args.toon;
  if (args.export_mode != null) doc.export_mode = args.export_mode;
  const changedRig = updates.length > 0 || args.clips != null || args.toon != null || Boolean(args.root);
  return respond(ctx, rig, { ...parts, doc }, args.bake !== false && changedRig);
}

export function partsTextRoute(ctx, request) {
  const mode = (request.queryParams.mode?.[0] || "skinned").trim().toLowerCase();
  oneOf(mode, MODES, "export mode", "mode");
  let text = "Static export: no parts.\n";
  if (mode !== "static") {
    const rig = propVariant(ctx, request.queryParams.variant?.[0]);
    const source = propSource(rig.files);
    if (!source) throw actionError(NO_MESH, "bad_request", { fix: MESH_FIX });
    ({ text } = exportParts(ctx, rig, source.blob, mode));
  }
  return { status: 200, content_type: "text/plain; charset=utf-8", body: new TextEncoder().encode(text),
    headers: { "cache-control": "no-store, no-cache, must-revalidate, max-age=0", pragma: "no-cache", expires: "0" } };
}

export function buildPartsActions() {
  const read = { effect: "read", group: "prop", kinds: ["prop"] };
  const edit = { effect: "project", undo: "snapshot", group: "prop", kinds: ["prop"], pluginPerm: "projects" };
  const str = { type: "string" };
  const bool = { type: "boolean" };
  const num = { type: "number" };
  const strings = { type: "array", items: str };
  const vector = { type: "array", items: num, minItems: 3, maxItems: 3 };
  const settings = { clips: strings, toon: bool };
  return {
    "prop.parts_get": {
      doc: "Read the prop parts, pivots, roles and clip settings.",
      ...read, title: "The prop's parts", http: "GET /props/parts", args: variantArgs(),
      run(ctx, args) {
        const rig = propVariant(ctx, args.variant);
        const parts = current(ctx, rig);
        return payload(ctx, rig, parts, { reconciled: parts.changed });
      },
    },
    "prop.parts_suggest_cuts": {
      doc: "Find likely cuts that separate fused pieces of the prop.",
      ...read, title: "Suggest cuts", http: "GET /props/parts/suggest-cuts", args: variantArgs(),
      run(ctx, args) {
        const rig = propVariant(ctx, args.variant);
        const source = propSource(rig.files);
        if (!source) throw actionError(NO_MESH, "bad_request", { fix: MESH_FIX });
        const category = readProjectData(ctx).character?.category ?? "other";
        const result = ctx.kernels.mesh_suggest_cuts({ mesh: source.blob, category, band_frac: 0.02, tiny_frac: 0.04 });
        const knife = rig.files.exists("hp_knife.npz")
          ? knifeArchiveState(ctx, rig.files.readBlob("hp_knife.npz")) : null;
        const canCarve = (knife?.knife_applied ?? -1) >= 0;
        return {
          ...result, variant: rig.id, category, can_carve: canCarve,
          applied_cuts: canCarve ? knife.cuts.length : 0,
          textured: source.file === "textured_mesh.glb" || Boolean(rig.meta.painted),
          refined: rig.meta.has_refined === true, ...(!canCarve && { carve_note: CARVE_NOTE }),
        };
      },
    },
    suggest_cuts: {
      title: "Suggest knife cuts (props)", group: "agent", effect: "read", kinds: ["prop"],
      doc: "Suggest knife cuts that separate fused parts of the model.",
      args: variantArgs(),
      run(ctx, args) { return ctx.call("prop.parts_suggest_cuts", args); },
    },
    "apply_suggested_cuts": {
      ...edit, title: "Apply suggested cuts", http: "POST /props/parts/apply-suggested-cuts",
      doc: "Choose suggested cuts by ID or confidence, append them to the saved cuts, and detect loose parts.",
      writes: ["base_mesh", "mesh_edits", "rigged_mesh"], gpu: true, long: true,
      args: variantArgs({ ids: strings, min_confidence: num, detect_parts: bool }),
      async run(ctx, args) {
        const { variant, cuts, can_carve, carve_note } = await ctx.call("prop.parts_suggest_cuts", { variant: args.variant });
        if (!can_carve) throw actionError(carve_note);
        const ids = args.ids && new Set(args.ids);
        if (ids) {
          const missing = [...ids].filter(id => !cuts.some(cut => cut.id === id)).sort();
          if (missing.length) throw actionError(`Unknown suggestion IDs: ${missing.join(", ")}.`, "bad_request", { field: "ids" });
        }
        const chosen = cuts.filter(cut => ids ? ids.has(cut.id) :
          args.min_confidence == null ? cut.default_on : cut.confidence >= args.min_confidence);
        if (!chosen.length) {
          return { variant, applied: [], note: "No cut suggestion matched.",
            suggestions: cuts.map(({ id, label, confidence }) => ({ id, label, confidence })) };
        }
        const existing = await ctx.call("mesh.knife.state", { variant });
        const additions = chosen.map(({ cut }) => ({ gap: 0.012, ...cut, enabled: true }));
        const result = await ctx.call("mesh.knife.set", { variant, cuts: [...existing.cuts, ...additions] });
        if (result.interrupted) return result;
        const parts = args.detect_parts === false ? {} :
          await ctx.call("prop.parts_detect", { variant, keep_edits: true, guess_roles: true });
        return { ...result, ...parts, applied: chosen.map(cut => cut.label) };
      },
    },
    "prop.parts_detect": {
      doc: "Find loose parts and make a skinned preview for inspection.",
      ...edit, title: "Find parts", http: "POST /props/parts/detect",
      args: variantArgs({ keep_edits: bool, guess_roles: bool, band_frac: num, tiny_frac: num }),
      run(ctx, args) {
        const rig = propVariant(ctx, args.variant);
        for (const key of ["band_frac", "tiny_frac"]) {
          const value = args[key];
          if (value != null && !(value > 0 && value <= 0.5)) {
            throw actionError(`${key} is a fraction of the model's size, above 0 and at most 0.5.`, "bad_request", { field: key });
          }
        }
        const source = propSource(rig.files);
        if (!source) throw actionError(NO_MESH, "bad_request", { fix: MESH_FIX });
        const params = partsContext(ctx, source.blob);
        params.band_frac = args.band_frac ?? params.band_frac;
        params.tiny_frac = args.tiny_frac ?? params.tiny_frac;
        const prev = args.keep_edits ? loadParts(ctx, rig.files) : null;
        const { doc } = ctx.kernels.mesh_parts_detect({ ...params, prev, guess_roles: !!args.guess_roles });
        if (prev) {
          doc.clips = prev.clips ?? [];
          doc.toon = prev.toon ?? true;
          doc.export_mode = prev.export_mode ?? "skinned";
        }
        return respond(ctx, rig, { source, params, doc }, true);
      },
    },
    "prop.parts_edit": {
      doc: "Edit part names, transforms and roles or change the clip settings. A role adds the clips it makes possible; pass clips to choose them.",
      ...edit, title: "Edit parts", http: "POST /props/parts",
      args: variantArgs({
        ...settings, root: str, export_mode: str, bake: bool,
        parts: { type: "array", items: { type: "object", additionalProperties: false, properties: {
          id: str, name: str, role: str, parent: { type: ["string", "null"] }, pivot: vector, pivot_auto: bool,
          axis: vector, axis_preset: str, limits: { type: "object", additionalProperties: false,
            properties: { min: num, max: num, rpm: num } },
          chain: { type: "integer" }, reset: bool,
        } } },
      }),
      run(ctx, args) {
        const rig = propVariant(ctx, args.variant);
        return updateParts(ctx, rig, args);
      },
    },
    "prop.parts_merge": {
      doc: "Make several selected parts move together.",
      ...edit, title: "Merge parts", http: "POST /props/parts/merge", args: variantArgs({ ids: strings, into: str }, ["ids"]),
      run(ctx, args) {
        const rig = propVariant(ctx, args.variant);
        const ids = [...new Set(args.ids.filter(Boolean))];
        if (ids.length < 2) throw actionError("Pick at least two parts to merge.", "bad_request", { field: "ids", fix: GET_FIX });
        if (args.into && !ids.includes(args.into)) {
          throw actionError("The part to keep must be one of the parts merged.", "bad_request", { field: "into" });
        }
        const parts = needCurrent(ctx, rig);
        const { doc, kept } = ctx.kernels.mesh_parts_merge({ ...parts.params, doc: parts.doc, ids, into: args.into || null });
        return respond(ctx, rig, { ...parts, doc }, true, { selected: kept });
      },
    },
    "prop.parts_split": {
      doc: "Split a part made of several disconnected pieces.",
      ...edit, title: "Split a part", http: "POST /props/parts/split", args: variantArgs({ id: str }, ["id"]),
      run(ctx, args) {
        const rig = propVariant(ctx, args.variant);
        if (!args.id) throw actionError("Say which part to split (its id).", "bad_request", { field: "id", fix: GET_FIX });
        const parts = needCurrent(ctx, rig);
        const { doc, ids } = ctx.kernels.mesh_parts_split({ ...parts.params, doc: parts.doc, id: args.id });
        return respond(ctx, rig, { ...parts, doc }, true, { selected: ids[0], new_ids: ids });
      },
    },
    "prop.parts_bake": {
      doc: "Bake the selected motion clips into the skinned preview.",
      ...edit, title: "Bake the clips", http: "POST /props/parts/bake", args: variantArgs(settings),
      run(ctx, args) {
        const rig = propVariant(ctx, args.variant);
        return args.clips != null || args.toon != null ? updateParts(ctx, rig, args) : respond(ctx, rig, needCurrent(ctx, rig), true);
      },
    },
  };
}
