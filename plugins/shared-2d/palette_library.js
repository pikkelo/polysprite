import { FIT_ARG, NONE, conceptColors, deriveFromConcept, flatColors, normalize, resolveRef } from "./palette.js";

// Concept and 3D each name these actions for their own screen; what they list and resolve is the same.
function paletteAction(declaration, properties, required, run) {
  return {
    doc: declaration.title, group: "palettes", effect: "read", agent: false, ...declaration,
    args: { type: "object", properties, required, additionalProperties: false }, run,
  };
}

export function paletteChoicesAction(declaration) {
  return paletteAction(declaration, { n: { type: "integer", minimum: 8, maximum: 48 } }, [], async (ctx, args) => {
    const n = conceptColors(args.n);
    const derived = ctx.project.info() ? await deriveFromConcept(ctx, n) : null;
    const concept = derived && { n, colors: flatColors(derived), ramps: derived.ramps, concept_sig: derived.concept_sig };
    const listed = await ctx.call("palette.list", {});
    return { none: { ...NONE }, concept, mine: listed.mine || [], classic: listed.classic || [] };
  });
}

// A page may only call its own plugin's actions, so each screen forwards My palettes edits to the palette plugin
// under ids of its own: `${prefix}save`, `${prefix}import`, `${prefix}rename`, `${prefix}delete`, `${prefix}restore`.
// Pages only see actions with an HTTP route, so each gets `POST ${route}<op>`.
export function paletteMineActions(prefix, route) {
  const id = { type: "string", maxLength: 16 };
  const name = { type: "string", maxLength: 200 };
  const ops = {
    save: ["Save a palette to My palettes", { name, ramps: { type: "array" } }, ["name", "ramps"]],
    import: ["Import a palette", { filename: name, file: {} }, ["filename", "file"]],
    rename: ["Rename a saved palette", { id, name }, ["id", "name"]],
    delete: ["Delete a saved palette", { id }, ["id"]],
    restore: ["Undo deleting a saved palette", { token: { type: "string", maxLength: 128 } }, ["token"]],
  };
  return Object.fromEntries(Object.entries(ops).map(([op, [title, properties, required]]) => [prefix + op,
    paletteAction({ title, effect: "global", http: `POST ${route}${op}` }, properties, required, (ctx, args) => {
      // Bytes from a page arrive as a buffer; another plugin's action reads them through a blob handle.
      if (op === "import" && !args.file?.$blob) args = { ...args, file: ctx.blobs.create(args.file) };
      return ctx.call("palettes.mine." + op, args);
    })]));
}

export function paletteResolveAction(declaration) {
  return paletteAction(declaration, {
    source: { type: "string", enum: ["none", "concept", "saved"] },
    colors: { type: "integer" }, origin: { type: "object" }, ramps: { type: "array" },
    fit: FIT_ARG,
  }, ["source"], async (ctx, args) => {
    const pal = await resolveRef(ctx, { ...args, ramps: undefined });
    return args.ramps == null || pal.source === "none" ? pal : normalize({ ...pal, ramps: args.ramps, edited: true });
  });
}
