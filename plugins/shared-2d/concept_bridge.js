// Reads the Concept plugin's concepts (optional).
// Always degrades cleanly when `concept` is disabled or the project has no concept yet.

export const NO_CONCEPT_MSG = "Upload a reference image on the T-Pose card, or enable the Concept plugin.";

export async function readConceptSafe(ctx, id = null) {
  try {
    return await ctx.call("concept.read", { id: id || null });
  } catch (err) {
    if (err && ["not_found", "unavailable"].includes(err.code)) return null;
    throw err;
  }
}

export async function listConceptsSafe(ctx) {
  try {
    const res = await ctx.call("concept.list", {});
    return {
      available: true,
      main_id: res?.main_id ?? null,
      items: Array.isArray(res?.items) ? res.items : [],
    };
  } catch (err) {
    if (err && ["not_found", "unavailable"].includes(err.code)) {
      return { available: false, main_id: null, items: [] };
    }
    throw err;
  }
}
