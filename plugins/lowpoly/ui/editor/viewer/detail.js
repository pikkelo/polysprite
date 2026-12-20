// ==== CODE-SPLIT: isolate detailTarget from app.js ====
const { clearDetailStamps, getDetailInfo, getDetailStamps, getDetailTarget, setDetailStamps, setDetailTarget } = ((api) => {
  /* ==== DETAIL-BRUSH ==== */
  // Density tool (D): paint where the next low-poly rebuild should spend more (More) or fewer (Less)
  // triangles at the same budget. Two weighted layers on the stamp registry (viewer/stamps.js), each
  // dab a row [x, y, z, radius, strength, stroke] in GLB space; the rows are the whole state, the app
  // stores them on the outfit (Apply: /edits/apply `detail` / `texel`) and every rebuild turns them
  // into QEM weights on the high-poly (same maths as the registry's weighted heat). Within one stroke a
  // vertex takes the strongest dab; strokes add up in log2 (a full-strength More stroke = 2x weight,
  // Less = 0.5x), clamped to 0.25x..4x. The heat overlay shows it: orange = more, blue = fewer.
  // TEXEL-DENSITY: the tool has two targets with their own layers. "mesh" = triangle density (above);
  // "texture" = texel density for the UV layout (clamp 1/8x..8x). Texture heat is green (more) /
  // violet (fewer) over a 4-texel checker of the current atlas, so the squares show today's texel size.
  // History keys stay "detail:mesh" / "detail:texture" (the layer ids).
  const LAYER = { mesh: "detail:mesh", texture: "detail:texture" };
  let detailTarget = "mesh";

  const targetOf = (t) => (t === "texture" ? "texture" : "mesh");

  // More / Less from the tool's mode; Ctrl/Alt erases, Shift flips More and Less
  function detailModeOf(e) {
    if (e && (e.ctrlKey || e.altKey)) return "erase";
    const base = brush.detailMode || "more";
    if (e && e.shiftKey && base !== "erase") return base === "more" ? "sub" : "add";
    return base === "erase" ? "erase" : base === "less" ? "sub" : "add";
  }

  function ringColor(target) {
    const m = brush.detailMode || "more";
    if (target === "texture") return m === "less" ? 0xa855f7 : m === "erase" ? 0xe5e7eb : 0x84cc16; // TEXEL-DENSITY
    return m === "less" ? 0x3b82f6 : m === "erase" ? 0xe5e7eb : 0xf97316;
  }

  for (const target of ["mesh", "texture"]) {
    stampLayer({
      id: LAYER[target],
      tool: "detail",
      active: target === "mesh",
      weighted: true,
      limit: target === "texture" ? 3.0 : 2.0,
      color: target === "texture" ? [0.52, 0.8, 0.09] : [0.98, 0.45, 0.09],
      colorLess: target === "texture" ? [0.66, 0.33, 0.97] : [0.23, 0.51, 0.96],
      checker: target === "texture" ? 4 : 0,
      modeOf: detailModeOf,
      weight: () => brush.strength,
      ringColor: () => ringColor(target),
      // (stamps, target): the app re-renders the stroke count (pending until Apply)
      onChange: (rows) => typeof api.onDetailStampsChanged === "function" && api.onDetailStampsChanged(rows, target),
    });
  }

  // TEXEL-DENSITY: switch the tool between triangle (mesh) and texel (texture) density
  function setDetailTarget(target) {
    detailTarget = targetOf(target);
    stampActivate(LAYER[detailTarget]);
    return detailTarget;
  }

  function getDetailTarget() {
    return detailTarget;
  }

  function setDetailStamps(rows, target = "mesh") {
    return stampSet(LAYER[targetOf(target)], rows);
  }

  function getDetailStamps(target = detailTarget) {
    return stampGet(LAYER[targetOf(target)]);
  }

  function getDetailInfo(target = detailTarget) {
    const t = targetOf(target);
    const rows = stampGet(LAYER[t]);
    const strokes = new Set(rows.map((s) => s[5]));
    let more = 0;
    let less = 0;
    const h = rows.length ? stampHeat(LAYER[t]) : null;
    if (h) {
      for (let i = 0; i < h.length; i++) {
        if (h[i] > 0.05) more++;
        else if (h[i] < -0.05) less++;
      }
    }
    return { stamps: rows.length, strokes: strokes.size, moreVerts: more, lessVerts: less, target: t };
  }

  // Clear: one pending step (Undo brings the strokes back)
  function clearDetailStamps() {
    return stampEdit(LAYER[detailTarget], []);
  }
  /* ==== /DETAIL-BRUSH ==== */

  return { clearDetailStamps, getDetailInfo, getDetailStamps, getDetailTarget, setDetailStamps, setDetailTarget };
})(LiteViewer); // ==== /CODE-SPLIT ====
