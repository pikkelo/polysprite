/* ==== PICTURE-INPAINT: the Inpaint tool (I) of picture mode, on the T-pose and the painted views ====
 * The tool is shared-2d's (image_inpaint.js). A try starts from the picture with its strokes and takes their place, so
 * it lies under the strokes and the outline painted after it. picture_edit.js opens the tool. */

// The concept the shown outfit was made from: a picture is drawn the way it was.
function picConcept() {
  const list = uiState.concepts || [];
  const id = getActiveOutfitObj()?.source_concept_id || uiState.mainConceptId;
  return list.find((c) => c.id === id) || null;
}

// The shown picture, as the Inpaint and Style tools take it.
const picTool = {
  frame: () => $("pic-frame"),
  picture: () => $("pic-img"),
  view: () => document.querySelector("#panel-3d .viewport-view"),
  redraw: () => picSync(),
  addStep: (key, _what, go) => {
    picAddStep(key, [{ go }]);
    syncEditButtonsState();
  },
};

// Draws a picture again from what a try starts from (inpaintTries' base).
async function picRedraw(label, action, key, args, { drawn, kept }) {
  const { camera: view, palette } = picItems().find((item) => item.key === key) || {};
  const [target, id] = key.split(":");
  return runEditorJob(label, action, {
    concept_id: picConcept()?.id ?? null, image_b64: await pictureB64(drawn || kept?.url || pic.urls.get(key)),
    palette: kept?.palette || palette,
    ...(view && { view }), ...(target === "outfit" && { variant: id }), ...args,
  });
}

const picInpaint = pictureInpaint({
  ...picTool,
  screen: "3d",
  save: picSaveAction,
  host: () => $("pic-inpaint-host"),
  basePrompt: () => inpaintBasePrompt((picConcept() || uiState.lastSnapshot)?.meta, uiState.character),
  styleRefs: () => uiState.lastSnapshot?.style_ref_count,
  run: (key, args, base) => picRedraw("Inpainting picture…", "lowpoly.picture_inpaint", key, args, base),
});
const picTries = picInpaint.tries;
/* ==== /PICTURE-INPAINT ==== */
