/* ==== PICTURE-STYLE: the Style tool (S) of picture mode, on the T-pose and the painted views ====
 * The tool is shared-2d's (image_style.js): a restyle is a try like Inpaint's (picture_inpaint.js). picture_edit.js
 * opens it. */

const picStyle = pictureRestyle({
  ...picTool,
  tries: picTries,
  host: () => $("pic-style-host"),
  pixel: () => styleIsPixel(outfitConcept() || uiState.lastSnapshot),
  key: () => pic.key,
  run: (key, args, base) => picRedraw("Updating style…", "lowpoly.picture_restyle", key, args, base),
  takeStep: (key, go, edits) => picTakeStep(key, [{ go }, ...edits]),
});
/* ==== /PICTURE-STYLE ==== */
