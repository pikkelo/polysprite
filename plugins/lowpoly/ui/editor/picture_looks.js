/* ==== PICTURE-LOOKS: the Palette tool (A), and on the T-pose the Outline tool (O) ====
 * Earlier strokes are in the Inpaint, Style or Palette try. Later strokes and then the outline go over it. */

const picLooks = pictureLooks({
  screen: "3d",
  save: picSaveAction,
  redraw: () => picSync(),
  outlineHost: () => $("pic-outline-host"),
  paletteHost: () => $("pic-palette-host"),
  item: picItem,
  savedUrl: (key) => pic.urls.get(key),
  tries: () => picTries,
  style: () => picStyle,
  title: () => "Palette",
  toolOff: () => {
    if (pic.tool === "palette") picSetTool("palette");
  },
});
/* ==== /PICTURE-LOOKS ==== */
