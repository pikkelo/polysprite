/* Concept card controls and the shared cutout/paint tool helpers. */

function xsCutTool(frame, target, screen, tool, item) {
  if (tool === "cut" && item) frame._enterCutoutMode?.({ target, id: item.id, screen });
  else if (frame.classList.contains("is-cutout-open")) frame._closeCutoutMode?.();
}

function xsPaintTool(frame, target, screen, tool, item) {
  if (tool === "paint" && item) frame._enterPaintMode?.({ target, id: item.id, screen, item });
  else if (frame.classList.contains("is-paint-open")) frame._closePaintMode?.();
}

// Concept's controls for shared-2d/style_options.js and its palette actions for shared-2d/palette_panel.js.
const STYLE_STRENGTH_CONTROLS = [
  { selectId: "anima-lora", wrapId: "lora-strength-wrap", inputId: "lora-strength", valId: "lora-val", isNumber: false, preview: true },
];

const PIXEL_TOGGLE_CONTROLS = [
  { checkId: "concept-use-pixel-lora", wrapId: "concept-gen-pixel-controls" },
  { checkId: "concept-use-pixel-lora", wrapId: "concept-palette-tag-row" },
];

const PALETTE_ACTIONS = { choices: "palette.choices", resolve: "palette.resolve", mine: "palette.mine_" };
const STYLE_SLIDERS_ACTION = "concept.style_sliders";
