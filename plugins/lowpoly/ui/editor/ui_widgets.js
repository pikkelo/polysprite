/* ==== 3D Editor Shared UI Widgets ====
   Dither choices and tag/post-config helpers used by the 3D workbench. */

// Dither choices (used by texture_shading.js).
const PX_DITHER = [["none", "None"], ["bayer-2", "2×2"], ["bayer-4", "4×4"]];
const pxDitherChoices = (cur) => (cur === "bayer-8" ? [...PX_DITHER, ["bayer-8", "8×8"]] : PX_DITHER);

// Tag textarea helpers & concept post-config defaults.
function appendTagToTextarea(el, tag) {
  const cur = el.value.trim();
  if (cur.toLowerCase().includes(tag.toLowerCase())) return;
  el.value = cur ? `${cur}, ${tag}` : tag;
  if (typeof autoGrowTextarea === "function") autoGrowTextarea(el);
  if (typeof schedulePromptPreview === "function") schedulePromptPreview();
}

function swapTagsInTextarea(el, pairStr) {
  const [a, b] = pairStr.split("|");
  const val = el.value;
  const reA = new RegExp(`\\b${a}\\b`, "i");
  const reB = new RegExp(`\\b${b}\\b`, "i");
  if (reA.test(val)) {
    el.value = val.replace(reA, b);
  } else if (reB.test(val)) {
    el.value = val.replace(reB, a);
  } else {
    appendTagToTextarea(el, a);
    return;
  }
  if (typeof autoGrowTextarea === "function") autoGrowTextarea(el);
  if (typeof schedulePromptPreview === "function") schedulePromptPreview();
}

// The 3D editor's controls for shared-2d/style_options.js and its palette actions for shared-2d/palette_panel.js.
const STYLE_STRENGTH_CONTROLS = [
  { selectId: "refine-lora", wrapId: "refine-lora-strength-wrap", inputId: "refine-lora-strength", valId: "refine-lora-val", isNumber: false, preview: false },
  { selectId: "ref-lora", wrapId: "ref-extra-lora-strength-wrap", inputId: "ref-extra-lora-strength", valId: "ref-extra-lora-val", isNumber: false, preview: true },
  { selectId: "tex-paint-lora", wrapId: "paint-lora-strength-wrap", inputId: "tex-paint-lora-strength", valId: "paint-lora-val", isNumber: false, preview: false },
];

const PIXEL_TOGGLE_CONTROLS = [
  { checkId: "ref-use-pixel-lora", wrapId: "ref-pixel-style-wrap" },
];

const PALETTE_ACTIONS = { choices: "lowpoly.palette_choices", resolve: "lowpoly.palette_resolve", mine: "lowpoly.palette_mine_" };
const STYLE_SLIDERS_ACTION = "lowpoly.style_sliders";
