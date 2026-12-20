/* ======================================================================== */
/* Tab 1: Concept & Identity (Card 2: Generate, Card 3: Tune #N)            */
/* ======================================================================== */

const CONCEPT_PALETTE_TAG_CHOICES = [
  ["auto", "Auto"],
  ["limited palette", "Retro"],
  ["rich palette", "Hi-bit"],
];

// Card 2 (Generate) independent inputs — never mutate the currently selected concept.
const conceptGen = withProjectSliders({
  values: {},
  outlineTag: "auto",
  paletteTag: "auto",
  palette: { source: "none" },
});

// What the Style and Palette tools keep for the selected concept; they share one preview.
const conceptPad = withProjectSliders({
  ...pictureStyleState(),
  genValues: {},
  savedValues: {},
  previewOutlineTag: "auto",
  swapPal: { source: "none" },
  savedSwapPal: { source: "none" },
  previewSwapPal: { source: "none" },
  denoise: PALETTE_STRENGTH,
  conceptId: null,
  previewId: null,
  previewValues: {},
  previewDenoise: PALETTE_STRENGTH,
  previewUseImg2Img: false,
  previewUrl: null,
  previewImageB64: null,
  previewAlready1x: false,
  previewSeed: null,
  previewTransparent: false,
  compareOrig: false,
  saveCopyBtn: null,
});

const conceptPictureKey = (id) => `concept:${id}`;

// The shown concept, as the Inpaint and Style tools take it.
const conceptPicture = {
  frame: () => $("concept-frame"),
  picture: () => $("concept-img"),
  view: () => $("concept-frame").parentElement,
  addStep: (key, what, go) => {
    xsPushStep("concept", { what, keys: [`inpaint:${key}`], undo: () => go(-1), redo: () => go(1) });
    xsRender("concept");
  },
};

function conceptHasList() {
  return Array.isArray(uiState.concepts) && uiState.concepts.length > 0;
}

function renderCharacterIdentity(c, previous) {
  if (c.character_name !== previous?.character_name) $("char-name").value = c.character_name || "";
  if (c.notes !== previous?.notes) $("char-notes").value = c.notes || "";
  if (c.category !== previous?.category) $("prop-category").value = c.category || "other";
  if (c.view !== previous?.view) $("prop-view").value = c.view || "auto";
  if (typeof autoGrowAllTextareas === "function") autoGrowAllTextareas();
}

/* ==== UX-B: Character Identity drives the Concept and T-pose prompts ==== */
function identityFormValues() {
  return {
    character_name: $("char-name").value.trim(),
    gender_tag: $("char-gender").value || "1other",
    appearance_tags: $("char-appearance").value.trim(),
    notes: $("char-notes").value.trim(),
    ...(window.PropsUI ? window.PropsUI.identityExtras() : {}),
  };
}

function projectIdentityValues() {
  const f = identityFormValues();
  if (conceptHasList()) {
    const out = { character_name: f.character_name, notes: f.notes };
    if (window.PropsUI) Object.assign(out, window.PropsUI.identityExtras());
    return out;
  }
  return f;
}

function identityFormChanged(f = projectIdentityValues()) {
  const c = uiState.character || {};
  if (f.character_name !== undefined && f.character_name !== (c.character_name || "")) return true;
  if (f.notes !== undefined && f.notes !== (c.notes || "").trim()) return true;
  if (f.gender_tag !== undefined && f.gender_tag !== (c.gender_tag || "1other")) return true;
  if (f.appearance_tags !== undefined && f.appearance_tags !== (c.appearance_tags || "").trim()) return true;
  return !!(window.PropsUI && !window.PropsUI.identitySame(f, c));
}

let identitySaveQueue = Promise.resolve();
function syncIdentityFromForm({ projectOnly = true } = {}) {
  const f = projectOnly ? projectIdentityValues() : identityFormValues();
  identitySaveQueue = identitySaveQueue.catch(() => {}).then(async () => {
    if (!identityFormChanged(f)) return;
    const st = await ps.call("character.meta", f);
    if (st?.character) {
      uiState.character = st.character;
      uiState.project = st.project;
    }
  });
  return identitySaveQueue;
}

function isLimitedPaletteTag(pal, isScene = false, maxSide = 704) {
  if (typeof ppalIsLimited !== "function" || !ppalIsLimited(pal)) return false;
  const n = typeof ppalColors === "function" ? ppalColors(pal).length : 0;
  if (n <= 0) return false;
  const limit = isScene || maxSide > 640 ? 24 : 16;
  return n <= limit;
}

function conceptStyleArgs() {
  const usePixel = $("concept-use-pixel-lora").checked;
  const args = {
    lora_file: usePixel ? uiState.defaultLora || DEFAULT_PIXEL_STYLE_LORA : "",
    lora_strength: 1.0,
    extra_lora_file: $("anima-lora").value || "",
    extra_lora_strength: effectiveStyleLoraStrength("anima-lora", "lora-strength"),
    outline_tag: usePixel ? conceptGen.outlineTag || "auto" : "auto",
    palette_tag: usePixel ? conceptGen.paletteTag || "auto" : "auto",
  };
  if (usePixel) {
    args.style_x = clampPixelStyle(conceptGen.values.look);
    args.style_y = clampPixelStyle(conceptGen.values.render);
  }
  args.style_sliders = styleSlidersPayload(conceptGen.values, conceptGen.list);
  return args;
}

let _conceptMp = null;
function conceptMpCtl() {
  if (!_conceptMp && typeof xsMegapixelsInit === "function") {
    _conceptMp = xsMegapixelsInit({
      inputId: "concept-megapixels",
      aspectId: "concept-aspect",
      outId: "concept-size",
      containerSel: "#card-concept-gen",
    });
  }
  return _conceptMp;
}
function conceptImageSize() { return conceptMpCtl() ? conceptMpCtl().size() : { width: 704, height: 704 }; }
function syncConceptSize() { conceptMpCtl()?.sync(); }
let conceptGenSliders = null;

function renderConceptGenControls() {
  renderGenPixelTags("concept", conceptGen, schedulePromptPreview);
  pxFillSeg($("concept-palette-tag"), CONCEPT_PALETTE_TAG_CHOICES, conceptGen.paletteTag, (v) => {
    conceptGen.paletteTag = v;
    renderConceptGenControls();
    schedulePromptPreview();
  });
  conceptGenSliders?.render();
  renderConceptPaletteButtons();
}

function initConceptGenStylePad() {
  mountPixelGenControls("concept", conceptGen, schedulePromptPreview);
  renderConceptGenControls();
  conceptGenSliders = mountStyleSliders($("concept-gen-sliders"), conceptGen, {
    pixel: () => $("concept-use-pixel-lora").checked,
    origin: () => 0,
    onInput: () => schedulePromptPreview(),
    onList: () => renderConceptPadUi(),
  });
}

function conceptGenPaletteScope() {
  return {
    id: "concept-gen",
    title: "Concept Palette",
    emptyLabel: "No limit",
    allowRamps: true,
    get: () => conceptGen.palette,
    applied: () => conceptGen.palette,
    isPending: () => false,
    onPick: (pal) => {
      conceptGen.palette = pal && pal.source ? pal : { source: "none" };
      renderConceptPaletteButtons();
      schedulePromptPreview();
    },
    onEdit: (pal) => {
      conceptGen.palette = pal && pal.source ? pal : { source: "none" };
      renderConceptPaletteButtons();
    },
  };
}

function exitCanvasToolsForTune() {
  const activeTool = typeof xsStates !== "undefined" ? xsStates.get("concept")?.tool : null;
  if (activeTool === "cut" || activeTool === "paint") {
    xsTool("concept", null);
  }
}

// The Palette tool (A): the panel on the selected concept, with the shared restyle preview.
const conceptRedraw = pictureRedraw(conceptPad, selectedConceptRow, (what, previous) =>
  commitConceptStyle(what, { ...captureTuneSnapshot(), ...previous }));

const conceptPalette = ppalTool({
  host: () => $("concept-palette-host"),
  scope: conceptTunePaletteScope,
  controls: () => ({
    state: conceptPad, keep: conceptRedraw.keepEdits(),
    changed: conceptRedraw.fromPicture() && (() => {
      renderConceptPadUi();
      return conceptStyle.auto();
    }),
    moved: conceptStyleMoved(), reset: resetConceptStyleToSaved,
    buttons: conceptStyle.previewButtons(),
  }),
  toolOff: () => {
    if (xsStates.get("concept")?.tool === "palette") xsTool("concept", null);
  },
});

function conceptTunePaletteScope() {
  const row = selectedConceptRow();
  const idx = row ? (uiState.concepts || []).findIndex((v) => v.id === row.id) : -1;
  const tag = idx >= 0 ? ` · #${idx + 1}` : "";
  return {
    id: "concept-tune",
    title: `Palette${tag}`,
    emptyLabel: "None",
    allowRamps: true,
    get: () => conceptPad.swapPal,
    applied: () => {
      const cur = selectedConceptRow();
      return (cur && cur.post_cfg && cur.post_cfg.palette_swap) || { source: "none" };
    },
    isPending: () => typeof ppalSig === "function" && ppalSig(conceptPad.swapPal) !== ppalSig(conceptPad.savedSwapPal),
    onPick: async (pal) => {
      const next = pal && pal.source ? pal : { source: "none" };
      const curRow = selectedConceptRow();
      if (!curRow) return;
      if (typeof ppalSig === "function" && ppalSig(conceptPad.swapPal) === ppalSig(next)) return;
      const beforeSnap = captureTuneSnapshot();
      conceptPad.swapPal = next;
      if (!conceptStyleMoved(curRow)) {
        clearConceptStylePreview();
      } else {
        await conceptStyle.auto();
      }
      renderConceptPadUi();
      renderConceptPaletteButtons();
      conceptPalette.render();
      recordConceptPreview("Palette swap", beforeSnap);
    },
    onEdit: async (pal, what) => {
      const next = pal && pal.source ? pal : { source: "none" };
      const curRow = selectedConceptRow();
      if (!curRow) return;
      const beforeSnap = captureTuneSnapshot();
      conceptPad.swapPal = next;
      await conceptStyle.auto();
      renderConceptPadUi();
      renderConceptPaletteButtons();
      conceptPalette.render();
      pushConceptStep(what || "Palette swap", beforeSnap);
    },
    onHover: null,
  };
}

function renderConceptPaletteButtons() {
  if (typeof ppalRenderBtn !== "function") return;
  const openId = typeof ppalScopeId === "function" ? ppalScopeId() : null;
  ppalRenderBtn($("concept-gen-palette-btn"), conceptGen.palette, {
    emptyLabel: "No limit",
    active: openId === "concept-gen",
    pending: false,
    labelPrefix: "Concept palette",
  });
}

/* ======================================================================== */
/* Concept Style (S) & Palette (A) Tools: Seed or Img2Img Diffusion Restyle */
/* ======================================================================== */

function selectedConceptRow() {
  const id = xsSelected("concept") || uiState.selectedConceptId;
  if (!id) return null;
  return (uiState.concepts || []).find((r) => r.id === id) || null;
}

function selectedConceptItem() {
  const id = xsSelected("concept") || uiState.selectedConceptId;
  if (!id) return null;
  return conceptItems().find((it) => it.id === id) || null;
}

// The limited palette a concept shows: its unsaved pick, then its applied swap, then the palette it was
// generated with.
function conceptShownPalette(item) {
  const row = item?.data || {};
  const pending = item && item.id === selectedConceptRow()?.id ? conceptPad.swapPal : null;
  return [pending, row.post_cfg?.palette_swap, row.meta?.palette].find(ppalIsLimited) || null;
}

function conceptStyleSliders(row = selectedConceptRow()) {
  return styleSlidersFor(conceptPad.list, styleIsPixel(row));
}

function conceptSlidersMoved(row = selectedConceptRow()) {
  return !!row && styleValuesDiffer(conceptPad.values, conceptPad.savedValues, conceptStyleSliders(row));
}

function conceptActiveDenoise(row = selectedConceptRow()) {
  if (!row) return conceptPad.denoise;
  return !conceptPalette.active() && conceptSlidersMoved(row) ? conceptPad.styleDenoise : conceptPad.denoise;
}

function conceptOutlineTag(row) {
  return conceptRedraw.fromPicture(row) ? row.meta?.outline_tag || "auto" : conceptPad.outlineTag;
}

function conceptStyleMoved(row = selectedConceptRow()) {
  if (!row) return false;
  const palMoved = typeof ppalSig === "function" && ppalSig(conceptPad.swapPal) !== ppalSig(conceptPad.savedSwapPal);
  return conceptSlidersMoved(row) || palMoved || conceptOutlineTag(row) !== (row.meta?.outline_tag || "auto");
}

function conceptHasPendingStyle(row = selectedConceptRow()) {
  if (!row || !conceptPad.previewUrl || conceptPad.previewId !== row.id) return false;
  const slidersPend = styleValuesDiffer(conceptPad.previewValues, conceptPad.savedValues, conceptStyleSliders(row));
  const palPend = typeof ppalSig === "function" && ppalSig(conceptPad.previewSwapPal) !== ppalSig(conceptPad.savedSwapPal);
  return slidersPend || palPend || conceptPad.previewOutlineTag !== (row.meta?.outline_tag || "auto");
}

function conceptPreviewMatchesPad(row = selectedConceptRow()) {
  if (!row || !conceptPad.previewUrl || conceptPad.previewId !== row.id) return false;
  const usesImg2Img = conceptRedraw.fromPicture(row);
  if (conceptPad.previewUseImg2Img !== usesImg2Img) return false;
  const slidersMatch = !styleValuesDiffer(conceptPad.previewValues, conceptPad.values, conceptStyleSliders(row));
  const palMatch = typeof ppalSig === "function" && ppalSig(conceptPad.previewSwapPal) === ppalSig(conceptPad.swapPal);
  const denoiseMatch = !usesImg2Img || Math.abs(conceptPad.previewDenoise - conceptActiveDenoise(row)) <= 0.005;
  return slidersMatch && palMatch && denoiseMatch && conceptPad.previewOutlineTag === conceptOutlineTag(row);
}

function clearConceptStylePreview() {
  conceptPad.previewId = null;
  conceptPad.previewUrl = null;
  conceptPad.previewImageB64 = null;
  conceptPad.previewAlready1x = false;
  conceptPad.previewSeed = null;
  conceptPad.previewTransparent = false;
  conceptPad.previewSwapPal = { source: "none" };
  conceptPad.compareOrig = false;
}

// The Style tool (S): shared-2d/image_style.js on the concepts. A concept that was not edited is restyled from its
// seed, and the Palette tool's swap is part of what its preview draws.
const conceptStyle = pictureStyle({
  ...conceptPicture,
  state: conceptPad,
  host: () => $("concept-style-host"),
  redraw: () => {
    renderConceptPadUi();
    xsRender("concept");
  },
  pixel: () => styleIsPixel(selectedConceptRow()),
  saved: () => conceptPad.savedValues,
  ...conceptRedraw,
  status: () => ({ moved: conceptStyleMoved(), matches: conceptPreviewMatchesPad(), reroll: isConceptStyleReroll() }),
  preview: drawConceptStyle,
  changed: () => {
    renderConceptPadUi();
    xsRender("concept");
  },
  released: ({ before }) => commitConceptStyle("Style sliders", { ...captureTuneSnapshot(), values: { ...before } }),
  listChanged: () => {
    if (!conceptStyleMoved()) clearConceptStylePreview();
    conceptGenSliders?.render();
  },
  reset: resetConceptStyleToSaved,
});

function openConceptStyle(item) {
  if (typeof xsCompare !== "undefined") xsCompare.cutOn = false;
  syncPadFromRow(item.data);
  conceptStyle.open(conceptPictureKey(item.id), item.data);
}

function openConceptPalette(item) {
  if (!item) return conceptPalette.close();
  if (typeof xsCompare !== "undefined") xsCompare.cutOn = false;
  syncPadFromRow(item.data);
  conceptPalette.open();
}

function isConceptStyleReroll(row = selectedConceptRow()) {
  return Boolean(row && conceptRedraw.fromPicture(row) && conceptPreviewMatchesPad(row) && conceptHasPendingStyle(row));
}

function renderConceptPadUi() {
  const row = selectedConceptRow();
  const hasPending = conceptHasPendingStyle(row);
  if (conceptPad.saveCopyBtn) {
    const hasInpaint = typeof conceptHasPendingInpaint === "function" && conceptHasPendingInpaint(row);
    const hasOutline = conceptHasPendingOutline(row);
    conceptPad.saveCopyBtn.hidden = !(hasPending || hasInpaint || hasOutline);
    conceptPad.saveCopyBtn.disabled = !!uiState.busy || conceptPad.previewing;
  }
  renderConceptPaletteButtons();
  conceptStyle.sync();
  conceptPalette.render();
}

function rowStyleValues(m, prefix = "") {
  const values = styleValuesFromPayload(m[`${prefix}style_sliders`] ?? m.style_sliders);
  const x = m[`${prefix}style_x`] ?? m.style_x ?? 0;
  const y = m[`${prefix}style_y`] ?? m.style_y ?? 0;
  return { values: { ...values, look: clampPixelStyle(x), render: clampPixelStyle(y) } };
}

function syncPadFromRow(row) {
  if (!row) {
    conceptPad.conceptId = null;
    conceptPad.genValues = {};
    conceptPad.savedValues = {};
    conceptPad.savedSwapPal = { source: "none" };
    conceptPad.swapPal = { source: "none" };
    clearConceptStylePreview();
    renderConceptPadUi();
    return;
  }
  const m = row.meta || {};
  const saved = rowStyleValues(m);
  const gen = rowStyleValues(m, "gen_");
  const savedSwap = (row.post_cfg && row.post_cfg.palette_swap && row.post_cfg.palette_swap.source)
    ? row.post_cfg.palette_swap
    : { source: "none" };
  const changedConcept = conceptPad.conceptId !== row.id;
  conceptPad.conceptId = row.id;
  conceptPad.genValues = gen.values;
  conceptPad.savedValues = saved.values;
  conceptPad.savedSwapPal = savedSwap;
  if (changedConcept || !conceptHasPendingStyle(row)) {
    conceptPad.values = { ...saved.values };
    conceptPad.outlineTag = m.outline_tag || "auto";
    conceptPad.swapPal = savedSwap;
    if (changedConcept) {
      conceptPad.keepEdits = true;
      clearConceptStylePreview();
    }
  }
  renderConceptPadUi();
}

function captureTuneSnapshot() {
  return {
    values: { ...conceptPad.values },
    outlineTag: conceptPad.outlineTag,
    previewOutlineTag: conceptPad.previewOutlineTag,
    keepEdits: conceptPad.keepEdits,
    denoise: conceptPad.denoise,
    styleDenoise: conceptPad.styleDenoise,
    swapPal: conceptPad.swapPal ? JSON.parse(JSON.stringify(conceptPad.swapPal)) : { source: "none" },
    previewId: conceptPad.previewId,
    previewValues: { ...conceptPad.previewValues },
    previewDenoise: conceptPad.previewDenoise,
    previewUseImg2Img: conceptPad.previewUseImg2Img,
    previewSwapPal: conceptPad.previewSwapPal ? JSON.parse(JSON.stringify(conceptPad.previewSwapPal)) : null,
    previewUrl: conceptPad.previewUrl,
    previewImageB64: conceptPad.previewImageB64,
    previewAlready1x: conceptPad.previewAlready1x,
    previewSeed: conceptPad.previewSeed,
    previewTransparent: conceptPad.previewTransparent,
    compareOrig: conceptPad.compareOrig,
  };
}

async function restoreTuneSnapshot(snap, redraw = true) {
  const curRow = selectedConceptRow();
  conceptPad.values = { ...snap.values };
  conceptPad.outlineTag = snap.outlineTag;
  conceptPad.previewOutlineTag = snap.previewOutlineTag;
  if (typeof snap.keepEdits === "boolean") conceptPad.keepEdits = snap.keepEdits;
  if (typeof snap.denoise === "number") conceptPad.denoise = snap.denoise;
  if (typeof snap.styleDenoise === "number") conceptPad.styleDenoise = snap.styleDenoise;
  conceptPad.swapPal = snap.swapPal ? JSON.parse(JSON.stringify(snap.swapPal)) : { source: "none" };
  if (snap.previewUrl && curRow && snap.previewId === curRow.id) {
    conceptPad.previewId = snap.previewId;
    conceptPad.previewValues = { ...snap.previewValues };
    conceptPad.previewDenoise = snap.previewDenoise ?? conceptActiveDenoise(curRow);
    conceptPad.previewUseImg2Img = Boolean(snap.previewUseImg2Img);
    conceptPad.previewSwapPal = snap.previewSwapPal ? JSON.parse(JSON.stringify(snap.previewSwapPal)) : null;
    conceptPad.previewUrl = snap.previewUrl;
    conceptPad.previewImageB64 = snap.previewImageB64 ?? null;
    conceptPad.previewAlready1x = Boolean(snap.previewAlready1x);
    conceptPad.previewSeed = snap.previewSeed ?? null;
    conceptPad.previewTransparent = Boolean(snap.previewTransparent);
    conceptPad.compareOrig = snap.compareOrig;
  } else {
    clearConceptStylePreview();
    if (redraw && conceptStyleMoved(curRow)) await conceptStyle.auto();
  }
  if (conceptPalette.active()) {
    conceptPalette.render();
    if (typeof ppal !== "undefined" && ppal.open) ppalRender();
  }
  renderConceptPadUi();
  renderConceptPaletteButtons();
  xsRender("concept");
}

async function commitConceptStyle(what, beforeSnap) {
  if (!conceptStyleMoved()) clearConceptStylePreview();
  await conceptStyle.auto();
  renderConceptPadUi();
  recordConceptPreview(what, beforeSnap);
}

// Slider and pick changes are steps only when they change the picture.
function recordConceptPreview(what, beforeSnap) {
  if (beforeSnap.previewUrl !== captureTuneSnapshot().previewUrl) pushConceptStep(what, beforeSnap);
  else xsRender("concept");
}

// A hand edit of the palette is a step even when no picture changes.
function pushConceptStep(what, beforeSnap) {
  const afterSnap = captureTuneSnapshot();
  xsPushStep("concept", {
    what,
    styleEdit: true,
    undo: () => restoreTuneSnapshot(beforeSnap, false),
    redo: () => restoreTuneSnapshot(afterSnap, false),
  });
  xsRender("concept");
}

function restoreConceptStyleValues(row) {
  conceptPad.values = { ...conceptPad.savedValues };
  conceptPad.outlineTag = row.meta?.outline_tag || "auto";
  conceptPad.swapPal = conceptPad.savedSwapPal;
}

function resetConceptStyleToSaved() {
  const row = selectedConceptRow();
  if (!row) return;
  const before = captureTuneSnapshot();
  restoreConceptStyleValues(row);
  if (conceptPalette.active()) ppalRender();
  commitConceptStyle("Reset style", before);
}

// Draws the moved sliders and the palette swap on the selected concept: whether it did.
async function drawConceptStyle(args) {
  const row = selectedConceptRow();
  if (!row || !conceptStyleMoved(row)) {
    clearConceptStylePreview();
    return false;
  }
  const targetValues = { ...conceptPad.values };
  const targetOutline = conceptOutlineTag(row);
  const targetSwap = conceptPad.swapPal && conceptPad.swapPal.source ? conceptPad.swapPal : { source: "none" };
  const targetId = row.id;
  const usesImg2Img = conceptRedraw.fromPicture(row);
  const targetDenoise = conceptActiveDenoise(row);
  const pendingCut = pictureEditUrl("concept", targetId, "cut");
  const out = await pictureJob("Updating style…", "style", () => ps.runJob(uiState.busyLabel, "concept.style_preview", {
    result_id: targetId,
    ...styleRequest(targetValues, conceptPad.list),
    outline_tag: targetOutline,
    palette_swap: targetSwap,
    use_img2img: usesImg2Img,
    ...(usesImg2Img ? { denoise: targetDenoise } : {}),
    ...args,
    ...(pendingCut ? { cutout_b64: pendingCut.replace(/^data:[^;]+;base64,/, "") } : {}),
  }, { toast: false, rethrow: true, syncState: false }));
  if (!out?.preview_b64 || selectedConceptRow()?.id !== targetId) return false;
  const canCacheRaw = Boolean(out.preview_transparent || row.post_cfg?.remove_bg === false);
  Object.assign(conceptPad, {
    previewId: targetId,
    previewValues: targetValues,
    previewOutlineTag: targetOutline,
    previewDenoise: targetDenoise,
    previewUseImg2Img: out.restyle_mode ? out.restyle_mode === "img2img" : usesImg2Img,
    previewSwapPal: targetSwap,
    previewUrl: `data:image/png;base64,${out.preview_b64}`,
    previewImageB64: canCacheRaw ? (out.image_b64 || out.preview_b64 || null) : null,
    previewAlready1x: Boolean(out.already1x),
    previewSeed: out.seed ?? null,
    previewTransparent: Boolean(out.preview_transparent),
    compareOrig: false,
  });
  return true;
}

async function applyConceptStyle(asCopy = false) {
  const row = selectedConceptRow();
  if (!row || !conceptHasPendingStyle(row) || uiState.busy) return;
  const targetId = row.id;
  const swap = conceptPad.previewSwapPal && conceptPad.previewSwapPal.source ? conceptPad.previewSwapPal : { source: "none" };
  const payload = {
    result_id: targetId,
    ...styleRequest(conceptPad.previewValues, conceptPad.list),
    outline_tag: conceptPad.previewOutlineTag,
    palette_swap: swap,
    as_copy: !!asCopy,
    use_img2img: conceptPad.previewUseImg2Img,
    ...(conceptPad.previewUseImg2Img ? { denoise: conceptPad.previewDenoise } : {}),
    ...(conceptPad.previewSeed != null ? { seed: conceptPad.previewSeed } : {}),
    ...(conceptPad.previewImageB64 ? {
      image_b64: conceptPad.previewImageB64,
      already1x: conceptPad.previewAlready1x,
    } : {}),
  };
  setBusy(true, asCopy ? "Saving styled copy…" : "Applying style…", "style");
  try {
    const out = await ps.runJob(uiState.busyLabel, "concept.style_apply", payload, {
      toast: false,
      rethrow: true,
      syncState: false,
    });
    if (out.interrupted) {
      notifyStopped();
      return;
    }
    clearConceptStylePreview();
    await applySessionSnapshot(out);
    toast(asCopy ? "Saved styled copy." : "Style applied.");
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
    renderConceptPadUi();
    xsRender("concept");
  }
}

function initConceptControls() {
  defineConceptScreen();
  initConceptGenStylePad();
  initConceptStyleRefs();
  $("concept-gen-palette-btn")?.addEventListener("click", () => {
    if (xsStates.get("concept")?.tool === "palette") xsTool("concept", null);
    ppalOpenFor(conceptGenPaletteScope());
  });
  conceptMpCtl()?.bind();
  for (const id of ["concept-auto-tags", "concept-auto-avoid"]) xsAutoTagsInit(id, schedulePromptPreview);
  for (const id of ["char-name", "char-notes"]) {
    $(id).addEventListener("change", () => syncIdentityFromForm({ projectOnly: true }).catch(err => toast(err.message, true)));
  }
  $("char-appearance").addEventListener("input", clearConceptNudge);
  for (const id of ["char-gender", "char-appearance"]) {
    $(id).addEventListener("change", () => {
      if (!conceptHasList()) {
        syncIdentityFromForm({ projectOnly: false }).catch(err => toast(err.message, true));
      }
    });
  }
  $("concept-use-pixel-lora").addEventListener("change", () => {
    syncStyleStrengthUi();
    conceptGenSliders?.render();
    schedulePromptPreview();
  });
  syncConceptSize();
  renderConceptGenControls();
  renderConceptPadUi();
}

function ensurePromptPreviewUi() {
  [
    ["concept", "prompt", "concept-advanced"],
  ].forEach(([kind, inputId, advancedId]) => {
    if ($(`${kind}-final-prompt`)) return;
    const input = $(inputId);
    const advanced = $(advancedId);
    if (!advanced) return;
    const box = document.createElement("div");
    box.className = "final-prompt";
    box.setAttribute("role", "note");
    box.setAttribute("aria-label", "Final prompt");
    box.innerHTML =
      `<div id="${kind}-final-prompt" class="final-prompt-text mono-dim"></div>`;
    advanced.appendChild(box);
    if (input) input.addEventListener("input", schedulePromptPreview);
  });
  ["char-gender", "char-appearance", "char-name", "negative", "post-rembg", "anima-lora"].forEach((id) => {
    const el = $(id);
    if (el && !el.dataset.uxbPreview) {
      el.dataset.uxbPreview = "1";
      el.addEventListener("input", schedulePromptPreview);
      el.addEventListener("change", schedulePromptPreview);
    }
  });
}

let _promptPreviewTimer = null;
function schedulePromptPreview() {
  clearTimeout(_promptPreviewTimer);
  _promptPreviewTimer = setTimeout(refreshPromptPreviews, 250);
}

function renderFinalPrompt(outEl, promptText, { conflict, genderTag, note } = {}) {
  if (!outEl) return;
  outEl.innerHTML = "";
  const head = document.createElement("div");
  head.className = "final-prompt-head";
  head.textContent = "Final prompt:";
  const body = document.createElement("div");
  body.className = "final-prompt-body";
  body.textContent = promptText || "(empty)";
  outEl.append(head, body);
  if (conflict) {
    const warn = document.createElement("div");
    warn.className = "final-prompt-warn";
    warn.textContent = `The prompt says "${conflict}" but the Identity is "${genderTag}". The prompt wins; edit it to change the character.`;
    outEl.appendChild(warn);
  }
  if (note) {
    const el = document.createElement("div");
    el.className = "final-prompt-note";
    el.textContent = note;
    outEl.appendChild(el);
  }
}

function buildPromptPreviewQuery(f) {
  const kind = "concept";
  const q = new URLSearchParams({
    kind,
    gender_tag: f.gender_tag,
    appearance_tags: f.appearance_tags,
  });
  if (!$("prompt")) return null;
  q.set("prompt", $("prompt").value);
  q.set("negative", $("negative").value);
  q.set("character_name", f.character_name);
  q.set("variant", uiState.activeVariant || "default");
  q.set("remove_bg", String($("post-rembg") ? $("post-rembg").checked : true));
  // Sliders are not prompt text: the preview shows the prompt without them.
  for (const [k, v] of Object.entries(conceptStyleArgs())) if (k !== "style_sliders") q.set(k, String(v));
  const sz = conceptImageSize();
  const usePix = $("concept-use-pixel-lora")?.checked;
  q.set("limited_palette", String(!!usePix && isLimitedPaletteTag(conceptGen.palette, false, Math.max(sz.width, sz.height))));
  if (f.category) q.set("category", f.category);
  if (f.view) q.set("view", f.view);
  const over = xsAutoTagsValue("concept-auto-tags");
  if (over !== undefined) q.set("auto_tags", over);
  return q;
}

async function refreshPromptPreviews() {
  ensurePromptPreviewUi();
  const kind = "concept";
  const q = buildPromptPreviewQuery($("card-identity") ? identityFormValues() : uiState.character);
  if (!q) return;
  const out = $(`${kind}-final-prompt`);
  try {
    const args = Object.fromEntries(q);
    for (const key of ["remove_bg", "limited_palette", "use_tpose_lora", "use_pixel_lora"]) {
      if (args[key] !== undefined) args[key] = args[key] === "true";
    }
    for (const key of ["style_x", "style_y", "lora_strength", "extra_lora_strength"]) {
      if (args[key] !== undefined) args[key] = Number(args[key]);
    }
    const r = await ps.call("prompt.preview", args);
    xsAutoTagsSync("concept-auto-tags", r.auto_tags);
    xsAutoTagsSync("concept-auto-avoid", r.auto_negative);
    renderFinalPrompt(out, r.prompt, { conflict: r.conflict, genderTag: r.gender_tag });
  } catch (_) {
    if (out) out.textContent = "";
  }
}

window.addEventListener("DOMContentLoaded", () => {
  ensurePromptPreviewUi();
  schedulePromptPreview();
});

/* ---- The Concept screen: newest on the left, Card 3 reflects selected concept ---- */

function conceptItems() {
  const rows = uiState.concepts || [];
  return rows.map((row, i) => {
    const pal = row.palette && row.palette.source !== "none" ? row.palette : null;
    const crownPart = row.id === uiState.mainConceptId
      ? (uiState.mainConceptPinned ? "Main concept (pinned)" : "Main concept (latest)")
      : `Concept ${i + 1}`;
    const title = pal ? `${crownPart} · ${pal.name}` : crownPart;
    const inpaintThumb = conceptTries.url(conceptPictureKey(row.id));
    const outlineThumb = conceptOutline.url(conceptPictureKey(row.id));
    return {
      id: row.id,
      label: `Concept ${i + 1}`,
      tileLabel: `#${i + 1}`,
      thumb: outlineThumb || inpaintThumb || row.url,
      seed: row.seed,
      title: [title, row.meta?.pixel_lora_file].filter(Boolean).join(" \u00b7 "),
      palette: pal,
      data: row,
    };
  }).reverse();
}

function conceptGenerating() {
  return uiState.busyKind === "concept" && ps.busy();
}

function renderConceptGenerateLabel() {
  const btn = $("btn-gen-concept");
  if (!btn) return;
  const running = conceptGenerating();
  btn.textContent = running ? "Reroll" : uiState.selectedConceptId ? "New" : "Generate";
  btn.disabled = uiState.busy && !running;
}

function renderConceptView() {
  xsRefresh("concept");
  const s = xsStates.get("concept");
  const want = uiState.selectedConceptId || null;
  if (s && want !== s.synced) {
    s.synced = want;
    if (s.sel !== want) xsSelect("concept", want);
  }
  renderConceptGenerateLabel();
  renderConceptNext();
  renderConceptGenControls();
  renderConceptStyleRefs();
  renderConceptPadUi();
}

const STYLE_REF_MAX = 3;

function styleRefIconSvg(id) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "ps-ico");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", `#${id}`);
  svg.appendChild(use);
  return svg;
}

function renderConceptStyleRefs() {
  const wrap = $("concept-style-ref-wrap");
  if (!wrap) return;
  const refs = Array.isArray(uiState.styleRefs) ? uiState.styleRefs : [];
  const pullRow = $("style-ref-pull-row");
  if (pullRow) pullRow.hidden = refs.length === 0;

  const hasConcept = Boolean(uiState.selectedConceptId || uiState.mainConceptId);
  const busy = Boolean(uiState.busy);
  const emptyRow = $("style-ref-empty-row");
  const activeBox = $("style-ref-active-box");
  if (emptyRow) emptyRow.hidden = refs.length > 0;
  if (activeBox) activeBox.hidden = refs.length === 0;

  const btnFile = $("btn-style-ref-file");
  const btnConcept = $("btn-style-ref-concept");
  if (btnFile) btnFile.disabled = busy;
  if (btnConcept) btnConcept.disabled = busy || !hasConcept;

  const countEl = $("style-ref-count");
  if (countEl) countEl.textContent = `(${refs.length}/${STYLE_REF_MAX})`;
  const clearBtn = $("btn-style-ref-clear");
  if (clearBtn) clearBtn.disabled = busy || refs.length === 0;

  const strip = $("style-ref-strip");
  if (strip) {
    strip.textContent = "";
    for (const ref of refs) {
      const thumb = document.createElement("div");
      thumb.className = "style-ref-thumb";
      if (ref.label) thumb.title = ref.label;
      if (ref.url) {
        const img = document.createElement("img");
        img.src = ref.url;
        img.alt = ref.label || "Style reference";
        thumb.appendChild(img);
      }
      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "style-ref-rm";
      rm.textContent = "×";
      rm.title = "Remove style reference";
      rm.setAttribute("aria-label", "Remove style reference");
      rm.disabled = busy;
      rm.addEventListener("click", () => removeStyleRef(ref.id));
      thumb.appendChild(rm);
      strip.appendChild(thumb);
    }
    if (refs.length < STYLE_REF_MAX) {
      const fileTile = document.createElement("button");
      fileTile.type = "button";
      fileTile.className = "style-ref-tile-btn";
      fileTile.title = "Add an image file from disk";
      fileTile.disabled = busy;
      fileTile.append(styleRefIconSvg("ps-icon-folder"), Object.assign(document.createElement("span"), { textContent: "File" }));
      fileTile.addEventListener("click", () => $("file-style-ref")?.click());
      strip.appendChild(fileTile);

      const conceptTile = document.createElement("button");
      conceptTile.type = "button";
      conceptTile.className = "style-ref-tile-btn";
      conceptTile.title = "Use the currently viewed concept";
      conceptTile.disabled = busy || !hasConcept;
      conceptTile.append(styleRefIconSvg("ps-icon-pick"), Object.assign(document.createElement("span"), { textContent: "Concept" }));
      conceptTile.addEventListener("click", addStyleRefFromConcept);
      strip.appendChild(conceptTile);
    }
  }

  const pull = Number.isFinite(Number(uiState.styleRefStrength)) ? Number(uiState.styleRefStrength) : 0;
  document.querySelectorAll("#style-ref-pull-seg button[data-style-pull]").forEach((btn) => {
    const val = parseFloat(btn.dataset.stylePull);
    const isNear = Math.abs(val - pull) < 0.15;
    btn.classList.toggle("active", isNear);
    btn.disabled = busy;
  });
}

async function addStyleRefFile(file) {
  if (!file) return;
  setBusy(true, "Adding style reference…");
  try {
    const st = await ps.call("concept.style_ref.add", {
      image_b64: await fileBase64(file),
      label: file.name || "Style ref",
    });
    await applySessionSnapshot(st);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
    const input = $("file-style-ref");
    if (input) input.value = "";
  }
}

async function addStyleRefFromConcept() {
  const cid = uiState.selectedConceptId || uiState.mainConceptId;
  if (!cid) return;
  setBusy(true, "Adding style reference…");
  try {
    const st = await ps.call("concept.style_ref.add", { concept_id: cid });
    await applySessionSnapshot(st);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function removeStyleRef(id) {
  if (!id) return;
  setBusy(true, "Removing style reference…");
  try {
    const st = await ps.call("concept.style_ref.remove", { id });
    await applySessionSnapshot(st);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function clearStyleRefs() {
  setBusy(true, "Clearing style references…");
  try {
    const st = await ps.call("concept.style_ref.remove", { clear: true });
    await applySessionSnapshot(st);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function setStyleRefPull(val) {
  try {
    const st = await ps.call("pixel.config", { style_ref_strength: val });
    await applySessionSnapshot(st);
  } catch (err) {
    toast(err.message, true);
  }
}

function initConceptStyleRefs() {
  const wrap = $("concept-style-ref-wrap");
  if (!wrap || wrap.dataset.boundStyleRef) return;
  wrap.dataset.boundStyleRef = "1";
  $("btn-style-ref-file")?.addEventListener("click", () => $("file-style-ref")?.click());
  $("btn-style-ref-concept")?.addEventListener("click", addStyleRefFromConcept);
  $("btn-style-ref-clear")?.addEventListener("click", clearStyleRefs);
  $("file-style-ref")?.addEventListener("change", (e) => addStyleRefFile(e.target.files?.[0]));
  document.querySelectorAll("#style-ref-pull-seg button[data-style-pull]").forEach((btn) => {
    btn.addEventListener("click", () => setStyleRefPull(parseFloat(btn.dataset.stylePull)));
  });
  wrap.addEventListener("dragover", (e) => {
    if (uiState.busy) return;
    e.preventDefault();
    wrap.classList.add("is-drop");
  });
  wrap.addEventListener("dragleave", (e) => {
    if (!wrap.contains(e.relatedTarget)) wrap.classList.remove("is-drop");
  });
  wrap.addEventListener("drop", (e) => {
    e.preventDefault();
    wrap.classList.remove("is-drop");
    if (uiState.busy) return;
    const file = Array.from(e.dataTransfer?.files || []).find((f) => f.type.startsWith("image/"));
    if (file) addStyleRefFile(file);
  });
}

function renderConceptNext() {
  const started = (uiState.variants || []).some(o => o.has_tpose || o.has_hp_mesh || o.has_lp_mesh || o.has_final_mesh);
  ps.suggestScreen("3d", !!uiState.mainConceptId && !started);
}

// The card is a draft for the next concept: it follows the settings it was filled from, not the picture being looked at.
function fillConceptCards(row, force = false) {
  const st = uiState.lastSnapshot;
  const meta = row?.meta || st.meta;
  const removeBg = row?.post_cfg?.remove_bg ?? st.post_cfg?.remove_bg;
  const fields = {
    "char-gender": meta.gender_tag ?? st.character.gender_tag,
    "char-appearance": meta.appearance_tags ?? st.character.appearance_tags,
    prompt: meta.prompt || "",
    negative: meta.negative || "",
  };
  for (const [id, value] of Object.entries(fields)) {
    const input = $(id);
    if (force || input.value === uiState.conceptFields?.[id] && input.value !== value) input.value = value;
  }
  clearConceptNudge();
  uiState.conceptFields = fields;
  uiState.conceptSettingsId = row?.id;
  const settings = JSON.stringify([meta, removeBg]);
  if (!force && settings === uiState.conceptSettings) return;
  uiState.conceptSettings = settings;
  $("post-rembg").checked = removeBg !== false;
  xsAutoTagsSet("concept-auto-tags", meta.auto_tags);
  xsAutoTagsSet("concept-auto-avoid", meta.auto_negative);
  const lora = meta.lora_file ?? uiState.availableDefaultLora;
  $("concept-use-pixel-lora").checked = isLockedStyleLora(lora) && !!lora;
  showSavedStyleLora(meta.extra_lora_file);
  $("anima-lora").strengths = new Map(Object.entries(meta.style_strengths ?? {}));
  $("lora-strength").value = meta.extra_lora_strength ?? $("lora-strength").defaultValue;
  conceptGen.outlineTag = meta.outline_tag || "auto";
  conceptGen.paletteTag = meta.palette_tag || "auto";
  conceptGen.values = rowStyleValues(meta).values;
  conceptGen.palette = meta.palette?.source ? meta.palette : { source: "none" };
  if (meta.width && meta.height) {
    $("concept-aspect").value = tposeAspectIdForSize(meta.width, meta.height);
    $("concept-megapixels").value = Math.max(0.25, Math.min(2, Math.round(meta.width * meta.height / 250000) / 4));
    xsSyncSegs();
  }
  syncStyleStrengthUi();
  syncConceptSize();
  renderConceptGenControls();
  if (typeof autoGrowAllTextareas === "function") autoGrowAllTextareas();
  schedulePromptPreview();
}

function useConceptSettings(row) {
  fillConceptCards(row, true);
  toast("Its settings are in the cards.");
}

function reuseConceptSeed(item) {
  xsKeepSeed("concept", item.seed, item.label);
  toast(`The next concept keeps ${item.label}'s seed.`);
}

async function useConceptAsMain(id, pinned = true) {
  setBusy(true, pinned ? "Pinning main concept" : "Unpinning main concept");
  try {
    const body = pinned ? { result_id: id, pinned: true } : { pinned: false };
    const out = await ps.call("concepts.main", body);
    if (pinned) out.concept_result_id = id;
    await applySessionSnapshot(out);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function toggleConceptCrown(id) {
  const alreadyPinnedHere = id === uiState.mainConceptId && !!uiState.mainConceptPinned;
  await useConceptAsMain(id, !alreadyPinnedHere);
}

async function deleteConcept(item) {
  if (conceptPad.previewId === item.id) clearConceptStylePreview();
  const out = await ps.call("concepts.delete", { result_id: item.id });
  await applySessionSnapshot(out);
  return out.undo;
}

async function restoreConcept(token) {
  const out = await ps.call("concepts.restore", { token });
  out.concept_result_id = out.restored_concept_id;
  await applySessionSnapshot(out);
  return out.restored_concept_id;
}

/* ======================================================================== */
/* Concept Inpaint Tool (I): shared-2d/image_inpaint.js on the concepts     */
/* ======================================================================== */

const conceptInpaint = pictureInpaint({
  screen: "concept",
  save: () => ({
    action: "concept.inpaint_apply",
    args: (_target, id, entry) => ({ result_id: id, image_b64: entry.imageB64, seed: entry.seed, pixel_lora_file: entry.pixel_lora_file, already1x: entry.already1x, as_copy: false }),
  }),
  redraw: () => {
    renderConceptPadUi();
    xsRender("concept");
  },
  ...conceptPicture,
  host: () => $("concept-inpaint-host"),
  basePrompt: (key) => inpaintBasePrompt((uiState.concepts || []).find((row) => conceptPictureKey(row.id) === key)?.meta, uiState.character),
  styleRefs: () => uiState.styleRefs?.length,
  run: (key, args, { drawn, kept }) => {
    const from = drawn || kept?.url;
    return ps.runJob("Inpainting picture…", "concept.inpaint_preview", {
      result_id: key.slice("concept:".length), ...args, ...(from ? { base_image_b64: from.split(",")[1] } : {}),
    }, { toast: false, rethrow: true, syncState: false });
  },
  entry: (out) => ({ already1x: Boolean(out.already1x) }),
  copied: async (out, keys) => {
    xsStates.get("concept").steps.project(keys);
    await applySessionSnapshot(out);
    const item = selectedConceptItem();
    if (conceptInpaint.active() && item) conceptInpaint.open(conceptPictureKey(item.id), item.data);
  },
});
const conceptTries = conceptInpaint.tries;

function conceptHasPendingInpaint(row = selectedConceptRow()) {
  return Boolean(row && conceptTries.entry(conceptPictureKey(row.id)));
}

/* ======================================================================== */
/* Concept Outline Tool (O): shared-2d/image_outline.js on the concepts     */
/* ======================================================================== */

const conceptOutline = pictureOutline({
  host: () => $("concept-outline-host"),
  screen: "concept",
  sourceUrl: (_target, id) => {
    const row = (uiState.concepts || []).find((r) => r.id === id) || null;
    return pictureEditUrl("concept", id) || conceptTries.url(conceptPictureKey(id)) || row?.url || null;
  },
  save: () => ({ action: "concept.outline_apply", args: (_target, id, cfg) => ({ result_id: id, ...cfg, as_copy: false }) }),
  redraw: () => {
    renderConceptPadUi();
    xsRender("concept");
  },
});

function conceptHasPendingOutline(row = selectedConceptRow()) {
  return Boolean(row && conceptOutline.cfg(conceptPictureKey(row.id)));
}

async function saveConceptOutlineAsCopy() {
  const row = selectedConceptRow();
  if (!row || !conceptHasPendingOutline(row) || uiState.busy) return;
  const id = row.id;
  const cfg = conceptOutline.cfg(conceptPictureKey(id));
  setBusy(true, "Saving outlined copy…", "outline");
  try {
    const out = await ps.runJob("Saving outlined copy…", "concept.outline_apply", {
      result_id: id,
      ...cfg,
      as_copy: true,
    }, { toast: false, rethrow: true, syncState: false });
    if (out.interrupted) {
      notifyStopped();
      return;
    }
    const key = `outline:${conceptPictureKey(id)}`;
    if (ps.pending.keys("concept", id).includes(key)) ps.pending.drop([key]);
    conceptOutline.forget([key]);
    await applySessionSnapshot(out);
    if (conceptOutline.active()) openConceptOutline(selectedConceptItem());
    toast("Saved outlined copy.");
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
    renderConceptPadUi();
  }
}

function openConceptOutline(item) {
  if (!item) return conceptOutline.close();
  if (typeof xsCompare !== "undefined") xsCompare.cutOn = false;
  conceptOutline.open("concept", item.id);
}

function defineConceptScreen() {
  const frame = $("concept-frame");
  const img = $("concept-img");
  const upload = xsHud("Upload", () => $("file-concept").click());
  upload.dataset.lockBusy = "";
  upload.title = "Add a picture of your own (PNG, JPEG or WebP)";

  const saveCopy = xsHud("Save as Copy", () => {
    if (conceptHasPendingInpaint()) conceptInpaint.saveCopy(conceptPictureKey(selectedConceptRow().id));
    else if (conceptHasPendingStyle()) applyConceptStyle(true);
    else if (conceptHasPendingOutline()) saveConceptOutlineAsCopy();
  });
  saveCopy.id = "btn-concept-save-copy";
  saveCopy.hidden = true;
  conceptPad.saveCopyBtn = saveCopy;

  xsDefine("concept", {
    label: "Concept",
    what: "Concepts",
    busyKind: "concept",
    items: conceptItems,
    toggles: [
      XS_ZOOM,
      { id: "checker", label: "Checker", value: true },
    ],
    view: frame,
    before: (item) => item.data.url,
    tools: [PAINT_TOOL, CUT_TOOL, INPAINT_TOOL, STYLE_TOOL, PALETTE_TOOL, OUTLINE_TOOL],
    toolEls: (tool, _item) => (
      tool === "inpaint" ? [$("concept-inpaint-host")]
        : tool === "style" ? [$("concept-style-host")]
          : tool === "palette" ? [$("concept-palette-host")]
            : tool === "outline" ? [$("concept-outline-host")]
              : tool === "paint" ? [$("concept-paint-host")]
                : [$("concept-cutout-host")]
    ),
    onTool: (tool, item) => {
      if (tool !== "inpaint") conceptInpaint.close();
      if (tool !== "style") conceptStyle.close();
      if (tool !== "palette") conceptPalette.close();
      if (tool !== "outline") conceptOutline.close();
      if (tool !== "cut") frame._closeCutoutMode?.();
      if (tool !== "paint") frame._closePaintMode?.();
      if (tool === "inpaint") conceptInpaint.open(conceptPictureKey(item.id), item.data);
      else if (tool === "style") openConceptStyle(item);
      else if (tool === "palette") openConceptPalette(item);
      else if (tool === "outline") openConceptOutline(item);
      else if (tool === "paint") xsPaintTool(frame, "concept", "concept", tool, item);
      else if (tool === "cut") xsCutTool(frame, "concept", "concept", tool, item);
    },
    editStep: conceptTries.editStep,
    commitExtras: () => [saveCopy],
    edits: {
      count: () => (conceptHasPendingStyle() ? 1 : 0),
      pending: (it) => !!(it && conceptHasPendingStyle(it.data)),
      snapshot: () => captureTuneSnapshot(),
      restore: (snap) => restoreTuneSnapshot(snap),
      discard: () => {
        clearConceptStylePreview();
        const row = selectedConceptRow();
        if (row) {
          restoreConceptStyleValues(row);
        }
        if (conceptPalette.active()) {
          conceptPalette.render();
          if (typeof ppal !== "undefined" && ppal.open) ppalRender();
        }
        renderConceptPadUi();
      },
      apply: async () => {
        if (conceptHasPendingStyle()) {
          await applyConceptStyle(false);
        }
      },
    },
    onApplied: (keys) => {
      pictureDocsForget(keys);
      conceptInpaint.forget(keys);
      conceptOutline.forget(keys);
    },
    onProjectChange: () => {
      conceptStyle.clear();
      conceptPalette.close();
      conceptOutline.close();
      conceptInpaint.clear();
      conceptOutline.clear();
      frame._closePaintMode?.();
      pictureDocs.clear();
      clearConceptStylePreview();
      conceptPad.conceptId = null;
    },
    corner: {
      icon: () => "crown",
      marked: (it) => it.id === uiState.mainConceptId,
      active: (it) => it.id === uiState.mainConceptId && !!uiState.mainConceptPinned,
      faint: (it) => it.id === uiState.mainConceptId && !uiState.mainConceptPinned,
      title: (it) => (it.id !== uiState.mainConceptId ? "Pin as Main"
        : uiState.mainConceptPinned ? "Main concept (click to unpin)" : "Main concept (latest — click to pin)"),
      toggle: (it) => toggleConceptCrown(it.id),
    },
    onSelectResult(item) {
      uiState.selectedConceptId = item ? item.id : null;
      xsStates.get("concept").synced = uiState.selectedConceptId;
      clearConceptStylePreview();
      syncPadFromRow(item ? item.data : null);
      if (conceptStyle.active()) {
        if (item) conceptStyle.open(conceptPictureKey(item.id), item.data);
        else conceptStyle.close();
      }
      if (conceptPalette.active()) {
        openConceptPalette(item);
      } else if (typeof ppalScopeId === "function" && ppalScopeId() === "concept-tune") {
        ppalClose();
      }
      if (conceptOutline.active()) openConceptOutline(item);
      renderConceptGenerateLabel();
    },
    draw(_el, item, view) {
      $("concept-empty").hidden = !!(uiState.concepts || []).length;
      const showingStylePreview = !!(item && conceptHasPendingStyle(item.data) && !conceptPad.compareOrig);
      const opaqueStylePreview = showingStylePreview && !conceptPad.previewTransparent;
      const liveGenerating = !!(uiState.busy && uiState.busyKind === "concept");
      frame.classList.toggle("preview-rgb-bg", opaqueStylePreview);
      frame.classList.toggle("checkerboard", (!!item || liveGenerating) && !!view.checker && !opaqueStylePreview);
      renderConceptPadUi();
      const liveImg = $("concept-live-img");
      if (liveGenerating && liveImg && !liveImg.hidden && liveImg.getAttribute("src")) {
        xsSizeImg(frame, liveImg, view.zoom, "__live__");
      }
      if (!item) {
        img.hidden = true;
        img.removeAttribute("src");
        return;
      }
      const baseProcessedUrl = pictureEditUrl("concept", item.id) || conceptTries.url(conceptPictureKey(item.id)) || item.data.url;
      const outlineUrl = conceptOutline.url(conceptPictureKey(item.id), baseProcessedUrl);
      const url = showingStylePreview
        ? conceptPad.previewUrl
        : outlineUrl || baseProcessedUrl;
      if (img.getAttribute("src") !== url) img.src = url;
      img.hidden = false;
      xsSizeImg(frame, img, view.zoom, item.id);
      if (frame.classList.contains("is-paint-open")) frame._syncPaintItem?.(item);
    },
    remove: deleteConcept,
    restore: restoreConcept,
    download: (item) => item.data.asset_url,
    reuse: (item) => useConceptSettings(item.data),
    reseed: (item) => reuseConceptSeed(item),
    stripActions: (items) => {
      if (!items.length) return [upload];
      const all = document.createElement("a");
      all.className = "btn-like hud-btn";
      all.href = "/api/plugins/concept/concepts/export-zip";
      all.onclick = (event) => {
        event.preventDefault();
        ps.assets.download(all.getAttribute("href")).catch(err => ps.toast(err.message, true));
      };
      all.textContent = "Download All";
      return [upload, all];
    },
    makingLabel: () => `#${(uiState.concepts || []).length + 1}`,
  });
}

function conceptSubjectMissing() {
  if ($("char-appearance").value.trim()) return false;
  if (uiState.kind === "prop" && $("char-name").value.trim()) return false;
  const norm = (s) => String(s || "").replace(/\s+/g, " ").trim().toLowerCase();
  const d = uiState.promptDefaults || {};
  const untouched = [
    d.prompt,
    d.prop_prompt,
    $("prompt").defaultValue,
  ]
    .filter(Boolean)
    .map(norm);
  return untouched.includes(norm($("prompt").value));
}

function nudgeConceptSubject() {
  const field = $("char-appearance");
  const note = $("subject-nudge");
  note.textContent = uiState.kind === "prop" ? "Describe the object first." : "Describe the character first.";
  note.hidden = false;
  field.classList.remove("nudge");
  void field.offsetWidth;
  field.classList.add("nudge");
  field.scrollIntoView({ block: "center", behavior: "smooth" });
  field.focus();
}

function clearConceptNudge() {
  const field = $("char-appearance");
  if (!field.value.trim()) return;
  $("subject-nudge").hidden = true;
  field.classList.remove("nudge");
}

async function generateConcept(event) {
  const replace = conceptGenerating();
  if (uiState.busy && (!replace || event?.detail > 1)) return;
  if (conceptSubjectMissing()) return nudgeConceptSubject();
  if (!replace) {
    clearConceptStylePreview();
    setBusy(true, "Generating concept…", "concept");
  }
  try {
    if (!replace) await syncIdentityFromForm({ projectOnly: true });
    const f = identityFormValues();
    const out = await ps.runJob("Generating concept…", "concept.generate", {
        prompt: $("prompt").value,
        negative: $("negative").value,
        gender_tag: f.gender_tag,
        appearance_tags: f.appearance_tags,
        ...conceptStyleArgs(),
        style_strengths: Object.fromEntries($("anima-lora").strengths),
        auto_tags: xsAutoTagsValue("concept-auto-tags"),
        auto_negative: xsAutoTagsValue("concept-auto-avoid"),
        palette: conceptGen.palette,
        ...conceptImageSize(),
        seed: replace ? -1 : xsSeedValue("concept"),
        post_cfg: { remove_bg: $("post-rembg").checked },
    }, { ...conceptJobOptions, replace });
    if (replace) return;
    if (out.interrupted) {
      renderConceptView();
      notifyStopped();
      return;
    }
    if (out.character) {
      await applySessionSnapshot(out, { generated: true });
    } else {
      uiState.conceptUrl = out.concept_url ? await ps.assets.url(out.concept_url).catch(() => null) : null;
      uiState.conceptSize = out.size;
      uiState.lastSeed = out.seed;
      renderConceptView();
    }
    conceptGen.generatedSeed = out.seed;
    xsSyncSeed("concept");
    toast("Concept ready.");
  } catch (err) {
    renderConceptView();
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    if (!replace) setBusy(false);
  }
}

async function uploadConceptFile(file) {
  if (!file) return;
  setBusy(true, "Uploading concept…");
  try {
    const out = await ps.runJob("Uploading concept…", "concept.upload",
      { image_b64: await fileBase64(file), post_cfg: { remove_bg: $("post-rembg").checked } }, { toast: false, rethrow: true, syncState: false });
    if (!out || out.interrupted) return;
    if (out.character) {
      await applySessionSnapshot(out);
    } else {
      uiState.conceptUrl = out.concept_url ? await ps.assets.url(out.concept_url).catch(() => null) : null;
      uiState.conceptSize = out.size;
      renderConceptView();
    }
    toast("Concept image loaded.");
  } catch (err) {
    if (!isAbortError(err)) toast(err.message, true);
  } finally {
    setBusy(false);
    $("file-concept").value = "";
  }
}
