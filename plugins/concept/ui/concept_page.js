/* Bind the Concept panel to the sandboxed page API. */

let localBusy = false;
function renderBusy() {
  uiState.busy = localBusy || ps.busy();
  document.querySelectorAll("[data-lock-busy]").forEach(button => { button.disabled = uiState.busy; });
  renderConceptGenerateLabel();
  const running = uiState.busy && uiState.busyKind === "concept";
  $("concept-frame").classList.toggle("is-generating", running);
  $("concept-live-overlay").hidden = !running;
  if (!running) {
    $("concept-live-img").hidden = true;
    $("concept-live-img").removeAttribute("src");
    $("concept-live-wait").hidden = false;
    $("concept-live-wait").textContent = "Starting…";
  }
  xsRender("concept");
  xsSyncMenu();
  if (typeof renderConceptStyleRefs === "function") renderConceptStyleRefs();
  // the open tool's buttons get their readiness back (a mask to inpaint, a moved pad to preview)
  if (typeof renderConceptPadUi === "function") renderConceptPadUi();
  if (typeof conceptInpaint !== "undefined") conceptInpaint.sync();
}

function setBusy(on, label = "Working…", kind = "generic") {
  localBusy = on;
  if (on) uiState.lastProgressStep = 0;
  uiState.busyKind = on ? kind : "generic";
  uiState.busyLabel = label;
  renderBusy();
}

const conceptJobOptions = {
  toast: false,
  rethrow: true,
  syncState: false,
  onPreview(url, step) {
    uiState.lastProgressStep = step;
    if (!url) return;
    xsLivePreview("concept", url);
    if (uiState.busyKind !== "concept") return;
    const img = $("concept-live-img");
    const firstFrame = img.hidden;
    img.src = url;
    img.hidden = false;
    $("concept-live-wait").hidden = true;
    const frame = $("concept-frame");
    if (frame) {
      if (firstFrame) {
        const view = (typeof xsStates !== "undefined" && xsStates.get("concept")?.view) || { zoom: "fit" };
        delete frame.dataset.xsZoom;
        if (typeof xsSizeImg === "function") xsSizeImg(frame, img, view.zoom, "__live__");
      } else {
        frame._reapplyZoom?.();
      }
    }
  },
};

const isProp = () => uiState.kind === "prop";

function swapAttr(el, attr, propValue) {
  if (!el) return;
  const key = `char${attr[0].toUpperCase()}${attr.slice(1)}`;
  const cur = el.getAttribute(attr) || "";
  if (isProp()) {
    if (cur !== propValue) el.dataset[key] = cur;
    el.setAttribute(attr, propValue);
  } else if (el.dataset[key] !== undefined && cur === propValue) {
    el.setAttribute(attr, el.dataset[key]);
  }
}

function identityExtras() {
  if (!isProp()) return {};
  return {
    category: $("prop-category")?.value || "other",
    view: $("prop-view")?.value || "auto",
  };
}

function identitySame(f, c) {
  if (!isProp()) return true;
  return (f.category || "other") === (c.category || "other") && (f.view || "auto") === (c.view || "auto");
}

async function saveObjectFields() {
  try {
    const st = await ps.call("character.meta", identityFormValues());
    await applySessionSnapshot(st);
  } catch (err) {
    toast(err.message, true);
  }
}

window.PropsUI = { identityExtras, identitySame };

function applySessionSnapshot(st, { generated = false } = {}) {
  return xsLoadSnapshot(st, () => ps.call("character.state"), (state, current) => renderConceptSnapshot(state, current, generated));
}

async function renderConceptSnapshot(st, current, generated) {
  const rawConcepts = st.concepts || [];
  const concepts = await Promise.all(rawConcepts.map(async row => ({
    ...row, asset_url: row.url,
    url: await ps.assets.url(row.url),
  })));
  if (!current()) return;
  const rawStyleRefs = Array.isArray(st.style_refs) ? st.style_refs : [];
  const styleRefs = await Promise.all(rawStyleRefs.map(async row => ({
    ...row,
    asset_url: row.url,
    url: row.url ? await ps.assets.url(row.url).catch(() => null) : null,
  })));
  if (!current()) return;
  const mainIdx = st.concept_url ? rawConcepts.findIndex(r => r.url === st.concept_url) : -1;
  const conceptUrl = mainIdx >= 0 ? concepts[mainIdx].url : (st.concept_url ? await ps.assets.url(st.concept_url).catch(() => null) : null);
  if (!current()) return;
  const sameProject = st.project?.path === uiState.project.path;
  if (!sameProject) {
    conceptGen.generatedSeed = st.seed;
    xsSyncSeed("concept");
  }
  xsRestoreSeeds(st, sameProject ? uiState.lastSnapshot : null);
  uiState.lastSnapshot = st;
  if (!sameProject) uiState.selectedConceptId = undefined;
  if (typeof st.kind === "string") {
    uiState.kind = st.kind === "prop" ? "prop" : "character";
    document.body.classList.toggle("kind-prop", uiState.kind === "prop");
  }
  swapAttr($("char-name"), "placeholder", "e.g. Toon Tank");
  swapAttr($("char-appearance"), "placeholder", "wooden treasure chest, iron bands, brass lock");
  swapAttr($("char-notes"), "placeholder", "Optional notes about the object…");
  if (st.prop) uiState.prop = st.prop;
  uiState.concepts = concepts;
  uiState.styleRefs = styleRefs;
  uiState.styleRefStrength = Number.isFinite(Number(st.style_ref_strength)) ? Number(st.style_ref_strength) : 0;
  uiState.styleSliders = st.style_sliders;
  const prevMain = uiState.mainConceptId;
  uiState.mainConceptId = st.main_concept_id || null;
  uiState.mainConceptPinned = !!st.main_concept_pinned;
  const newMain = uiState.mainConceptId && uiState.mainConceptId !== prevMain ? uiState.mainConceptId : null;
  const selectedConcept = st.concept_result_id || newMain || uiState.selectedConceptId;
  uiState.selectedConceptId = uiState.concepts.some(v => v.id === selectedConcept) ? selectedConcept
    : uiState.selectedConceptId === null ? null : uiState.mainConceptId;
  uiState.conceptUrl = conceptUrl;
  uiState.conceptSize = st.concept_size;
  uiState.lastSeed = st.seed;
  uiState.activeVariant = st.active_variant;
  uiState.variants = st.variants;
  const shownId = uiState.selectedConceptId || uiState.mainConceptId;
  const shown = concepts.find(v => v.id === shownId);
  const refill = !sameProject || generated;
  const source = concepts.find(v => v.id === uiState.conceptSettingsId);
  // A deletion leaves the project's character alone, while Undo restores it: when the picture the cards
  // were filled from is gone and the character did not move, the words stay with the user.
  if (uiState.conceptSettingsId && !source && JSON.stringify(st.character) === JSON.stringify(uiState.character)) uiState.conceptFields = null;
  fillConceptCards(refill || newMain ? shown : source ?? shown, refill);
  syncPadFromRow(shown);
  renderCharacterIdentity(st.character, sameProject ? uiState.character : null);
  uiState.character = st.character;
  schedulePromptPreview();
  if (st.project) uiState.project = st.project;
  ppalNoteSnapshot();
  renderConceptView();
}

// Cut Out and Paint are tools of the screen (shared-2d/extra_screens.js), their edits pending; the live
// generation preview shares the picture's pan and zoom.
function initConceptPictureTools() {
  const frame = $("concept-frame");
  const picture = () => {
    const live = $("concept-live-img");
    const over = $("concept-live-overlay");
    return live && !live.hidden && over && !over.hidden ? live : $("concept-img");
  };
  const inpaintUrl = (target, id, look) => conceptTries.url(`${target}:${id}`, look);
  attachInlineZoomPan(frame, picture, null, null, {
    externalBarHost: $("concept-cutout-host"),
    pending: true,
    actions: { layers: "cutout.layers", save: "cutout.save" },
    zoomImages: () => [$("concept-img"), $("concept-live-img")],
    inpaintUrl,
  });
  attachPixelPaint(frame, picture, {
    externalBarHost: $("concept-paint-host"), inpaintUrl,
    palette: conceptShownPalette,
    save: () => ({ action: "concept.paint_save", args: (_target, id, image_b64) => ({ result_id: id, image_b64 }) }),
  });
}

async function refreshImageState() {
  await applySessionSnapshot();
}

window.addEventListener("DOMContentLoaded", () => {
  initImagePage();
  initConceptControls();
  xsSeedInit("concept", {
    form: conceptGen,
    action: "concept.seed_lock",
  });
  initCollapsibleStageCards();
  initInlineZoomFrames();
  initConceptPictureTools();
  xsBindSegs();
  $("btn-gen-concept").onclick = generateConcept;
  $("file-concept").onchange = e => uploadConceptFile(e.target.files[0]);
  $("prop-category").onchange = saveObjectFields;
  $("prop-view").onchange = saveObjectFields;
  $("post-rembg").onchange = schedulePromptPreview;
  $("anima-lora").onchange = () => {
    showSavedStyleLora($("anima-lora").value);
    syncStyleStrengthUi();
    schedulePromptPreview();
  };
  $("lora-strength").oninput = () => {
    syncStyleStrengthUi();
    schedulePromptPreview();
  };
  document.addEventListener("input", (ev) => {
    if (ev.target && ev.target.tagName === "TEXTAREA") autoGrowTextarea(ev.target);
  });
  document.querySelectorAll("details").forEach((det) => {
    det.addEventListener("toggle", () => {
      if (det.open) requestAnimationFrame(() => autoGrowAllTextareas(det));
    });
  });
  document.querySelectorAll("[data-open-guide]").forEach(el => {
    el.onclick = () => ps.navigate("guide");
  });
  ps.mount("screen.workbench", null, {
    toolbar: false,
    async mount() {
      await loadImageOptions();
      ps.on("state", () => refreshImageState().catch(err => toast(err.message, true)));
      await refreshImageState();
    },
    onShow() { xsRender("concept"); },
  });
  ps.on("busy", renderBusy);
  ps.on("pending", () => xsRender("concept"));
});
