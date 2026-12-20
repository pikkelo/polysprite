function getStopButtons() {
  return [
    $("btn-stop"),
    $("btn-tpose-stop-early"),
    $("btn-cancel-tpose"),
  ].filter(Boolean);
}

const liveMvState = {
  active: false,
  hasCubeContent: false,
  sawStrip: false,
  inRefine: false,
  refineViewIdx: 0,
  lastRefineStep: 0,
  sawRefineGap: false,
  sawRefineFrame: false,
  probeSeq: 0,
  bound: false,
};

function bindLiveMvControls() {
  if (liveMvState.bound) return;
  liveMvState.bound = true;
  const cubeEl = $("tpose-live-cube");
  if (cubeEl && typeof MvLiveCube !== "undefined") {
    MvLiveCube.init(cubeEl);
  }
}

function applyLiveMvDisplay() {
  const isMvLive = !!(uiState.busy && (uiState.busyKind === "paint" || uiState.busyKind === "refine"));
  const isMeshLive = !!(uiState.busy && uiState.busyKind === "mesh");
  const isCubeLive = isMvLive || isMeshLive;
  const cubeEl = $("tpose-live-cube");
  const imgEl = $("tpose-live-img");
  const waitEl = $("tpose-live-wait");

  const showCube = !!(isCubeLive && liveMvState.hasCubeContent && cubeEl);
  if (cubeEl) cubeEl.hidden = !showCube;
  if (showCube) {
    if (imgEl) imgEl.hidden = true;
    if (waitEl) waitEl.hidden = true;
    if (typeof MvLiveCube !== "undefined") {
      MvLiveCube.syncLayout();
      requestAnimationFrame(() => MvLiveCube.syncLayout());
    }
  } else if (isCubeLive && liveMvState.hasCubeContent) {
    if (imgEl && imgEl.getAttribute("src")) {
      imgEl.hidden = false;
      if (waitEl) waitEl.hidden = true;
    }
  }
}

function updateLiveMvBadge(prog) {
  const badge = $("tpose-live-badge");
  const progWrap = $("tpose-live-progress");
  const progBar = $("tpose-live-bar");
  const isMvLive = !!(uiState.busy && (uiState.busyKind === "paint" || uiState.busyKind === "refine"));
  const isMeshLive = !!(uiState.busy && uiState.busyKind === "mesh");
  const isCubeLive = isMvLive || isMeshLive;

  if (progWrap) progWrap.hidden = !isMeshLive;
  if (!badge) return;
  badge.hidden = !isCubeLive;
  if (!isCubeLive) return;

  if (isMeshLive) {
    if (prog?.fraction) progBar.value = prog.fraction;
    else progBar.removeAttribute("value");
    badge.textContent = uiState.interruptedRequested ? "Stopping…" : uiState.busyLabel;
    return;
  }

  const stage = prog?.stage;
  const isRef = liveMvState.inRefine || stage === "texture_refine" || stage === "refine_views_anima";
  if (isRef && typeof MvLiveCube !== "undefined") {
    const face = MvLiveCube.FACES[liveMvState.refineViewIdx];
    const faceName = face ? face.label.toUpperCase() : "EXTRA VIEW";
    badge.textContent = `LIVE REFINE · ${faceName}`;
  } else {
    badge.textContent = "LIVE PAINT";
  }
}

function resetLiveMvCube() {
  liveMvState.active = false;
  liveMvState.hasCubeContent = false;
  liveMvState.sawStrip = false;
  liveMvState.inRefine = false;
  liveMvState.refineViewIdx = 0;
  liveMvState.lastRefineStep = 0;
  liveMvState.sawRefineGap = false;
  liveMvState.sawRefineFrame = false;
  liveMvState.probeSeq += 1;
  if (typeof MvLiveCube !== "undefined") MvLiveCube.stop();
  if ($("tpose-live-cube")) $("tpose-live-cube").hidden = true;
  if ($("tpose-live-badge")) $("tpose-live-badge").hidden = true;
  if ($("tpose-live-progress")) $("tpose-live-progress").hidden = true;
}

function syncLivePreviewPanels(step = 0, total = 0, imgB64 = null, prog = null, previewMeta = null) {
  bindLiveMvControls();
  const inGarmentStudio = typeof garmentStudio !== "undefined" && garmentStudio.open;
  const tposeRunning = !!(uiState.busy && uiState.busyKind === "tpose" && !inGarmentStudio);
  const isMvLive = !!(uiState.busy && (uiState.busyKind === "paint" || uiState.busyKind === "refine"));
  const isMeshLive = !!(uiState.busy && uiState.busyKind === "mesh");
  const isCubeLive = isMvLive || isMeshLive;
  const showOverlay = uiState.busy && (tposeRunning || isCubeLive);

  if ($("btn-gen-tpose")) $("btn-gen-tpose").hidden = tposeRunning;
  if ($("btn-cancel-tpose")) $("btn-cancel-tpose").hidden = !tposeRunning;

  $("tpose-live-overlay").hidden = !showOverlay;

  if (!isCubeLive) {
    if (liveMvState.active) resetLiveMvCube();
  } else if (!liveMvState.active) {
    liveMvState.active = true;
    liveMvState.hasCubeContent = false;
    liveMvState.sawStrip = false;
    liveMvState.inRefine = false;
    liveMvState.refineViewIdx = 0;
    liveMvState.lastRefineStep = 0;
    liveMvState.sawRefineGap = false;
    liveMvState.sawRefineFrame = false;
    if (typeof MvLiveCube !== "undefined") {
      MvLiveCube.clearFaces();
      MvLiveCube.clearUserInteract();
      MvLiveCube.setRefiningFace(-1);
      // Standalone Refine (not paint+refine): pre-seed the live cube with existing painted (or swapped) views!
      const seedViews = (!uiState.hasRefined && Array.isArray(uiState.swapped) && uiState.swapped.length)
        ? uiState.swapped
        : uiState.painted;
      const standaloneRefine =
        uiState.busyKind === "refine" &&
        Array.isArray(seedViews) &&
        seedViews.length > 0;
      if (standaloneRefine) {
        const faceIdxs = MvLiveCube.resolveBaseFaceIndices(uiState.paintedCameras, seedViews.length);
        const faces = faceIdxs.map((vi) => (vi >= 0 ? seedViews[vi] : null));
        MvLiveCube.setFaces(faces, null, faceIdxs);
        MvLiveCube.setRefiningFace(0);
        liveMvState.inRefine = true;
        liveMvState.hasCubeContent = true;
        applyLiveMvDisplay();
        MvLiveCube.introToFace(0);
      }
    }
    if (isMeshLive) applyLiveMvDisplay();
  }

  if (isCubeLive) {
    updateLiveMvBadge(prog);
    if (isMvLive && !imgB64 && liveMvState.inRefine && liveMvState.sawRefineFrame && (!prog || !prog.running || !prog.step)) {
      liveMvState.sawRefineGap = true;
    }
  }

  if (!imgB64) return;
  const dataUrl = /^(?:data|blob):/.test(imgB64) ? imgB64 : "data:image/png;base64," + imgB64;

  if (tposeRunning) {
    const liveImg = $("tpose-live-img");
    liveImg.src = dataUrl;
    liveImg.hidden = false;
    $("tpose-live-wait").hidden = true;
    setLiveTposePreview(dataUrl);
  } else if (isCubeLive) {
    const liveImg = $("tpose-live-img");
    liveImg.src = dataUrl;
    if (typeof MvLiveCube === "undefined" || !$("tpose-live-cube")) {
      liveImg.hidden = false;
      $("tpose-live-wait").hidden = true;
      return;
    }
    const seq = ++liveMvState.probeSeq;
    const stage = (prog && prog.stage) || "";
    const probe = new Image();
    probe.onload = () => {
      if (seq !== liveMvState.probeSeq || !liveMvState.active) return;
      const w = probe.naturalWidth || 0;
      const h = probe.naturalHeight || 0;
      const isVertStrip = w > 0 && h >= w * 5;
      const isHorizStrip = h > 0 && w >= h * 5;

      if (isVertStrip || isHorizStrip) {
        // Live MV-Paint 6-view strip: slice directly across all 6 cube faces!
        const firstStrip = !liveMvState.hasCubeContent;
        MvLiveCube.setStrip(dataUrl, isHorizStrip, previewMeta && previewMeta.strip_frame);
        MvLiveCube.setRefiningFace(-1);
        liveMvState.hasCubeContent = true;
        liveMvState.sawStrip = true;
        liveMvState.inRefine = false;
        applyLiveMvDisplay();
        if (firstStrip) {
          MvLiveCube.introToFace(0);
          MvLiveCube.setAutoSpin(true, -18);
        }
        updateLiveMvBadge(prog);
      } else {
        // Per-view live preview (Refine pass or single-view paint step)
        if (!liveMvState.inRefine) {
          liveMvState.inRefine = true;
          liveMvState.refineViewIdx = 0;
          liveMvState.lastRefineStep = 0;
          liveMvState.sawRefineGap = false;
          liveMvState.sawRefineFrame = false;
          MvLiveCube.setAutoSpin(false);
        }
        const metaView = previewMeta && Number.isInteger(previewMeta.view) ? previewMeta.view : -1;
        const frame =
          previewMeta && Array.isArray(previewMeta.frame) && previewMeta.frame.length === 3
            ? previewMeta.frame
            : null;
        if (metaView >= 0) {
          // The engine says which view this is; extra camera views have no cube face.
          liveMvState.refineViewIdx = MvLiveCube.faceForView(metaView);
        } else if (stage === "refine_views_anima" && total >= 6 && step > 0) {
          const nViews = Math.max(1, (uiState.painted || []).length || 6);
          const perView = Math.max(1, Math.round(total / nViews));
          liveMvState.refineViewIdx = Math.min(5, Math.floor((step - 1) / perView));
        } else if (
          liveMvState.sawRefineFrame &&
          (liveMvState.sawRefineGap ||
            (step > 0 && liveMvState.lastRefineStep > 0 && step < liveMvState.lastRefineStep))
        ) {
          liveMvState.refineViewIdx = Math.min(5, liveMvState.refineViewIdx + 1);
        }
        liveMvState.sawRefineGap = false;
        liveMvState.sawRefineFrame = true;
        if (step > 0) liveMvState.lastRefineStep = step;

        const fi = liveMvState.refineViewIdx;
        if (fi < 0) {
          MvLiveCube.setRefiningFace(-1);
          updateLiveMvBadge(prog);
          return;
        }
        const firstFrame = !liveMvState.hasCubeContent;
        MvLiveCube.setFace(fi, dataUrl, frame);
        MvLiveCube.setRefiningFace(fi);
        liveMvState.hasCubeContent = true;
        applyLiveMvDisplay();
        if (firstFrame) {
          MvLiveCube.introToFace(fi);
        } else if (!MvLiveCube.userInteractedRecently(3200)) {
          MvLiveCube.focusFace(fi, { tilted: true });
        }
        updateLiveMvBadge(prog);
      }
    };
    probe.src = dataUrl;
  }
}

function syncContextualBusyButtons() {
  if (uiState.busy) return;
  const a = outfitFacts();
  const hasAnyMesh = !!(a.hasLp || a.hasFinal || a.hasRigged);
  $("btn-redecimate").disabled = !a.hasHp;
  const canKnife = !!(a.hasHp && (typeof activeKnifeApplied !== "function" || activeKnifeApplied() >= 0));
  if ($("btn-knife")) $("btn-knife").disabled = !canKnife;
  syncKnifeButtons(uiState.knifeCount || 0);
  if (typeof syncMeshOptionsUI === "function") syncMeshOptionsUI();
  $("btn-align-mesh").disabled = !(a.hasHp || a.hasLp);
  syncCharacterHeight();
  $("btn-rig-mesh").disabled = !(a.hasLp || a.hasFinal);
  const currentRig = displayedRigInfo();
  const humanoidRig = !!currentRig && currentRig.preset !== "free";
  const baseRigLocked = (typeof isBaseRigSelected === "function" && isBaseRigSelected()) ||
    ((uiState.activeOutfit || "default") !== "default" && (currentRig?.preset === "base" || currentRig?.skeleton_source === "default"));
  $("btn-tune-joints").disabled = !currentRig || baseRigLocked;
  $("btn-tune-joints").title = baseRigLocked
    ? "Edit joints on Default Outfit"
    : "Adjust 3D rig joint positions interactively (J)";
  if (typeof renderRigType === "function") renderRigType();
  if ($("btn-auto-wiggle")) $("btn-auto-wiggle").disabled = !humanoidRig;
  if ($("btn-paint-wiggle")) $("btn-paint-wiggle").disabled = !hasAnyMesh;
  syncPipelineState();
}

/* ==== UX-A: pipeline state (status line per step card, one primary "next" button) ==== */
const fmtInt = (n) => Math.round(Number(n) || 0).toLocaleString("en-US");

// What is done / locked / next for the active outfit. Steps: tpose → mesh → texture → rig → export.
function computePipelineState() {
  const model = typeof psPipelineSteps === "function" ? psPipelineSteps() : null;
  const context = model ? psPipe.model.context || {} : {};
  const order = model ? model.map((s) => s.id) : ["tpose", "mesh", "texture", "rig", "export"];
  const steps = {};
  for (const id of order) {
    const state = model ? model.find((s) => s.id === id) : null;
    steps[id] = state ? { done: !!state.done, lock: state.lock || "", settled: !!state.settled }
      : { done: false, lock: "", settled: false };
  }
  const o = getActiveOutfitObj() || {};
  const stats = o.mesh_stats, atlas = o.atlas_info, rigInfo = o.rig_info;
  // These strings only format the state; readiness and progression come from the plugin.
  const info = {
    tpose: context.has_tpose ? "✓ Ready" : "Optional — uses concept if skipped",
    mesh: stats && stats.faces ? `${fmtInt(stats.faces)} tris` : "",
    texture: atlas && atlas.width ? `${atlas.width}×${atlas.height} atlas · ${atlas.colors ? `${fmtInt(atlas.colors)} colors` : "full RGB"}` : o.has_final_mesh ? "Textured" : "",
    rig: rigInfo ? `${rigInfo.bone_count || 22} bones · ${(rigInfo.animations || []).length} clips` : "",
    export: "",
  };
  for (const id of order) if (!(id in info)) info[id] = "";
  return { steps, next: model ? psPipe.model.next : null, info, order,
    isDefault: !!context.is_default, hasMesh: !!context.has_mesh,
    outfitName: context.outfit_name || "this outfit", hasTpose: !!context.has_tpose,
    needsRefine: !!context.needs_refine, needsViews: !!context.needs_views };
}

function setStepStatus(key, kind, text, detail = "") {
  const el = $(`step-status-${key}`);
  if (!el) return;
  el.className = `step-status ${kind}`;
  el.hidden = kind === "done" && uiState.kind !== "prop";
  el.textContent = el.hidden ? "" : text;
  if (detail) {
    const note = document.createElement("span");
    note.className = "step-status-detail";
    note.textContent = detail;
    el.appendChild(note);
  }
  if (el.style) el.style.color = kind === "warn" ? "var(--ps-warn, var(--danger, #ff8a5c))" : ""; // T-pose figure guard
  markStepCard(`card-step-${key}`, { next: kind === "next", done: kind === "done" || kind === "ready", locked: kind === "locked" });
}

function markStepCard(id, { next = false, done = false, locked = false }) {
  const card = $(id);
  if (!card) return;
  card.classList.toggle("step-next", next);
  card.classList.toggle("step-done", done);
  card.classList.toggle("step-locked", locked);
}

// Button for each step that gets the gold "primary" look only when it is the next step.
const STEP_MAIN_BUTTON = {
  tpose: "btn-gen-tpose",
  mesh: "btn-gen-mesh",
  texture: "btn-paint-bake",
  rig: "btn-rig-mesh",
  export: "btn-export-zip",
};

function syncPipelineState() {
  const context = psPipe.model?.context;
  for (const button of document.querySelectorAll("#paint-source button")) {
    const available = button.value === "tpose" ? context?.has_tpose : context?.has_reference;
    const active = !!available && button.value === context.paint_source;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
    button.disabled = !!uiState.busy || !available;
    button.title = available ? "" : button.value === "concept" ? "Missing Concept or uploaded reference" : `Missing ${button.textContent}`;
  }
  const p = computePipelineState();
  const busy = !!uiState.busy;
  Object.entries(STEP_MAIN_BUTTON).forEach(([key, id]) => {
    const btn = $(id);
    const st = p.steps[key];
    if (!btn || !st) return; // STEP-MODEL: a declared step for the other kind of project
    btn.classList.toggle("primary", p.next === key);
    if (!btn.dataset.baseTitle) btn.dataset.baseTitle = btn.title || "";
    if (!busy) {
      btn.disabled = !!st.lock || !!extensionStepButtons.get(key)?.disabled;
      btn.title = st.lock ? `${key === "texture" ? "Generate" : "Locked:"} ${st.lock}` : btn.dataset.baseTitle;
    }
    // The engine found 2+ figures in this outfit's T-pose: the user erases the extras or re-rolls.
    const tposeWarn = key === "tpose" && !st.lock ? (getActiveOutfitObj() || {}).tpose_warning : null;
    // RB-27: the last texture run couldn't put the touch-ups / face back on
    const texWarn = key === "texture" && st.done && !st.lock ? (getActiveOutfitObj() || {}).texture_warning : null;
    // Existing texture readiness is independent of the reference required to generate another.
    const texture = key === "texture" ? getActiveOutfitObj() : null;
    if (texture?.has_final_mesh && st.lock) {
      setStepStatus(key, texture.texture_warning ? "warn" : "ready",
        texture.texture_warning || "✓ Texture ready", `Generate ${st.lock}`);
    }
    else if (key === "rig" && uiState.rigPreviewId) setStepStatus(key, "next", `Preview · ${displayedRigInfo()?.bone_count || 0} bones`);
    else if (tposeWarn) setStepStatus(key, "warn", tposeWarn);
    else if (texWarn) setStepStatus(key, "warn", texWarn);
    else if (key === "tpose" && st.done && !st.lock) setStepStatus(key, "done", "✓ Ready");
    else if (st.done && !st.lock) setStepStatus(key, key === "texture" && p.needsViews && p.next === key ? "next" : "done", `✓ Done${p.info[key] ? ` · ${p.info[key]}` : ""}`);
    else if (key === "tpose" && st.settled) setStepStatus(key, "done", p.info.tpose);
    else if (st.lock) setStepStatus(key, "locked", `${key === "texture" ? "Generate" : "Locked:"} ${st.lock}`);
    else if (p.next === key) setStepStatus(key, "next", key === "export" ? "▶ Ready to export" : "▶ Next step");
    else if (key === "export") {
      const o = getActiveOutfitObj() || {};
      const missing = [];
      if (!o.has_final_mesh) missing.push("texture");
      if (!o.has_rigged_mesh) missing.push(uiState.kind === "prop" ? "parts" : "rig");
      setStepStatus(key, "todo", missing.length ? `Available now (later steps add ${missing.join(" and ")})` : "Ready to export");
    }
    else setStepStatus(key, "todo", "Not done yet");
    // Next task and readiness are independent: a blocked next step still keeps its place in the flow.
    $(`card-step-${key}`)?.classList.toggle("step-next", p.next === key);
  });
  // Refine is never the next step; Repaint highlights when Texture palette changes.
  if (typeof updateRefineButtonState === "function") updateRefineButtonState();
  if (typeof tshSyncRepaintHighlight === "function") tshSyncRepaintHighlight();
  // Tune works on the texture, so it follows that step.
  const prop = uiState.kind === "prop";
  const isDone = (key) => !!($(`card-step-${key}`)?.classList.contains("step-done") || p.steps[key]?.done);
  const texDone = isDone("texture");
  const partsDone = prop && propPartsDone();
  markStepCard("card-colors", { done: texDone, locked: !texDone });
  if (prop) {
    const partsNext = p.next === "rig";
    markStepCard("card-parts", { next: partsNext, done: partsDone, locked: !partsDone && !!p.steps.rig?.lock });
    $("btn-parts-detect")?.classList.toggle("primary", partsNext);
  }
  autoFoldPipelineCards(p);
  renderViewportEmptyState(p);
  renderExportCard(p);
  if (typeof syncEditButtonsState === "function" && $("touchup-bar")) syncEditButtonsState();
}

function setStageCardCollapsed(card, collapsed) {
  if (!card) return;
  const next = !!collapsed;
  if (card.classList.contains("is-collapsed") === next) return;
  card.classList.toggle("is-collapsed", next);
  const head = card.querySelector(":scope > .stage-head");
  if (head) head.setAttribute("aria-expanded", String(!next));
  if (!next && typeof autoGrowAllTextareas === "function") {
    requestAnimationFrame(() => autoGrowAllTextareas(card));
  }
}

// Collapsible step cards: click a card's header (or press Enter / Space on it) to fold or unfold its body.
function initCollapsibleStageCards() {
  document.querySelectorAll(".stage-card > .stage-head").forEach(bindCollapsibleStageCard);
}

// One card's header; also used for the cards made from the step model (pipeline_steps.js).
function bindCollapsibleStageCard(head) {
  const card = head && head.parentElement;
  if (!card || head.dataset.collapseBound) return;
  head.dataset.collapseBound = "1";
  head.tabIndex = 0;
  head.setAttribute("role", "button");
  head.setAttribute("aria-expanded", String(!card.classList.contains("is-collapsed")));
  const toggle = () => {
    const open = card.classList.contains("is-collapsed");
    setStageCardCollapsed(card, !open);
    if (open) requestAnimationFrame(() => card.scrollIntoView({ block: "nearest" }));
  };
  head.addEventListener("click", (e) => {
    if (e.target.closest("button, a, input, select, summary, label")) return;
    toggle();
  });
  head.addEventListener("keydown", (e) => {
    if (e.target !== head) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggle();
    }
  });
}

function propPartsDone(o = getActiveOutfitObj()) {
  if (!o) return false;
  if (o.has_rigged_mesh || (o.rig_info && o.rig_info.preset === "prop_parts")) return true;
  return o.id === (uiState.activeOutfit || "default") && typeof gpFound === "function" && gpFound();
}

function bindAutoFoldStageListeners() {
  const bar = document.querySelector("#panel-3d > .sidebar");
  if (!bar || bar.dataset.autoFoldBound) return;
  bar.dataset.autoFoldBound = "1";
  const noteUserToggle = (card) => {
    if (!card || !card.id) return;
    if (!uiState.userToggledCards) uiState.userToggledCards = new Set();
    uiState.userToggledCards.add(card.id);
  };
  bar.addEventListener("click", (e) => {
    if (e.target.closest("button, a, input, select, summary, label")) return;
    const head = e.target.closest(".stage-card > .stage-head");
    if (head && head.parentElement?.parentElement === bar) noteUserToggle(head.parentElement);
  });
  bar.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    const head = e.target;
    if (head?.classList?.contains("stage-head") && head.parentElement?.parentElement === bar) {
      noteUserToggle(head.parentElement);
    }
  });
}

// On project load / outfit switch, open the next task and the last completed step.
// New props offer either a reference view or a mesh, so both entry cards start open. Keep manual choices on refresh.
function autoFoldPipelineCards(p = computePipelineState()) {
  if (uiState.project.path === null) return;  // folding again when the project arrives would close a card opened meanwhile
  if (typeof psPipelineSteps !== "function" || !psPipelineSteps()) return;
  const bar = document.querySelector("#panel-3d > .sidebar");
  if (!bar) return;
  bindAutoFoldStageListeners();
  const projName = uiState.project.path;
  const key = `${projName}|${uiState.kind || "character"}|${uiState.activeOutfit || "default"}`;
  const pipeSig = typeof psPipe !== "undefined" && psPipe ? psPipe.orderSig || "" : "";
  const keyChanged = uiState.autoFoldKey !== key;
  const sigChanged = !keyChanged && uiState.autoFoldPipeSig !== pipeSig;
  if (!keyChanged && !sigChanged) return;
  if (keyChanged) {
    uiState.autoFoldKey = key;
    uiState.userToggledCards = new Set();
  }
  uiState.autoFoldPipeSig = pipeSig;

  const isProp = uiState.kind === "prop";
  const o = getActiveOutfitObj();
  const partsDone = isProp && propPartsDone(o);

  const visibleCards = Array.from(bar.querySelectorAll(":scope > .stage-card")).filter((c) => {
    if (typeof psCardShownForKind === "function") return psCardShownForKind(c);
    return !c.hidden && !(isProp ? c.classList.contains("char-only") : c.classList.contains("prop-only"));
  });
  if (!visibleCards.length) return;

  let openStep = p.next === "concept" ? "tpose" : p.next;
  if (isProp && openStep === "export" && !partsDone && visibleCards.some(c => c.dataset.step === "parts")) {
    openStep = "parts";
  }
  if (!visibleCards.some(c => c.dataset.step === openStep)) {
    openStep = visibleCards.find(c => !p.steps[c.dataset.step]?.done && !p.steps[c.dataset.step]?.settled)?.dataset.step
      || "export";
  }
  const openSteps = new Set([openStep]);
  if (isProp && !p.hasMesh && !p.hasTpose) {
    openSteps.add("tpose");
    openSteps.add("mesh");
  }
  const openIdx = visibleCards.findIndex((c) => c.dataset.step === openStep);
  const doneCards = visibleCards.filter((c, i) => {
    const s = c.dataset.step;
    if (!s || s === openStep || s === "colors") return false;
    if (openIdx >= 0 && i >= openIdx) return false;
    return s === "parts" ? partsDone : !!p.steps[s]?.done;
  });
  if (doneCards.length) {
    openSteps.add(doneCards[doneCards.length - 1].dataset.step);
  }

  const manual = uiState.userToggledCards || new Set();
  visibleCards.forEach((card) => {
    if (!keyChanged && manual.has(card.id)) return;
    setStageCardCollapsed(card, !openSteps.has(card.dataset.step));
  });
}

// Viewport empty state: crisp state + direct action when the active outfit has no mesh yet.
function renderViewportEmptyState(p = computePipelineState()) {
  const box = $("viewport-empty");
  if (!box) return;
  const show = !p.hasMesh && !uiState.busy;
  box.hidden = !show;
  if (!show) return;

  const actions = [];
  if (uiState.kind === "prop") {
    $("viewport-empty-title").textContent = p.next === "concept" ? "No object yet" : "No 3D mesh yet";
    if (p.next === "concept") {
      actions.push({ label: "Go to Concept", primary: true, run: () => ps?.navigate?.("concept") });
    } else {
      actions.push({ label: "Generate 3D Mesh", primary: true, run: () => $("btn-gen-mesh")?.click() });
    }
    actions.push({ label: "Import .GLB", run: () => $("btn-import-mesh")?.click() });
  } else if (p.next === "concept") {
    $("viewport-empty-title").textContent = "No character yet";
    actions.push({ label: "Go to Concept", primary: true, run: () => ps?.navigate?.("concept") });
    actions.push({ label: "Import .GLB", run: () => $("btn-import-mesh")?.click() });
  } else if (!p.isDefault) {
    $("viewport-empty-title").textContent = `No mesh for ${p.outfitName}`;
    if (!p.hasTpose) {
      if (typeof isActiveGarment === "function" && isActiveGarment()) {
        actions.push({ label: "Paint Garment Mask…", primary: true, run: () => typeof openGarmentInpaintStudio === "function" && openGarmentInpaintStudio() });
      } else {
        actions.push({ label: "Generate T-Pose", primary: true, run: () => $("btn-gen-tpose")?.click() });
      }
    } else {
      actions.push({ label: "Generate 3D Mesh", primary: true, run: () => $("btn-gen-mesh")?.click() });
    }
  } else {
    $("viewport-empty-title").textContent = "No 3D mesh yet";
    if (!p.hasTpose) {
      actions.push({ label: "Generate T-Pose", primary: true, run: () => $("btn-gen-tpose")?.click() });
    } else {
      actions.push({ label: "Generate 3D Mesh", primary: true, run: () => $("btn-gen-mesh")?.click() });
    }
    actions.push({ label: "Import .GLB", run: () => $("btn-import-mesh")?.click() });
  }

  const host = $("viewport-empty-actions");
  if (!host) return;
  host.replaceChildren();
  actions.forEach(({ label, primary, run }) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = primary ? "small primary" : "small";
    btn.textContent = label;
    btn.onclick = run;
    host.appendChild(btn);
  });
}
