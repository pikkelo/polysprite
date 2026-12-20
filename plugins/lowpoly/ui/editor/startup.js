let suppressStateSnapshotDepth = 0;
let deferredStateSnapshot = false;

async function withSuppressedStateSnapshot(fn) {
  suppressStateSnapshotDepth += 1;
  try {
    return await fn();
  } finally {
    suppressStateSnapshotDepth = Math.max(0, suppressStateSnapshotDepth - 1);
    if (suppressStateSnapshotDepth === 0 && deferredStateSnapshot) {
      deferredStateSnapshot = false;
      editorReady?.then(() => applySessionSnapshot(null)).catch(err => toast(err.message, true));
    }
  }
}

function applySessionSnapshot(st, forceMeshReload = false) {
  deferredStateSnapshot = false;
  const complete = st?.project && st.variants?.every(row => row.mesh_assets);
  return xsLoadSnapshot(complete ? st : null, editorState, (state, current) => renderEditorSnapshot(state, current, forceMeshReload));
}

async function renderEditorSnapshot(st, current, forceMeshReload) {
  const assets = rows => Promise.all((rows || []).map(url => url ? ps.assets.url(url) : null));
  const rawConcepts = st.concepts || [];
  const tposes = (key) => Promise.all((st.variants || []).map((row) => (row[key] ? ps.assets.url(row[key]).catch(() => null) : null)));
  const [urls, pictureUrls, concepts, normals, painted, refined, swapped] = await Promise.all([
    tposes("tpose_url"), tposes("tpose_picture_url"),
    Promise.all(rawConcepts.map(async row => ({ ...row, url: await ps.assets.url(row.url) }))),
    assets(st.normals), assets(st.painted), assets(st.refined), assets(st.swapped),
  ]);
  if (!current()) return;
  const mainIdx = st.concept_url ? rawConcepts.findIndex(r => r.url === st.concept_url) : -1;
  const conceptUrl = mainIdx >= 0
    ? concepts[mainIdx].url
    : ("concept_url" in st ? (st.concept_url ? await ps.assets.url(st.concept_url).catch(() => null) : null) : uiState.conceptUrl);
  const customRefUrl = st.custom_ref_url ?? null;
  if (!current()) return;
  const variants = (st.variants || []).map((row, i) => ({ ...row, tpose_url: urls[i], tpose_picture_url: pictureUrls[i] }));
  const sameOutfit = uiState.project.path === st.project?.path && uiState.activeOutfit === st.active_variant;
  const previous = sameOutfit ? uiState.lastSnapshot : null;
  const keepInputs = sameOutfit && workspaceUnsaved;
  const changed = key => !previous || JSON.stringify(previous[key]) !== JSON.stringify(st[key]);
  uiState.lastSnapshot = st; // LIVE-SYNC / ps.state.get()
  const undo = st.undo || ps.state.get()?.undo;
  uiState.applyHistory = undo;
  const kind = typeof st.kind === "string" ? st.kind : st.project?.kind;
  if (typeof kind === "string") {
    uiState.kind = kind === "prop" ? "prop" : "character";
    const isProp = uiState.kind === "prop";
    document.body.classList.toggle("kind-prop", isProp);
    $("panel-3d")?.classList.toggle("no-variants", isProp);
  }
  if (st.prop) uiState.prop = st.prop;
  uiState.styleSliders = st.style_sliders;
  // A state summary always carries concept_url / raw_url (null = none): `??` kept a stale concept after New
  uiState.concepts = concepts;
  const prevMain = uiState.mainConceptId;
  uiState.mainConceptId = st.main_concept_id || null;
  uiState.mainConceptPinned = !!st.main_concept_pinned;
  // the concept the state names, else a new Main Concept (one sent from another screen), else the picked
  // one; the main one when that's gone (none when cleared)
  const newMain = uiState.mainConceptId && uiState.mainConceptId !== prevMain ? uiState.mainConceptId : null;
  const selectedConcept = st.concept_result_id || newMain || uiState.selectedConceptId;
  uiState.selectedConceptId = uiState.concepts.some(v => v.id === selectedConcept) ? selectedConcept
    : uiState.selectedConceptId === null ? null : uiState.mainConceptId;
  uiState.conceptUrl = conceptUrl;
  uiState.customRefUrl = customRefUrl;
  uiState.conceptSize = st.concept_size ?? uiState.conceptSize;
  uiState.lastSeed = st.seed ?? uiState.lastSeed;
  uiState.normals = normals.some(Boolean) ? normals : [];
  uiState.painted = painted.some(Boolean) ? painted : [];
  uiState.refined = refined.some(Boolean) ? refined : [];
  uiState.swapped = swapped.some(Boolean) ? swapped : [];
  uiState.hasRefined = !!st.has_refined;
  if (Array.isArray(st.painted_cameras)) uiState.paintedCameras = st.painted_cameras;
  uiState.defaultRefinePrompt = st.default_refine_prompt || "";

  if (st.character) {
    uiState.character = st.character;
  }

  const settingsId = st.concept_result_id || uiState.selectedConceptId || uiState.mainConceptId;
  const settingsResult = uiState.concepts.find(v => v.id === settingsId);
  uiState.conceptSettingsId = settingsResult?.id || uiState.mainConceptId;

  if (changed("ref_meta")) applyRefMetaToInputs(st.ref_meta);
  if (!keepInputs && changed("mesh_source") && st.mesh_source) $("mesh-source").value = st.mesh_source;
  const maxFaces = state => {
    const active = state.variants.find(row => row.id === state.active_variant);
    const suggested = state.prop && !outfitHasAnyMesh(active) ? state.prop.categories?.[state.prop.category]?.tris : null;
    return state.max_faces ?? suggested ?? $("faces-slider").defaultValue;
  };
  const faces = maxFaces(st);
  if (!keepInputs && (!previous || maxFaces(previous) !== faces)) {
    $("faces-slider").value = faces;
    $("faces-val").textContent = Number(faces).toLocaleString("en-US");
  }
  xsRestoreSeeds(st, previous);
  if (typeof syncMeshSeedUi === "function") syncMeshSeedUi();
  if (!keepInputs && changed("bake_cfg")) applyBakeCfgToInputs(st.bake_cfg);
  if (!keepInputs && (changed("bake_cfg") || changed("paint_defaults"))) {
    applyPaintSettings({ ...st.paint_defaults, ...st.bake_cfg });
  }
  if (!keepInputs && changed("refine_cfg")) applyRefineCfgToInputs(st.refine_cfg);
  syncStyleStrengthUi();
  if (typeof schedulePromptPreview === "function") schedulePromptPreview();
  syncAutoRefinePrompt(uiState.defaultRefinePrompt);

  if (Array.isArray(st.variants)) {
    uiState.outfits = variants;
    uiState.nextVariantName = st.next_variant_name;
  }
  if (st.active_variant) {
    if (uiState.activeOutfit !== st.active_variant) resetMirrorCenter();
    uiState.activeOutfit = st.active_variant;
  }
  renderRigType();
  if (Array.isArray(st.anim_library) && st.anim_library.length) {
    uiState.animLibrary = st.anim_library;
  }
  const activeOutfitSnap = getActiveOutfitObj();
  const snapSelectedClips =
    (activeOutfitSnap && Array.isArray(activeOutfitSnap.selected_clips) && activeOutfitSnap.selected_clips) ||
    (Array.isArray(st.selected_clips) ? st.selected_clips : null);
  if (snapSelectedClips) {
    uiState.selectedClips = new Set(snapSelectedClips);
  }
  const snapCustomAnims =
    (activeOutfitSnap && Array.isArray(activeOutfitSnap.custom_anims) && activeOutfitSnap.custom_anims) ||
    (Array.isArray(st.custom_anims) ? st.custom_anims : null);
  if (snapCustomAnims) {
    uiState.customAnims = snapCustomAnims;
  }
  if (st.project && typeof st.project === "object") {
    const nextPath = st.project.path || "";  // the project's identity: its path in the projects folder
    if (uiState._outfitSessionProj !== undefined && uiState._outfitSessionProj !== nextPath) {
      uiState.loadedMeshUrl = null;
      uiState.loadedOutfitId = null;
      uiState.layeredOutfits?.clear?.();
      uiState.baseOverlayStyle = null;
      uiState.exportBundle = "separate";
      uiState.lastExport = null;
      renderLastExport();
    }
    uiState._outfitSessionProj = nextPath;
    uiState.project = { name: st.project.title || "", path: nextPath, folder: st.project.folder || "", exists: !!st.project.exists };
  }
  if (typeof tshNoteSnapshot === "function") tshNoteSnapshot(st); // active outfit's Texture Palette & Tune
  if (typeof ppalNoteSnapshot === "function") ppalNoteSnapshot();

  renderOutfitSelectors();
  renderTPoseSection(sameOutfit);
  if (typeof syncMeshOptionsUI === "function") syncMeshOptionsUI();
  if (typeof renderPaintLayerCount === "function") renderPaintLayerCount();
  // Fold before the refresh lays the cards out: a later fold would close a card opened meanwhile.
  if (forceMeshReload && !uiState.loadedMeshUrl) uiState.autoFoldKey = undefined;
  await psPipelineRefresh();
  if (!current()) return;
  renderAnimPackUI();
  renderViewsGrid(); // TEXTURE-VIEWS
  await syncViewportAndMeshUI(st, forceMeshReload, current);
  if (!current()) return; // a newer snapshot started meanwhile: this one is stale
  if (window.PropsUI) window.PropsUI.apply(st); // props: Object card, View / Front & Size / Icons (props.js)
  if (typeof autoGrowAllTextareas === "function") autoGrowAllTextareas();
}

async function initializeEditor() {
  LiteViewer.init();
  let modelToolsReady = Promise.resolve();
  LiteViewer.onModelLoaded = (info) => {
    updateViewerRigControls(info);
    const activeO = getActiveOutfitObj();
    LiteViewer?.setDoubleSided?.(!!activeO?.double_sided);
    refreshProjectionBase();
    refreshSculptBase();
    hiddenFillOnModelLoaded(); // HIDDEN-FILL
    modelToolsReady = detailOnModelLoaded(); // wait for saved density edits before revealing the model
    if (typeof tshOnModelLoaded === "function") tshOnModelLoaded(info);
    viewControls.refreshLight();
  };
  LiteViewer.onEditMessage = (msg) => toast(msg, true);
  LiteViewer.onEditNotice = (msg) => toast(msg); // informational, not an error

  // Shared view settings and camera navigation.
  await viewControls.init();
  provideEditorViewer();
  initEditorExtensions();

  $("hud-ghost").onclick = toggleGhostCompare;
  $("hud-skeleton").onclick = () => {
    uiState.skeletonVisible = !uiState.skeletonVisible;
    $("hud-skeleton").classList.toggle("active", uiState.skeletonVisible);
    if (typeof LiteViewer.setSkeletonVisible === "function") {
      LiteViewer.setSkeletonVisible(uiState.skeletonVisible);
    }
  };
  $("anim-select").onchange = async (e) => {
    const sel = e.target;
    const id = sel.selectedOptions[0]?.dataset.clipId;
    if (!id) return LiteViewer.playAnimation(sel.value);
    try {
      const clip = await ps.call("clips.get", { clip_id: id });
      if (sel.selectedOptions[0]?.dataset.clipId === id) LiteViewer.playClipData(clip);
    } catch (err) {
      syncAnimSelectTransient(sel, animState());
      toast(err.message, true);
    }
  };

  // Sliders & Visibility (table-driven from ui_widgets.js STYLE_STRENGTH_CONTROLS)
  STYLE_STRENGTH_CONTROLS.forEach(({ selectId, inputId, valId, preview }) => {
    $(selectId)?.addEventListener("change", () => {
      syncStyleStrengthUi();
      if (preview) schedulePromptPreview();
    });
    $(inputId)?.addEventListener("input", (e) => {
      if (valId && $(valId)) $(valId).textContent = Number(e.target.value).toFixed(2);
    });
  });
  ["ref-use-tpose-lora", "ref-use-pixel-lora"].forEach((id) => {
    $(id)?.addEventListener("change", () => {
      syncStyleStrengthUi();
      schedulePromptPreview();
    });
  });
  $("post-rembg")?.addEventListener("change", () => schedulePromptPreview());
  $("swap-lora-strength").oninput = (e) =>
    ($("swap-lora-val").textContent = Number(e.target.value).toFixed(2));
  $("refine-denoise").oninput = (e) => {
    $("refine-denoise-val").textContent = Number(e.target.value).toFixed(2);
    syncSliderResets();
  };
  $("refine-cnet-strength").oninput = (e) => {
    $("refine-cnet-val").textContent = Number(e.target.value).toFixed(2);
    syncSliderResets();
  };
  $("refine-use-depth")?.addEventListener("change", syncRefineDepthUi);
  document.querySelectorAll("[data-slider-reset]").forEach((btn) => {
    btn.onclick = (e) => {
      e.preventDefault();
      e.stopPropagation();
      const slider = $(btn.dataset.sliderReset);
      if (!slider) return;
      slider.value = slider.defaultValue;
      slider.dispatchEvent(new Event("input"));
      slider.dispatchEvent(new Event("change")); // persists like a drag
    };
  });
  syncRefineDepthUi();
  $("faces-slider").oninput = (e) =>
    ($("faces-val").textContent = Number(e.target.value).toLocaleString("en-US"));
  bindWorkspaceSettingsPersistence();

  $("tex-nearest").onchange = () => {
    LiteViewer.setOption("nearestFilter", $("tex-nearest").checked);
    $("hud-nearest").classList.toggle("active", $("tex-nearest").checked);
  };

  document.querySelectorAll("[data-ref-chip]").forEach((btn) => {
    btn.onclick = () => appendTagToTextarea($("ref-prompt"), btn.dataset.refChip);
  });
  document.querySelectorAll("[data-ref-swap]").forEach((btn) => {
    btn.onclick = () => swapTagsInTextarea($("ref-prompt"), btn.dataset.refSwap);
  });

  xsSeedInit("tpose", { getPicked: tposeSeedPicked, action: "lowpoly.seed_lock" });
  xsSeedInit("paint", { getPicked: paintSeedPicked, action: "lowpoly.seed_lock" });
  xsSeedInit("refine", { onChange: persistWorkspaceSettings });
  $("btn-autofill-refine").onclick = async () => {
    const variant = uiState.activeOutfit;
    const field = $("refine-prompt");
    const before = field.value;
    try {
      const { prompt } = await ps.call("lowpoly.prompt_preview", { kind: "refine", variant });
      if (variant !== uiState.activeOutfit || field.value !== before) return;
      field.value = prompt;
      field.dispatchEvent(new Event("input", { bubbles: true }));
      persistWorkspaceSettings();
    } catch (err) {
      toast(err.message, true);
    }
  };

  // Tab 4 bindings
  $("btn-new-outfit").onclick = () => createNewOutfitQuick("full");
  if ($("btn-new-garment")) $("btn-new-garment").onclick = () => createNewOutfitQuick("garment");
  document.querySelectorAll("[data-outfit-kind]").forEach((btn) => {
    btn.onclick = async () => {
      if ((uiState.activeOutfit || "default") === "default") return;
      const outfit_kind = btn.dataset.outfitKind === "garment" ? "garment" : "full";
      try {
        const st = await ps.call("outfits.update", { variant: uiState.activeOutfit, outfit_kind });
        await applySessionSnapshot(st, false);
      } catch (err) { toast(err.message, true); }
    };
  });
  ["swap-outfit-name", "swap-outfit-prompt", "swap-outfit-negative"].forEach((id) => {
    $(id).addEventListener("change", () => saveActiveOutfitMeta(true));
  });

  if ($("btn-remesh-solid")) $("btn-remesh-solid").onclick = remeshAsSolid;

  $("btn-gen-tpose").onclick = generateTPose;
  if ($("btn-upload-tpose")) $("btn-upload-tpose").onclick = () => $("file-tpose").click();
  if ($("file-tpose")) $("file-tpose").onchange = (e) => uploadDirectTPoseFile(e.target.files[0]);
  if ($("btn-clear-tpose")) $("btn-clear-tpose").onclick = clearTPose;
  $("btn-upload-ref").onclick = () => $("file-ref").click();
  $("file-ref").onchange = (e) => uploadCustomRefFile(e.target.files[0]);

  $("btn-gen-mesh").onclick = generateLowPolyMesh;
  if (typeof initMeshSeedControls === "function") initMeshSeedControls();
  $("mesh-source")?.addEventListener("change", () => syncPipelineState());
  $("btn-redecimate").onclick = redecimateMesh;
  if ($("btn-knife")) $("btn-knife").onclick = () => setKnifeActive(!uiState.knifeOn);
  $("btn-knife-reset").onclick = resetKnifeCuts; // Fix Shape & Mesh Options › Remove All Cuts
  if ($("btn-clear-paint-layer")) $("btn-clear-paint-layer").onclick = clearPaintLayer;
  $("knife-depth").onchange = () =>
    LiteViewer?.setKnifeOptions?.({ depth: parseFloat($("knife-depth").value || "20") / 100 });
  document.querySelectorAll(".knife-shape-btn").forEach((b) => {
    b.onclick = () => setKnifeShape(b.dataset.knifeShape);
  });
  document.querySelectorAll(".knife-op-btn").forEach((b) => {
    b.onclick = () => setKnifeOp(b.dataset.knifeOp);
  });
  if ($("btn-knife-mirror")) $("btn-knife-mirror").onclick = toggleKnifeMirrorX;
  LiteViewer.onKnifeSelectionChanged = () => {
    syncKnifeControlsUI();
    if (uiState.knifeOn && $("touchup-hint")) syncEditButtonsState();
  };
  LiteViewer.onKnifeChanged = (count) => {
    syncKnifeButtons(count);
    knifeNote(); // ONE-EDIT-MODEL: a drawn, moved or removed line is one step in the one history
  };
  // ONE-EDIT-MODEL: steps the app keeps (cut lines and cut edits, pivot moves) come back through here
  LiteViewer.onAppHistory = (tag, snap) => {
    if (tag === "knife") knifeRestore(snap);
    else if (tag === "pivot" && typeof partsRestorePending === "function") partsRestorePending(snap);
    else if (tag.startsWith("pending:")) ps.pending.restore(tag.slice("pending:".length), snap).catch(err => toast(err.message, true));
    else if (tag.startsWith("extension:")) ps.extensions.restoreEdit(tag, snap).catch(err => toast(err.message, true));
  };
  LiteViewer.appEditPending = (tag) => (tag === "knife" ? knifeHasPending() : undefined);
  const prevLoadedKnife = LiteViewer.onModelLoaded;
  LiteViewer.onModelLoaded = (info) => {
    if (typeof prevLoadedKnife === "function") prevLoadedKnife(info);
    knifeOnModelLoaded();
  };
  LiteViewer.onKnifeMessage = (msg) => toast(msg, true);
  LiteViewer.onKnifeAppliedPicked = (idx) => {
    // Click on an applied cut's plane in the viewport (-1: clicked empty space or picked a new cut)
    if (uiState.knifeSel === idx) return;
    uiState.knifeSel = idx;
    renderKnifeList();
    syncKnifeControlsUI();
  };
  LiteViewer.onKnifeCutEdited = (idx, data) => {
    const cut = (uiState.knifeEdit || [])[idx];
    if (!cut) return;
    const keys =
      data.kind === "box"
        ? ["mode", "center", "half", "axis_u", "axis_v", "axis_w", "mirror_x"]
        : data.kind === "cylinder"
          ? ["mode", "center", "axis", "radius", "half_height", "mirror_x"]
          : ["eye", "r0", "r1", "dmin", "dmax"];
    for (const k of keys) {
      if (data[k] !== undefined) cut[k] = data[k];
    }
    renderKnifeList();
    syncKnifeControlsUI();
    knifeNote();
  };
  $("btn-align-mesh").onclick = alignActiveMesh;
  $("mesh-height").addEventListener("change", () => {
    $("mesh-height").dataset.userSet = "1";
    $("mesh-height").value = characterHeight().toFixed(2);
  });
  $("btn-import-mesh").onclick = () => $("file-mesh").click();
  $("file-mesh").onchange = (e) => uploadMeshFile(e.target.files[0]);

  $("btn-paint-bake").onclick = paintAndBake;
  $("paint-quality-seg")?.addEventListener("click", event => {
    const button = event.target.closest("button[data-paint-quality]");
    if (!button) return;
    syncPaintQualityUi(button.dataset.paintQuality, { updateRes: true });
    persistWorkspaceSettings();
  });
  $("paint-backend").onchange = () => {
    updatePaintBackendUi(true);
    renderViewsGrid();
    syncPipelineState();
  };
  $("paint-resolution").onchange = () => updatePaintBackendUi(true, { keepRes: true });
  $("paint-source")?.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    paintSourceChoice = button.value;
    $("paint-source").dispatchEvent(new Event("change"));
  });
  $("btn-refine-texture").onclick = refineTexture;
  if ($("btn-clear-refine")) $("btn-clear-refine").onclick = clearRefineTexture;
  $("btn-rig-mesh").onclick = rigActiveMesh;
  document.querySelectorAll("[data-skel-mode]").forEach((btn) => {
    btn.onclick = async () => {
      const mode = btn.dataset.skelMode === "base" ? "base" : "own";
      const o = getActiveOutfitObj() || {};
      const preset = mode === "base" ? "base" : (o.rig_info?.preset === "free" ? "free" : "mixamo_22");
      try {
        const body = { variant: uiState.activeOutfit, preset };
        if (preset === "base") body.weight_method = selectedWeightMethod();
        const st = await ps.call("rig.type", body);
        await applySessionSnapshot(st, false);
      } catch (err) { toast(err.message, true); }
    };
  });
  for (const [id, preset] of [["rig-type-humanoid", "mixamo_22"], ["rig-type-free", "free"]]) {
    if ($(id)) $(id).onclick = async () => {
      try {
        const st = await ps.call("rig.type", { variant: uiState.activeOutfit, preset });
        await applySessionSnapshot(st, false);
      } catch (err) { toast(err.message, true); }
    };
  }
  document.querySelectorAll("[data-weight-method]").forEach((btn) => {
    btn.onclick = async () => {
      const weight_method = btn.dataset.weightMethod === "reskin" ? "reskin" : "transfer";
      try {
        const st = await ps.call("rig.type", { variant: uiState.activeOutfit, preset: "base", weight_method });
        await applySessionSnapshot(st, false);
      } catch (err) { toast(err.message, true); }
    };
  });
  if ($("btn-rig-reapply-base")) $("btn-rig-reapply-base").onclick = rigActiveMesh;
  $("btn-tune-joints").onclick = () => setActiveEditTool(uiState.editTool === "joints" ? "orbit" : "joints");
  $("file-anim").onchange = (e) => uploadAnimFile(e.target.files[0]);
  $("btn-auto-wiggle").onclick = autoSeedWiggle;
  $("btn-paint-wiggle").onclick = () =>
    setActiveEditTool(uiState.editTool === "wiggle" ? "orbit" : "wiggle");


  getStopButtons().forEach(button => { button.onclick = () => ps.jobs.stop().catch(err => toast(err.message, true)); });
  initCollapsibleStageCards();
  await Promise.all([initExportCard(), initOutfitStrip(), initEditorResizers()]);
  initBrushPaletteHooks();
  initPartsCard();
  initSuggestCuts();
  initViewsGrid();
  initPictureEdit();
  await loadEditorOptions();
  initAnimTransport();
  bindLiveMvControls();
  initTposeSizeControls();
  xsBindSegs();
  initAutoTagsFields();
  initInlineZoomFrames();
  initMvPreview();
  initTouchUpDock();
  // Hidden workbenches receive project changes when shown. Read assets only after that handoff.
  await firstShow;
  await applySessionSnapshot(null, true);
  await modelToolsReady;
  syncVisibility();
  document.addEventListener("input", event => {
    if (event.target.tagName === "TEXTAREA") autoGrowTextarea(event.target);
  });
  document.querySelectorAll("details").forEach(details => {
    details.addEventListener("toggle", () => {
      if (details.open) requestAnimationFrame(() => autoGrowAllTextareas(details));
    });
  });
}
let editorReady, showEditor;
const firstShow = new Promise(resolve => { showEditor = resolve; });
ps.mount("screen.workbench", null, {
  toolbar: false,
  edits: { apply: applyEditsRun },
  mount() {
    const opening = initializeEditor();
    editorReady = opening.catch(err => { toast(err.message, true); console.error(err); });
    return opening; // the launch screen waits for the model; a failed one is a failed launch
  },
  onShow() { showEditor(); LiteViewer.resume(); updateExtensionPositions(true); },
  onHide() { LiteViewer.setMirrorAdjusting(false); LiteViewer.suspend(); },
});
ps.on("state", st => {
  if (uiState.project.path && uiState.project.path !== st.project?.path) LiteViewer.clear();
  if (suppressStateSnapshotDepth > 0) {
    deferredStateSnapshot = true;
    return;
  }
  editorReady?.then(() => applySessionSnapshot(null)).catch(err => toast(err.message, true));
  viewControls.refreshLight(); // a job, Undo or Redo may have changed the outfit's shadow texture
});
ps.on("busy", syncEditorBusy);
ps.on("pointerOutside", () => window.dispatchEvent(new Event("ps:viewport-leave")));
ps.on("pending", () => { if (editorReady) syncEditButtonsState(); });
