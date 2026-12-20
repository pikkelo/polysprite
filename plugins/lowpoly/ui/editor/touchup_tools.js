// Joints tool: the hovered bone's name follows the cursor.
const jointCursor = { x: 0, y: 0 };
function syncJointCursorLabel() {
  const lbl = $("joint-cursor-label");
  const pane = document.querySelector("#panel-3d .viewport-view"); // the labels sit in the view box
  if (!lbl || !pane) return;
  const show = uiState.editTool === "joints" && !!uiState.hoveredJoint;
  lbl.hidden = !show;
  if (!show) return;
  const r = pane.getBoundingClientRect();
  lbl.textContent = uiState.hoveredJoint;
  lbl.style.left = `${jointCursor.x - r.left + 14}px`;
  lbl.style.top = `${jointCursor.y - r.top + 10}px`;
}
document.addEventListener("pointermove", (e) => {
  jointCursor.x = e.clientX;
  jointCursor.y = e.clientY;
  if (uiState.editTool === "joints" && uiState.hoveredJoint) syncJointCursorLabel();
});

// Cut tool (K) in the touch-up bar: the knife mode, toggled like the other tools.
function toggleKnifeTool() {
  const btn = $("btn-touchup-knife");
  if (!uiState.knifeOn && btn && btn.disabled) {
    const nMesh = (typeof stepNo === "function" && stepNo("mesh", 2)) || 2;
    toast(`Cut needs a generated 3D mesh for this outfit (card ${nMesh} · Generate).`, true);
    return;
  }
  setKnifeActive(!uiState.knifeOn);
}

// [ / ] keys: step a touch-up slider and fire its input handler.
function nudgeBrushSlider(id, dir) {
  const el = $(id);
  if (!el) return;
  const cur = parseFloat(el.value);
  const step = parseFloat(el.step || "1") || 1;
  const min = parseFloat(el.min);
  const max = parseFloat(el.max);
  // Size moves ~10 % per press (at least 1 px) so big brushes don't take 50 presses
  const delta = id === "brush-size" ? Math.max(step, Math.round(cur * 0.1)) : step;
  const next = Math.max(min, Math.min(max, cur + dir * delta));
  el.value = String(next);
  el.dispatchEvent(new Event("input", { bubbles: true }));
}

function editUndo() {
  if (uiState.busy) return false;
  if (picActive()) return picUndo();
  const shadeOk = typeof tshCanUndo === "function" && tshCanUndo();
  const viewOk = !!LiteViewer?.canUndo?.();
  if (uiState.lastEditSource === "shading" && shadeOk) return tshUndo();
  if (viewOk) return LiteViewer.undoEdit();
  if (shadeOk) return tshUndo();
  if (uiState.applyHistory && uiState.applyHistory.can_undo) return stepLastApply(false);
  return false;
}

function editRedo() {
  if (uiState.busy) return false;
  if (picActive()) return picRedo();
  const shadeOk = typeof tshCanRedo === "function" && tshCanRedo();
  const viewOk = !!LiteViewer?.canRedo?.();
  if (uiState.lastEditSource === "shading" && shadeOk) return tshRedo();
  if (viewOk) return LiteViewer.redoEdit();
  if (shadeOk) return tshRedo();
  if (uiState.applyHistory && uiState.applyHistory.can_redo) return stepLastApply(true);
  return false;
}

// View ▾ (edit bar) and More ▾ (options row): one open at a time; a click outside or Esc closes them
// (Esc then does nothing else, so it never leaves the tool at the same time).
function openToolMenus() {
  return document.querySelectorAll("#panel-3d details.hud-menu[open], #panel-3d details.opt-more[open]");
}

function closeToolMenus(except = null) {
  let n = 0;
  openToolMenus().forEach((d) => {
    if (d === except || (except && d.contains(except))) return;
    d.open = false;
    n++;
  });
  return n;
}

// Scrolling a toolbar must not clip the menu above/below its button.
function positionToolMenu(menu) {
  if (!menu.open) return;
  const pop = menu.querySelector(":scope > .hud-popover");
  const anchor = menu.querySelector(":scope > summary");
  if (!pop || !anchor) return;
  const a = anchor.getBoundingClientRect();
  const r = pop.getBoundingClientRect();
  const above = !!menu.closest("#touchup-panel");
  pop.style.left = `${Math.max(8, Math.min(a.left, innerWidth - r.width - 8))}px`;
  pop.style.top = `${Math.max(8, Math.min(above ? a.top - r.height - 8 : a.bottom + 8, innerHeight - r.height - 8))}px`;
}

function initHorizontalWheelScroll() {
  if (initHorizontalWheelScroll.done) return;
  initHorizontalWheelScroll.done = true;
  document.addEventListener("wheel", (event) => {
    if (event.ctrlKey || event.metaKey || event.defaultPrevented) return;
    const target = event.target instanceof Element ? event.target : null;
    if (!target || target.closest("canvas, select, textarea, input[type='number']")) return;
    let scroller = null;
    let verticalParent = false;
    for (let el = target; el && el !== document.body && el !== document.documentElement; el = el.parentElement) {
      const style = getComputedStyle(el);
      const canX = (style.overflowX === "auto" || style.overflowX === "scroll") && el.scrollWidth > el.clientWidth + 1;
      const canY = (style.overflowY === "auto" || style.overflowY === "scroll") && el.scrollHeight > el.clientHeight + 1;
      if (!scroller) {
        if (canY && !canX) return; // inside a vertical scroller: keep normal vertical scrolling
        if (canX && !canY) {
          scroller = el;
          continue;
        }
      } else if (canY) {
        verticalParent = true;
        break;
      }
    }
    if (!scroller) return;
    const delta = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY;
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? scroller.clientWidth : 1;
    if (!delta) return;
    const canMove = delta > 0
      ? scroller.scrollLeft + scroller.clientWidth < scroller.scrollWidth - 1
      : scroller.scrollLeft > 1;
    if (verticalParent && !canMove) return;
    event.preventDefault();
    scroller.scrollLeft += delta * unit;
  }, { passive: false });
}

function initToolbarScroll() {
  document.querySelectorAll(".mode-tabs, .edit-view-controls, .tool-options-scroll").forEach(attachToolbarScroll);
  initHorizontalWheelScroll();
}

function initToolMenus() {
  if (initToolMenus.done) return;
  initToolMenus.done = true;
  initToolbarScroll();
  document.addEventListener("pointerdown", (e) => {
    openToolMenus().forEach((d) => {
      if (!d.contains(e.target)) d.open = false;
    });
  }, true);
  document.querySelectorAll("#panel-3d details.hud-menu, #panel-3d details.opt-more").forEach((d) => {
    const pop = d.querySelector(":scope > .hud-popover");
    if (pop) new ResizeObserver(() => positionToolMenu(d)).observe(pop);
    d.addEventListener("toggle", () => {
      if (d.open) {
        closeToolMenus(d);
        positionToolMenu(d);
      }
    });
  });
  const reposition = () => {
    openToolMenus().forEach(positionToolMenu);
    openBrushColorPop(false);
    if (typeof openWeightBonePopover === "function") openWeightBonePopover(false);
  };
  const pane = document.querySelector("#panel-3d .viewport-pane");
  const viewRows = Array.from(pane.querySelectorAll(".edit-view-controls"));
  const editBar = $("edit-bar");
  const hint = $("touchup-hint");
  const fitHint = () => { hint.style.visibility = hint.scrollWidth > hint.clientWidth ? "hidden" : ""; };
  new ResizeObserver(fitHint).observe(hint);
  new MutationObserver(fitHint).observe(hint, { childList: true });
  const resizePane = () => {
    // Picture mode swaps in its own middle group: measure whichever one shows.
    const viewRow = viewRows.find((row) => row.getClientRects().length) || viewRows[0];
    const style = getComputedStyle(viewRow);
    const items = Array.from(viewRow.children).filter((el) => el.getClientRects().length);
    const viewWidth = items.reduce((width, el) => {
      const itemStyle = getComputedStyle(el);
      return width + el.getBoundingClientRect().width + parseFloat(itemStyle.marginLeft) + parseFloat(itemStyle.marginRight);
    }, parseFloat(style.paddingLeft) + parseFloat(style.paddingRight)) + Math.max(0, items.length - 1) * parseFloat(style.columnGap);
    const historyWidth = pane.querySelector(".edit-history").getBoundingClientRect().width;
    const commitWidth = pane.querySelector(".edit-commit").getBoundingClientRect().width;
    const barStyle = getComputedStyle(editBar);
    const spacing = 2 * parseFloat(barStyle.columnGap)
      + parseFloat(barStyle.paddingLeft) + parseFloat(barStyle.paddingRight);
    const centeredWidth = viewWidth + 2 * Math.max(historyWidth, commitWidth) + spacing;
    // Scroll the middle strip before moving it above Undo/Redo and Apply.
    const narrow = editBar.clientWidth < Math.max(720, historyWidth + commitWidth + 160 + spacing);
    pane.classList.toggle("is-narrow", narrow);
    pane.classList.toggle("is-compact", !narrow && editBar.clientWidth < centeredWidth);
    reposition();
  };
  const paneObserver = new ResizeObserver(resizePane);
  paneObserver.observe(pane);
  viewRows.forEach((row) => {
    paneObserver.observe(row);
    Array.from(row.children).forEach((item) => paneObserver.observe(item));
  });
  paneObserver.observe(pane.querySelector(".edit-commit"));
  resizePane();
  window.addEventListener("resize", reposition);
  document.querySelectorAll(".edit-view-controls, .tool-options-scroll").forEach((row) => {
    row.addEventListener("scroll", reposition);
  });
  document.addEventListener(
    "keydown",
    (e) => {
      if (e.key !== "Escape" || !openToolMenus().length) return;
      closeToolMenus();
      e.preventDefault();
      e.stopPropagation();
    },
    true,
  );
}

// ONE-EDIT-MODEL: Esc step 2: a selected cut (drawn or applied) or a selected part / pivot
function escClearsSelection() {
  if (typeof psToolEscape === "function" && psToolEscape()) return true; // PAGE-API: a plugin tool's selection
  if (uiState.knifeOn && (LiteViewer?.clearKnifeCutSelection?.() || (uiState.knifeSel ?? -1) >= 0)) {
    if ((uiState.knifeSel ?? -1) >= 0) {
      uiState.knifeSel = -1;
      renderKnifeList();
    }
    syncEditButtonsState();
    return true;
  }
  const vp = LiteViewer?.getPartToolState?.(); // GRAB-PART: the selected part
  if ((vp && vp.sel) || (typeof partsUi !== "undefined" && partsUi.sel.length)) {
    gpSelect(null);
    return true;
  }
  const vs = LiteViewer?.getVertexSelectState?.(); // VERTEX-SELECT: the vertex selection
  if (vsInSelectMode() && vs && vs.count > 0) {
    LiteViewer?.clearVertexSelection?.();
    vsSyncOpts();
    return true;
  }
  return false;
}

/* ==== VERTEX-SELECT (Grab > Select) ==== */
function vsInSelectMode() {
  return uiState.editTool === "sculpt_grab" && uiState.grabMode === "select";
}

function vsPushOptionsToViewer() {
  LiteViewer?.setVertexSelectOptions?.({
    shape: uiState.vertexSelectShape || "box",
    through: !!uiState.vertexSelectThrough,
    softRadius: Math.max(0, (uiState.vertexSelectSoftRadiusMm || 0) / 1000),
  });
}

function vsSyncOpts(stateFromViewer = null) {
  const opts = $("grab-select-opts");
  if (!opts) return;
  const st = stateFromViewer || LiteViewer?.getVertexSelectState?.() || {};
  const count = Number(st.count ?? st.vertCount ?? 0) || 0;
  const shape = uiState.vertexSelectShape === "lasso" ? "lasso" : "box";
  document.querySelectorAll(".vs-shape-btn").forEach((b) => {
    const active = b.dataset.vsShape === shape;
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", String(active));
  });
  if ($("vs-through")) $("vs-through").checked = !!uiState.vertexSelectThrough;
  if ($("vs-count")) $("vs-count").textContent = `${count} vert${count === 1 ? "" : "s"}`;
  const noSel = count <= 0 || !!uiState.busy;
  if ($("btn-vs-shrink")) $("btn-vs-shrink").disabled = noSel;
  if ($("btn-vs-grow")) $("btn-vs-grow").disabled = noSel;
  if ($("btn-vs-push-out")) $("btn-vs-push-out").disabled = noSel;
  if ($("btn-vs-clear")) $("btn-vs-clear").disabled = noSel;
  const clrBtn = $("btn-vs-clear-body");
  if (clrBtn) {
    const baseObj = typeof getBaseOutfitObj === "function" ? getBaseOutfitObj() : null;
    const show =
      uiState.kind !== "prop" &&
      (uiState.activeOutfit || "default") !== "default" &&
      typeof outfitHasAnyMesh === "function" &&
      outfitHasAnyMesh(baseObj);
    clrBtn.hidden = !show;
    clrBtn.disabled = !!uiState.busy;
  }
}

function vsApplyNudge() {
  const num = (id, def = 0) => {
    const v = parseFloat($(id)?.value ?? "");
    return Number.isFinite(v) ? v : def;
  };
  const mv = [num("vs-move-x") / 100, num("vs-move-y") / 100, num("vs-move-z") / 100];
  const turn = [num("vs-turn-x"), num("vs-turn-y"), num("vs-turn-z")];
  const scale = [
    Math.max(0.05, num("vs-scale-x", 100) / 100),
    Math.max(0.05, num("vs-scale-y", 100) / 100),
    Math.max(0.05, num("vs-scale-z", 100) / 100),
  ];
  ["vs-move-x", "vs-move-y", "vs-move-z", "vs-turn-x", "vs-turn-y", "vs-turn-z"].forEach((id) => {
    if ($(id)) $(id).value = "0";
  });
  ["vs-scale-x", "vs-scale-y", "vs-scale-z"].forEach((id) => {
    if ($(id)) $(id).value = "100";
  });
  if (mv.some((x) => x !== 0) || turn.some((x) => x !== 0) || scale.some((x) => Math.abs(x - 1) > 1e-4)) {
    LiteViewer?.nudgeSelectedVertices?.(mv, turn, scale);
  }
}

async function vsClearBody() {
  if (uiState.busy) return;
  const st = LiteViewer?.getVertexSelectState?.() || {};
  const hadMask = (st.count || 0) > 0;
  const totalBefore = st.total ?? st.totalVerts ?? 0;
  let mask = hadMask ? (LiteViewer?.getVertexSelectMask?.() || null) : null;
  if (!(await confirmMeshReplace("Clear Body"))) return;
  if (mask) {
    const stAfter = LiteViewer?.getVertexSelectState?.() || {};
    const totalAfter = stAfter.total ?? stAfter.totalVerts ?? 0;
    if (totalAfter !== totalBefore) mask = null;
  }
  const clearance_m = Math.max(0.001, Math.min(0.02, (uiState.vertexSelectClearanceMm || 4) / 1000));
  setBusy(true, "Clearing base body clipping…");
  try {
    await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob(uiState.busyLabel, "mesh.clear_body", {
        variant: uiState.activeOutfit || "default",
        mask: mask ?? undefined,
        clearance_m,
      });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped();
        return;
      }
      await applySessionSnapshot(await editorState(), true);
      toast("Cleared base body clipping.");
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
    vsSyncOpts();
  }
}

function initVertexSelectControls() {
  document.querySelectorAll(".vs-shape-btn").forEach((btn) => {
    btn.onclick = () => {
      uiState.vertexSelectShape = btn.dataset.vsShape === "lasso" ? "lasso" : "box";
      vsPushOptionsToViewer();
      vsSyncOpts();
    };
  });
  if ($("vs-through")) {
    $("vs-through").onchange = (e) => {
      uiState.vertexSelectThrough = !!e.target.checked;
      vsPushOptionsToViewer();
    };
  }
  if ($("btn-vs-shrink")) $("btn-vs-shrink").onclick = () => LiteViewer?.growVertexSelection?.(-1);
  if ($("btn-vs-grow")) $("btn-vs-grow").onclick = () => LiteViewer?.growVertexSelection?.(1);
  if ($("btn-vs-push-out")) {
    $("btn-vs-push-out").onclick = (e) => LiteViewer?.pushSelectedAlongNormals?.(e.shiftKey ? -0.002 : 0.002);
  }
  if ($("btn-vs-clear-body")) $("btn-vs-clear-body").onclick = vsClearBody;
  if ($("btn-vs-invert")) $("btn-vs-invert").onclick = () => LiteViewer?.invertVertexSelection?.();
  if ($("btn-vs-clear")) $("btn-vs-clear").onclick = () => LiteViewer?.clearVertexSelection?.();
  if ($("vs-clearance")) {
    $("vs-clearance").oninput = (e) => {
      const mm = Math.max(1, Math.min(12, parseInt(e.target.value || "4", 10) || 4));
      uiState.vertexSelectClearanceMm = mm;
      if ($("vs-clearance-val")) $("vs-clearance-val").textContent = `${mm} mm`;
    };
  }
  if ($("vs-soft-radius")) {
    $("vs-soft-radius").oninput = (e) => {
      const mm = Math.max(0, Math.min(40, parseInt(e.target.value || "0", 10) || 0));
      uiState.vertexSelectSoftRadiusMm = mm;
      if ($("vs-soft-radius-val")) $("vs-soft-radius-val").textContent = `${mm} mm`;
      vsPushOptionsToViewer();
    };
  }
  ["vs-move-x", "vs-move-y", "vs-move-z", "vs-turn-x", "vs-turn-y", "vs-turn-z", "vs-scale-x", "vs-scale-y", "vs-scale-z"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    el.onchange = vsApplyNudge;
    el.onkeydown = (e) => {
      if (e.key === "Enter") e.target.blur();
    };
  });
  if (LiteViewer) {
    LiteViewer.onVertexSelectChanged = (st) => vsSyncOpts(st);
  }
  vsPushOptionsToViewer();
  vsSyncOpts();
}
/* ==== /VERTEX-SELECT ==== */

function initTouchUpDock() {
  initBrushColorPop(); // the color swatch opens the palette
  initToolMenus();
  renderRecentSwatches();
  document.querySelectorAll(".touchup-tool[data-tool]").forEach((btn) => {
    const target = btn.dataset.tool || "";
    if (target.startsWith("ps:")) return;
    btn.onclick = () => {
      if (target === "knife") return toggleKnifeTool();
      if (target === "paint" || target === "transparent") return selectBrushFillTool(target); // BRUSH-FILL
      setActiveEditTool(uiState.editTool === target ? "orbit" : target);
    };
  });

  $("brush-color").oninput = () => {
    renderRecentSwatches();
    pushBrushOptionsToViewer();
  };
  $("brush-color").onchange = () => {
    pushRecentColor($("brush-color").value);
    pushBrushOptionsToViewer();
  };
  $("line-width").oninput = () => { // PIXEL-LINE
    $("line-width-val").textContent = $("line-width").value;
    pushBrushOptionsToViewer();
  };
  $("brush-size").oninput = () => {
    $("brush-size-val").textContent = $("brush-size").value;
    pushBrushOptionsToViewer();
  };
  $("bucket-tolerance").oninput = () => {
    $("bucket-tolerance-val").textContent = $("bucket-tolerance").value;
    pushBrushOptionsToViewer();
  };
  $("brush-strength").oninput = () => {
    const val = parseFloat($("brush-strength").value || "1");
    $("brush-strength-val").textContent = val.toFixed(2);
    if (uiState.editTool === "bucket") {
      uiState.bucketStrength = val;
    } else if (uiState.editTool === "paint" || uiState.editTool === "erase" || uiState.editTool === "transparent") {
      if ($("brush-pixel-art")?.checked) uiState.pixelPaintStrength = val;
      else uiState.smoothPaintStrength = val;
    } else if (uiState.editTool === "detail") {
      uiState.detailStrength = val; // DETAIL-BRUSH
    }
    pushBrushOptionsToViewer();
  };
  $("brush-softness").oninput = () => {
    $("brush-softness-val").textContent = Number($("brush-softness").value).toFixed(2);
    pushBrushOptionsToViewer();
  };
  $("brush-pixel-art").onchange = () => {
    syncStrengthSliderForTool(uiState.editTool);
    renderRecentSwatches();
    pushBrushOptionsToViewer();
  };
  if ($("btn-mirror-x")) {
    $("btn-mirror-x").onclick = toggleMirrorX;
  }

  initMirrorCenter();
  initWiggleModeToggle();
  initVertexSelectControls(); // VERTEX-SELECT
  initDetailBrush(); // DETAIL-BRUSH
  initHiddenFill(); // HIDDEN-FILL
  initPaintAlpha(); // PAINT-ALPHA
  initWeightPaint(); // WEIGHT-PAINT
  if ($("btn-touchup-autowiggle")) {
    $("btn-touchup-autowiggle").onclick = autoSeedWiggle;
  }
  if ($("btn-touchup-clearwiggle")) {
    $("btn-touchup-clearwiggle").onclick = () => {
      if (LiteViewer?.clearWiggle?.()) {
        toast("Cleared jiggle weights.");
      }
    };
  }

  $("btn-edit-undo").onclick = () => editUndo();
  $("btn-edit-redo").onclick = () => editRedo();
  $("btn-edit-reset").onclick = () => discardEdits(); // ONE-EDIT-MODEL: Discard, which Undo brings back
  if ($("btn-joints-auto")) $("btn-joints-auto").onclick = () => LiteViewer?.resetJointsToAuto?.();
  $("btn-save-edits").onclick = save3dEdits;

  if (LiteViewer) {
    LiteViewer.onColorPicked = (hex) => {
      if (!hex) return;
      $("brush-color").value = hex;
      pushRecentColor(hex);
      if (uiState.editTool === "eyedropper") selectBrushFillTool("paint", uiState.bfMode?.paint || "brush");
    };
    LiteViewer.onEditStateChanged = (st) => {
      if (st && st.dirty) uiState.lastEditSource = "viewer";
      syncEditButtonsState(st);
      publishEditorPendingEdits().catch(err => toast(err.message, true));
      if ($("brush-pixel-art")?.checked) renderRecentSwatches();
    };
    LiteViewer.onJointHover = (name) => {
      uiState.hoveredJoint = name || null;
      syncJointCursorLabel();
    };
  }

  // Tool toggle / undo / redo keyboard shortcuts
  const TEXT_INPUT_TYPES = new Set(["text", "number", "search", "email", "password", "url", "tel"]);
  const isTextInputElement = (el) => {
    while (el && el.shadowRoot && el.shadowRoot.activeElement) el = el.shadowRoot.activeElement;
    if (!el || !el.tagName) return false;
    if (el.isContentEditable) return true;
    const tag = el.tagName.toUpperCase();
    if (tag === "TEXTAREA" || tag === "SELECT") return true;
    if (tag === "INPUT") {
      return TEXT_INPUT_TYPES.has(String(el.type || "text").toLowerCase());
    }
    return false;
  };

  // Consume the editor’s history shortcuts before the frame forwards shell shortcuts.
  window.addEventListener("keydown", event => {
    if (event.isComposing || event.defaultPrevented) return;
    const key = event.key.toLowerCase();
    if (key === "escape" && (uiState.knifeOn || uiState.editTool !== "orbit")
        && !(event.ctrlKey || event.shiftKey || event.altKey || event.metaKey)
        && $("multiview-preview-overlay").hidden && !isTextInputElement(event.target)) {
      event.preventDefault();
      if (!escClearsSelection()) {
        if (uiState.knifeOn) setKnifeActive(false);
        psToolOff();
        setActiveEditTool("orbit");
      }
      return;
    }
    if (!(event.ctrlKey || event.metaKey) || event.altKey) return;
    if (key !== "s" && isTextInputElement(event.target)) return;
    if (!["s", "y", "z"].includes(key) || $("touchup-bar").hidden) return;
    event.preventDefault();
    if (key === "s") {
      if (!$("btn-save-edits").disabled) applyEditsRun();
    } else if (key === "z" && !event.shiftKey) editUndo();
    else editRedo();
  }, { capture: true });
  window.addEventListener("keydown", (e) => {
    // BUGBASH-F8: no touch-up shortcuts behind an open dialog (choice, About, Guide, Apply to All…)
    if (e.defaultPrevented || document.querySelector(".models-modal-overlay:not([hidden])")) return;

    if (isTextInputElement(document.activeElement) || isTextInputElement(e.target)) return;

    const mod = e.ctrlKey || e.metaKey;
    const key = e.key.toLowerCase();

    if (!$("multiview-preview-overlay").hidden) {
      if (key === "escape") {
        e.preventDefault();
        closeMultiviewPreview();
        return;
      }
      if (!mod && !e.altKey) {
        if (uiState.mvPreviewMode === "cube" && typeof MvPreviewCube !== "undefined") {
          if (e.key === "ArrowLeft") { e.preventDefault(); MvPreviewCube.nudge(90, 0); return; }
          if (e.key === "ArrowRight") { e.preventDefault(); MvPreviewCube.nudge(-90, 0); return; }
          if (e.key === "ArrowUp") { e.preventDefault(); MvPreviewCube.nudge(0, 90); return; }
          if (e.key === "ArrowDown") { e.preventDefault(); MvPreviewCube.nudge(0, -90); return; }
        } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
          const count = Math.max(
            (uiState.painted || []).length,
            (uiState.refined || []).length,
            (uiState.swapped || []).length,
            (uiState.normals || []).length
          );
          if (count > 1) {
            e.preventDefault();
            const next = ((uiState.mvPreviewIdx || 0) + (e.key === "ArrowRight" ? 1 : -1) + count) % count;
            openMultiviewPreview(next);
            return;
          }
        }
        if (/^[1-9]$/.test(e.key)) {
          const idx = Number(e.key) - 1;
          const count = Math.max(
            (uiState.painted || []).length,
            (uiState.refined || []).length,
            (uiState.swapped || []).length,
            (uiState.normals || []).length
          );
          if (idx < count) {
            e.preventDefault();
            openMultiviewPreview(idx);
            return;
          }
        }
      }
      return;
    }

    if (uiState.activeMode !== "3d" || $("touchup-bar").hidden) return;
    // Blender-like viewport camera shortcuts (e.code so they work regardless of NumLock and don't collide with top-row 1)
    if (e.code === "Numpad1") {
      e.preventDefault();
      LiteViewer.setCameraView?.(0, mod ? 180 : 0);
      return;
    }
    if (e.code === "Numpad3") {
      e.preventDefault();
      LiteViewer.setCameraView?.(0, mod ? 270 : 90);
      return;
    }
    if (e.code === "Numpad7") {
      e.preventDefault();
      LiteViewer.setCameraView?.(mod ? -90 : 90, mod ? 180 : 0);
      return;
    }
    if (e.code === "Numpad5" && !mod) {
      e.preventDefault();
      LiteViewer.toggle?.("ortho");
      return;
    }
    if (e.code === "Numpad9" && !mod) {
      e.preventDefault();
      LiteViewer.flipCameraView?.();
      return;
    }
    if (e.code === "Numpad4" && !mod) {
      e.preventDefault();
      LiteViewer.orbitCameraStep?.(-15, 0);
      return;
    }
    if (e.code === "Numpad6" && !mod) {
      e.preventDefault();
      LiteViewer.orbitCameraStep?.(15, 0);
      return;
    }
    if (e.code === "Numpad8" && !mod) {
      e.preventDefault();
      LiteViewer.orbitCameraStep?.(0, -15);
      return;
    }
    if (e.code === "Numpad2" && !mod) {
      e.preventDefault();
      LiteViewer.orbitCameraStep?.(0, 15);
      return;
    }
    if ((e.code === "NumpadDecimal" || e.code === "Home") && !mod) {
      e.preventDefault();
      LiteViewer.resetCamera?.();
      return;
    }
    if (mod) return;

    if (key === "escape" || key === "v" || key === "1") {
      e.preventDefault();
      // ONE-EDIT-MODEL: Esc lets go of a selection first (open menus and popovers close before this
      // handler), then leaves the tool. It never drops pending edits.
      if (key === "escape" && escClearsSelection()) return;
      if (uiState.knifeOn) setKnifeActive(false);
      if (typeof psToolOff === "function") psToolOff(); // PAGE-API
      setActiveEditTool("orbit");
      return;
    }
    if (key === "delete" || key === "backspace") {
      if (uiState.knifeOn && typeof deleteSelectedKnifeCutApp === "function" && deleteSelectedKnifeCutApp()) {
        e.preventDefault();
        return;
      }
      if (typeof gpInPartMode === "function" && gpInPartMode()) {
        e.preventDefault(); // GRAB-PART: Del deletes the selected part (pending until Apply)
        gpDelete();
        return;
      }
    }
    if (key === "x") { // Unified Mirror X symmetry across all 3D tools
      e.preventDefault();
      toggleMirrorX();
      return;
    }
    if (key === "k") {
      e.preventDefault();
      if ($("btn-touchup-knife")?.disabled) return; // BUGBASH-F8: the shortcut obeys the disabled button
      toggleKnifeTool();
      return;
    }
    if (key === "q") {
      const grabBtn = document.querySelector('.touchup-tool[data-tool="sculpt_grab"]');
      if (grabBtn && (grabBtn.disabled || grabBtn.closest(".char-only, .prop-only")?.offsetParent === null)) return;
      e.preventDefault();
      if (uiState.editTool === "sculpt_grab" && uiState.grabMode === "select") {
        setActiveEditTool("orbit");
      } else {
        setGrabMode("select");
        if (uiState.editTool !== "sculpt_grab") setActiveEditTool("sculpt_grab");
      }
      return;
    }
    // [ / ] brush size, Shift+[ / ] strength (e.code: Shift turns the key into { / })
    if (e.code === "BracketLeft" || e.code === "BracketRight") {
      e.preventDefault();
      const lineOn = uiState.lineMode && (uiState.editTool === "paint" || uiState.editTool === "transparent");
      nudgeBrushSlider(lineOn ? "line-width" : e.shiftKey ? "brush-strength" : "brush-size", e.code === "BracketRight" ? 1 : -1);
      return;
    }
    const toolMap = {
      b: "paint",
      e: "erase",
      t: "transparent", // PAINT-ALPHA
      g: "bucket",
      l: "line", // PIXEL-LINE
      r: "tri", // PIXEL-TRI: Fill's Tri toggle: Fill's Tri toggle
      m: "sculpt_grab",
      i: "eyedropper",
      s: "sculpt_smooth",
      w: "wiggle",
      d: "detail", // DETAIL-BRUSH
      j: "joints",
      h: "weights", // WEIGHT-PAINT
    };
    if (toolMap[key]) {
      e.preventDefault();
      const target = toolMap[key];
      // BUGBASH-F8: the shortcut obeys the tool button's disabled state (Fill lives on the Paint button)
      const toolBtn = document.querySelector(`.touchup-tool[data-tool="${target === "bucket" || target === "line" || target === "tri" ? "paint" : target}"]`);
      if (toolBtn && (toolBtn.disabled || toolBtn.closest(".char-only, .prop-only")?.offsetParent === null)) return; // hidden on this kind of project
      // BRUSH-FILL: B / T always open Paint / See-thru as a brush (never close it), G = Paint's Fill mode,
      // so B and G swap back and forth. Clicking the tool button still reopens its last mode / closes it.
      if (target === "paint" || target === "transparent") return selectBrushFillTool(target, "brush");
      if (target === "bucket") return selectBrushFillTool("paint", "fill");
      if (target === "line") {
        // PIXEL-LINE: L draws lines with whichever of Paint / See-thru is open, else with Paint
        const o = brushFillOwner();
        return selectBrushFillTool(o === "transparent" ? "transparent" : "paint", "line");
      }
      if (target === "tri") {
        const inPaintBrush = (uiState.editTool === "paint" || uiState.editTool === "transparent" || uiState.editTool === "erase") && !uiState.lineMode;
        return inPaintBrush ? togglePaintTri() : toggleFillTri(); // PAINT-TRI / PIXEL-TRI
      }
      setActiveEditTool(uiState.editTool === target ? "orbit" : target);
    }
  });
  syncBrushMirrorForTool(uiState.editTool);
  syncBrushPixelArtFromAtlas();
  syncStrengthSliderForTool(uiState.editTool);
  pushBrushOptionsToViewer();
  syncEditButtonsState();
}

/* ==== HIDDEN-FILL ==== */
// Fill tool (G) "Hidden" mode + the Views tool's magenta (TEXTURE-VIEWS: it shows the map while it is on). Texture no bake view saw is filled by the bake
// from its surroundings and often takes the wrong material; this recolors a whole hidden region in
// one click. Map: GET /mesh/bake-seen; painting, hover tint, undo:
// viewer.js HIDDEN-FILL block. The fill is an ordinary paint edit, so Save Edits puts it in the
// paint layer and it survives re-bakes and rebuilds.
function hiddenFillUrl() {
  const o = getActiveOutfitObj();
  const stage = uiState.activeMeshStage;
  // The map belongs to the textured mesh's atlas (final / rigged share it); hp / lp have their own UVs
  if (!o || !(o.has_final_mesh || o.has_rigged_mesh) || (stage && stage !== "final" && stage !== "rigged")) return null;
  return uiState.activeOutfit || "default";
}

function hiddenFillOnModelLoaded() {
  LiteViewer?.setHiddenMaskSource?.(hiddenFillUrl());
}

function renderHiddenFillStatus(info = LiteViewer?.getHiddenFillInfo?.()) {
  const el = $("hidden-fill-status");
  if (!el) return;
  let text = "";
  let title = "";
  if (info && (uiState.fillMode === "hidden" || info.show)) {
    if (info.status === "loading") text = "Finding hidden areas…";
    else if (info.status === "error" || info.status === "none") text = info.message || "No hidden-area map for this model.";
    else if (info.ready) {
      text = `${info.percent.toFixed(0)}% hidden · ${info.regions} area${info.regions === 1 ? "" : "s"}${info.byPart ? " (by body part)" : ""}`;
      if (info.source === "estimate") {
        text += " · estimated";
        title = "This outfit was baked before Polysprite recorded hidden areas, so they were estimated from the mesh. Re-bake the texture for the exact map.";
      }
    }
  }
  el.textContent = text;
  el.title = title;
  el.classList.toggle("is-error", !!info && info.status === "error");
}

function hiddenFillSyncUi(tool = uiState.editTool) {
  const isBucket = tool === "bucket";
  const mode = uiState.fillMode || "color";
  const colorOn = mode === "color" && uiState.fillColor !== false;
  if ($("touchup-fill-opts")) $("touchup-fill-opts").hidden = !isBucket;
  document.querySelectorAll(".fill-mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.fillMode === "hidden" ? mode === "hidden" : colorOn));
  const triBtn = $("btn-fill-tri"); // PIXEL-TRI
  if (triBtn) {
    const triOn = mode !== "hidden" && !!uiState.fillTri;
    triBtn.classList.toggle("active", triOn);
    triBtn.setAttribute("aria-pressed", triOn ? "true" : "false");
  }
  if (isBucket && mode === "hidden") {
    // Whole regions in one flat color: no tolerance / strength sliders (Mirror X still applies)
    if ($("touchup-brush-sliders")) $("touchup-brush-sliders").hidden = true;
  }
  renderHiddenFillStatus();
}


function initHiddenFill() {
  uiState.fillMode = uiState.fillMode || "color";
  if (uiState.fillColor === undefined) uiState.fillColor = true; // PIXEL-TRI
  document.querySelectorAll(".fill-mode-btn").forEach((btn) => {
    btn.onclick = () => {
      if (btn.dataset.fillMode === "hidden") {
        uiState.fillMode = "hidden";
      } else if (uiState.fillMode !== "hidden" && uiState.fillColor !== false && uiState.fillTri) {
        uiState.fillColor = false; // Color clicked while it is on beside Tri: Tri alone
      } else {
        uiState.fillMode = "color";
        uiState.fillColor = true;
      }
      pushBrushOptionsToViewer();
      syncEditButtonsState();
    };
  });
  const triBtn = $("btn-fill-tri"); // PIXEL-TRI
  if (triBtn) triBtn.onclick = () => toggleFillTri(true);
  const paintTriBtn = $("btn-paint-tri"); // PAINT-TRI
  if (paintTriBtn) paintTriBtn.onclick = () => togglePaintTri();
  if (LiteViewer) {
    // the Views tool shows the map quietly: an untextured model just has no magenta yet
    LiteViewer.onHiddenFillStatus = (info) => renderHiddenFillStatus(info);
  }
}
/* ==== /HIDDEN-FILL ==== */

function togglePaintTri() {
  uiState.paintTri = !uiState.paintTri;
  pushBrushOptionsToViewer();
  syncEditButtonsState();
}

// PIXEL-TRI: the Tri toggle of Fill (button, or R). From outside Fill, R opens Fill with Tri alone
// (flat-fill triangles); inside Fill it toggles Tri beside the color fill. Color and Tri are never
// both off.
function toggleFillTri(fromButton = false) {
  const inFill = uiState.editTool === "bucket";
  if (!inFill && !fromButton) {
    const o = brushFillOwner();
    uiState.fillTri = true;
    uiState.fillColor = false;
    uiState.fillMode = "color";
    return selectBrushFillTool(o === "transparent" ? "transparent" : "paint", "fill");
  }
  if (uiState.fillMode === "hidden") {
    uiState.fillMode = "color";
    uiState.fillTri = true;
  } else {
    uiState.fillTri = !uiState.fillTri;
  }
  if (!uiState.fillTri) uiState.fillColor = true;
  pushBrushOptionsToViewer();
  syncEditButtonsState();
}

/* ==== PAINT-ALPHA ==== */
// See-thru tool (T) and the Fill tool's See-thru toggle: texels become fully transparent (alpha 0,
// never partial). The model then renders as an alpha cutout with back faces culled, so a hole shows
// the surface behind it (bangs -> forehead), or the background where nothing is behind. Save Edits
// stores them in the paint layer (they survive re-bakes); export writes alphaMode MASK + RGBA atlas.
// Brush / material logic: viewer.js PAINT-ALPHA blocks.
function initPaintAlpha() {
  uiState.fillClear = !!uiState.fillClear;
  initBrushFill(); // BRUSH-FILL
}
/* ==== /PAINT-ALPHA ==== */

/* ==== DETAIL-BRUSH ==== */
// Detail tool (D): paint where the low-poly rebuild spends more / fewer triangles at the same budget.
// The viewer keeps the brush dabs as 3D stamps (viewer.js DETAIL-BRUSH). ONE-EDIT-MODEL: strokes are
// pending edits like any other; Apply (edit bar) saves them to the outfit (POST /mesh/detail-stamps,
// sidecar detail_stamps.json) and rebuilds the low-poly mesh with them.
// Rebuild at Tri Count, knife cuts, Generate 3D Mesh and GLB import use the saved stamps too.
// TEXEL-DENSITY: the tool's target switch (Mesh | Texture). Texture stamps = texel density for the UV
// atlas, saved to /mesh/texel-stamps; Apply re-lays out the UVs and
// re-projects the cached bake views (POST /texture/apply-density).
const detailSync = { loadSeq: 0 };
const texelState = { applied: true, densityOn: false, outfit: null }; // TEXEL-DENSITY
// Mesh detail: applied = the current mesh was built with exactly the saved strokes
const detailMeshState = { applied: true, outfit: null };

function detailNoteServer(res) {
  if (!res) return;
  detailMeshState.applied = res.applied !== false;
  detailMeshState.outfit = res.outfit_id || uiState.activeOutfit || "default";
}

function detailTarget() {
  return uiState.detailTarget === "texture" ? "texture" : "mesh"; // TEXEL-DENSITY
}

function renderDetailCount() {
  const el = $("detail-stamp-count");
  if (!el) return;
  const tex = detailTarget() === "texture"; // TEXEL-DENSITY
  const info = LiteViewer?.getDetailInfo?.(detailTarget());
  el.title = "";
  if (!info || !info.stamps) {
    el.textContent = "Nothing painted";
    return;
  }
  el.textContent = `${info.strokes} stroke${info.strokes === 1 ? "" : "s"}`;
  el.title = tex
    ? `${info.stamps} brush dabs · ${info.moreVerts} vertices get more texels, ${info.lessVerts} fewer`
    : `${info.stamps} brush dabs · ${info.moreVerts} vertices get more triangles, ${info.lessVerts} fewer`;
}

function renderDetailModeButtons(held = null) {
  const shown = held || uiState.detailMode || "more";
  document.querySelectorAll(".detail-mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.detailMode === shown);
    btn.classList.toggle("held", !!held && btn.dataset.detailMode === held);
  });
}

function detailSyncUi(tool = uiState.editTool) {
  const isDetail = tool === "detail";
  if ($("touchup-detail-opts")) $("touchup-detail-opts").hidden = !isDetail;
  texelSyncUi(); // TEXEL-DENSITY
  const canDetail = outfitFacts().hasHp;
  const btn = $("btn-touchup-detail");
  if (btn) {
    const nMesh = (typeof stepNo === "function" && stepNo("mesh", 2)) || 2;
    btn.disabled = !canDetail || !!uiState.busy;
    btn.title = canDetail ? "Density (D)" : `Density (D) needs a generated or imported mesh (step ${nMesh})`;
  }
  if (isDetail) {
    renderDetailModeButtons();
    renderDetailCount();
  }
}

async function detailOnModelLoaded() {
  const seq = ++detailSync.loadSeq;
  const outfit = uiState.activeOutfit || "default";
  try {
    const [data, tex] = await Promise.all([
      ps.call("texture.detail_stamps", { variant: outfit }),
      ps.call("texture.texel_stamps", { variant: outfit }).catch(() => null), // TEXEL-DENSITY
    ]);
    const df = LiteViewer?.getDirtyFlags?.() || {};
    if (seq !== detailSync.loadSeq || df.dirtyDetail || df.dirtyTexel) return; // a newer load, or painting meanwhile
    LiteViewer?.setDetailStamps?.(data.stamps || [], "mesh");
    LiteViewer?.setDetailStamps?.((tex && tex.stamps) || [], "texture");
    detailNoteServer(data);
    texelNoteServer(tex);
  } catch (_) {
    const df = LiteViewer?.getDirtyFlags?.() || {};
    if (seq === detailSync.loadSeq && !df.dirtyDetail && !df.dirtyTexel) {
      LiteViewer?.setDetailStamps?.([], "mesh");
      LiteViewer?.setDetailStamps?.([], "texture");
    }
  }
  renderDetailCount();
  texelSyncUi();
}

// ==== TEXEL-DENSITY ====
function texelNoteServer(res) {
  texelState.applied = !res || res.applied !== false;
  texelState.densityOn = !!(res && res.density_on);
  texelState.outfit = (res && res.outfit_id) || uiState.activeOutfit || "default";
  renderDetailCount();
  texelSyncUi();
}

function setDetailTargetUi(target) {
  uiState.detailTarget = target === "texture" ? "texture" : "mesh";
  LiteViewer?.setDetailTarget?.(uiState.detailTarget);
  texelSyncUi();
  renderDetailCount();
  syncEditButtonsState();
}

function texelSyncUi() {
  const tex = detailTarget() === "texture";
  document.querySelectorAll(".detail-target-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.detailTarget === (tex ? "texture" : "mesh"));
  });
  const legend = document.querySelector("#touchup-detail-opts .detail-legend");
  if ($("touchup-detail-opts")) $("touchup-detail-opts").classList.toggle("is-texture", tex); // More / Less color chips
  if (legend) {
    legend.classList.toggle("is-texture", tex);
    legend.title = tex
      ? "Violet = fewer texels, grey = unchanged, green = more. Checker squares are 4 x 4 texels. Strokes stack up to 8x."
      : "Blue = fewer triangles, grey = unchanged, orange = more. Strokes stack up to 4x.";
  }
  document.querySelectorAll(".detail-mode-btn").forEach((btn) => {
    const m = btn.dataset.detailMode;
    if (m === "more") btn.title = tex ? "More texture pixels here (green) · hold Shift for Less" : "More triangles here (orange) · hold Shift for Less";
    else if (m === "less") btn.title = tex ? "Fewer texture pixels here (violet) · hold Shift for More" : "Fewer triangles here (blue) · hold Shift for More";
  });
  if ($("btn-touchup-cleardetail")) {
    $("btn-touchup-cleardetail").title = tex ? "Remove all painted texture density from this outfit" : "Remove all painted detail from this outfit";
  }
}

// ONE-EDIT-MODEL: texture density is applied by Apply (touchup_dock.js applyEditsRun); this asks
// first when there are no cached bake views to re-project. Returns false to stop the Apply.
async function confirmTexelDensityResample() {
  const avail = outfitFacts();
  if (!(avail.hasLp || avail.hasFinal)) {
    const nMesh = (typeof stepNo === "function" && stepNo("mesh", 2)) || 2;
    toast(`Build the low-poly mesh first (step ${nMesh} · 3D Mesh).`, true);
    return false;
  }
  const textured = !!(avail.hasFinal || avail.hasBaked);
  if (!(textured && !avail.hasPainted)) return true;
  // no cached bake views: the original texture is re-sampled onto the new layout (no new detail);
  // the engine keeps that original, so erasing the strokes and applying again restores it
  const pick = await askChoice({
    title: "No cached bake views",
    message: [
      "The texture will be re-sampled, not re-baked: bigger areas get no new detail, smaller ones lose some.",
      "The original is kept: erase the strokes and apply again to restore it.",
    ],
    choices: [CHOICE_CANCEL, { id: "go", label: "Apply Anyway", primary: true }],
  });
  return !!pick;
}
// ==== /TEXEL-DENSITY ====

function initDetailBrush() {
  uiState.detailMode = uiState.detailMode || "more";
  uiState.detailTarget = uiState.detailTarget || "mesh"; // TEXEL-DENSITY
  document.querySelectorAll(".detail-target-btn").forEach((btn) => {
    btn.onclick = () => setDetailTargetUi(btn.dataset.detailTarget);
  });
  document.querySelectorAll(".detail-mode-btn").forEach((btn) => {
    btn.onclick = () => {
      uiState.detailMode = btn.dataset.detailMode || "more";
      renderDetailModeButtons();
      pushBrushOptionsToViewer();
      syncEditButtonsState();
    };
  });
  const onMods = (e) => {
    if (uiState.editTool !== "detail") return;
    const base = uiState.detailMode || "more";
    const held = e.ctrlKey || e.altKey ? "erase" : e.shiftKey && base !== "erase" ? (base === "more" ? "less" : "more") : null;
    renderDetailModeButtons(held);
  };
  window.addEventListener("keydown", onMods);
  window.addEventListener("keyup", onMods);
  window.addEventListener("blur", () => renderDetailModeButtons());
  if ($("btn-touchup-cleardetail")) {
    $("btn-touchup-cleardetail").onclick = () => {
      if (!LiteViewer?.clearDetailStamps?.()) toast("Nothing painted yet."); // a pending step: Undo brings it back
    };
  }
  if (LiteViewer) LiteViewer.onDetailStampsChanged = () => renderDetailCount(); // ONE-EDIT-MODEL: pending until Apply
  renderDetailModeButtons();
}
/* ==== /DETAIL-BRUSH ==== */

/* ==== BRUSH-FILL ==== */
// Fill is a mode of Paint and of See-thru, not a tool of its own: the touch-up bar shows Paint and
// See-thru, each with a Brush / Fill switch. Internally Fill is still the "bucket" edit tool;
// uiState.fillClear says whose fill it is (See-thru = fill with transparency). Each tool remembers
// its last mode, so B / T reopen it the way you left it; G jumps to Paint › Fill.
function brushFillOwner(tool = uiState.editTool) {
  if (tool === "bucket") return uiState.fillClear ? "transparent" : "paint";
  if (tool === "eyedropper") return "paint";
  return tool;
}

function selectBrushFillTool(owner, mode = null) {
  uiState.bfMode = uiState.bfMode || { paint: "brush", transparent: "brush" };
  const current = brushFillOwner();
  if (!mode && current === owner) return setActiveEditTool("orbit"); // clicking the active tool closes it
  const m = mode || uiState.bfMode[owner] || "brush";
  uiState.bfMode[owner] = m;
  uiState.lineMode = m === "line"; // PIXEL-LINE: Line is a mode of the paint / see-thru tool
  if (m === "fill") {
    uiState.fillClear = owner === "transparent";
    setActiveEditTool("bucket");
  } else {
    setActiveEditTool(owner);
  }
}

function brushFillSyncUi(tool = uiState.editTool) {
  const owner = brushFillOwner(tool);
  const isFill = tool === "bucket";
  // the owning tool's button stays lit in Fill mode (there is no separate Fill button)
  document.querySelectorAll("#touchup-bar .touchup-tool").forEach((btn) => {
    if (btn.dataset.tool === "paint" || btn.dataset.tool === "transparent") {
      btn.classList.toggle("active", btn.dataset.tool === owner && (tool === owner || isFill || tool === "eyedropper"));
    }
  });
  const isLine = !!uiState.lineMode && (tool === "paint" || tool === "transparent");
  document.querySelectorAll(".brushfill-btn").forEach((b) => {
    const mode = isFill ? "fill" : isLine ? "line" : "brush";
    b.classList.toggle("active", tool !== "eyedropper" && b.dataset.bf === mode);
  });
  const paintTriBtn = $("btn-paint-tri");
  if (paintTriBtn) {
    const showPaintTri = (tool === "paint" || tool === "transparent" || tool === "erase") && !isLine;
    paintTriBtn.hidden = !showPaintTri;
    paintTriBtn.classList.toggle("active", !!uiState.paintTri);
    paintTriBtn.setAttribute("aria-pressed", uiState.paintTri ? "true" : "false");
  }
  const opts = $("touchup-paint-opts");
  if (opts && isFill && uiState.fillClear) opts.classList.add("is-clear"); // no color for See-thru › Fill
}

function initBrushFill() {
  uiState.bfMode = uiState.bfMode || { paint: "brush", transparent: "brush" };
  document.querySelectorAll(".brushfill-btn").forEach((b) => {
    b.onclick = () => selectBrushFillTool(brushFillOwner(), b.dataset.bf === "fill" || b.dataset.bf === "line" ? b.dataset.bf : "brush");
  });
}
/* ==== /BRUSH-FILL ==== */
