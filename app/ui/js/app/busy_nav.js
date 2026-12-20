/* Busy state, GPU status meter, screen navigation, and universal Shell Edit Bar (Undo/Redo/Apply/Discard). */

function setBusy(on, label = "Working…", kind = "generic") {
  uiState.busyDepth = on ? (uiState.busyDepth || 0) + 1 : Math.max(0, (uiState.busyDepth || 0) - 1);
  if (!on && uiState.busyDepth > 0) return;
  if (on && uiState.busyDepth > 1) {
    document.querySelectorAll("[data-lock-busy]").forEach((btn) => {
      btn.disabled = true;
    });
    return;
  }
  const wasBusy = uiState.busy;
  if (on && typeof snapshotSeq !== "undefined") ++snapshotSeq;
  uiState.busy = on;
  uiState.busyKind = on ? kind : "generic";
  document.dispatchEvent(new CustomEvent("ps:busy", { detail: { on, kind, label, wasBusy } }));
  document.querySelectorAll("[data-lock-busy]").forEach((btn) => {
    btn.disabled = on;
  });
  getStopButtons().forEach((btn) => {
    btn.disabled = !on;
  });
  const strip = $("progress-strip");
  if (strip) strip.hidden = !on;
  if (on) {
    uiState.interruptedRequested = false;
    startJobRecord(label, kind);
    if ($("progress-elapsed")) $("progress-elapsed").textContent = "0s";
  } else {
    if (typeof finishJobRecord === "function") finishJobRecord();
    refreshStatus();
  }
  renderAgentJobStrip();
  renderGpuMeter();
  if (typeof renderProjectStatus === "function") renderProjectStatus();
  shellSyncEditBar();
}

async function sendInterrupt() {
  if (!uiState.busy) return;
  uiState.interruptedRequested = true;
  getStopButtons().forEach((btn) => {
    btn.disabled = true;
  });
  if ($("progress-label")) $("progress-label").textContent = "Stopping…";
  window.ps.jobs.cancelAll();
  try {
    await api("/jobs/stop", { method: "POST", body: "{}" });
  } catch (err) {
    toast(err.message, true);
  }
}

function isAbortError(err) {
  return uiState.interruptedRequested || (err && /interrupt|cancel/i.test(err.message || ""));
}

function notifyStopped() {
  if (uiState.job) uiState.job.stopped = true;
  toast("Stopped.");
}

function renderGpuMeter() {
  const g = uiState.gpu || { state: "connecting" };
  const busy = !!uiState.busy;
  const used = Number(g.usedMb) || 0;
  const total = Number(g.totalMb) || 0;
  const frac = used / (total || 24 * 1024);
  const lit = g.state === "ok" ? Math.min(10, Math.ceil(frac * 10 - 0.05)) : 0;
  ["gpu-meter", "gpu-meter-big"].forEach((id) => {
    const m = $(id);
    if (!m) return;
    m.classList.toggle("busy", busy && g.state === "ok");
    Array.from(m.children || []).forEach((cell, k) => cell.classList.toggle("on", k < lit));
  });
  const btn = $("btn-gpu-meter");
  if (btn) {
    btn.classList.toggle("is-offline", g.state !== "ok");
    btn.classList.toggle("is-down", g.state === "offline");
    btn.title = g.state === "offline" ? "Engine offline" : g.state === "connecting" ? "Connecting…" : "GPU memory";
  }
  const st = $("core-status");
  if (!st) return;
  if (g.state === "connecting") st.textContent = "Connecting…";
  else if (g.state === "offline") st.textContent = "Engine offline";
  else {
    const gb = (used / 1024).toFixed(1);
    const job = uiState.job;
    const what = busy ? (job?.title ? String(job.title).replace(/…$/, "") : "busy") : "idle";
    st.textContent = `${total ? `${gb} of ${Math.round(total / 1024)} GB` : `${gb} GB`} · ${what}${!busy && g.note ? ` · ${g.note}` : ""}`;
  }
}

async function refreshStatus() {
  try {
    const v = await api("/vram");
    const vm = (v && v.vram) || v || {};
    const t = v && typeof v.tier === "object" && v.tier ? v.tier : {};
    const usedMb = Number(vm.allocated_mb ?? vm.used_mb ?? (v && (v.allocated_mb ?? v.used_mb))) || 0;
    const detectedGb = Number(t.detected_gb ?? (v && v.detected_gb)) || 0;
    const totalMb = Number(vm.total_mb ?? (v && v.total_mb) ?? (detectedGb ? detectedGb * 1024 : 0)) || 0;
    uiState.gpu = { state: "ok", usedMb, totalMb, note: "" };
    const stEl = $("core-status");
    if (stEl) {
      const gb = (usedMb / 1024).toFixed(1);
      stEl.title = `Video memory in use: ${gb} GB`;
    }
    if (typeof vramTiersOnStatus === "function" && v && typeof v === "object") {
      vramTiersOnStatus(v);
    }
  } catch (_) {
    uiState.gpu = { ...(uiState.gpu || {}), state: "offline" };
    if ($("core-status")) $("core-status").title = "Can't reach the Polysprite engine.";
  }
  renderGpuMeter();
}

/* ======================================================================== */
/* Universal Shell Edit Bar (Undo / Redo / Pending / Discard / Apply)       */
/* ======================================================================== */

function shellPendingCountForActive() {
  const hostPending = window.psScreenPending?.(uiState.activeMode, undefined, true).length || 0;
  const cur = uiState.activeMode;
  const xsPending =
    cur && typeof xsDefs !== "undefined" && xsDefs.has(cur) && typeof xsPendingCount === "function"
      ? xsPendingCount(xsDefs.get(cur))
      : 0;
  return Math.max(hostPending, xsPending);
}

function shellSyncEditBar() {
  const bar = $("shell-edit-bar");
  if (bar) bar.hidden = shellScreenInfo(uiState.activeMode)?.layout !== "split";
  const undoBtn = $("btn-shell-undo");
  const redoBtn = $("btn-shell-redo");
  const pendGroup = $("shell-pending-group");
  const pendCountEl = $("shell-pending-count");
  const discardBtn = $("btn-shell-discard");
  const applyBtn = $("btn-shell-apply");
  if (!undoBtn && !redoBtn) return;

  const busy = !!uiState.busy;
  const cur = uiState.activeMode;
  const xsState = cur && typeof xsStates !== "undefined" ? xsStates.get(cur) : null;
  const kernelUndo = uiState.undo || {};
  const canUndo = !busy && Boolean((xsState && xsState.undo.length > 0) || kernelUndo.can_undo);
  const canRedo = !busy && Boolean((xsState && xsState.redo.length > 0) || kernelUndo.can_redo);

  if (undoBtn) undoBtn.disabled = !canUndo;
  if (redoBtn) redoBtn.disabled = !canRedo;

  for (const tab of document.querySelectorAll(".mode-tab[data-mode]")) {
    const count = window.psScreenPending?.(tab.dataset.mode).length;
    if (count) tab.dataset.pending = count;
    else delete tab.dataset.pending;
  }
  const pendingN = shellPendingCountForActive();
  if (pendGroup) pendGroup.hidden = pendingN === 0;
  if (pendCountEl) {
    pendCountEl.textContent = pendingN ? `${pendingN} ${pendingN === 1 ? "change" : "changes"}` : "No changes";
    pendCountEl.classList.toggle("has", pendingN > 0);
  }
  if (discardBtn) discardBtn.disabled = busy || !pendingN;
  if (applyBtn) {
    applyBtn.disabled = busy || !pendingN;
    applyBtn.classList.toggle("primary", pendingN > 0 && !busy);
  }
}

async function shellUndo() {
  if (uiState.busy) return;
  const cur = uiState.activeMode;
  const xsState = cur && typeof xsStates !== "undefined" ? xsStates.get(cur) : null;
  if (xsState && xsState.undo.length > 0 && typeof xsUndo === "function") {
    await xsUndo(cur);
    shellSyncEditBar();
    return;
  }
  if (!uiState.undo || !uiState.undo.can_undo) return;
  setBusy(true, "Undoing…");
  try {
    await api("/undo", { method: "POST", body: "{}" });
    const st = await api("/state");
    await applySessionSnapshot(st, false);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function shellRedo() {
  if (uiState.busy) return;
  const cur = uiState.activeMode;
  const xsState = cur && typeof xsStates !== "undefined" ? xsStates.get(cur) : null;
  if (xsState && xsState.redo.length > 0 && typeof xsRedo === "function") {
    await xsRedo(cur);
    shellSyncEditBar();
    return;
  }
  if (!uiState.undo || !uiState.undo.can_redo) return;
  setBusy(true, "Redoing…");
  try {
    await api("/redo", { method: "POST", body: "{}" });
    const st = await api("/state");
    await applySessionSnapshot(st, false);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function shellDiscard() {
  if (uiState.busy) return;
  const cur = uiState.activeMode;
  if (cur && typeof xsDefs !== "undefined" && xsDefs.has(cur) && typeof xsPendingCount === "function" && xsPendingCount(xsDefs.get(cur)) > 0) {
    await xsDiscard(cur);
  }
  window.psPendingDrop(window.psScreenPending(cur, undefined, true));
  shellSyncEditBar();
}

async function shellApply() {
  if (uiState.busy) return;
  const keys = window.psScreenPending(uiState.activeMode, undefined, true);
  if (!keys.length) return true;
  try {
    const apply = window.psFrames?.applyWorkbenchEdits(uiState.activeMode);
    if (apply ? !(await apply) : !(await window.psPendingApplyKeys(keys))) return false;
  } catch (err) {
    toast(err.message, true);
    return false;
  }
  shellSyncEditBar();
  return true;
}

function initShellEditBar() {
  $("btn-shell-undo")?.addEventListener("click", shellUndo);
  $("btn-shell-redo")?.addEventListener("click", shellRedo);
  $("btn-shell-discard")?.addEventListener("click", shellDiscard);
  $("btn-shell-apply")?.addEventListener("click", shellApply);
  document.addEventListener("ps:pending", shellSyncEditBar);

  const onHistoryKey = (e) => {
    const mod = e.ctrlKey || e.metaKey;
    if (!mod || e.altKey) return false;
    const k = String(e.key || "").toLowerCase();
    if (k !== "z" && k !== "y") return false;
    const t = e.target;
    if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return false;
    if (document.querySelector(".models-modal-overlay:not([hidden])")) return false;
    e.preventDefault();
    if (k === "y" || e.shiftKey) shellRedo();
    else shellUndo();
    return true;
  };
  if (window.psKeyDispatch) {
    window.psKeyDispatch.register("shell-history", onHistoryKey, { phase: "bubble", priority: 5 });
  }
  shellSyncEditBar();
}

/* ======================================================================== */
/* Screen Navigation                                                        */
/* ======================================================================== */

async function requestStudioMode(mode) {
  const cur = uiState.activeMode;
  if (mode === cur) return true;
  const pendingN = shellPendingCountForActive();
  if (cur === "3d" && pendingN > 0 && window.psFrames?.hasWorkbenchEdits(cur)) {
    const pick = await askChoice({
      title: "Apply your changes?",
      message: "The 3D view has unapplied changes.",
      choices: [CHOICE_CANCEL, { id: "discard", label: "Discard Changes", danger: true }, { id: "apply", label: "Apply", primary: true }],
    });
    if (!pick) return false;
    if (pick === "apply") {
      const ok = await shellApply();
      if (!ok) return false;
    } else {
      await shellDiscard();
    }
  }
  if (window.psKeyDispatch && window.psKeyDispatch.isCaptured()) {
    window.psKeyDispatch.exitCapture("navigate");
  }
  setStudioMode(mode);
  return true;
}

function setStudioMode(mode) {
  const prev = uiState.activeMode;
  if (typeof xsBeforeMode === "function") xsBeforeMode(mode);
  uiState.activeMode = mode;
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle("active", active);
    if (btn.getAttribute("role") === "tab") btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll("[data-mode-panel]").forEach((panel) => {
    panel.hidden = panel.dataset.modePanel !== mode;
  });
  if (typeof autoGrowAllTextareas === "function") requestAnimationFrame(() => autoGrowAllTextareas());
  if (typeof xsOnMode === "function") xsOnMode(mode);
  shellSyncVariantUi();
  if (window.psFrames && typeof window.psFrames.onScreenChanged === "function") {
    window.psFrames.onScreenChanged(prev, mode);
  }
  shellSyncEditBar();
  positionTopOverlays();
  try {
    localStorage.setItem("polysprite.studioMode", mode);
  } catch (_) {}
}

function restoreStudioMode() {
  let saved = null;
  try {
    saved = localStorage.getItem("polysprite.studioMode");
  } catch (_) {}
  const kind = uiState.kind || "";
  const kindInfo = typeof shellKindInfo === "function" ? shellKindInfo(kind) : null;
  const defaultScreen = (kindInfo && kindInfo.default_screen) || "";
  const panelExists = (id) => !!(id && document.querySelector(`[data-mode-panel="${CSS.escape(id)}"]`));

  if (saved && panelExists(saved)) {
    const sc = typeof shellScreenInfo === "function" ? shellScreenInfo(saved) : null;
    const fits = !sc || !Array.isArray(sc.kinds) || !sc.kinds.length || !kind || sc.kinds.includes(kind);
    if (fits) {
      setStudioMode(saved);
      return;
    }
  }
  if (defaultScreen && panelExists(defaultScreen)) {
    setStudioMode(defaultScreen);
    return;
  }
  const firstPanel = document.querySelector("#studio-stage > [data-mode-panel]");
  if (firstPanel && firstPanel.dataset.modePanel) {
    setStudioMode(firstPanel.dataset.modePanel);
  }
}

async function startFirstRunDialogs() {
  let seen = false;
  try {
    seen = localStorage.getItem("polysprite.guideSeen") === "1" ||
      new URLSearchParams(window.location.search).get("noguide") === "1";
  } catch (_) {}
  await refreshSetupStatus({ autoOpenIfMissing: true });
  if (seen || (uiState.project && uiState.project.exists)) return;
  const models = $("models-modal-overlay");
  if (!models || models.hidden) {
    if (typeof openGuide === "function") openGuide();
    return;
  }
  const mo = new MutationObserver(() => {
    if (!models.hidden) return;
    mo.disconnect();
    if (uiState.project && uiState.project.exists) return;
    if (typeof openGuide === "function") openGuide();
  });
  mo.observe(models, { attributes: true, attributeFilter: ["hidden"] });
}
