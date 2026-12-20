/* ======================================================================== */
/* Pure Studio Shell Session Sync & Startup                                 */
/* ======================================================================== */

let snapshotSeq = 0;

async function applySessionSnapshot(st) {
  if (!st || typeof st !== "object") return;
  const seq = ++snapshotSeq;
  if (st.project && !st.undo) {
    st = await api("/state");
    if (seq !== snapshotSeq) return;
  }
  uiState.lastSnapshot = st;

  const projObj = st.project && typeof st.project === "object" ? st.project : null;
  const rawKind = typeof st.kind === "string"
    ? st.kind
    : projObj && typeof projObj.kind === "string"
      ? projObj.kind
      : "";

  const variants = projObj?.variants || [];
  uiState.variants = variants.map((v) => typeof v === "string" ? { id: v } : v);
  uiState.activeVariant = projObj?.active_variant || "default";

  if (st.undo && typeof st.undo === "object") {
    uiState.undo = {
      can_undo: !!st.undo.can_undo,
      can_redo: !!st.undo.can_redo,
      undo: Array.isArray(st.undo.undo) ? st.undo.undo : [],
      redo: Array.isArray(st.undo.redo) ? st.undo.redo : [],
    };
  } else {
    uiState.undo = { can_undo: false, can_redo: false, undo: [], redo: [] };
  }

  if (projObj) {
    const nextPath = projObj.path || "";
    const prevPath = uiState._sessionProjectPath;
    if (prevPath !== undefined && prevPath !== nextPath) {
      if (window.psKeyDispatch && window.psKeyDispatch.isCaptured()) {
        window.psKeyDispatch.exitCapture("project-change");
      }
      if (typeof window.psPendingDiscardAll === "function") {
        window.psPendingDiscardAll();
      }
    }
    uiState._sessionProjectPath = nextPath;
    const pName = projObj.name || projObj.title || (nextPath ? nextPath.split("/").pop() : "");
    const pFolder = projObj.folder ?? (nextPath.includes("/") ? nextPath.slice(0, nextPath.lastIndexOf("/")) : "");
    const pExists = "exists" in projObj ? !!projObj.exists : Boolean(nextPath);
    uiState.project = { name: pName, path: nextPath, folder: pFolder, exists: pExists };
    renderProjectStatus();
  } else if (st.project === null) {
    const prevPath = uiState._sessionProjectPath;
    uiState._sessionProjectPath = "";
    uiState.project = { name: "", path: "", folder: "", exists: false };
    renderProjectStatus();
    if (prevPath) {
      if (window.psKeyDispatch && window.psKeyDispatch.isCaptured()) {
        window.psKeyDispatch.exitCapture("project-change");
      }
      if (typeof window.psPendingDiscardAll === "function") {
        window.psPendingDiscardAll();
      }
    }
  }

  if (rawKind) {
    if (typeof shellSetKind === "function") shellSetKind(rawKind);
    else {
      uiState.kind = rawKind;
      document.body.dataset.kind = rawKind;
    }
  } else {
    if (typeof shellSyncKindVisibility === "function") shellSyncKindVisibility();
    if (typeof shellSyncVariantUi === "function") shellSyncVariantUi();
  }

  if (typeof shellSyncEditBar === "function") shellSyncEditBar();
  if (seq !== snapshotSeq) return;
  if (typeof autoGrowAllTextareas === "function") autoGrowAllTextareas();
  if (typeof liveSyncEmit === "function") liveSyncEmit("state", st);
  const status = projObj ? await api(`/steps/status?variant=${encodeURIComponent(uiState.activeVariant)}`).catch(() => null) : null;
  if (seq !== snapshotSeq) return;
  psPipe.steps = status?.steps || null;
  liveSyncEmit("pipeline", psPipe.steps);
}

/* ======================================================================== */
/* Initialization                                                           */
/* ======================================================================== */

async function initializeStudio() {
  getStopButtons().forEach((btn) => {
    btn.onclick = sendInterrupt;
  });

  // GPU memory popover
  const gpuBtn = $("btn-gpu-meter");
  const gpuPop = $("gpu-pop");
  const closeGpuPop = () => {
    if (!gpuPop || !gpuBtn) return;
    gpuPop.hidden = true;
    gpuBtn.setAttribute("aria-expanded", "false");
  };
  if (gpuBtn && gpuPop) {
    gpuBtn.onclick = (e) => {
      e.stopPropagation();
      gpuPop.hidden = !gpuPop.hidden;
      gpuBtn.setAttribute("aria-expanded", gpuPop.hidden ? "false" : "true");
      if (!gpuPop.hidden) {
        renderGpuMeter();
        if (typeof placeHeaderPopover === "function") placeHeaderPopover(gpuPop, gpuBtn);
      }
    };
    document.addEventListener("mousedown", (e) => {
      if (!gpuPop.hidden && !gpuPop.contains(e.target) && !gpuBtn.contains(e.target)) closeGpuPop();
    });
    const onGpuPopEsc = (e) => {
      if (e.key === "Escape" && !gpuPop.hidden) {
        e.stopPropagation();
        closeGpuPop();
        return true;
      }
      return false;
    };
    if (window.psKeyDispatch) window.psKeyDispatch.register("gpu-pop-esc", onGpuPopEsc, { phase: "capture", priority: 65 });
    else document.addEventListener("keydown", onGpuPopEsc, true);
  }
  const unloadBtn = $("btn-unload");
  if (unloadBtn) {
    unloadBtn.onclick = async () => {
      closeGpuPop();
      try {
        const r = await api("/unload", { method: "POST" });
        toast(`Freed memory (${(r.freed || []).join(", ") || "already clean"})`);
        refreshStatus();
      } catch (err) {
        toast(err.message, true);
      }
    };
  }

  if (typeof initGuide === "function") initGuide();
  if (typeof initAbout === "function") initAbout();
  if (typeof initShellEditBar === "function") initShellEditBar();
  if (typeof shellInitVariantBar === "function") shellInitVariantBar();

  // Fetch UI manifest first so dynamic tabs, kinds, split screens & slots initialize cleanly.
  const initialManifest = await api("/ui/manifest").catch(() => null);
  if (initialManifest && typeof initialManifest === "object") {
    psPipe.manifest = initialManifest;
    if (typeof shellSyncManifest === "function") shellSyncManifest(initialManifest);
    if (typeof xsSyncManifestScreens === "function") xsSyncManifestScreens(initialManifest);
  }

  if (typeof initModelsSetupModal === "function") initModelsSetupModal();
  if (typeof initPluginsDialog === "function") initPluginsDialog();
  if (typeof initVramTiers === "function") initVramTiers();
  if (typeof llmLoad === "function") llmLoad().catch(() => {});

  const statePromise = api("/state");
  statePromise.catch(() => {});

  let snap = await statePromise;
  if (!snap?.project) {
    const rawKinds = initialManifest?.kinds;
    const kindIds = Array.isArray(rawKinds)
      ? rawKinds.map((k) => (typeof k === "string" ? k : k?.id || k?.name)).filter(Boolean)
      : Object.keys(rawKinds || {});
    const defaultKind = kindIds.includes("character") ? "character" : kindIds[0];
    if (defaultKind) {
      try {
        const list = await api("/projects");
        const firstEntry = Array.isArray(list?.entries) && list.entries.find((e) => e?.path);
        if (firstEntry) {
          await api("/projects/open", { method: "POST", body: JSON.stringify({ path: firstEntry.path }) });
        } else {
          await api("/projects/create", { method: "POST", body: JSON.stringify({ kind: defaultKind }) });
        }
        snap = await api("/state");
      } catch (_) {}
    }
  }
  await applySessionSnapshot(snap);

  if (typeof refreshSetupStatus === "function") {
    await startFirstRunDialogs();
  }

  if (typeof autoGrowTextarea === "function") {
    document.addEventListener("input", (ev) => {
      if (ev.target && ev.target.tagName === "TEXTAREA") autoGrowTextarea(ev.target);
    });
    document.querySelectorAll("details").forEach((det) => {
      det.addEventListener("toggle", () => {
        if (det.open) requestAnimationFrame(() => autoGrowAllTextareas(det));
      });
    });
    autoGrowAllTextareas();
  }

  if (typeof psStart === "function") await psStart();
  restoreStudioMode();
  // The launch screen stays until the workspace's model is on screen; a model that fails is a failed launch.
  if (window.psFrames?.workbenchOpened) await window.psFrames.workbenchOpened(uiState.activeMode);
  positionTopOverlays();
  await new Promise(requestAnimationFrame);
}

window.addEventListener("DOMContentLoaded", async () => {
  const startupScreen = window.psStartup;
  if (startupScreen) startupScreen.onRetry = () => window.location.reload();
  document.body.classList.add("session-loading");
  try {
    await initializeStudio();
    document.body.classList.remove("session-loading");
    if (startupScreen) startupScreen.complete();
    refreshStatus();
    setInterval(refreshStatus, 6000);
    if (typeof liveSyncStart === "function") liveSyncStart();
  } catch (error) {
    if (startupScreen) {
      startupScreen.fail("Could not open workspace.", error.stack || error.message || String(error));
    }
  }
});
