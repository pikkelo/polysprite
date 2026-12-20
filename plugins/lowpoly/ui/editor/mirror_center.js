// One editor setting shared by every Mirror X surface tool; not a pending edit.
function syncMirrorCenterControls() {
  const state = LiteViewer.getMirrorAdjustState();
  const input = $("mirror-center-position");
  if (document.activeElement !== input) input.value = String(Number(uiState.mirrorCenter.toFixed(3)));
  $("mirror-center-reset").disabled = Math.abs(uiState.mirrorCenter) < 1e-8;
  $("mirror-center-adjust").textContent = state.adjusting ? "Done adjusting" : "Adjust center";
}

function changeMirrorCenter(x) {
  if (!Number.isFinite(x)) return;
  uiState.mirrorCenter = LiteViewer.setBrushOptions({ mirrorCenter: x }).mirrorCenter;
  syncMirrorCenterControls();
}

function resetMirrorCenter() {
  LiteViewer.resetMirrorReference();
  changeMirrorCenter(0);
  $("mirror-center-menu").open = false;
}

function initMirrorCenter() {
  const menu = $("mirror-center-menu");
  const input = $("mirror-center-position");
  $("btn-mirror-menu").addEventListener("click", (event) => {
    if ($("btn-mirror-menu").disabled) { event.preventDefault(); event.stopImmediatePropagation(); }
  }, true);
  LiteViewer.onMirrorCenterChanged = (x) => {
    uiState.mirrorCenter = x;
    syncMirrorCenterControls();
  };
  LiteViewer.onMirrorAdjustChanged = (state) => {
    syncMirrorCenterControls();
    if (state.adjusting && !state.draggable) {
      menu.open = true;
      requestAnimationFrame(() => positionToolMenu(menu));
    }
  };
  $("mirror-center-adjust").onclick = () => {
    const next = !LiteViewer.getMirrorAdjustState().adjusting;
    if (next && uiState.knifeOn) setKnifeActive(false);
    if (next && !uiState.mirrorX) toggleMirrorX();
    menu.open = false;
    LiteViewer.setMirrorAdjusting(next);
    syncMirrorCenterControls();
  };
  $("mirror-center-reset").onclick = () => changeMirrorCenter(0);
  input.oninput = () => {
    if (input.value.trim() && !input.validity.badInput) changeMirrorCenter(Number(input.value));
  };
  input.onblur = syncMirrorCenterControls;
  $("mirror-center-decrease").onclick = () => changeMirrorCenter(uiState.mirrorCenter - 0.01);
  $("mirror-center-increase").onclick = () => changeMirrorCenter(uiState.mirrorCenter + 0.01);
  menu.addEventListener("toggle", syncMirrorCenterControls);
  syncMirrorCenterControls();
}

// Only an explicit Fit/Size operation may change the frozen reference scale. A reload or
// remesh never measures a new reference from its possibly different silhouette.
async function applyMirrorResizeSnapshot(snapshot, previousBounds) {
  const outfit = uiState.activeOutfit;
  await applySessionSnapshot(snapshot, true);
  const nextBounds = LiteViewer.getMirrorResizeBounds();
  if (uiState.activeOutfit === outfit && previousBounds && nextBounds) {
    // Height is unchanged by Front's Y turns. Flat meshes use their bounds diagonal.
    const useHeight = previousBounds.height > 0 && nextBounds.height > 0;
    const previousSpan = useHeight ? previousBounds.height : previousBounds.diagonal;
    const nextSpan = useHeight ? nextBounds.height : nextBounds.diagonal;
    if (previousSpan > 0 && nextSpan > 0) {
      const scale = nextSpan / previousSpan;
      const translation = nextBounds.centerX - scale * previousBounds.centerX;
      LiteViewer.scaleMirrorReference(scale, translation);
    }
  }
  syncMirrorCenterControls();
}
