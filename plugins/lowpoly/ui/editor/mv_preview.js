function initMvPreview() {
  const mvBeforeFrame = $("mv-preview-before-frame");
  const mvAfterFrame = $("mv-preview-after-frame");
  const syncMvSibling = (sibling) => (t) => {
    if (!$("mv-preview-before-col").hidden && sibling && sibling._setTransform) {
      sibling._setTransform(t.scale, t.tx, t.ty);
    }
  };
  attachInlineZoomPan(mvBeforeFrame, () => $("mv-preview-before-img"), null, syncMvSibling(mvAfterFrame));
  attachInlineZoomPan(mvAfterFrame, () => $("mv-preview-after-img"), null, syncMvSibling(mvBeforeFrame));

  if (typeof MvPreviewCube !== "undefined") {
    MvPreviewCube.init($("mv-preview-before-cube"), $("mv-preview-after-cube"), {
      onFrontFaceChange: (_faceIdx, viewIdx) => {
        if (uiState.mvPreviewOpen && uiState.mvPreviewMode === "cube" && viewIdx >= 0) {
          syncMvPreviewHighlight(viewIdx);
        }
      },
      onFaceClick: (_faceIdx, viewIdx) => {
        if (uiState.mvPreviewOpen && uiState.mvPreviewMode === "cube" && viewIdx >= 0) {
          syncMvPreviewHighlight(viewIdx);
        }
      },
    });
  }
  const mvModeSeg = $("mv-preview-mode-seg");
  if (mvModeSeg) {
    mvModeSeg.addEventListener("click", (e) => {
      const b = e.target.closest("[data-mv-mode]");
      if (!b || !uiState.mvPreviewOpen) return;
      openMultiviewPreview(uiState.mvPreviewIdx || 0, { mode: b.dataset.mvMode });
    });
  }

  $("btn-mv-preview-close").onclick = closeMultiviewPreview;
  $("multiview-preview-overlay").addEventListener("click", (e) => {
    if (e.target === $("multiview-preview-overlay")) closeMultiviewPreview();
  });
}
