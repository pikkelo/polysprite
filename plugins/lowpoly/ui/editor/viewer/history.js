  function setEditTool(tool) {
    const prev = brush.tool;
    const next = VALID_TOOLS.has(tool) ? tool : "orbit";
    // TEXTURE-PREVIEW: brushes / fill / pick work on the real texture, so a preview ends here
    if (next !== "orbit" && next !== "joints" && tunerPreviewTex) {
      setTexturePreview(null);
      if (typeof LiteViewer.onTexturePreviewEnded === "function") LiteViewer.onTexturePreviewEnded();
    }
    brush.tool = next;
    syncTriWire(); // PIXEL-TRI
    if (next !== "sculpt_grab" && editModel) showPieceHighlight(editModel, -1); // MOVE-PIECE
    wiggleHeatmapUniform.value = next === "wiggle" ? 1.0 : 0.0;
    wiggleSwayUniform.value = next === "wiggle" ? 0.55 : 1.0;
    weightHeatmapUniform.value = next === "weights" ? 1.0 : 0.0; // WEIGHT-PAINT
    stampSyncView(); // STAMP-LAYERS: the tool's layer is tinted (or the one shown outside its tool)
    if (next !== "weights") {
      wpStopFlex(); // WEIGHT-PAINT: the flexed bone goes back to the pose
      wpHover(null);
    }
    if (brushRing && brushRing.material && brushRing.material.color) {
      // PAINT-ALPHA: magenta ring for the Transparent brush; STAMP-LAYERS: the layer's color (Density: orange More / blue Less)
      brushRing.material.color.setHex(
        next === "wiggle" ? 0xfb923c : next === "transparent" ? 0xe879f9 : stampRingColor() ?? surfaceRingColor() ?? 0x38bdf8
      );
      if (next === "weights") brushRing.material.color.setHex(WP_MODE_COLORS[wpState.mode] || 0xef4444); // WEIGHT-PAINT
    }
    if (next !== "orbit") {
      holdAnimationForTool(next); // ANIM-PAUSE: surface tools pause the clip, the others go to bind
      state.turntable = false;
    }
    if ((next === "orbit" || next === "joints" || next === "bucket" || (typeof vertexSelectActive === "function" && vertexSelectActive())) && brushRing) {
      brushRing.visible = false;
    }
    if (next !== "bucket") hfHover(null); // HIDDEN-FILL
    if ((prev === "joints" || prev === "bucket") && next !== prev) {
      if (prev === "joints") {
        if (hoveredJointIdx !== -1 && typeof LiteViewer.onJointHover === "function") {
          LiteViewer.onJointHover(null);
        }
        hoveredJointIdx = -1;
        activeJointIdx = -1;
      }
      if (renderer && renderer.domElement && renderer.domElement.style) {
        renderer.domElement.style.cursor = "";
      }
    }
    if (skeletonHelper) {
      skeletonHelper.visible = state.skeletonVisible && next !== "joints";
    }
    if (jointGizmoGroup) {
      jointGizmoGroup.visible = next === "joints";
      if (next === "joints") updateJointGizmos();
    }
    if (prev !== next && (prev === "joints" || next === "joints")) {
      applyMaterialState();
    }
    wpSyncMarkers(); // WEIGHT-PAINT: joint squares only with the Weights tool
    if (prev !== next) {
      ptModeChanged(); // GRAB-PART
      if (typeof vsModeChanged === "function") vsModeChanged();
    }
    notifyEditStateChanged();
    return brush.tool;
  }

  function setBrushOptions(opts = {}) {
    if (!opts || typeof opts !== "object") return getBrushOptions();
    const previousSize = brush.size;
    if (typeof opts.color === "string" && /^#[0-9a-fA-F]{3,6}$/.test(opts.color.trim())) {
      brush.color = opts.color.trim();
    }
    if (opts.size !== undefined && Number.isFinite(Number(opts.size))) {
      brush.size = Math.max(2, Math.min(80, Number(opts.size)));
    }
    if (opts.strength !== undefined && Number.isFinite(Number(opts.strength))) {
      brush.strength = Math.max(0.05, Math.min(1.0, Number(opts.strength)));
    }
    if (opts.softness !== undefined && Number.isFinite(Number(opts.softness))) {
      brush.softness = Math.max(0.0, Math.min(1.0, Number(opts.softness)));
    }
    const previousMirror = brush.mirrorX;
    const previousPlane = brush.mirrorPlaneX;
    const previousCenter = brush.mirrorCenter;
    if (opts.mirrorX !== undefined) brush.mirrorX = !!opts.mirrorX;
    if (opts.mirrorCenter !== undefined && Number.isFinite(Number(opts.mirrorCenter))) {
      const center = Number(opts.mirrorCenter);
      const plane = mirrorAdjust.referenceOriginX + center * mirrorAdjust.referenceWidth;
      if (Number.isFinite(plane)) {
        brush.mirrorCenter = center;
        brush.mirrorPlaneX = plane;
      }
    }
    if (previousMirror !== brush.mirrorX || previousPlane !== brush.mirrorPlaneX || previousCenter !== brush.mirrorCenter) {
      wpState.partKey = "";
      wpState.hoverKey = "";
      wpHover(null);
      hfHover(null);
      wpWriteHeat(editModel);
      syncMirrorPlaneGuide(true);
      refreshMirrorAdjust();
      refreshBrushCursor();
      if (previousCenter !== brush.mirrorCenter && typeof LiteViewer.onMirrorCenterChanged === "function") {
        LiteViewer.onMirrorCenterChanged(brush.mirrorCenter);
      }
    }
    if (opts.pixelArt !== undefined) {
      brush.pixelArt = !!opts.pixelArt;
    }
    if (opts.lineMode !== undefined) brush.lineMode = !!opts.lineMode; // PIXEL-LINE
    if (opts.fillTri !== undefined) brush.fillTri = !!opts.fillTri; // PIXEL-TRI
    if (opts.paintTri !== undefined) brush.paintTri = !!opts.paintTri; // PAINT-TRI
    if (opts.fillColor !== undefined) brush.fillColor = !!opts.fillColor;
    if (opts.lineWidth !== undefined && Number.isFinite(Number(opts.lineWidth))) brush.lineWidth = Math.max(1, Math.min(12, Math.round(Number(opts.lineWidth))));
    if (typeof opts.ditherMode === "string") {
      brush.ditherMode = opts.ditherMode;
    }
    if (opts.bucketTolerance !== undefined && Number.isFinite(Number(opts.bucketTolerance))) {
      brush.bucketTolerance = Math.max(0, Math.min(128, Math.round(Number(opts.bucketTolerance))));
    }
    if (opts.wiggleMode === "paint" || opts.wiggleMode === "erase" || opts.wiggleMode === "smooth") {
      brush.wiggleMode = opts.wiggleMode;
    }
    if ((opts.grabMode === "region" || opts.grabMode === "part" || opts.grabMode === "select") && opts.grabMode !== brush.grabMode) {
      brush.grabMode = opts.grabMode; // GRAB-PART: Region | Part | Select
      if (editModel) showPieceHighlight(editModel, -1);
      if (brushRing) brushRing.visible = false;
      ptModeChanged();
      if (typeof vsModeChanged === "function") vsModeChanged();
    }
    if (opts.fillMode !== undefined) hfSetFillMode(opts.fillMode); // HIDDEN-FILL
    if (opts.fillClear !== undefined) brush.fillClear = !!opts.fillClear; // PAINT-ALPHA
    if (opts.detailMode === "more" || opts.detailMode === "less" || opts.detailMode === "erase") {
      brush.detailMode = opts.detailMode; // DETAIL-BRUSH
      stampSyncView(); // the ring takes the mode's color
    }
    hfSyncUniforms(); // HIDDEN-FILL: hover preview follows the brush color
    syncTriWire(); // PIXEL-TRI
    if (brush.size !== previousSize) refreshBrushCursor();
    return getBrushOptions();
  }

  function getBrushOptions() {
    return {
      tool: brush.tool,
      color: brush.color,
      size: brush.size,
      strength: brush.strength,
      softness: brush.softness,
      mirrorX: brush.mirrorX,
      mirrorCenter: brush.mirrorCenter,
      mirrorPlaneX: brush.mirrorPlaneX,
      mirrorReferenceWidth: mirrorAdjust.referenceWidth,
      mirrorReferenceOriginX: mirrorAdjust.referenceOriginX,
      pixelArt: brush.pixelArt,
      lineMode: !!brush.lineMode, // PIXEL-LINE
      fillTri: !!brush.fillTri, // PIXEL-TRI
      paintTri: !!brush.paintTri, // PAINT-TRI
      fillColor: brush.fillColor !== false,
      lineWidth: brush.lineWidth,
      ditherMode: brush.ditherMode,
      bucketTolerance: brush.bucketTolerance,
      wiggleMode: brush.wiggleMode,
      grabMode: brush.grabMode, // MOVE-PIECE
      fillClear: !!brush.fillClear, // PAINT-ALPHA
      detailMode: brush.detailMode, // DETAIL-BRUSH
    };
  }

  // PAINT-ALPHA: transparent texels in the 3D view's texture right now (Save Edits keeps them)
  function getClearTexelCount() {
    const d = editModel && editModel.liveImageData ? editModel.liveImageData.data : null;
    if (!d) return 0;
    let n = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i] < PAINT_ALPHA_CUT) n++;
    return n;
  }

  function canUndo() {
    return !!(editModel && editModel.undoStack.length > 0);
  }

  function canRedo() {
    return !!(editModel && editModel.redoStack.length > 0);
  }

  function hasDirtyJoints() {
    return !!getDirtyFlags().dirtyJoints;
  }

  function hasUnsavedEdits() {
    return !!getDirtyFlags().dirty; // ONE-EDIT-MODEL: every tool's pending edits
  }

  function syncHasRealTextureAfterHistory() {
    if (!editModel) return;
    const { dirtyTexture } = getDirtyFlags();
    const nextReal = !!(editModel.initialHasRealTexture || dirtyTexture);
    if (editModel.hasRealTexture !== nextReal) {
      editModel.hasRealTexture = nextReal;
      applyMaterialState();
    }
  }

  // ==== ONE-EDIT-MODEL: one history for every 3D tool, in the order things happened ====
  // Entry kinds: paint, sculpt, wiggle, stamp (a stamp layer: Density), joints, weights (state the viewer owns),
  // "app" (state the app owns: drawn cut lines, applied-cut edits, pivot moves; restored through
  // LiteViewer.onAppHistory(tag, snapshot, side)), "setting" (TEXTURE-VIEWS: a change that took effect
  // at once, e.g. an added view: in the history, but never pending, so Apply / Discard leave it alone)
  // and "discard" (Discard: the entries it dropped, so Undo brings them back and Redo discards them again).
  function applyHistoryEntry(entry, side) {
    const snap = entry[side];
    if (entry.kind === "paint") {
      applyPaintSnapshot(editModel, snap);
      syncHasRealTextureAfterHistory();
    } else if (entry.kind === "sculpt") {
      applySculptSnapshot(editModel, snap);
      if (knife.on && typeof syncKnifeBasePose === "function") syncKnifeBasePose(true);
      ptRefresh(); // GRAB-PART: the selection and gizmo follow a moved part
      ptNotify();
      if (typeof vsRefresh === "function") vsRefresh();
      if (brush.mirrorX) syncMirrorPlaneGuide(true);
    } else if (entry.kind === "wiggle") {
      applyWiggleSnapshot(editModel, snap);
    } else if (entry.kind === "stamp") {
      stampApplySnapshot(entry.layer, snap); // STAMP-LAYERS
    } else if (entry.kind === "joints") {
      applyJointSnapshot(snap);
    } else if (entry.kind === "weights") {
      wpApplySnapshot(editModel, snap); // WEIGHT-PAINT
    } else if (entry.kind === "remove") {
      ptApplyRemoved(snap); // GRAB-PART: deleted parts (pending)
      if (typeof vsRefresh === "function") vsRefresh();
    } else if (entry.kind === "app" || entry.kind === "setting") {
      if (typeof LiteViewer.onAppHistory === "function") LiteViewer.onAppHistory(entry.tag, snap, side);
    }
  }

  // TEXTURE-VIEWS: a setting that already took effect (an added or removed view) joins the history
  function pushSettingEdit(tag, before, after) {
    if (!editModel) return false;
    pushUndoEntry(editModel, { kind: "setting", tag: String(tag), before, after });
    return true;
  }

  // An edit the app keeps itself (a cut line, a pivot move) joins the one history.
  function pushAppEdit(tag, before, after) {
    if (!editModel) return false;
    pushUndoEntry(editModel, { kind: "app", tag: String(tag), before, after });
    return true;
  }

  // App edits whose owner went away (a plugin page turned off or reloaded): out of the history, as if
  // never made (also from inside Discard steps); their values are the owner's to drop.
  function dropAppEdits(tags) {
    if (!editModel || !tags || !tags.length) return;
    const drop = new Set(tags.map(String));
    const keep = (e) => !(e.kind === "app" && drop.has(e.tag));
    const prune = (stack) => stack.filter(keep).map((e) => (e.kind === "discard" ? { ...e, stack: prune(e.stack) } : e));
    editModel.undoStack = prune(editModel.undoStack);
    editModel.redoStack = prune(editModel.redoStack);
    const keys = permanentDirtyKeys(editModel);
    const left = keys.filter((k) => !drop.has(k.replace(/^app:/, "")));
    keys.length = 0;
    keys.push(...left);
    notifyEditStateChanged();
  }

  // Full current state of the kinds whose oldest steps fell off the history (a Discard of those
  // can't be rebuilt from the steps that are left).
  function captureLostKinds() {
    const lost = {};
    const m = editModel;
    if (m.permanentlyDirtyPaint && m.liveImageData) lost.paint = new Uint8ClampedArray(m.liveImageData.data);
    if (m.permanentlyDirtyGeom && m.worldPositions) lost.sculpt = new Float32Array(m.worldPositions);
    if (m.permanentlyDirtyWiggle && m.wiggleValues) lost.wiggle = new Float32Array(m.wiggleValues);
    if (m.permanentlyDirtyJoints && jointState) lost.joints = new Float32Array(jointState.currentPositions);
    if (m.permanentlyDirtyWeights && m.wp) lost.weights = { J: new Uint16Array(m.wp.J), W: new Float32Array(m.wp.W) };
    for (const k of permanentDirtyKeys(m)) {
      if (stampLayerOf(k)) (lost.stamps = lost.stamps || {})[k] = stampGet(k); // STAMP-LAYERS: key = layer id
      else if (k === "remove" && m.removedMask) lost.remove = new Uint8Array(m.removedMask); // GRAB-PART
    }
    return lost;
  }

  function restoreLostKinds(lost) {
    if (!lost) return;
    if (lost.paint) applyPaintSnapshot(editModel, lost.paint);
    if (lost.sculpt) applySculptSnapshot(editModel, lost.sculpt);
    if (lost.wiggle) applyWiggleSnapshot(editModel, lost.wiggle);
    if (lost.joints) applyJointSnapshot(lost.joints);
    if (lost.weights) wpApplySnapshot(editModel, lost.weights);
    for (const [id, rows] of Object.entries(lost.stamps || {})) stampApplySnapshot(id, rows); // STAMP-LAYERS
    if (lost.remove) ptApplyRemoved(lost.remove); // GRAB-PART
  }

  const PERMANENT_FLAGS = ["permanentlyDirtyPaint", "permanentlyDirtyGeom", "permanentlyDirtyWiggle", "permanentlyDirtyJoints", "permanentlyDirtyWeights"];

  // Discard everything pending into `entry` (a "discard" step): newest first back to the start.
  function discardInto(entry) {
    const m = editModel;
    entry.kind = "discard";
    entry.stack = m.undoStack.slice();
    entry.flags = PERMANENT_FLAGS.filter((f) => m[f]);
    entry.keys = permanentDirtyKeys(m).slice();
    entry.lost = captureLostKinds();
    for (let i = entry.stack.length - 1; i >= 0; i--) {
      const k = entry.stack[i].kind;
      if (k !== "discard" && k !== "setting") applyHistoryEntry(entry.stack[i], "before");
    }
    // steps that fell off the history: back to the model as loaded
    if (m.permanentlyDirtyPaint && m.initialImageData) applyPaintSnapshot(m, m.initialImageData.data);
    if (m.permanentlyDirtyGeom && m.initialWorldPositions) applySculptSnapshot(m, m.initialWorldPositions);
    if (m.permanentlyDirtyWiggle && m.initialWiggleValues) applyWiggleSnapshot(m, m.initialWiggleValues);
    if (m.permanentlyDirtyJoints && jointState && jointState.initialPositions) applyJointSnapshot(jointState.initialPositions);
    if (m.permanentlyDirtyWeights && m.wp) wpApplySnapshot(m, { J: m.wp.initJ, W: m.wp.initW });
    if (permanentDirtyKeys(m).includes("remove")) ptApplyRemoved(null); // GRAB-PART
    PERMANENT_FLAGS.forEach((f) => (m[f] = false));
    permanentDirtyKeys(m).length = 0;
    m.undoStack.length = 0;
    m.undoStack.push(...entry.stack.filter((e) => e.kind === "setting"), entry); // settings stay as they are
    syncHasRealTextureAfterHistory();
  }

  // Undo of a Discard: what it dropped comes back, replayed in order.
  function restoreDiscarded(entry) {
    const m = editModel;
    restoreLostKinds(entry.lost);
    for (const e of entry.stack) if (e.kind !== "discard" && e.kind !== "setting") applyHistoryEntry(e, "after");
    m.undoStack.length = 0;
    m.undoStack.push(...entry.stack);
    PERMANENT_FLAGS.forEach((f) => (m[f] = entry.flags.includes(f)));
    const keys = permanentDirtyKeys(m);
    keys.length = 0;
    keys.push(...entry.keys);
    syncHasRealTextureAfterHistory();
  }

  function undoEdit() {
    if (!canUndo()) return false;
    const entry = editModel.undoStack.pop();
    editModel.redoStack.push(entry);
    if (entry.kind === "discard") restoreDiscarded(entry);
    else applyHistoryEntry(entry, "before");
    notifyEditStateChanged();
    return true;
  }

  function redoEdit() {
    if (!canRedo()) return false;
    const entry = editModel.redoStack.pop();
    if (entry.kind === "discard") discardInto(entry);
    else {
      editModel.undoStack.push(entry);
      applyHistoryEntry(entry, "after");
    }
    notifyEditStateChanged();
    return true;
  }

  // Discard (edit bar): drops every pending edit as one step that Undo can bring back.
  // `record` = false: forget them for good (the model is about to be replaced).
  function resetEdits(record = true) {
    if (!editModel) return false;
    if (record) {
      if (!hasUnsavedEdits()) return false;
      editModel.redoStack.length = 0;
      discardInto({});
      notifyEditStateChanged();
      return true;
    }
    if (editModel.initialImageData) {
      applyPaintSnapshot(editModel, editModel.initialImageData.data);
    }
    if (editModel.initialWorldPositions) {
      applySculptSnapshot(editModel, editModel.initialWorldPositions);
    }
    if (editModel.initialWiggleValues) {
      applyWiggleSnapshot(editModel, editModel.initialWiggleValues);
    }
    if (jointState && jointState.initialPositions) {
      applyJointSnapshot(jointState.initialPositions);
    }
    if (editModel.wp) wpApplySnapshot(editModel, { J: editModel.wp.initJ, W: editModel.wp.initW }); // WEIGHT-PAINT
    if (editModel.removedMask) ptApplyRemoved(null); // GRAB-PART
    for (let i = editModel.undoStack.length - 1; i >= 0; i--) {
      const e = editModel.undoStack[i];
      if (e.kind === "stamp" || e.kind === "app") applyHistoryEntry(e, "before");
    }
    editModel.undoStack.length = 0;
    editModel.redoStack.length = 0;
    PERMANENT_FLAGS.forEach((f) => (editModel[f] = false));
    permanentDirtyKeys(editModel).length = 0;
    syncHasRealTextureAfterHistory();
    notifyEditStateChanged();
    return true;
  }
  // ==== /ONE-EDIT-MODEL ====

  function float32ArrayToBase64(f32) {
    const bytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
    let binary = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
  }

  // Projection-only texture (server `paint_base.png`) for the Erase brush; must match the atlas size.
  let projectionBase = { data: null, w: 0, h: 0, token: 0 };

  function setProjectionBase(url) {
    const token = projectionBase.token + 1;
    projectionBase = { data: null, w: 0, h: 0, token };
    attachProjectionBase();
    if (!url) return;
    const img = new Image();
    img.onload = () => {
      if (projectionBase.token !== token) return;
      const cv = document.createElement("canvas");
      cv.width = img.naturalWidth;
      cv.height = img.naturalHeight;
      const ctx = cv.getContext("2d", { willReadFrequently: true }) || cv.getContext("2d");
      ctx.drawImage(img, 0, 0);
      projectionBase = {
        data: ctx.getImageData(0, 0, cv.width, cv.height).data,
        w: cv.width,
        h: cv.height,
        token,
      };
      attachProjectionBase();
    };
    img.src = url;
  }

  function attachProjectionBase() {
    if (!editModel) return;
    const p = projectionBase;
    editModel.projectionData =
      p.data && p.w === editModel.texWidth && p.h === editModel.texHeight ? p.data : null;
  }

  function hasProjectionBase() {
    return !!(editModel && editModel.projectionData);
  }

  function exportEdits() {
    if (!editModel) {
      return {
        dirtyTexture: false,
        dirtyGeometry: false,
        dirtyWiggle: false,
        dirtyWeights: false, // WEIGHT-PAINT
        weights: null,
        textureDataUrl: null,
        positionsBase64: null,
        wiggleBase64: null,
        vertexCount: 0,
        removedBase64: null, // GRAB-PART
      };
    }
    const { dirtyTexture, dirtyGeometry, dirtyWiggle, dirtyWeights, dirtyRemove } = getDirtyFlags();
    const weights = dirtyWeights ? exportWeights() : null; // WEIGHT-PAINT: changed skin rows
    return {
      dirtyTexture,
      dirtyGeometry,
      dirtyWiggle,
      dirtyWeights: !!weights,
      weights,
      textureDataUrl:
        dirtyTexture && editModel.paintCanvas ? editModel.paintCanvas.toDataURL("image/png") : null,
      positionsBase64:
        dirtyGeometry && editModel.worldPositions
          ? float32ArrayToBase64(editModel.worldPositions)
          : null,
      wiggleBase64:
        dirtyWiggle && editModel.wiggleValues
          ? float32ArrayToBase64(editModel.wiggleValues)
          : null,
      vertexCount: editModel.totalVerts,
      // GRAB-PART: deleted parts, one byte per vertex (1 = its triangles go)
      removedBase64: dirtyRemove && editModel.removedMask ? float32ArrayToBase64(editModel.removedMask) : null,
    };
  }

