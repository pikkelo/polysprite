  function attachInputListeners() {
    if (pointerListenersAttached || !renderer || !renderer.domElement) return;
    pointerListenersAttached = true;
    const dom = renderer.domElement;
    dom.tabIndex = -1;
    dom.addEventListener("pointerenter", rememberBrushCursorPointer, { capture: true });
    dom.addEventListener("pointermove", rememberBrushCursorPointer, { capture: true });
    dom.addEventListener("pointerleave", forgetBrushCursorPointer);


    // Knife tool intercepts left-drag before paint/joint handlers and OrbitControls.
    dom.addEventListener(
      "pointerdown",
      (e) => {
        if (mirrorAdjust.adjusting) return;
        if (!knife.on || e.button !== 0 || spaceHeld || !currentGroup) return;
        if (knife.splitForward) return; // CUT-SPLIT: a turn handed over from the side view
        // Selected cut: corner handles / plane body take priority over drawing a new line
        const editDrag = beginKnifeEditDrag(e);
        // A left-drag that starts off the mesh (and off every cut plane) orbits, like the other
        // tools. Ctrl/Alt+drag still starts a line anywhere (e.g. from empty space into a gap).
        if (!editDrag && !e.ctrlKey && !e.altKey && !getHitInfo(e.clientX, e.clientY) && !knifePlaneAt(e.clientX, e.clientY)) {
          knife.orbitClick = { id: e.pointerId, x: e.clientX, y: e.clientY };
          return; // let OrbitControls rotate
        }
        e.stopImmediatePropagation();
        e.preventDefault();
        try {
          dom.setPointerCapture(e.pointerId);
        } catch (_) {}
        if (editDrag) {
          dom.style.cursor = "grabbing";
          const dr = knife.drag;
          setKnifeHover(dr.kind === "corner" || dr.kind === "csg_handle" ? dr.corner : -1, dr.kind === "edge" ? dr.edge : -1, dr.kind === "rotate");
          return;
        }
        knife.stroke = { id: e.pointerId, x0: e.clientX, y0: e.clientY, x1: e.clientX, y1: e.clientY };
        drawKnifeLine(knife.stroke);
      },
      { capture: true }
    );
    dom.addEventListener(
      "pointermove",
      (e) => {
        if (mirrorAdjust.adjusting) return;
        if (knife.drag && knife.drag.id === e.pointerId) {
          e.stopImmediatePropagation();
          updateKnifeEditDrag(e);
          return;
        }
        if (knife.on && !knife.stroke && knife.selData && e.buttons === 0) {
          const rot = pickKnifeRotHandle(e.clientX, e.clientY);
          const corner = rot ? -1 : pickKnifeCorner(e.clientX, e.clientY);
          const edge = rot || corner >= 0 ? -1 : pickKnifeEdge(e.clientX, e.clientY);
          setKnifeHover(corner, edge, rot);
          dom.style.cursor = rot || edge >= 0 ? "grab" : corner >= 0 || pickKnifePlane(e.clientX, e.clientY) ? "move" : "crosshair";
        }
        if (!knife.stroke || knife.stroke.id !== e.pointerId) return;
        e.stopImmediatePropagation();
        knife.stroke.x1 = e.clientX;
        knife.stroke.y1 = e.clientY;
        drawKnifeLine(knife.stroke);
      },
      { capture: true }
    );
    const endKnife = (e) => {
      if (knife.orbitClick && knife.orbitClick.id === e.pointerId) {
        const oc = knife.orbitClick;
        knife.orbitClick = null;
        // A click (not an orbit drag) on empty space still deselects the current cut
        if (knife.on && Math.hypot(e.clientX - oc.x, e.clientY - oc.y) < 5) pickKnifeCutAt(e.clientX, e.clientY);
        return;
      }
      if (knife.drag && knife.drag.id === e.pointerId) {
        e.stopImmediatePropagation();
        try {
          dom.releasePointerCapture(e.pointerId);
        } catch (_) {}
        dom.style.cursor = "crosshair";
        endKnifeEditDrag();
        setKnifeHover(-1, -1);
        return;
      }
      if (!knife.stroke || knife.stroke.id !== e.pointerId) return;
      e.stopImmediatePropagation();
      try {
        dom.releasePointerCapture(e.pointerId);
      } catch (_) {}
      const s = knife.stroke;
      knife.stroke = null;
      drawKnifeLine(null);
      const res = finishKnifeStroke(s);
      if (res === "too_short") pickKnifeCutAt(e.clientX, e.clientY);
      else if (res === "missed" && typeof LiteViewer.onKnifeMessage === "function") {
        LiteViewer.onKnifeMessage(
          knife.shape === "plane" ? "Knife line must cross the mesh." : "Place the cut shape on the mesh."
        );
      }
    };
    dom.addEventListener("pointerup", endKnife, { capture: true });
    dom.addEventListener("pointercancel", endKnife, { capture: true });
    dom.addEventListener("pointerleave", () => {
      if (knife.hover && !knife.drag) setKnifeHover(-1, -1);
    });

    // Scale references (20 cm banana / 1.70 m human / 3D point-to-point ruler)
    dom.addEventListener("pointermove", (e) => {
      if (!scaleBanana.on || e.buttons !== 0) return;
      if (scaleBanana.kind === "ruler") {
        updateScaleRulerHover(e.clientX, e.clientY, !!e.shiftKey);
      } else if (!scaleBanana.pinned) {
        placeScaleBananaAt(e.clientX, e.clientY);
      }
    });
    dom.addEventListener("pointerdown", (e) => {
      if (!scaleBanana.on || e.button !== 0 || knife.on || brush.tool !== "orbit") {
        scaleBanana.clickDown = null;
        return;
      }
      scaleBanana.clickDown = { x: e.clientX, y: e.clientY };
    });
    dom.addEventListener("pointerup", (e) => {
      if (!scaleBanana.clickDown) return;
      const d = scaleBanana.clickDown;
      scaleBanana.clickDown = null;
      if (!scaleBanana.on || e.button !== 0) return;
      if (Math.hypot(e.clientX - d.x, e.clientY - d.y) < 5) {
        if (scaleBanana.kind === "ruler") {
          clickScaleRuler(e.clientX, e.clientY, !!e.shiftKey);
        } else {
          scaleBanana.pinned = !scaleBanana.pinned;
          if (!scaleBanana.pinned) placeScaleBananaAt(e.clientX, e.clientY);
          if (typeof LiteViewer.onScaleBananaChanged === "function") {
            LiteViewer.onScaleBananaChanged(getScaleBananaState());
          }
        }
      }
    });

    const TEXT_INPUT_TYPES = new Set(["text", "number", "search", "email", "password", "url", "tel"]);
    const isFormFocus = (target) => {
      if (!target || !target.tagName) return false;
      if (target.isContentEditable) return true;
      const tag = target.tagName.toUpperCase();
      if (tag === "TEXTAREA" || tag === "SELECT") return true;
      if (tag === "INPUT") {
        return TEXT_INPUT_TYPES.has(String(target.type || "text").toLowerCase());
      }
      return false;
    };

    window.addEventListener("keydown", (e) => {
      if (e.code === "Space" && !isFormFocus(e.target)) {
        spaceHeld = true;
        if (brushRing) brushRing.visible = false;
      }
      if (e.key === "Shift" || e.key === "Control" || e.key === "Alt") stampHover(e);
    });
    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") spaceHeld = false;
      if (e.key === "Shift" || e.key === "Control" || e.key === "Alt") stampHover(e);
    });
    window.addEventListener("blur", () => {
      forgetBrushCursorPointer();
      spaceHeld = false;
      suppressNextMouseDown = false;
      if (dom.style) dom.style.cursor = "";
    });
    dom.addEventListener("contextmenu", (e) => e.preventDefault());

    let suppressNextMouseDown = false;
    const syncMouseButtons = (e) => {
      if (!controls || !controls.mouseButtons || typeof THREE.MOUSE === "undefined") return;
      if (e.button === 1) {
        controls.mouseButtons.MIDDLE = e.shiftKey ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
      } else if (e.button === 2) {
        controls.mouseButtons.RIGHT = e.shiftKey ? THREE.MOUSE.ROTATE : THREE.MOUSE.PAN;
      } else if (e.button === 0) {
        controls.mouseButtons.LEFT = spaceHeld && e.shiftKey ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
      }
    };

    dom.addEventListener(
      "mousedown",
      (e) => {
        if (mirrorAdjust.adjusting) return;
        syncMouseButtons(e);
        if (suppressNextMouseDown && e.button === 0) {
          suppressNextMouseDown = false;
          e.stopPropagation();
          e.preventDefault();
        }
      },
      { capture: true }
    );

    dom.addEventListener(
      "pointerdown",
      (e) => {
        if (mirrorAdjust.adjusting) return;
        dom.focus({ preventScroll: true });
        syncMouseButtons(e);
        if (brush.tool === "orbit" || spaceHeld || e.button !== 0 || !currentGroup) {
          return;
        }

        if (brush.tool === "joints") {
          const jHit = getJointHitInfo(e.clientX, e.clientY);
          if (!jHit || !jointState || !jointGizmoGroup) {
            if (hoveredJointIdx !== -1) {
              hoveredJointIdx = -1;
              updateJointGizmos();
              if (typeof LiteViewer.onJointHover === "function") LiteViewer.onJointHover(null);
            }
            suppressNextMouseDown = false;
            return;
          }

          suppressNextMouseDown = true;
          e.stopPropagation();
          e.preventDefault();
          if (typeof dom.setPointerCapture === "function") {
            try {
              dom.setPointerCapture(e.pointerId);
            } catch (_) {}
          }

          const idx = jHit.idx;
          activeJointIdx = idx;
          hoveredJointIdx = idx;
          updateJointGizmos();
          if (typeof LiteViewer.onJointHover === "function") LiteViewer.onJointHover(wpLabel(jointState.bones[idx]));
          if (dom.style) dom.style.cursor = "grabbing";

          jointGizmoGroup.updateMatrixWorld(true);
          const p = jointState.currentPositions;
          const jLocal = new THREE.Vector3(p[idx * 3], p[idx * 3 + 1], p[idx * 3 + 2]);
          const jScene = jLocal.clone().applyMatrix4(jointGizmoGroup.matrixWorld);
          const camDir = new THREE.Vector3();
          camera.getWorldDirection(camDir);
          const dragPlane = new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, jScene);
          const startHitScene = intersectDragPlane(e.clientX, e.clientY, dragPlane) || jScene.clone();
          const invGroup = new THREE.Matrix4().copy(jointGizmoGroup.matrixWorld).invert();
          const startHitLocal = startHitScene.clone().applyMatrix4(invGroup);

          activeStroke = {
            kind: "joints",
            pointerId: e.pointerId,
            idx,
            mirrorIdx: findMirrorJointIndex(idx),
            dragPlane,
            startHitLocal,
            startJointLocal: jLocal,
            beforePos: new Float32Array(p),
            changed: false,
          };
          return;
        }

        if (!editModel) return;

        // WEIGHT-PAINT: a joint square picks its bone (before the surface: markers draw on top)
        if (brush.tool === "weights") {
          const mk = wpMarkerAt(e.clientX, e.clientY);
          if (mk >= 0) {
            suppressNextMouseDown = true;
            e.stopPropagation();
            e.preventDefault();
            selectWeightBone(mk);
            activeStroke = { kind: "miss", pointerId: e.pointerId };
            return;
          }
        }

        const hit = getHitInfo(e.clientX, e.clientY);
        if (!hit) {
          // Empty background click/drag passes straight through to OrbitControls.
          suppressNextMouseDown = false;
          return;
        }

        suppressNextMouseDown = true;
        e.stopPropagation();
        e.preventDefault();
        if (typeof dom.setPointerCapture === "function") {
          try {
            dom.setPointerCapture(e.pointerId);
          } catch (_) {}
        }

        if (brush.tool === "eyedropper" || ((brush.tool === "paint" || brush.tool === "bucket") && e.altKey)) {
          pickColorFromHit(hit);
          activeStroke = { kind: "miss", pointerId: e.pointerId };
          return;
        }

        if (brush.tool === "weights") {
          // WEIGHT-PAINT: Alt+click picks the strongest bone; otherwise a stroke (or Part: one click)
          const ws = wpBeginStroke(editModel, hit, e);
          activeStroke = ws || { kind: "miss" };
          activeStroke.pointerId = e.pointerId;
          return;
        }

        if (brush.tool === "bucket") {
          if (brush.fillMode === "hidden") hfApplyFill(editModel, hit, hfModeOf(e)); // HIDDEN-FILL
          else if (brush.fillTri && brush.fillColor === false) {
            // PIXEL-TRI (Tri alone): press fills the triangle under the cursor, drag the ones it crosses
            if (!editModel.liveImageData) return;
            activeStroke = {
              kind: "tri",
              clear: !!brush.fillClear,
              pointerId: e.pointerId,
              rgb: parseHexRgb(brush.color),
              baseData: new Uint8ClampedArray(editModel.liveImageData.data),
              done: new Set(),
              changed: false,
            };
            drawTriFill(editModel, activeStroke, hit);
            return;
          } else applyBucketFill(editModel, hit);
          activeStroke = { kind: "bucket", pointerId: e.pointerId, changed: false };
          return;
        }

        const { pScene, pLocal, nLocal } = hitToGlbSpace(hit);
        const radius = Math.max(0.004, computeWorldBrushRadius(hit.distance));

        if (pixelLineActive()) {
          // PIXEL-LINE: press = line start, drag = live preview, release = one undo step
          if (!editModel.liveImageData) return;
          activeStroke = {
            kind: "line",
            clear: brush.tool === "transparent",
            pointerId: e.pointerId,
            rgb: parseHexRgb(brush.color),
            baseData: new Uint8ClampedArray(editModel.liveImageData.data),
            startX: e.clientX,
            startY: e.clientY,
            changed: false,
          };
          drawPixelLine(editModel, activeStroke, e.clientX, e.clientY);
          return;
        }

        if (brush.tool === "paint" || brush.tool === "erase" || brush.tool === "transparent") {
          if (!editModel.liveImageData || !editModel.strokeWeights) return;
          if (brush.tool === "erase" && !editModel.projectionData) {
            if (typeof LiteViewer.onEditMessage === "function") {
              LiteViewer.onEditMessage("Erase needs the projection texture — re-bake this outfit once to enable it.");
            }
            return;
          }
          const baseData = new Uint8ClampedArray(editModel.liveImageData.data);
          editModel.strokeWeights.fill(0);
          activeStroke = {
            kind: "paint",
            erase: brush.tool === "erase",
            clear: brush.tool === "transparent", // PAINT-ALPHA
            pointerId: e.pointerId,
            rgb: parseHexRgb(brush.color),
            baseData,
            x: e.clientX,
            y: e.clientY,
            changed: false,
          };
          paintDab(editModel, activeStroke, pLocal, nLocal, paintBrushRadius(hit.distance));
          return;
        }

        if (brush.tool === "wiggle") {
          const beforeWig = new Float32Array(editModel.wiggleValues);
          const wigMode = e.shiftKey ? "smooth" : e.ctrlKey || e.altKey ? "erase" : brush.wiggleMode || "paint";
          activeStroke = {
            kind: "wiggle",
            mode: wigMode,
            pointerId: e.pointerId,
            beforeWig,
            radius,
            changed: false,
          };
          if (applyWigglePaintStep(editModel, pLocal, radius, wigMode)) {
            activeStroke.changed = true;
            writeClustersToWiggle(editModel);
          }
          return;
        }

        if (brush.tool === "surface") {
          // SURFACE-BRUSH: the owner is told which texels each dab covers; radius and mode fixed per stroke
          const surf = surfaceToolBrush();
          const st = surf && surfaceBeginStroke(surf, e);
          if (!st) return;
          activeStroke = st;
          activeStroke.pointerId = e.pointerId;
          activeStroke.radius = paintBrushRadius(hit.distance);
          surfaceDab(activeStroke, pLocal, nLocal, activeStroke.radius);
          return;
        }

        const stampL = stampToolLayer();
        if (stampL || brush.tool === "stamp") {
          // STAMP-LAYERS (Density, plugin masks): the radius and mode are fixed for the stroke
          if (!stampL) return;
          activeStroke = stampBeginStroke(stampL, e);
          activeStroke.pointerId = e.pointerId;
          activeStroke.radius = radius;
          stampDab(activeStroke, pLocal, radius);
          return;
        }

        if (pieceModeActive()) return; // GRAB-PART: Part mode is part_tool.js (select, gizmo, drag a part)

        // Sculpt modes
        const beforePos = new Float32Array(editModel.worldPositions);
        if (brush.tool === "sculpt_grab" && !e.shiftKey) {
          const camDir = new THREE.Vector3();
          camera.getWorldDirection(camDir);
          const dragPlane = new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, pScene);
          const r2 = radius * radius;
          const centers = editModel.clusterCenters;
          const captured = [];
          // MOVE-PIECE: Piece mode moves the whole loose piece under the cursor, rigidly
          const piece = pieceModeActive() ? pieceAtHit(editModel, hit) : -1;

          if (piece >= 0) {
            for (const c of editModel.pieceClusters[piece]) {
              const b = c * 3;
              captured.push({ c, w: 1, mx: 1, sx: centers[b], sy: centers[b + 1], sz: centers[b + 2] });
            }
            if (brush.mirrorX) {
              // Mirror X: the piece nearest the mirrored point moves mirrored (the other ear, wheel...)
              let best = -1;
              let bestD = radius * radius * 4;
              for (let c = 0; c < editModel.clusterCount; c++) {
                const b = c * 3;
                const d2 = (centers[b] - (2 * brush.mirrorPlaneX - pLocal.x)) ** 2 + (centers[b + 1] - pLocal.y) ** 2 + (centers[b + 2] - pLocal.z) ** 2;
                if (d2 < bestD) {
                  bestD = d2;
                  best = c;
                }
              }
              const twin = best >= 0 ? editModel.pieceOf[best] : -1;
              if (twin >= 0 && twin !== piece) {
                for (const c of editModel.pieceClusters[twin]) {
                  const b = c * 3;
                  captured.push({ c, w: 1, mx: -1, sx: centers[b], sy: centers[b + 1], sz: centers[b + 2] });
                }
              }
            }
            showPieceHighlight(editModel, piece);
            if (brushRing) brushRing.visible = false;
          } else for (let c = 0; c < editModel.clusterCount; c++) {
            const b = c * 3;
            const d2 =
              (centers[b] - pLocal.x) ** 2 +
              (centers[b + 1] - pLocal.y) ** 2 +
              (centers[b + 2] - pLocal.z) ** 2;
            if (d2 < r2) {
              const w = computeBrushFalloff(d2, r2, brush.softness) * brush.strength;
              captured.push({ c, w, mx: 1, sx: centers[b], sy: centers[b + 1], sz: centers[b + 2] });
            } else if (brush.mirrorX) {
              const md2 =
                (centers[b] - (2 * brush.mirrorPlaneX - pLocal.x)) ** 2 +
                (centers[b + 1] - pLocal.y) ** 2 +
                (centers[b + 2] - pLocal.z) ** 2;
              if (md2 < r2) {
                const w = computeBrushFalloff(md2, r2, brush.softness) * brush.strength;
                captured.push({ c, w, mx: -1, sx: centers[b], sy: centers[b + 1], sz: centers[b + 2] });
              }
            }
          }

          if (!captured.some(point => point.mx === 1 && point.w > 0)) {
            warnBrushMiss();
            activeStroke = { kind: "miss", pointerId: e.pointerId };
            return;
          }
          activeStroke = {
            kind: "sculpt",
            mode: "grab",
            pointerId: e.pointerId,
            beforePos,
            dragPlane,
            startScene: pScene.clone(),
            captured,
            piece,
            changed: false,
          };
          return;
        }

        activeStroke = {
          kind: "sculpt",
          mode: brush.tool,
          pointerId: e.pointerId,
          beforePos,
          radius,
          changed: false,
        };

        if (brush.tool === "sculpt_smooth" || e.shiftKey) {
          if (applySculptSmoothStep(editModel, pLocal, radius)) {
            activeStroke.changed = true;
            writeClustersToWorldPositions(editModel);
            syncMeshGeometryAndNormals(editModel, true);
          }
        }
      },
      { capture: true }
    );

    dom.addEventListener(
      "pointermove",
      (e) => {
        if (mirrorAdjust.adjusting) return;
        if (brush.tool === "orbit" || !currentGroup) return;

        if (brush.tool === "joints" || (activeStroke && activeStroke.kind === "joints")) {
          if (!activeStroke) {
            if (spaceHeld) {
              if (hoveredJointIdx !== -1) {
                hoveredJointIdx = -1;
                updateJointGizmos();
                if (typeof LiteViewer.onJointHover === "function") LiteViewer.onJointHover(null);
              }
              if (dom.style) dom.style.cursor = "";
              return;
            }
            const jHit = getJointHitInfo(e.clientX, e.clientY);
            const nextIdx = jHit ? jHit.idx : -1;
            if (nextIdx !== hoveredJointIdx) {
              hoveredJointIdx = nextIdx;
              updateJointGizmos();
              if (typeof LiteViewer.onJointHover === "function") {
                LiteViewer.onJointHover(nextIdx >= 0 && jointState ? wpLabel(jointState.bones[nextIdx]) : null);
              }
            }
            if (dom.style) dom.style.cursor = nextIdx >= 0 ? "grab" : "";
            return;
          }

          if (activeStroke.pointerId !== e.pointerId) return;
          e.stopPropagation();
          e.preventDefault();

          const ptScene = intersectDragPlane(e.clientX, e.clientY, activeStroke.dragPlane);
          if (!ptScene || !jointState || !jointGizmoGroup) return;

          jointGizmoGroup.updateMatrixWorld(true);
          const invGroup = new THREE.Matrix4().copy(jointGizmoGroup.matrixWorld).invert();
          const ptLocal = ptScene.clone().applyMatrix4(invGroup);
          const deltaLocal = ptLocal.sub(activeStroke.startHitLocal);
          const nx = activeStroke.startJointLocal.x + deltaLocal.x;
          const ny = activeStroke.startJointLocal.y + deltaLocal.y;
          const nz = activeStroke.startJointLocal.z + deltaLocal.z;
          const p = jointState.currentPositions;
          const idx = activeStroke.idx;
          p[idx * 3] = nx;
          p[idx * 3 + 1] = ny;
          p[idx * 3 + 2] = nz;

          if (brush.mirrorX && activeStroke.mirrorIdx >= 0 && activeStroke.mirrorIdx !== idx) {
            const mb = activeStroke.mirrorIdx * 3;
            p[mb] = 2 * brush.mirrorPlaneX - nx;
            p[mb + 1] = ny;
            p[mb + 2] = nz;
          }

          activeStroke.changed = true;
          updateJointGizmos();
          return;
        }

        if (!editModel) return;

        if (!activeStroke || activeStroke.pointerId !== e.pointerId) {
          const hoverHit = getHitInfo(e.clientX, e.clientY);
          updateBrushCursor(hoverHit);
          if (pieceModeActive()) {
            // GRAB-PART: no brush ring in Part mode (part_tool.js shows the part under the cursor)
            if (brushRing) brushRing.visible = false;
            return;
          }
          hfHover(hoverHit, e); // HIDDEN-FILL
          wpHover(hoverHit, e); // WEIGHT-PAINT: influences under the cursor
          stampHover(e); // STAMP-LAYERS: ring swaps to erase color while Shift / Ctrl / Alt is held
          surfaceHover(e); // SURFACE-BRUSH: the ring takes the color a stroke would have
          return;
        }

        e.stopPropagation();
        e.preventDefault();

        if (activeStroke.kind === "miss") return;

        if (activeStroke.kind === "tri") {
          const hit = getHitInfo(e.clientX, e.clientY);
          updateBrushCursor(hit);
          if (hit) drawTriFill(editModel, activeStroke, hit);
          return;
        }

        if (activeStroke.kind === "line") {
          updateBrushCursor(getHitInfo(e.clientX, e.clientY));
          drawPixelLine(editModel, activeStroke, e.clientX, e.clientY);
          return;
        }

        if (activeStroke.kind === "paint") {
          const dx = e.clientX - activeStroke.x, dy = e.clientY - activeStroke.y;
          const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) / brush.size));
          let hit;
          for (let i = 1; i <= steps; i++) {
            hit = getHitInfo(activeStroke.x + dx * i / steps, activeStroke.y + dy * i / steps);
            if (hit) {
              const { pLocal, nLocal } = hitToGlbSpace(hit);
              paintDab(editModel, activeStroke, pLocal, nLocal, paintBrushRadius(hit.distance));
            }
          }
          activeStroke.x = e.clientX;
          activeStroke.y = e.clientY;
          updateBrushCursor(hit);
          return;
        }

        if (activeStroke.kind === "weights") {
          // WEIGHT-PAINT
          const hit = getHitInfo(e.clientX, e.clientY);
          updateBrushCursor(hit);
          if (hit) wpStrokeMove(editModel, activeStroke, hit, e);
          return;
        }

        if (activeStroke.kind === "wiggle") {
          const hit = getHitInfo(e.clientX, e.clientY);
          updateBrushCursor(hit);
          if (!hit) return;
          const { pLocal } = hitToGlbSpace(hit);
          const radius = activeStroke.radius || Math.max(0.004, computeWorldBrushRadius(hit.distance));
          const wigMode = e.shiftKey ? "smooth" : e.ctrlKey || e.altKey ? "erase" : activeStroke.mode || "paint";
          if (applyWigglePaintStep(editModel, pLocal, radius, wigMode)) {
            activeStroke.changed = true;
            writeClustersToWiggle(editModel);
          }
          return;
        }

        if (activeStroke.kind === "surface") {
          const hit = getHitInfo(e.clientX, e.clientY);
          updateBrushCursor(hit);
          if (!hit) return;
          const { pLocal, nLocal } = hitToGlbSpace(hit);
          surfaceDab(activeStroke, pLocal, nLocal, activeStroke.radius);
          return;
        }

        if (activeStroke.kind === "stamp") {
          // STAMP-LAYERS: one stroke keeps its mode (Density: a stroke is either More or Less)
          const hit = getHitInfo(e.clientX, e.clientY);
          updateBrushCursor(hit);
          if (!hit) return;
          const { pLocal } = hitToGlbSpace(hit);
          stampDab(activeStroke, pLocal, activeStroke.radius);
          return;
        }

        if (activeStroke.kind === "sculpt") {
          if (activeStroke.mode === "grab") {
            const ptScene = intersectDragPlane(e.clientX, e.clientY, activeStroke.dragPlane);
            if (!ptScene) return;
            currentGroup.updateMatrixWorld(true);
            const invGroup = new THREE.Matrix4().copy(currentGroup.matrixWorld).invert();
            const deltaLocal = ptScene
              .clone()
              .sub(activeStroke.startScene)
              .applyMatrix4(new THREE.Matrix4().extractRotation(invGroup));
            const centers = editModel.clusterCenters;
            for (let i = 0; i < activeStroke.captured.length; i++) {
              const item = activeStroke.captured[i];
              const b = item.c * 3;
              centers[b] = item.sx + deltaLocal.x * item.w * item.mx;
              centers[b + 1] = item.sy + deltaLocal.y * item.w;
              centers[b + 2] = item.sz + deltaLocal.z * item.w;
            }
            if (activeStroke.captured.length > 0) {
              activeStroke.changed = true;
              writeClustersToWorldPositions(editModel);
              syncMeshGeometryAndNormals(editModel, true);
              if (activeStroke.piece >= 0) showPieceHighlight(editModel, activeStroke.piece); // MOVE-PIECE
            }
            return;
          }

          const hit = getHitInfo(e.clientX, e.clientY);
          updateBrushCursor(hit);
          if (!hit) return;
          const { pLocal } = hitToGlbSpace(hit);
          const radius = activeStroke.radius || Math.max(0.004, computeWorldBrushRadius(hit.distance));
          if (activeStroke.mode === "sculpt_smooth" || e.shiftKey) {
            if (applySculptSmoothStep(editModel, pLocal, radius)) {
              activeStroke.changed = true;
              writeClustersToWorldPositions(editModel);
              syncMeshGeometryAndNormals(editModel, true);
            }
          }
        }
      },
      { capture: true }
    );

    const finishStroke = (e) => {
      suppressNextMouseDown = false;
      if (!activeStroke || activeStroke.pointerId !== e.pointerId) return;
      if (typeof dom.releasePointerCapture === "function") {
        try {
          dom.releasePointerCapture(e.pointerId);
        } catch (_) {}
      }

      const stroke = activeStroke;
      activeStroke = null;

      if (stroke.kind === "joints") {
        activeJointIdx = -1;
        if (dom.style) dom.style.cursor = hoveredJointIdx >= 0 ? "grab" : "";
        updateJointGizmos();
        if (!stroke.changed || !jointState) return;
        const afterPos = new Float32Array(jointState.currentPositions);
        if (editModel && !floatArraysEqual(stroke.beforePos, afterPos, 1e-6)) {
          pushUndoEntry(editModel, {
            kind: "joints",
            before: stroke.beforePos,
            after: afterPos,
          });
        } else {
          notifyEditStateChanged();
        }
        return;
      }

      if (!editModel || !stroke.changed) return;

      if (stroke.kind === "paint" || stroke.kind === "line" || stroke.kind === "tri") { // PIXEL-LINE: same undo entry as a brush stroke
        if (!stroke.clear) syncCutoutMaterial(editModel); // PAINT-ALPHA: erase / paint may remove the last hole
        pushUndoEntry(editModel, {
          kind: "paint",
          before: stroke.baseData,
          after: new Uint8ClampedArray(editModel.liveImageData.data),
        });
      } else if (stroke.kind === "sculpt") {
        refreshTriangleCache(editModel);
        if (brush.mirrorX) syncMirrorPlaneGuide(true);
        pushUndoEntry(editModel, {
          kind: "sculpt",
          before: stroke.beforePos,
          after: new Float32Array(editModel.worldPositions),
        });
      } else if (stroke.kind === "wiggle") {
        pushUndoEntry(editModel, {
          kind: "wiggle",
          before: stroke.beforeWig,
          after: new Float32Array(editModel.wiggleValues),
        });
      } else if (stroke.kind === "surface") {
        surfaceEndStroke(stroke); // SURFACE-BRUSH: its owner records the stroke
      } else if (stroke.kind === "stamp") {
        stampEndStroke(stroke); // STAMP-LAYERS: a history step, or the layer's owner records it
      } else if (stroke.kind === "weights") {
        wpFinishStroke(editModel, stroke); // WEIGHT-PAINT: one undo step per stroke
      }
    };

    dom.addEventListener("pointerup", finishStroke, { capture: true });
    dom.addEventListener("pointercancel", finishStroke, { capture: true });
    const leaveViewport = () => {
      forgetBrushCursorPointer();
      if (!activeStroke && brushRing) brushRing.visible = false;
      hfHover(null); // HIDDEN-FILL
      wpHover(null); // WEIGHT-PAINT
      if (!activeStroke && editModel) showPieceHighlight(editModel, -1); // MOVE-PIECE
      if (!activeStroke && hoveredJointIdx !== -1) {
        hoveredJointIdx = -1;
        updateJointGizmos();
        if (typeof LiteViewer.onJointHover === "function") LiteViewer.onJointHover(null);
      }
      if (!activeStroke && dom.style) dom.style.cursor = "";
    };
    dom.addEventListener("pointerleave", leaveViewport);
    window.addEventListener("ps:viewport-leave", leaveViewport);
  }

  function applyPaintSnapshot(model, pixelBytes) {
    if (!model || !model.paintCtx || !model.liveImageData) return;
    model.liveImageData.data.set(pixelBytes);
    model.paintCtx.putImageData(model.liveImageData, 0, 0);
    if (model.paintTexture) model.paintTexture.needsUpdate = true;
    model.paletteDirty = true;
    syncCutoutMaterial(model); // PAINT-ALPHA: undo / redo / reset may add or remove holes
  }

  function applySculptSnapshot(model, posBytes) {
    if (!model) return;
    model.worldPositions.set(posBytes);
    rebuildClusterCentersFromWorld(model);
    refreshTriangleCache(model);
    syncMeshGeometryAndNormals(model, true);
  }

  function applyWiggleSnapshot(model, wigBytes) {
    if (!model || !model.wiggleValues || !wigBytes) return;
    model.wiggleValues.set(wigBytes);
    rebuildClusterWiggleFromValues(model);
    writeClustersToWiggle(model);
  }

  // ONE-EDIT-MODEL: what a history step leaves pending ("paint", "detail:mesh", "app:knife", ...)
  function historyKey(e) {
    if (!e) return null;
    if (e.kind === "stamp") return e.layer; // STAMP-LAYERS: the layer id ("detail:mesh", "detail:texture")
    if (e.kind === "app") {
      // an owner whose edits net out to nothing (a dismissed suggestion) leaves nothing pending
      if (typeof LiteViewer.appEditPending === "function" && LiteViewer.appEditPending(e.tag) === false) return null;
      return `app:${e.tag}`;
    }
    if (e.kind === "discard" || e.kind === "setting") return null; // TEXTURE-VIEWS: settings aren't pending
    return e.kind;
  }

  // Keys of steps that fell off the history (stamp layers, app; the older kinds keep their flags).
  function permanentDirtyKeys(model) {
    if (!model.permanentDirtyKeys) model.permanentDirtyKeys = [];
    return model.permanentDirtyKeys;
  }

  function getDirtyFlags() {
    if (!editModel) {
      const dj = !!(jointState && !floatArraysEqual(jointState.currentPositions, jointState.initialPositions));
      return {
        dirtyTexture: false,
        dirtyGeometry: false,
        dirtyWiggle: false,
        dirtyJoints: dj,
        dirtyWeights: false, // WEIGHT-PAINT
        keys: dj ? ["joints"] : [],
        dirty: dj,
      };
    }
    const keys = new Set(permanentDirtyKeys(editModel));
    if (editModel.permanentlyDirtyPaint) keys.add("paint");
    if (editModel.permanentlyDirtyGeom) keys.add("sculpt");
    if (editModel.permanentlyDirtyWiggle) keys.add("wiggle");
    if (editModel.permanentlyDirtyJoints) keys.add("joints");
    if (editModel.permanentlyDirtyWeights) keys.add("weights"); // WEIGHT-PAINT
    for (let i = 0; i < editModel.undoStack.length; i++) {
      const k = historyKey(editModel.undoStack[i]);
      if (k) keys.add(k);
    }
    return {
      dirtyTexture: keys.has("paint"),
      dirtyGeometry: keys.has("sculpt"),
      dirtyWiggle: keys.has("wiggle"),
      dirtyJoints: keys.has("joints"),
      dirtyWeights: keys.has("weights"), // WEIGHT-PAINT
      dirtyDetail: keys.has("detail:mesh"), // DETAIL-BRUSH
      dirtyTexel: keys.has("detail:texture"), // TEXEL-DENSITY
      dirtyRemove: keys.has("remove"), // GRAB-PART: deleted parts
      keys: Array.from(keys),
      dirty: keys.size > 0,
    };
  }

  // EDIT-BAR: how many steps Apply would keep (one per stroke, line or drag, from every tool).
  // `more`: older steps fell off the history (or joints moved without a step), so it's a lower bound.
  function getUnsavedEditCount() {
    const f = getDirtyFlags();
    let count = 0;
    const byKey = {};
    // A pending entry's undo step ("app:pending:<key>") is counted and named by ps.pending, not here.
    const mine = (k) => k && !k.startsWith("app:pending:");
    if (editModel) {
      for (let i = 0; i < editModel.undoStack.length; i++) {
        const k = historyKey(editModel.undoStack[i]);
        if (mine(k)) {
          count++;
          byKey[k] = (byKey[k] || 0) + 1;
        }
      }
    }
    for (const k of f.keys || []) {
      if (mine(k) && !byKey[k]) byKey[k] = 1;
    }
    const more = !!(
      editModel &&
      (editModel.permanentlyDirtyPaint || editModel.permanentlyDirtyGeom || editModel.permanentlyDirtyWiggle ||
        editModel.permanentlyDirtyJoints || editModel.permanentlyDirtyWeights || permanentDirtyKeys(editModel).length)
    );
    return { count, more: more || ((f.keys || []).some(mine) && count === 0), dirty: f.dirty, keys: f.keys, byKey };
  }

  function notifyEditStateChanged() {
    if (typeof LiteViewer.onEditStateChanged !== "function") return;
    const { dirtyTexture, dirtyGeometry, dirtyWiggle, dirtyJoints, dirtyWeights, dirty, keys } = getDirtyFlags();
    LiteViewer.onEditStateChanged({
      tool: brush.tool,
      canUndo: canUndo(),
      canRedo: canRedo(),
      dirty, // ONE-EDIT-MODEL: every tool's pending edits
      keys,
      dirtyTexture,
      dirtyGeometry,
      dirtyWiggle,
      dirtyJoints,
      dirtyWeights, // WEIGHT-PAINT
      wiggleVerts: editModel ? editModel.activeWiggleVerts || 0 : 0,
    });
  }

