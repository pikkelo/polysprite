  /* ==== PAINT-PICK ==== The texel the brush centre is on always gets painted (full strength, never
     dithered out): texels are otherwise picked by 3D distance of their *centres*, so with a small
     brush a neighbour whose centre is closer won over the texel under the cursor. A brush smaller
     than one texel paints exactly that texel. -> { hitPidx (-1: none), onlyHit }; the surface brush too */
  function brushCentreTexel(model, pLocal, nLocal, radius) {
    const W = model.texWidth;
    const H = model.texHeight;
    const pos = model.worldPositions;
    const tris = model.triData;
    const px0 = pLocal.x, py0 = pLocal.y, pz0 = pLocal.z;
    const rMinX = px0 - radius, rMaxX = px0 + radius;
    const rMinY = py0 - radius, rMaxY = py0 + radius;
    const rMinZ = pz0 - radius, rMaxZ = pz0 + radius;
    let hitPidx = -1;
    let onlyHit = false;
    let bestD = Infinity;
    for (let ti = 0; ti < tris.length; ti++) {
      const t = tris[ti];
      if (!t.hasUV) continue;
      if (t.maxX < rMinX || t.minX > rMaxX || t.maxY < rMinY || t.minY > rMaxY || t.maxZ < rMinZ || t.minZ > rMaxZ) continue;
      if (t.nx * nLocal.x + t.ny * nLocal.y + t.nz * nLocal.z <= 0.05) continue;
      const i0 = t.gv0 * 3, i1 = t.gv1 * 3, i2 = t.gv2 * 3;
      const ax = pos[i0], ay = pos[i0 + 1], az = pos[i0 + 2];
      const e1x = pos[i1] - ax, e1y = pos[i1 + 1] - ay, e1z = pos[i1 + 2] - az;
      const e2x = pos[i2] - ax, e2y = pos[i2 + 1] - ay, e2z = pos[i2 + 2] - az;
      const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      const nn = nx * nx + ny * ny + nz * nz;
      if (nn < 1e-24) continue;
      const wx = px0 - ax, wy = py0 - ay, wz = pz0 - az;
      const k = (wx * nx + wy * ny + wz * nz) / nn;
      const dPlane = Math.abs(k) * Math.sqrt(nn);
      if (dPlane >= bestD) continue;
      const qx = wx - k * nx, qy = wy - k * ny, qz = wz - k * nz; // projected onto the plane
      const d00 = e1x * e1x + e1y * e1y + e1z * e1z, d01 = e1x * e2x + e1y * e2y + e1z * e2z;
      const d11 = e2x * e2x + e2y * e2y + e2z * e2z;
      const d20 = qx * e1x + qy * e1y + qz * e1z, d21 = qx * e2x + qy * e2y + qz * e2z;
      const den = d00 * d11 - d01 * d01;
      if (Math.abs(den) < 1e-30) continue;
      const w1 = (d11 * d20 - d01 * d21) / den, w2 = (d00 * d21 - d01 * d20) / den, w0 = 1 - w1 - w2;
      const eps = -1e-4;
      if (w0 < eps || w1 < eps || w2 < eps) continue;
      const uvx = w0 * t.u0 + w1 * t.u1 + w2 * t.u2;
      const uvy = w0 * t.v0 + w1 * t.v1 + w2 * t.v2;
      const hx = Math.max(0, Math.min(W - 1, Math.floor(uvx)));
      const hy = Math.max(0, Math.min(H - 1, Math.floor(uvy)));
      const uvArea = Math.abs((t.u1 - t.u0) * (t.v2 - t.v0) - (t.u2 - t.u0) * (t.v1 - t.v0));
      bestD = dPlane;
      hitPidx = hy * W + hx;
      // world size of one texel on this triangle; brush diameter under it = single-texel brush
      onlyHit = uvArea > 1e-9 && 2 * radius <= Math.sqrt(Math.sqrt(nn) / uvArea);
    }
    return { hitPidx, onlyHit };
  }
  /* ==== /PAINT-PICK ==== */

  function stampPaintAt(model, stroke, pLocal, nLocal, radius) {
    if (!model || !model.paintCtx || !model.liveImageData || !model.strokeWeights) return false;
    const W = model.texWidth;
    const H = model.texHeight;
    const pos = model.worldPositions;
    const tris = model.triData;
    const [br, bg, bb] = stroke.rgb;
    const baseData = stroke.baseData;
    const liveData = model.liveImageData.data;
    const sW = model.strokeWeights;
    // Erase brush: the target color per texel is the projection texture, not one solid color
    const proj = stroke.erase ? model.projectionData : null;
    const clearing = !!stroke.clear; // PAINT-ALPHA: Transparent brush
    const alphaSeeds = []; // PAINT-ALPHA: texels whose alpha flipped (their gutter follows)

    const px0 = pLocal.x,
      py0 = pLocal.y,
      pz0 = pLocal.z;
    const rMinX = px0 - radius,
      rMaxX = px0 + radius;
    const rMinY = py0 - radius,
      rMaxY = py0 + radius;
    const rMinZ = pz0 - radius,
      rMaxZ = pz0 + radius;
    const r2 = radius * radius;

    const bc = brush.pixelArt ? ensureBucketCache(model) : null;
    const dirtyBox = { minX: W, minY: H, maxX: -1, maxY: -1 };
    const pixelArtSeeds = brush.pixelArt ? [] : null;

    const { hitPidx, onlyHit } = brushCentreTexel(model, pLocal, nLocal, radius); // PAINT-PICK

    let triList = tris;
    if (brush.paintTri) {
      const activeTri = findClosestSurfaceTri(model, pLocal, nLocal);
      if (!activeTri) return false;
      triList = [activeTri];
    }

    for (let ti = 0; ti < triList.length; ti++) {
      const t = triList[ti];
      if (!t.hasUV) continue;
      if (
        !brush.paintTri && (
          t.maxX < rMinX ||
          t.minX > rMaxX ||
          t.maxY < rMinY ||
          t.minY > rMaxY ||
          t.maxZ < rMinZ ||
          t.minZ > rMaxZ
        )
      ) {
        continue;
      }
      if (!brush.paintTri && t.nx * nLocal.x + t.ny * nLocal.y + t.nz * nLocal.z <= 0.05) {
        continue;
      }

      const i0 = t.gv0 * 3,
        i1 = t.gv1 * 3,
        i2 = t.gv2 * 3;
      const ax = pos[i0],
        ay = pos[i0 + 1],
        az = pos[i0 + 2];
      const bx = pos[i1],
        by = pos[i1 + 1],
        bz = pos[i1 + 2];
      const cx = pos[i2],
        cy = pos[i2 + 1],
        cz = pos[i2 + 2];

      const xStart = Math.max(0, t.uvMinX);
      const xEnd = Math.min(W - 1, t.uvMaxX);
      const yStart = Math.max(0, t.uvMinY);
      const yEnd = Math.min(H - 1, t.uvMaxY);

      const maxUvPad = brush.paintTri ? 0.5 : (brush.pixelArt ? 0.65 : brush.softness <= 0.15 ? 1.0 : 1.8);

      for (let py = yStart; py <= yEnd; py++) {
        for (let px = xStart; px <= xEnd; px++) {
          const b = closestTriangleEdgeBary(
            px + 0.5,
            py + 0.5,
            t.u0,
            t.v0,
            t.u1,
            t.v1,
            t.u2,
            t.v2
          );
          if (!b || b.dUv > maxUvPad) continue;

          const qx = b.cw0 * ax + b.cw1 * bx + b.cw2 * cx;
          const qy = b.cw0 * ay + b.cw1 * by + b.cw2 * cy;
          const qz = b.cw0 * az + b.cw1 * bz + b.cw2 * cz;

          const dx = qx - px0,
            dy = qy - py0,
            dz = qz - pz0;
          const dist2 = dx * dx + dy * dy + dz * dz;
          const pidx = py * W + px;
          const isHit = pidx === hitPidx; // PAINT-PICK
          if (onlyHit && !isHit) continue;
          if (dist2 >= r2 && !isHit) continue;

          const falloff = isHit ? brush.strength : computeBrushFalloff(dist2, r2, brush.softness) * brush.strength;
          if (falloff > sW[pidx]) {
            sW[pidx] = falloff;
            const off = pidx * 4;
            const tr = proj ? proj[off] : br;
            const tg = proj ? proj[off + 1] : bg;
            const tb = proj ? proj[off + 2] : bb;
            if (clearing || baseData[off + 3] < PAINT_ALPHA_CUT) {
              /* PAINT-ALPHA: binary alpha. The texel flips when the brush's inner half covers it
                 (Bayer threshold in Pixel mode); no color blending with a transparent texel. */
              // Erase restores every transparent texel the brush touches, so a dithered or slightly
              // different stroke path never leaves see-through specks behind
              const on =
                proj && !clearing
                  ? true
                  : brush.pixelArt
                    ? sW[pidx] > bayerThreshold(px, py, brush.ditherMode)
                    : falloff >= 0.5 * brush.strength;
              if (on && clearing) {
                liveData[off] = baseData[off];
                liveData[off + 1] = baseData[off + 1];
                liveData[off + 2] = baseData[off + 2];
                liveData[off + 3] = 0;
              } else if (on) {
                liveData[off] = tr;
                liveData[off + 1] = tg;
                liveData[off + 2] = tb;
                liveData[off + 3] = 255;
              } else {
                liveData[off] = baseData[off];
                liveData[off + 1] = baseData[off + 1];
                liveData[off + 2] = baseData[off + 2];
                liveData[off + 3] = baseData[off + 3];
              }
              if (on && (liveData[off + 3] < PAINT_ALPHA_CUT) !== (baseData[off + 3] < PAINT_ALPHA_CUT)) {
                alphaSeeds.push(pidx);
              }
            } else if (brush.pixelArt) {
              const paintOn = sW[pidx] > bayerThreshold(px, py, brush.ditherMode);
              if (paintOn) {
                liveData[off] = tr;
                liveData[off + 1] = tg;
                liveData[off + 2] = tb;
                if (pixelArtSeeds) pixelArtSeeds.push(pidx);
              } else {
                liveData[off] = baseData[off];
                liveData[off + 1] = baseData[off + 1];
                liveData[off + 2] = baseData[off + 2];
              }
              liveData[off + 3] = baseData[off + 3];
            } else {
              const inv = 1 - falloff;
              liveData[off] = Math.round(baseData[off] * inv + tr * falloff);
              liveData[off + 1] = Math.round(baseData[off + 1] * inv + tg * falloff);
              liveData[off + 2] = Math.round(baseData[off + 2] * inv + tb * falloff);
              liveData[off + 3] = baseData[off + 3];
            }
            if (px < dirtyBox.minX) dirtyBox.minX = px;
            if (px > dirtyBox.maxX) dirtyBox.maxX = px;
            if (py < dirtyBox.minY) dirtyBox.minY = py;
            if (py > dirtyBox.maxY) dirtyBox.maxY = py;
          }
        }
      }
    }

    if (bc && pixelArtSeeds && pixelArtSeeds.length > 0) {
      dilateGutterPixels(W, H, liveData, baseData, bc.uvValidMask, pixelArtSeeds, dirtyBox, 2);
    }
    if (alphaSeeds.length > 0) {
      // PAINT-ALPHA: gutter texels take the new alpha too, in smooth mode as well
      const abc = bc || ensureBucketCache(model);
      if (abc) dilateGutterPixels(W, H, liveData, baseData, abc.uvValidMask, alphaSeeds, dirtyBox, 2);
      if (clearing && !model.cutoutOn) setCutoutMaterial(model, true);
    }

    if (dirtyBox.maxX >= dirtyBox.minX && dirtyBox.maxY >= dirtyBox.minY) {
      model.paintCtx.putImageData(
        model.liveImageData,
        0,
        0,
        dirtyBox.minX,
        dirtyBox.minY,
        dirtyBox.maxX - dirtyBox.minX + 1,
        dirtyBox.maxY - dirtyBox.minY + 1
      );
      if (model.paintTexture) model.paintTexture.needsUpdate = true;
      model.paletteDirty = true;
      stroke.changed = true;
      if (!model.hasRealTexture) {
        model.hasRealTexture = true;
        applyMaterialState();
      }
      return true;
    }
    return false;
  }

  function paintDab(model, stroke, pLocal, nLocal, radius) {
    stampPaintAt(model, stroke, pLocal, nLocal, radius);
    if (brush.mirrorX) {
      stampPaintAt(model, stroke,
        new THREE.Vector3(2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z),
        new THREE.Vector3(-nLocal.x, nLocal.y, nLocal.z), radius);
    }
  }

  function applySculptSmoothStep(model, pLocal, radius) {
    const r2 = radius * radius;
    const centers = model.clusterCenters;
    const snap = new Float32Array(centers);
    let moved = false;

    const smoothSide = (cx0, cy0, cz0) => {
      for (let c = 0; c < model.clusterCount; c++) {
        const b = c * 3;
        const dx = snap[b] - cx0;
        const dy = snap[b + 1] - cy0;
        const dz = snap[b + 2] - cz0;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= r2) continue;
        const adj = model.clusterAdj[c];
        if (!adj || adj.length === 0) continue;

        let ax = 0,
          ay = 0,
          az = 0;
        for (let k = 0; k < adj.length; k++) {
          const nb = adj[k] * 3;
          ax += snap[nb];
          ay += snap[nb + 1];
          az += snap[nb + 2];
        }
        const invN = 1 / adj.length;
        ax *= invN;
        ay *= invN;
        az *= invN;

        const w = computeBrushFalloff(d2, r2, brush.softness) * brush.strength * 0.55;
        centers[b] += (ax - snap[b]) * w;
        centers[b + 1] += (ay - snap[b + 1]) * w;
        centers[b + 2] += (az - snap[b + 2]) * w;
        moved = true;
      }
    };

    smoothSide(pLocal.x, pLocal.y, pLocal.z);
    if (brush.mirrorX) smoothSide(2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z);
    return moved;
  }

  function warnBrushMiss() {
    LiteViewer.onEditNotice?.("Try a larger brush or drag closer to a vertex.");
  }

  function applyWigglePaintStep(model, pLocal, radius, mode) {
    if (!model || !model.clusterWiggle) return false;
    const r2 = radius * radius;
    const centers = model.clusterCenters;
    const cw = model.clusterWiggle;
    const snap = mode === "smooth" ? new Float32Array(cw) : null;
    let changed = false;

    const paintSide = (px, py, pz, phaseBias) => {
      let reached = false;
      for (let c = 0; c < model.clusterCount; c++) {
        const b = c * 3;
        const cx = centers[b];
        const cy = centers[b + 1];
        const cz = centers[b + 2];
        const dx = cx - px;
        const dy = cy - py;
        const dz = cz - pz;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= r2) continue;

        const falloff = computeBrushFalloff(d2, r2, brush.softness);
        if (falloff <= 1e-4) continue;
        reached = true;

        if (mode === "smooth" && snap) {
          const adj = model.clusterAdj[c];
          if (!adj || adj.length === 0) continue;
          let af = 0;
          let asw = 0;
          for (let k = 0; k < adj.length; k++) {
            const nb = adj[k] * 3;
            af += snap[nb];
            asw += snap[nb + 1];
          }
          const invN = 1 / adj.length;
          af *= invN;
          asw *= invN;
          const w = Math.min(1, falloff * brush.strength * 0.55);
          const nf = Math.max(0, Math.min(1, snap[b] + (af - snap[b]) * w));
          const nsw = Math.max(0, Math.min(1, snap[b + 1] + (asw - snap[b + 1]) * w));
          // Same 0.015 cut-off as erase: below it the value is exactly 0 (no tint, saved as 0).
          cw[b] = nf < 0.015 ? 0 : nf;
          cw[b + 1] = nf < 0.015 ? 0 : nsw;
          if (nf < 0.015) cw[b + 2] = 0;
          changed = true;
        } else if (mode === "erase") {
          const curF = cw[b];
          if (curF <= 0) continue;
          const rate = Math.min(1, falloff * brush.strength * 0.65);
          const nf = curF * (1 - rate);
          if (nf < 0.015) {
            cw[b] = 0;
            cw[b + 1] = 0;
            cw[b + 2] = 0;
          } else {
            cw[b + 1] = cw[b + 1] * (nf / Math.max(1e-4, curF));
            cw[b] = nf;
          }
          changed = true;
        } else {
          const curF = cw[b];
          const rate = Math.min(1, falloff * brush.strength * 0.52);
          const nf = Math.min(1, curF + (1 - curF) * rate);
          if (Math.abs(nf - curF) > 1e-4) {
            cw[b] = nf;
            cw[b + 1] = Math.max(cw[b + 1] * 0.5, nf * 0.82);
            if (curF <= 0.015) {
              const ang = Math.atan2(cx, cz - 0.02) / (Math.PI * 2);
              cw[b + 2] = (((ang + 1.0 + cy * 0.65 + phaseBias) % 1.0) + 1.0) % 1.0;
            }
            changed = true;
          }
        }
      }
      return reached;
    };

    const source = paintSide(pLocal.x, pLocal.y, pLocal.z, 0.0);
    if (brush.mirrorX) {
      const mirror = paintSide(2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z, 0.27);
      if (source !== mirror && !activeStroke.warned) {
        activeStroke.warned = true;
        warnBrushMiss();
      }
    }
    return changed;
  }

  function clearWiggle() {
    if (!editModel || !editModel.wiggleValues) return false;
    const before = new Float32Array(editModel.wiggleValues);
    let anyActive = false;
    for (let i = 0; i < before.length; i += 3) {
      if (before[i] > 1e-4) {
        anyActive = true;
        break;
      }
    }
    if (!anyActive) return false;
    editModel.clusterWiggle.fill(0);
    writeClustersToWiggle(editModel);
    pushUndoEntry(editModel, {
      kind: "wiggle",
      before,
      after: new Float32Array(editModel.wiggleValues),
    });
    return true;
  }

  function intersectDragPlane(clientX, clientY, plane) {
    if (!renderer || !camera) return null;
    const rect = renderer.domElement.getBoundingClientRect
      ? renderer.domElement.getBoundingClientRect()
      : { left: 0, top: 0, width: 800, height: 600 };
    if (rect.width <= 0 || rect.height <= 0) return null;
    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, camera);
    const out = new THREE.Vector3();
    return raycaster.ray.intersectPlane(plane, out) ? out : null;
  }

  function pushUndoEntry(model, entry) {
    if (!model) return;
    model.redoStack.length = 0;
    model.undoStack.push(entry);
    while (model.undoStack.length > MAX_UNDO) {
      const dropped = model.undoStack.shift();
      if (dropped.kind === "paint") model.permanentlyDirtyPaint = true;
      else if (dropped.kind === "sculpt") model.permanentlyDirtyGeom = true;
      else if (dropped.kind === "wiggle") model.permanentlyDirtyWiggle = true;
      else if (dropped.kind === "joints") model.permanentlyDirtyJoints = true;
      else if (dropped.kind === "weights") model.permanentlyDirtyWeights = true; // WEIGHT-PAINT
      else {
        const k = historyKey(dropped); // ONE-EDIT-MODEL: stamp layers, cut lines, pivots
        const keys = permanentDirtyKeys(model);
        if (k && !keys.includes(k)) keys.push(k);
      }
    }
    notifyEditStateChanged();
  }

  /* ==== MOVE-PIECE: Move (M) in Piece mode picks a whole loose piece (a connected part of the mesh) ==== */
  function ensureMeshPieces(model) {
    if (!model) return null;
    if (model.pieceOf && model.pieceOf.length === model.clusterCount) return model.pieceOf;
    const pieceOf = new Int32Array(model.clusterCount).fill(-1);
    const pieces = [];
    const stack = [];
    for (let s = 0; s < model.clusterCount; s++) {
      if (pieceOf[s] >= 0) continue;
      const id = pieces.length;
      const members = [];
      pieceOf[s] = id;
      stack.push(s);
      while (stack.length) {
        const c = stack.pop();
        members.push(c);
        const adj = model.clusterAdj[c] || [];
        for (let k = 0; k < adj.length; k++) {
          const n = adj[k];
          if (pieceOf[n] < 0) {
            pieceOf[n] = id;
            stack.push(n);
          }
        }
      }
      pieces.push(members);
    }
    model.pieceOf = pieceOf;
    model.pieceClusters = pieces;
    model.pieceTris = null;
    return pieceOf;
  }

  function pieceAtHit(model, hit) {
    if (!model || !hit || !hit.face) return -1;
    const rec = model.meshRecords.find((r) => r.mesh === hit.object);
    if (!rec) return -1;
    const pieceOf = ensureMeshPieces(model);
    const c = model.vertToCluster[rec.vertexOffset + hit.face.a];
    return c >= 0 && c < pieceOf.length ? pieceOf[c] : -1;
  }

  function pieceTriangles(model, id) {
    ensureMeshPieces(model);
    if (!model.pieceTris) {
      model.pieceTris = model.pieceClusters.map(() => []);
      const tris = model.triData;
      for (let i = 0; i < tris.length; i++) {
        const pid = model.pieceOf[tris[i].c0];
        if (pid >= 0) model.pieceTris[pid].push(i);
      }
    }
    return model.pieceTris[id] || [];
  }

  // Tinted copy of the hovered / dragged piece's triangles, drawn over the surface
  function showPieceHighlight(model, id) {
    if (!model) return;
    let ov = model.pieceOverlay;
    if (id < 0 || !currentGroup) {
      if (ov) ov.visible = false;
      model.pieceOverlayId = -1;
      return;
    }
    const triIdx = pieceTriangles(model, id);
    const need = triIdx.length * 9;
    if (!ov || ov.parent !== currentGroup) {
      // drawn through the surface (the shaded mesh can sit a hair off these positions): an x-ray tint
      const mat = new THREE.MeshBasicMaterial({
        color: 0x0ea5e9,
        transparent: true,
        opacity: 0.3,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
      });
      ov = new THREE.Mesh(new THREE.BufferGeometry(), mat);
      ov.raycast = () => {}; // never picked: tools still hit the real surface
      ov.frustumCulled = false;
      ov.renderOrder = 3;
      ov.name = "piece-highlight";
      currentGroup.add(ov);
      model.pieceOverlay = ov;
    }
    let attr = ov.geometry.getAttribute("position");
    if (!attr || attr.array.length !== need) {
      attr = new THREE.BufferAttribute(new Float32Array(need), 3);
      ov.geometry.setAttribute("position", attr);
    }
    const pos = model.worldPositions;
    const arr = attr.array;
    for (let i = 0; i < triIdx.length; i++) {
      const t = model.triData[triIdx[i]];
      const g = [t.gv0, t.gv1, t.gv2];
      for (let k = 0; k < 3; k++) {
        arr[i * 9 + k * 3] = pos[g[k] * 3];
        arr[i * 9 + k * 3 + 1] = pos[g[k] * 3 + 1];
        arr[i * 9 + k * 3 + 2] = pos[g[k] * 3 + 2];
      }
    }
    attr.needsUpdate = true;
    ov.visible = true;
    model.pieceOverlayId = id;
  }

  function pieceModeActive() {
    return brush.tool === "sculpt_grab" && brush.grabMode === "part"; // GRAB-PART
  }
  /* ==== /MOVE-PIECE ==== */
