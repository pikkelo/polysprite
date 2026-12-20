  // --- Interactive Raycasting, Eyedropper, Seam-Safe 3D Paint & Weld-Aware Sculpting ---

  function getHitInfo(clientX, clientY) {
    if (!renderer || !camera || !currentGroup) return null;
    const rect = renderer.domElement.getBoundingClientRect
      ? renderer.domElement.getBoundingClientRect()
      : { left: 0, top: 0, width: 800, height: 600 };
    if (rect.width <= 0 || rect.height <= 0) return null;

    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(pointerNdc, camera);
    const hits = raycaster.intersectObject(currentGroup, true);
    // PAINT-ALPHA: color tools reach through see-through texels to the surface you can see
    const skipClear = !!(editModel && editModel.cutoutOn && CLEAR_TOOLS_SKIP.has(brush.tool));
    for (let i = 0; i < hits.length; i++) {
      const h = hits[i];
      if (h.object && h.object.isMesh) {
        if (skipClear && hitTexelIsClear(editModel, h)) continue;
        return h;
      }
    }
    return null;
  }

  // The texture point under the pointer: {x, y} from the image's top left, 0..1 (null: no model there).
  function textureUvAt(clientX, clientY) {
    const hit = getHitInfo(clientX, clientY);
    if (!hit || !hit.uv) return null;
    const flip = !!(editModel && editModel.paintTexture && editModel.paintTexture.flipY);
    const u = hit.uv.x - Math.floor(hit.uv.x);
    const v = hit.uv.y - Math.floor(hit.uv.y);
    return { x: u, y: flip ? 1 - v : v };
  }

  /* ==== PAINT-ALPHA ==== */
  function hitTexelIndex(model, hit) {
    if (!model || !hit || !hit.uv || !model.texWidth || !model.texHeight) return -1;
    const W = model.texWidth;
    const H = model.texHeight;
    const v = model.paintTexture && model.paintTexture.flipY ? 1 - hit.uv.y : hit.uv.y;
    const px = Math.max(0, Math.min(W - 1, Math.floor(hit.uv.x * W)));
    const py = Math.max(0, Math.min(H - 1, Math.floor(v * H)));
    return py * W + px;
  }

  function hitTexelIsClear(model, hit) {
    if (!model || !model.liveImageData) return false;
    if (!model.meshRecords.some((r) => r.mesh === hit.object)) return false;
    const idx = hitTexelIndex(model, hit);
    return idx >= 0 && model.liveImageData.data[idx * 4 + 3] < PAINT_ALPHA_CUT;
  }

  function hasClearTexels(model) {
    const d = model && model.liveImageData ? model.liveImageData.data : null;
    if (!d) return false;
    for (let i = 3; i < d.length; i += 4) if (d[i] < PAINT_ALPHA_CUT) return true;
    return false;
  }

  // Alpha cutout material on while any texel is transparent; the material the GLB loaded with otherwise
  function setCutoutMaterial(model, on) {
    if (!model) return;
    on = !!on;
    if (model.cutoutOn === on) return;
    model.cutoutOn = on;
    for (const rec of model.meshRecords) {
      const m = rec.stdMat;
      if (!m) continue;
      m.userData = m.userData || {};
      if (m.userData._origAlphaTest === undefined) {
        m.userData._origAlphaTest = m.alphaTest || 0;
        m.userData._origSide = m.side;
      }
      m.alphaTest = on ? 0.5 : m.userData._origAlphaTest;
      m.side = on ? THREE.FrontSide : m.userData._origSide;
      m.needsUpdate = true;
    }
    applyMaterialState();
  }

  function syncCutoutMaterial(model) {
    if (model) setCutoutMaterial(model, hasClearTexels(model));
  }
  /* ==== /PAINT-ALPHA ==== */

  /* ==== PAINT-PICK ==== Color brushes stamp with their real size: the 0.004 floor the other tools
     use is about one texel on a 512 atlas, so a small brush could never paint a single texel. */
  const PAINT_RADIUS_TOOLS = new Set(["paint", "erase", "transparent", "surface"]); // SURFACE-BRUSH: texels too
  function paintBrushRadius(hitDistance) {
    return Math.max(1e-5, computeWorldBrushRadius(hitDistance));
  }
  /* ==== /PAINT-PICK ==== */

  function computeWorldBrushRadius(hitDistance) {
    const container = document.getElementById("viewport");
    const hPx = Math.max(1, container ? container.clientHeight : 600);
    return (brush.size / hPx) * cameraViewHeight(hitDistance);
  }

  /* ==== ANIM-PAUSE ==== Surface tools work on a paused clip: r128 raycasts the skinned (posed)
     surface, while paint / fill / detail / wiggle work in bind space (model.worldPositions). The hit
     is mapped by its triangle (hit.face) and barycentrics against the posed corners onto the bind
     triangle; the texel is unchanged (same barycentrics as hit.uv). pScene / nScene stay posed
     (the brush ring sits where the user sees the surface). */
  const _bpA = new THREE.Vector3();
  const _bpB = new THREE.Vector3();
  const _bpC = new THREE.Vector3();
  const _bpP = new THREE.Vector3();
  const _bpBary = new THREE.Vector3();
  const _bpInv = new THREE.Matrix4();
  function hitToBindSpace(hit) {
    const obj = hit && hit.object;
    if (!editModel || !obj || !obj.isSkinnedMesh || !hit.face || typeof obj.boneTransform !== "function") return null;
    const mat = Array.isArray(obj.material) ? obj.material[hit.face.materialIndex || 0] : obj.material;
    if (!mat || !mat.skinning) return null; // r128 raycasts the unskinned surface then: the plain path is exact
    const rec = editModel.meshRecords.find((r) => r.mesh === obj);
    const pos = obj.geometry && obj.geometry.attributes.position;
    if (!rec || !pos) return null;
    const { a, b, c } = hit.face;
    _bpA.fromBufferAttribute(pos, a);
    _bpB.fromBufferAttribute(pos, b);
    _bpC.fromBufferAttribute(pos, c);
    obj.boneTransform(a, _bpA); // r128: transforms the position passed in
    obj.boneTransform(b, _bpB);
    obj.boneTransform(c, _bpC);
    _bpInv.copy(obj.matrixWorld).invert();
    _bpP.copy(hit.point).applyMatrix4(_bpInv);
    THREE.Triangle.getBarycoord(_bpP, _bpA, _bpB, _bpC, _bpBary);
    if (!Number.isFinite(_bpBary.x) || !Number.isFinite(_bpBary.y) || !Number.isFinite(_bpBary.z)) return null;
    const wp = editModel.worldPositions;
    const ia = (rec.vertexOffset + a) * 3;
    const ib = (rec.vertexOffset + b) * 3;
    const ic = (rec.vertexOffset + c) * 3;
    const w0 = _bpBary.x, w1 = _bpBary.y, w2 = _bpBary.z;
    const pLocal = new THREE.Vector3(
      w0 * wp[ia] + w1 * wp[ib] + w2 * wp[ic],
      w0 * wp[ia + 1] + w1 * wp[ib + 1] + w2 * wp[ic + 1],
      w0 * wp[ia + 2] + w1 * wp[ib + 2] + w2 * wp[ic + 2]
    );
    // same winding as the stamp's triangle normals (triData), so the facing test agrees
    const e1 = new THREE.Vector3(wp[ib] - wp[ia], wp[ib + 1] - wp[ia + 1], wp[ib + 2] - wp[ia + 2]);
    const e2 = new THREE.Vector3(wp[ic] - wp[ia], wp[ic + 1] - wp[ia + 1], wp[ic + 2] - wp[ia + 2]);
    const nLocal = e1.cross(e2);
    if (nLocal.lengthSq() < 1e-24) return null;
    nLocal.normalize();
    return { pLocal, nLocal };
  }

  // Tools that work on a paused clip; the others (sculpt, joints; the knife) need the rest pose.
  const PAUSE_TOOLS = new Set(["paint", "erase", "transparent", "bucket", "eyedropper", "detail", "wiggle", "weights", "surface"]); // WEIGHT-PAINT: weights too; SURFACE-BRUSH

  function notifyAnimationState(reason) {
    if (typeof LiteViewer.onAnimationStateChanged === "function") {
      try {
        LiteViewer.onAnimationStateChanged({ ...getAnimationState(), reason });
      } catch (err) {
        console.warn("onAnimationStateChanged:", err);
      }
    }
  }

  // Leave the clip for a tool: pause it where it is, or go to the bind pose; the app is told either way.
  function holdAnimationForTool(tool) {
    if (state.currentAnimation === "bind") return;
    if (PAUSE_TOOLS.has(tool) && activeAction) {
      if (!state.animPaused) {
        setAnimationPaused(true);
        notifyAnimationState("tool-pause");
      }
      return;
    }
    playAnimation("bind");
    notifyAnimationState("tool-bind");
  }
  /* ==== /ANIM-PAUSE ==== */

  function hitToGlbSpace(hit) {
    currentGroup.updateMatrixWorld(true);
    const invGroup = new THREE.Matrix4().copy(currentGroup.matrixWorld).invert();
    const pScene = hit.point;
    const faceN =
      hit.face && hit.face.normal
        ? hit.face.normal.clone()
        : new THREE.Vector3(0, 0, 1);
    const nScene = faceN.clone().transformDirection(hit.object.matrixWorld).normalize();
    const bind = hitToBindSpace(hit); // ANIM-PAUSE: posed hit -> bind space
    if (bind) return { pScene, nScene, pLocal: bind.pLocal, nLocal: bind.nLocal };
    const pLocal = pScene.clone().applyMatrix4(invGroup);
    const nLocal = nScene.clone().transformDirection(invGroup).normalize();
    return { pScene, nScene, pLocal, nLocal };
  }

  let brushCursorPointer = null;

  function rememberBrushCursorPointer(event) {
    brushCursorPointer = { x: event.clientX, y: event.clientY };
  }

  function forgetBrushCursorPointer() {
    brushCursorPointer = null;
    if (brushRing) brushRing.visible = false;
  }

  // Redraw from the real pointer position; never dispatch input or touch the stroke/history.
  function refreshBrushCursor() {
    if (!brushCursorPointer || !renderer || !renderer.domElement) return;
    const dom = renderer.domElement;
    const { x, y } = brushCursorPointer;
    const rect = dom.getBoundingClientRect();
    if (x < rect.left || x >= rect.right || y < rect.top || y >= rect.bottom ||
        document.elementFromPoint(x, y) !== dom || knife.on || pieceModeActive()) {
      if (brushRing) brushRing.visible = false;
      return;
    }
    updateBrushCursor(getHitInfo(x, y));
  }

  function updateBrushCursor(hit) {
    if (typeof getMirrorAdjustState === "function" && getMirrorAdjustState().adjusting) {
      if (brushRing) brushRing.visible = false;
      return;
    }
    const dom = renderer && renderer.domElement;
    if (brush.tool === "bucket") {
      if (brushRing) brushRing.visible = false;
      if (dom && dom.style) dom.style.cursor = !spaceHeld && hit ? "crosshair" : "";
      return;
    }
    if (pixelLineActive()) { // PIXEL-LINE: a crosshair, no brush ring (the line is one texel wide)
      if (brushRing) brushRing.visible = false;
      if (dom && dom.style) dom.style.cursor = !spaceHeld && hit ? "crosshair" : "";
      return;
    }
    if (!brushRing) return;
    if (brush.tool === "orbit" || brush.tool === "joints" || spaceHeld || !hit || !currentGroup) {
      brushRing.visible = false;
      return;
    }
    const { pScene, nScene } = hitToGlbSpace(hit);
    const r = PAINT_RADIUS_TOOLS.has(brush.tool) ? paintBrushRadius(hit.distance) : Math.max(0.002, computeWorldBrushRadius(hit.distance)); // PAINT-PICK
    // PAINT-PICK: on the surface (the ring draws without depth test): lifting it along the normal
    // shifted it off the cursor at close zoom / grazing angles
    brushRing.position.copy(pScene);
    brushRing.quaternion.setFromUnitVectors(zAxis, nScene);
    brushRing.scale.setScalar(r);
    brushRing.visible = true;
  }

  function parseHexRgb(hexStr) {
    const clean = String(hexStr || "#ffffff").replace("#", "");
    if (clean.length === 3) {
      return [
        parseInt(clean[0] + clean[0], 16) || 0,
        parseInt(clean[1] + clean[1], 16) || 0,
        parseInt(clean[2] + clean[2], 16) || 0,
      ];
    }
    const val = parseInt(clean.slice(0, 6), 16);
    if (!Number.isFinite(val)) return [255, 255, 255];
    return [(val >> 16) & 255, (val >> 8) & 255, val & 255];
  }

  function rgbToHex(r, g, b) {
    const to2 = (n) => Math.max(0, Math.min(255, n | 0)).toString(16).padStart(2, "0");
    return `#${to2(r)}${to2(g)}${to2(b)}`;
  }

  function pickColorFromHit(hit) {
    if (!editModel || !editModel.liveImageData || !hit || !hit.uv) return null;
    const W = editModel.texWidth;
    const H = editModel.texHeight;
    if (W <= 0 || H <= 0) return null;

    const u = hit.uv.x;
    const v = editModel.paintTexture && editModel.paintTexture.flipY ? 1 - hit.uv.y : hit.uv.y;
    const px = Math.max(0, Math.min(W - 1, Math.floor(u * W)));
    const py = Math.max(0, Math.min(H - 1, Math.floor(v * H)));
    const off = (py * W + px) * 4;
    const d = editModel.liveImageData.data;
    const hex = rgbToHex(d[off], d[off + 1], d[off + 2]);
    brush.color = hex;
    if (typeof LiteViewer.onColorPicked === "function") LiteViewer.onColorPicked(hex);
    return hex;
  }

  function closestTriangleEdgeBary(px, py, u0, v0, u1, v1, u2, v2) {
    const denom = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
    if (Math.abs(denom) < 1e-6) return null;

    const w1 = ((px - u0) * (v2 - v0) - (u2 - u0) * (py - v0)) / denom;
    const w2 = ((u1 - u0) * (py - v0) - (px - u0) * (v1 - v0)) / denom;
    const w0 = 1 - w1 - w2;

    if (w0 >= 0 && w1 >= 0 && w2 >= 0) {
      return { cw0: w0, cw1: w1, cw2: w2, dUv: 0 };
    }

    // Closest point on the 3 edges in UV pixel space
    let bestD2 = Infinity;
    let cw0 = 0,
      cw1 = 0,
      cw2 = 0;

    // Edge 0-1
    let dx = u1 - u0,
      dy = v1 - v0;
    let len2 = dx * dx + dy * dy;
    let t = len2 > 1e-9 ? Math.max(0, Math.min(1, ((px - u0) * dx + (py - v0) * dy) / len2)) : 0;
    let d2 = (px - (u0 + t * dx)) ** 2 + (py - (v0 + t * dy)) ** 2;
    if (d2 < bestD2) {
      bestD2 = d2;
      cw0 = 1 - t;
      cw1 = t;
      cw2 = 0;
    }

    // Edge 1-2
    dx = u2 - u1;
    dy = v2 - v1;
    len2 = dx * dx + dy * dy;
    t = len2 > 1e-9 ? Math.max(0, Math.min(1, ((px - u1) * dx + (py - v1) * dy) / len2)) : 0;
    d2 = (px - (u1 + t * dx)) ** 2 + (py - (v1 + t * dy)) ** 2;
    if (d2 < bestD2) {
      bestD2 = d2;
      cw0 = 0;
      cw1 = 1 - t;
      cw2 = t;
    }

    // Edge 2-0
    dx = u0 - u2;
    dy = v0 - v2;
    len2 = dx * dx + dy * dy;
    t = len2 > 1e-9 ? Math.max(0, Math.min(1, ((px - u2) * dx + (py - v2) * dy) / len2)) : 0;
    d2 = (px - (u2 + t * dx)) ** 2 + (py - (v2 + t * dy)) ** 2;
    if (d2 < bestD2) {
      bestD2 = d2;
      cw0 = t;
      cw1 = 0;
      cw2 = 1 - t;
    }

    return { cw0, cw1, cw2, dUv: Math.sqrt(bestD2) };
  }

  function computeBrushFalloff(dist2, radius2, softness = brush.softness) {
    if (dist2 >= radius2 || radius2 <= 0) return 0;
    const t = Math.sqrt(Math.max(0, dist2) / radius2);
    const s = Math.max(0, Math.min(1, Number.isFinite(softness) ? softness : 0.5));
    const inner = 1.0 - s;
    if (t <= inner) return 1.0;
    const u = (t - inner) / Math.max(1e-5, s);
    return 0.5 * (1.0 + Math.cos(Math.PI * Math.min(1.0, u)));
  }

  function computeModelPalette(model) {
    if (!model || !model.liveImageData) {
      if (model) {
        model.paletteCache = [];
        model.paletteDirty = false;
      }
      return [];
    }
    const data = model.liveImageData.data;
    const counts = new Map();
    for (let i = 0; i < data.length; i += 4) {
      if (data[i + 3] < 128) continue;
      const key = (data[i] << 16) | (data[i + 1] << 8) | data[i + 2];
      counts.set(key, (counts.get(key) || 0) + 1);
      if (counts.size > 256) {
        model.paletteCache = [];
        model.paletteDirty = false;
        return model.paletteCache;
      }
    }
    const sorted = Array.from(counts.keys())
      .sort((a, b) => {
        const ar = (a >> 16) & 255, ag = (a >> 8) & 255, ab = a & 255;
        const br = (b >> 16) & 255, bg = (b >> 8) & 255, bb = b & 255;
        const al = 0.299 * ar + 0.587 * ag + 0.114 * ab;
        const bl = 0.299 * br + 0.587 * bg + 0.114 * bb;
        return al !== bl ? al - bl : a - b;
      })
      .map((rgb) => rgbToHex((rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255));
    model.paletteCache = sorted;
    model.paletteDirty = false;
    return sorted;
  }

  function getModelPalette() {
    if (!editModel) return [];
    if (editModel.paletteDirty || !editModel.paletteCache) {
      return computeModelPalette(editModel).slice();
    }
    return editModel.paletteCache.slice();
  }

  function ensureBucketCache(model) {
    if (!model) return null;
    if (model.bucketCache) return model.bucketCache;
    const W = model.texWidth;
    const H = model.texHeight;
    const N = W * H;
    if (W <= 0 || H <= 0) return null;

    const uvValidMask = new Uint8Array(N);
    const tris = model.triData;
    const edgeMap = new Map();

    const addEdge = (ti, ca, ua, va, cb, ub, vb) => {
      const flipped = ca > cb;
      const minC = flipped ? cb : ca;
      const maxC = flipped ? ca : cb;
      const key = `${minC}:${maxC}`;
      let list = edgeMap.get(key);
      if (!list) {
        list = [];
        edgeMap.set(key, list);
      }
      list.push({
        ti,
        u0: flipped ? ub : ua,
        v0: flipped ? vb : va,
        u1: flipped ? ua : ub,
        v1: flipped ? va : vb,
      });
    };

    for (let ti = 0; ti < tris.length; ti++) {
      const t = tris[ti];
      if (!t.hasUV) continue;
      const xStart = Math.max(0, t.uvMinX);
      const xEnd = Math.min(W - 1, t.uvMaxX);
      const yStart = Math.max(0, t.uvMinY);
      const yEnd = Math.min(H - 1, t.uvMaxY);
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
          if (b && b.dUv <= 0.75) {
            uvValidMask[py * W + px] = 1;
          }
        }
      }
      addEdge(ti, t.c0, t.u0, t.v0, t.c1, t.u1, t.v1);
      addEdge(ti, t.c1, t.u1, t.v1, t.c2, t.u2, t.v2);
      addEdge(ti, t.c2, t.u2, t.v2, t.c0, t.u0, t.v0);
    }

    const seamNeighbors = new Map();
    const linkSeamPair = (a, b) => {
      if (a === b || a < 0 || b < 0) return;
      let la = seamNeighbors.get(a);
      if (!la) {
        la = [];
        seamNeighbors.set(a, la);
      }
      if (!la.includes(b)) la.push(b);
      let lb = seamNeighbors.get(b);
      if (!lb) {
        lb = [];
        seamNeighbors.set(b, lb);
      }
      if (!lb.includes(a)) lb.push(a);
    };

    const sampleEdgeTexels = (edge, s) => {
      const u = edge.u0 + (edge.u1 - edge.u0) * s;
      const v = edge.v0 + (edge.v1 - edge.v0) * s;
      const cx = Math.max(0, Math.min(W - 1, Math.floor(u)));
      const cy = Math.max(0, Math.min(H - 1, Math.floor(v)));
      const out = [];
      const cIdx = cy * W + cx;
      const t = tris[edge.ti];
      const pushIfInTri = (px, py) => {
        if (px < 0 || px >= W || py < 0 || py >= H) return;
        const idx = py * W + px;
        if (!uvValidMask[idx]) return;
        const b = closestTriangleEdgeBary(px + 0.5, py + 0.5, t.u0, t.v0, t.u1, t.v1, t.u2, t.v2);
        if (b && b.dUv <= 0.85) out.push(idx);
      };
      pushIfInTri(cx, cy);
      if (cx > 0) pushIfInTri(cx - 1, cy);
      if (cx + 1 < W) pushIfInTri(cx + 1, cy);
      if (cy > 0) pushIfInTri(cx, cy - 1);
      if (cy + 1 < H) pushIfInTri(cx, cy + 1);
      if (out.length === 0 && uvValidMask[cIdx]) out.push(cIdx);
      return out;
    };

    for (const list of edgeMap.values()) {
      if (list.length < 2) continue;
      for (let i = 0; i < list.length; i++) {
        for (let j = i + 1; j < list.length; j++) {
          const eA = list[i];
          const eB = list[j];
          if (
            Math.hypot(eA.u0 - eB.u0, eA.v0 - eB.v0) <= 1.0 &&
            Math.hypot(eA.u1 - eB.u1, eA.v1 - eB.v1) <= 1.0
          ) {
            continue;
          }
          const lenA = Math.hypot(eA.u1 - eA.u0, eA.v1 - eA.v0);
          const lenB = Math.hypot(eB.u1 - eB.u0, eB.v1 - eB.v0);
          const K = Math.max(4, Math.ceil(Math.max(lenA, lenB) * 1.5));
          for (let k = 0; k <= K; k++) {
            const s = k / K;
            const pixA = sampleEdgeTexels(eA, s);
            const pixB = sampleEdgeTexels(eB, s);
            for (let ia = 0; ia < pixA.length; ia++) {
              for (let ib = 0; ib < pixB.length; ib++) {
                linkSeamPair(pixA[ia], pixB[ib]);
              }
            }
          }
        }
      }
    }

    model.bucketCache = { uvValidMask, seamNeighbors };
    return model.bucketCache;
  }

  function dilateGutterPixels(W, H, liveData, baseData, uvValidMask, seedPixels, dirtyBox, passes = 2) {
    if (!seedPixels || seedPixels.length === 0) return;
    const seen = new Set(seedPixels);
    let frontier = seedPixels;
    for (let pass = 0; pass < passes && frontier.length > 0; pass++) {
      const next = [];
      for (let k = 0; k < frontier.length; k++) {
        const pidx = frontier[k];
        const px = pidx % W;
        const py = (pidx - px) / W;
        const soff = pidx * 4;
        const r = liveData[soff];
        const g = liveData[soff + 1];
        const b = liveData[soff + 2];
        const a = liveData[soff + 3];
        const nbs = [
          px > 0 ? pidx - 1 : -1,
          px + 1 < W ? pidx + 1 : -1,
          py > 0 ? pidx - W : -1,
          py + 1 < H ? pidx + W : -1,
        ];
        for (let ni = 0; ni < 4; ni++) {
          const nb = nbs[ni];
          if (nb < 0 || uvValidMask[nb] !== 0 || seen.has(nb)) continue;
          seen.add(nb);
          const noff = nb * 4;
          liveData[noff] = r;
          liveData[noff + 1] = g;
          liveData[noff + 2] = b;
          // PAINT-ALPHA: the gutter follows a transparent edge texel (no opaque seam at UV borders)
          liveData[noff + 3] = a < PAINT_ALPHA_CUT ? 0 : baseData[noff + 3] || a || 255;
          const nx = nb % W;
          const ny = (nb - nx) / W;
          if (nx < dirtyBox.minX) dirtyBox.minX = nx;
          if (nx > dirtyBox.maxX) dirtyBox.maxX = nx;
          if (ny < dirtyBox.minY) dirtyBox.minY = ny;
          if (ny > dirtyBox.maxY) dirtyBox.maxY = ny;
          next.push(nb);
        }
      }
      frontier = next;
    }
  }

  function closestPointOnTriBary(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz) {
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const apx = px - ax, apy = py - ay, apz = pz - az;
    const d1 = abx * apx + aby * apy + abz * apz;
    const d2 = acx * apx + acy * apy + acz * apz;
    let w0, w1, w2;
    if (d1 <= 0 && d2 <= 0) {
      w0 = 1; w1 = 0; w2 = 0;
    } else {
      const bpx = px - bx, bpy = py - by, bpz = pz - bz;
      const d3 = abx * bpx + aby * bpy + abz * bpz;
      const d4 = acx * bpx + acy * bpy + acz * bpz;
      if (d3 >= 0 && d4 <= d3) {
        w0 = 0; w1 = 1; w2 = 0;
      } else {
        const vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) {
          const v = d1 / (d1 - d3);
          w0 = 1 - v; w1 = v; w2 = 0;
        } else {
          const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
          const d5 = abx * cpx + aby * cpy + abz * cpz;
          const d6 = acx * cpx + acy * cpy + acz * cpz;
          if (d6 >= 0 && d5 <= d6) {
            w0 = 0; w1 = 0; w2 = 1;
          } else {
            const vb = d5 * d2 - d1 * d6;
            if (vb <= 0 && d2 >= 0 && d6 <= 0) {
              const w = d2 / (d2 - d6);
              w0 = 1 - w; w1 = 0; w2 = w;
            } else {
              const va = d3 * d6 - d5 * d4;
              if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
                const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                w0 = 0; w1 = 1 - w; w2 = w;
              } else {
                const denom = 1 / (va + vb + vc);
                w1 = vb * denom;
                w2 = vc * denom;
                w0 = 1 - w1 - w2;
              }
            }
          }
        }
      }
    }
    const qx = w0 * ax + w1 * bx + w2 * cx - px;
    const qy = w0 * ay + w1 * by + w2 * cy - py;
    const qz = w0 * az + w1 * bz + w2 * cz - pz;
    return { w0, w1, w2, dist2: qx * qx + qy * qy + qz * qz };
  }

  function findClosestSurfaceTri(model, pLocal, nLocal) {
    const r = findClosestSurfacePick(model, pLocal, nLocal);
    return r ? r.t : null;
  }

  function findClosestSurfaceUV(model, pLocal, nLocal) {
    const pick = findClosestSurfacePick(model, pLocal, nLocal);
    if (!pick) return null;
    const { t, res } = pick;
    const W = model.texWidth;
    const H = model.texHeight;
    const u = res.w0 * t.u0 + res.w1 * t.u1 + res.w2 * t.u2;
    const v = res.w0 * t.v0 + res.w1 * t.v1 + res.w2 * t.v2;
    return {
      px: Math.max(0, Math.min(W - 1, Math.floor(u))),
      py: Math.max(0, Math.min(H - 1, Math.floor(v))),
    };
  }

  function findClosestSurfacePick(model, pLocal, nLocal) {
    const pos = model.worldPositions;
    const tris = model.triData;
    const W = model.texWidth;
    const H = model.texHeight;
    let bestAligned = null;
    let bestAlignedD2 = Infinity;
    let bestAny = null;
    let bestAnyD2 = Infinity;
    for (let ti = 0; ti < tris.length; ti++) {
      const t = tris[ti];
      if (!t.hasUV) continue;
      const i0 = t.gv0 * 3, i1 = t.gv1 * 3, i2 = t.gv2 * 3;
      const res = closestPointOnTriBary(
        pLocal.x, pLocal.y, pLocal.z,
        pos[i0], pos[i0 + 1], pos[i0 + 2],
        pos[i1], pos[i1 + 1], pos[i1 + 2],
        pos[i2], pos[i2 + 1], pos[i2 + 2]
      );
      const ndot = t.nx * nLocal.x + t.ny * nLocal.y + t.nz * nLocal.z;
      if (ndot > 0.1 && res.dist2 < bestAlignedD2) {
        bestAlignedD2 = res.dist2;
        bestAligned = { t, res };
      }
      if (res.dist2 < bestAnyD2) {
        bestAnyD2 = res.dist2;
        bestAny = { t, res };
      }
    }
    return bestAligned && bestAlignedD2 <= bestAnyD2 * 4 + 1e-6 ? bestAligned : bestAny;
  }

  function applyBucketFill(model, hit, hitOverride = null) {
    if (!model || !model.paintCtx || !model.liveImageData) return false;
    if (!hitOverride && (!hit || !hit.uv)) return false;
    const W = model.texWidth;
    const H = model.texHeight;
    const N = W * H;
    if (W <= 0 || H <= 0) return false;

    const bc = ensureBucketCache(model);
    if (!bc) return false;
    const { uvValidMask, seamNeighbors } = bc;

    const baseData = new Uint8ClampedArray(model.liveImageData.data);
    const liveData = model.liveImageData.data;
    const [br, bg, bb] = parseHexRgb(brush.color);
    const tol = Math.max(0, Math.min(128, Math.round(brush.bucketTolerance ?? 32)));
    const str = Math.max(0.05, Math.min(1.0, Number(brush.strength) || 1.0));

    let seedPx, seedPy, pLocal, nLocal;
    if (hitOverride) {
      seedPx = Math.max(0, Math.min(W - 1, hitOverride.px | 0));
      seedPy = Math.max(0, Math.min(H - 1, hitOverride.py | 0));
      pLocal = hitOverride.pLocal || new THREE.Vector3();
      nLocal = hitOverride.nLocal || new THREE.Vector3(0, 0, 1);
    } else {
      const u = hit.uv.x;
      const v = model.paintTexture && model.paintTexture.flipY ? 1 - hit.uv.y : hit.uv.y;
      seedPx = Math.max(0, Math.min(W - 1, Math.floor(u * W)));
      seedPy = Math.max(0, Math.min(H - 1, Math.floor(v * H)));
      ({ pLocal, nLocal } = hitToGlbSpace(hit));
    }

    const resolveValidSeed = (sx, sy) => {
      const idx = sy * W + sx;
      if (uvValidMask[idx]) return idx;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = sx + dx, ny = sy + dy;
          if (nx >= 0 && nx < W && ny >= 0 && ny < H && uvValidMask[ny * W + nx]) {
            return ny * W + nx;
          }
        }
      }
      return -1;
    };

    const seeds = [];
    const primarySeed = resolveValidSeed(seedPx, seedPy);
    if (primarySeed >= 0) seeds.push(primarySeed);

    if (brush.mirrorX) {
      const mp = new THREE.Vector3(2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z);
      const mn = new THREE.Vector3(-nLocal.x, nLocal.y, nLocal.z);
      const mUV = findClosestSurfaceUV(model, mp, mn);
      if (mUV) {
        const mSeed = resolveValidSeed(mUV.px, mUV.py);
        if (mSeed >= 0 && mSeed !== primarySeed) seeds.push(mSeed);
      }
    }

    if (seeds.length === 0) {
      // POLISH-B (B25): say why nothing happened
      if (!hitOverride && typeof LiteViewer.onEditMessage === "function") LiteViewer.onEditMessage("Nothing to fill here: click on the textured surface.");
      return false;
    }

    // PIXEL-TRI: Color + Tri = the color region inside the clicked triangle only
    const triMask = brush.fillTri && brush.fillColor !== false ? buildTriMask(model, hitOverride ? null : hit, pLocal, nLocal) : null;
    if (triMask) for (let i = 0; i < seeds.length; i++) triMask[seeds[i]] = 1;
    const visited = new Uint8Array(N);
    const queue = new Int32Array(N);
    const seedGroup = new Uint8Array(N);
    const seedRgbs = [];
    let head = 0;
    let tail = 0;

    const seedClear = []; // PAINT-ALPHA: a transparent seed floods the connected transparent texels
    for (let sIdx = 0; sIdx < seeds.length; sIdx++) {
      const s = seeds[sIdx];
      const off = s * 4;
      seedRgbs.push([baseData[off], baseData[off + 1], baseData[off + 2]]);
      seedClear.push(baseData[off + 3] < PAINT_ALPHA_CUT);
      visited[s] = 1;
      seedGroup[s] = sIdx;
      queue[tail++] = s;
    }

    const filledPixels = [];
    const dirtyBox = { minX: W, maxX: -1, minY: H, maxY: -1 };
    const withinTol = (pidx, sId) => {
      const off = pidx * 4;
      const clear = baseData[off + 3] < PAINT_ALPHA_CUT;
      if (clear !== seedClear[sId]) return false;
      if (clear) return true;
      const [sr, sg, sb] = seedRgbs[sId];
      return (
        Math.abs(baseData[off] - sr) <= tol &&
        Math.abs(baseData[off + 1] - sg) <= tol &&
        Math.abs(baseData[off + 2] - sb) <= tol
      );
    };

    while (head < tail) {
      const curr = queue[head++];
      const sId = seedGroup[curr];
      filledPixels.push(curr);

      const px = curr % W;
      const py = (curr - px) / W;
      if (px < dirtyBox.minX) dirtyBox.minX = px;
      if (px > dirtyBox.maxX) dirtyBox.maxX = px;
      if (py < dirtyBox.minY) dirtyBox.minY = py;
      if (py > dirtyBox.maxY) dirtyBox.maxY = py;

      const nbs4 = [
        px > 0 ? curr - 1 : -1,
        px + 1 < W ? curr + 1 : -1,
        py > 0 ? curr - W : -1,
        py + 1 < H ? curr + W : -1,
      ];
      for (let i = 0; i < 4; i++) {
        const nb = nbs4[i];
        if (nb >= 0 && !visited[nb] && uvValidMask[nb] && (!triMask || triMask[nb]) && withinTol(nb, sId)) {
          visited[nb] = 1;
          seedGroup[nb] = sId;
          queue[tail++] = nb;
        }
      }
      const sLinks = seamNeighbors.get(curr);
      if (sLinks) {
        for (let i = 0; i < sLinks.length; i++) {
          const nb = sLinks[i];
          if (!visited[nb] && uvValidMask[nb] && (!triMask || triMask[nb]) && withinTol(nb, sId)) {
            visited[nb] = 1;
            seedGroup[nb] = sId;
            queue[tail++] = nb;
          }
        }
      }
    }

    if (filledPixels.length === 0) return false;

    const fillClear = !!brush.fillClear;
    for (let i = 0; i < filledPixels.length; i++) {
      const pidx = filledPixels[i];
      const off = pidx * 4;
      /* PAINT-ALPHA: binary alpha - see-thru fill, or color onto transparent texels (opaque again) */
      if (fillClear || baseData[off + 3] < PAINT_ALPHA_CUT) {
        const px = pidx % W;
        const py = (pidx - px) / W;
        const on = brush.pixelArt ? str >= 0.99 || str > bayerThreshold(px, py, brush.ditherMode) : true;
        if (on && fillClear) {
          liveData[off + 3] = 0; // keep the RGB underneath
        } else if (on) {
          liveData[off] = br;
          liveData[off + 1] = bg;
          liveData[off + 2] = bb;
          liveData[off + 3] = 255;
        }
        continue;
      }
      if (brush.pixelArt) {
        const px = pidx % W;
        const py = (pidx - px) / W;
        const on = str >= 0.99 || str > bayerThreshold(px, py, brush.ditherMode);
        if (on) {
          liveData[off] = br;
          liveData[off + 1] = bg;
          liveData[off + 2] = bb;
        } else {
          liveData[off] = baseData[off];
          liveData[off + 1] = baseData[off + 1];
          liveData[off + 2] = baseData[off + 2];
        }
        liveData[off + 3] = baseData[off + 3];
      } else {
        const inv = 1 - str;
        liveData[off] = Math.round(baseData[off] * inv + br * str);
        liveData[off + 1] = Math.round(baseData[off + 1] * inv + bg * str);
        liveData[off + 2] = Math.round(baseData[off + 2] * inv + bb * str);
        liveData[off + 3] = baseData[off + 3];
      }
    }

    // a fill that changes no texel adds no empty undo step; the same color says nothing (it is
    // visible that nothing happened), but a See-thru fill on see-through texels says why
    let anyChanged = false;
    for (let i = 0; i < filledPixels.length && !anyChanged; i++) {
      const off = filledPixels[i] * 4;
      anyChanged = liveData[off] !== baseData[off] || liveData[off + 1] !== baseData[off + 1] || liveData[off + 2] !== baseData[off + 2] || liveData[off + 3] !== baseData[off + 3];
    }
    if (!anyChanged) {
      if (!hitOverride && fillClear) {
        const msg = "Nothing to fill here: it is see-through already.";
        if (typeof LiteViewer.onEditNotice === "function") LiteViewer.onEditNotice(msg);
        else if (typeof LiteViewer.onEditMessage === "function") LiteViewer.onEditMessage(msg);
      }
      return false;
    }

    dilateGutterPixels(W, H, liveData, baseData, uvValidMask, filledPixels, dirtyBox, 2);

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
    if (!model.hasRealTexture) {
      model.hasRealTexture = true;
      applyMaterialState();
    }
    syncCutoutMaterial(model); // PAINT-ALPHA
    pushUndoEntry(model, {
      kind: "paint",
      before: baseData,
      after: new Uint8ClampedArray(liveData),
    });
    return true;
  }

  /* ==== PIXEL-LINE ==== Paint / See-thru "Line" mode: press, drag, release draws a one-texel-wide,
     hard-edged straight line *as seen on screen*. The screen segment is sampled with raycasts; each
     hit gives a texel and consecutive texels on the same surface are joined with Bresenham, so the
     line is gap-free and follows the surface; a miss or a jump across a seam / to another part just
     breaks the line there. The line is re-drawn from the stroke's base pixels on every move (live
     preview) and committed as one undo step on release. Mirror X draws the mirrored line too. */
  const LINE_JOIN_MAX_GAP = 12; // texels; further apart = a different surface patch, don't join
  const LINE_PACK = 100000; // texel (x, y) packed as y * LINE_PACK + x; atlases stay far below this

  function pixelLineActive() {
    return !!brush.lineMode && (brush.tool === "paint" || brush.tool === "transparent");
  }

  function bresenhamTexels(x0, y0, x1, y1, out) {
    const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0);
    const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    let err = dx + dy;
    for (;;) {
      out.push(y0 * LINE_PACK + x0);
      if (x0 === x1 && y0 === y1) break;
      const e2 = 2 * err;
      if (e2 >= dy) { err += dy; x0 += sx; }
      if (e2 <= dx) { err += dx; y0 += sy; }
    }
  }

  // Texels covered by the screen segment (ax,ay)-(bx,by); mirrored = the X-mirrored line
  function pixelLineTexels(model, ax, ay, bx, by, mirrored) {
    const W = model.texWidth;
    const len = Math.hypot(bx - ax, by - ay);
    const steps = Math.max(1, Math.ceil(len / 1.5));
    const packed = [];
    let prev = null;
    for (let i = 0; i <= steps; i++) {
      const f = i / steps;
      const hit = getHitInfo(ax + (bx - ax) * f, ay + (by - ay) * f);
      let cur = null;
      if (hit && hit.uv && hit.object && model.meshRecords.some((r) => r.mesh === hit.object)) {
        if (!mirrored) {
          const idx = hitTexelIndex(model, hit);
          if (idx >= 0) cur = { x: idx % W, y: (idx - (idx % W)) / W };
        } else {
          const { pLocal, nLocal } = hitToGlbSpace(hit);
          const m = findClosestSurfaceUV(
            model,
            new THREE.Vector3(2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z),
            new THREE.Vector3(-nLocal.x, nLocal.y, nLocal.z)
          );
          if (m) cur = { x: m.px, y: m.py };
        }
      }
      if (cur && prev && Math.max(Math.abs(cur.x - prev.x), Math.abs(cur.y - prev.y)) <= LINE_JOIN_MAX_GAP) {
        bresenhamTexels(prev.x, prev.y, cur.x, cur.y, packed);
      } else if (cur) {
        packed.push(cur.y * LINE_PACK + cur.x);
      }
      prev = cur;
    }
    return packed;
  }

  function drawPixelLine(model, stroke, x1, y1) {
    if (!model || !model.paintCtx || !model.liveImageData) return false;
    const W = model.texWidth, H = model.texHeight;
    const bc = ensureBucketCache(model);
    if (!bc) return false;
    const live = model.liveImageData.data;
    live.set(stroke.baseData); // re-draw from the pre-stroke pixels: the preview is the result

    let packed = pixelLineTexels(model, stroke.startX, stroke.startY, x1, y1, false);
    if (brush.mirrorX) packed = packed.concat(pixelLineTexels(model, stroke.startX, stroke.startY, x1, y1, true));
    const seen = new Set();
    const seeds = [];
    const [r, g, b] = stroke.rgb;
    // width w: a w x w pixel disc (2 and 3 stay squares) stamped on every line texel
    const w = Math.max(1, brush.lineWidth | 0);
    const c = (w - 1) / 2;
    const lim = (w / 2) * (w / 2) + 0.01;
    const offs = [];
    for (let j = 0; j < w; j++) for (let i = 0; i < w; i++) if ((i - c) ** 2 + (j - c) ** 2 <= lim) offs.push([Math.round(i - c - 0.01), Math.round(j - c - 0.01)]);
    for (const key of packed) {
      const cx = key % LINE_PACK;
      const cy = (key - cx) / LINE_PACK;
      for (const [ox, oy] of offs) {
        const px = cx + ox, py = cy + oy;
        if (px < 0 || px >= W || py < 0 || py >= H) continue;
        const pidx = py * W + px;
        if (seen.has(pidx) || (w > 1 && !bc.uvValidMask[pidx])) continue; // wide lines stay on the atlas islands
        seen.add(pidx);
        const off = pidx * 4;
        if (stroke.clear) {
          live[off + 3] = 0; // keep the RGB underneath, like the See-thru brush
        } else {
          live[off] = r; live[off + 1] = g; live[off + 2] = b; live[off + 3] = 255;
        }
        seeds.push(pidx);
      }
    }
    const dirtyBox = { minX: W, minY: H, maxX: -1, maxY: -1 };
    if (seeds.length) dilateGutterPixels(W, H, live, stroke.baseData, bc.uvValidMask, seeds, dirtyBox, 2);

    model.paintCtx.putImageData(model.liveImageData, 0, 0);
    if (model.paintTexture) model.paintTexture.needsUpdate = true;
    model.paletteDirty = true;
    stroke.changed = seeds.length > 0;
    if (stroke.changed && !model.hasRealTexture) {
      model.hasRealTexture = true;
      applyMaterialState();
    }
    if (stroke.clear && stroke.changed) setCutoutMaterial(model, true);
    return stroke.changed;
  }
  /* ==== /PIXEL-LINE ==== */

  /* ==== PIXEL-TRI ==== Fill's "Tri" toggle. Alone: click (or drag across) mesh triangles to flat-fill
     every atlas texel the triangle covers with the brush color (See-thru: make them transparent), hard
     edged, a triangle once per stroke. Together with Color: the color flood fill is limited to the
     clicked triangle (color region x triangle). Mirror X handles the mirrored triangle too. One undo
     step per stroke. While Tri is on, a wireframe overlay shows the triangles on the textured model. */
  // Calls fn(px, py) for every atlas texel the triangle covers (edge texels included)
  function forEachTriTexel(model, t, fn) {
    const W = model.texWidth, H = model.texHeight;
    if (!t || !t.hasUV) return;
    const xe = Math.min(W - 1, t.uvMaxX), ye = Math.min(H - 1, t.uvMaxY);
    for (let py = Math.max(0, t.uvMinY); py <= ye; py++) {
      for (let px = Math.max(0, t.uvMinX); px <= xe; px++) {
        const bary = closestTriangleEdgeBary(px + 0.5, py + 0.5, t.u0, t.v0, t.u1, t.v1, t.u2, t.v2);
        if (bary && bary.dUv <= 0.5) fn(px, py);
      }
    }
  }

  // The clicked triangle (+ its mirror) as a texel mask, for the Color x Tri flood fill
  function buildTriMask(model, hit, pLocal, nLocal) {
    const mask = new Uint8Array(model.texWidth * model.texHeight);
    const tris = [];
    const t0 = hit ? hitTriangle(model, hit) : findClosestSurfaceTri(model, pLocal, nLocal);
    if (t0) tris.push(t0);
    if (brush.mirrorX) {
      const m = findClosestSurfaceTri(model, new THREE.Vector3(2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z), new THREE.Vector3(-nLocal.x, nLocal.y, nLocal.z));
      if (m) tris.push(m);
    }
    for (const t of tris) forEachTriTexel(model, t, (px, py) => { mask[py * model.texWidth + px] = 1; });
    return mask;
  }

  function getTriWireCount() {
    return editModel && editModel.triWire ? editModel.triWire.filter((w) => w.visible).length : 0;
  }

  // Wireframe overlay (triangle edges drawn over the textured surface) while Fill + Tri is on
  function syncTriWire() {
    const m = editModel;
    if (!m || !m.meshRecords) return;
    const stampL = typeof stampToolLayer === "function" ? stampToolLayer() : null;
    const on = (brush.tool === "bucket" && !!brush.fillTri && brush.fillMode !== "hidden")
      || ((brush.tool === "paint" || brush.tool === "transparent" || brush.tool === "erase") && !brush.lineMode && !!brush.paintTri)
      || (brush.tool === "sculpt_grab" && (brush.grabMode === "region" || brush.grabMode === "select"))
      || !!(stampL && stampL.vertices);
    if (on && !m.triWire) {
      m.triWire = [];
      for (const rec of m.meshRecords) {
        const src = rec.mesh;
        if (!src || !src.parent) continue;
        const mat = new THREE.MeshBasicMaterial({ color: 0x000000, wireframe: true, transparent: true, opacity: 0.5, depthWrite: false });
        if (src.isSkinnedMesh) mat.skinning = true;
        const w = src.clone(false); // shares the geometry (sculpt follows) and, if skinned, the skeleton
        w.material = mat;
        w.raycast = () => {}; // never picked: brushes still hit the real surface
        w.frustumCulled = false;
        w.renderOrder = 2;
        w.name = "tri-wire";
        src.parent.add(w);
        m.triWire.push(w);
      }
    }
    if (m.triWire) for (const w of m.triWire) w.visible = on;
    // push the textured surface back a little so the lines are not eaten by it (GL lines ignore offsets)
    for (const rec of m.meshRecords) {
      const sm = rec.stdMat;
      if (!sm) continue;
      sm.userData = sm.userData || {};
      if (on && !sm.userData._triOffset) {
        sm.userData._triOffset = true;
        sm.polygonOffset = true;
        sm.polygonOffsetFactor = 1;
        sm.polygonOffsetUnits = 1;
        sm.needsUpdate = true;
      } else if (!on && sm.userData._triOffset) {
        sm.userData._triOffset = false;
        sm.polygonOffset = false;
        sm.needsUpdate = true;
      }
    }
  }
  function hitTriangle(model, hit) {
    if (!hit || !hit.face || !hit.object) return null;
    const rec = model.meshRecords.find((r) => r.mesh === hit.object);
    if (!rec) return null;
    const a = rec.vertexOffset + hit.face.a, b = rec.vertexOffset + hit.face.b, c = rec.vertexOffset + hit.face.c;
    const tris = model.triData;
    let base = 0;
    for (const r of model.meshRecords) {
      if (r === rec) break;
      base += r.index ? Math.floor(r.index.array.length / 3) : Math.floor(r.vertexCount / 3);
    }
    const guess = tris[base + (hit.faceIndex | 0)];
    if (guess && guess.gv0 === a && guess.gv1 === b && guess.gv2 === c) return guess;
    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      if (t.gv0 === a && t.gv1 === b && t.gv2 === c) return t;
    }
    return null;
  }

  function drawTriFill(model, stroke, hit) {
    if (!model || !model.paintCtx || !model.liveImageData || !hit) return false;
    const bc = ensureBucketCache(model);
    if (!bc) return false;
    const W = model.texWidth, H = model.texHeight;
    const list = [];
    const t0 = hitTriangle(model, hit);
    if (t0) list.push(t0);
    if (brush.mirrorX) {
      const { pLocal, nLocal } = hitToGlbSpace(hit);
      const m = findClosestSurfaceTri(model, new THREE.Vector3(2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z), new THREE.Vector3(-nLocal.x, nLocal.y, nLocal.z));
      if (m) list.push(m);
    }
    const live = model.liveImageData.data;
    const [r, g, b] = stroke.rgb;
    const seeds = [];
    for (const t of list) {
      if (!t.hasUV || stroke.done.has(t)) continue;
      stroke.done.add(t);
      forEachTriTexel(model, t, (px, py) => {
        const off = (py * W + px) * 4;
        if (stroke.clear) {
          live[off + 3] = 0; // keep the RGB underneath
        } else {
          live[off] = r; live[off + 1] = g; live[off + 2] = b; live[off + 3] = 255;
        }
        seeds.push(py * W + px);
      });
    }
    if (!seeds.length) return false;
    const dirtyBox = { minX: W, minY: H, maxX: -1, maxY: -1 };
    dilateGutterPixels(W, H, live, stroke.baseData, bc.uvValidMask, seeds, dirtyBox, 2);
    model.paintCtx.putImageData(model.liveImageData, 0, 0);
    if (model.paintTexture) model.paintTexture.needsUpdate = true;
    model.paletteDirty = true;
    stroke.changed = true;
    if (!model.hasRealTexture) {
      model.hasRealTexture = true;
      applyMaterialState();
    }
    if (stroke.clear) setCutoutMaterial(model, true);
    return true;
  }
  /* ==== /PIXEL-TRI ==== */
