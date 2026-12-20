// ==== CODE-SPLIT: isolate vertex_select state from global scope ====
const {
  vertexSelectActive,
  setVertexSelectOptions,
  getVertexSelectState,
  getVertexSelectMask,
  growVertexSelection,
  invertVertexSelection,
  clearVertexSelection,
  deleteSelectedVertices,
  pushSelectedAlongNormals,
  nudgeSelectedVertices,
  vsModeChanged,
  vsAfterLoad,
  vsDispose,
  vsRefresh,
  vsSyncGizmo,
  vsTick,
} = ((api) => {
  /* ==== VERTEX-SELECT: Grab > Select (Box / Lasso, Through, Mirror X, Soft Falloff, Shared Gizmo) ==== */
  const vs = {
    shape: "box", // "box" | "lasso"
    through: false,
    softRadius: 0,
    selected: new Set(), // Set<clusterIdx>
    softWeights: new Map(), // Map<clusterIdx, weight in (0, 1]>
    ov: null, // { root, points, tris }
    svg: null,
    boxEl: null,
    lassoEl: null,
    bound: false,
    marquee: null,
    drag: null,
  };

  function vertexSelectActive() {
    return brush.tool === "vertex_select" || (brush.tool === "sculpt_grab" && brush.grabMode === "select");
  }

  function vsClusterRemoved(m, c) {
    if (!m || !m.removedMask) return false;
    const members = m.clusterMembersList[c];
    if (!members || !members.length) return false;
    for (let i = 0; i < members.length; i++) {
      if (!m.removedMask[members[i]]) return false;
    }
    return true;
  }

  function vsHasRemoved(m) {
    return !!(m && m.removedMask && m.removedMask.some((x) => x));
  }

  function vsSelectionCenter(m) {
    const out = new THREE.Vector3();
    if (!m || !vs.selected.size) return out;
    const cc = m.clusterCenters;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let n = 0;
    vs.selected.forEach((c) => {
      if (c < 0 || c >= m.clusterCount) return;
      const b = c * 3;
      const x = cc[b], y = cc[b + 1], z = cc[b + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
      n++;
    });
    if (!n) return out;
    return out.set((minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5);
  }

  function getVertexSelectState() {
    const m = editModel;
    let vertCount = 0;
    if (m) {
      vs.selected.forEach((c) => {
        if (c >= 0 && c < m.clusterCount) vertCount += m.clusterMembersList[c].length;
      });
    }
    return {
      active: vertexSelectActive(),
      count: m ? vs.selected.size : 0,
      vertCount,
      total: m ? m.clusterCount : 0,
      totalVerts: m ? m.totalVerts : 0,
      shape: vs.shape,
      through: vs.through,
      softRadius: vs.softRadius,
      hasRemoved: vsHasRemoved(m),
      center: m && vs.selected.size ? vsSelectionCenter(m).toArray() : null,
    };
  }

  function getVertexSelectMask() {
    const m = editModel;
    if (!m || !vs.selected.size) return null;
    const out = new Array(m.totalVerts).fill(false);
    vs.selected.forEach((c) => {
      if (c < 0 || c >= m.clusterCount) return;
      const members = m.clusterMembersList[c];
      for (let k = 0; k < members.length; k++) out[members[k]] = true;
    });
    return out;
  }

  function vsNotify() {
    if (typeof api.onVertexSelectChanged === "function") {
      api.onVertexSelectChanged(getVertexSelectState());
    }
  }

  function vsPruneRemoved() {
    const m = editModel;
    if (!m) {
      vs.selected.clear();
      return;
    }
    Array.from(vs.selected).forEach((c) => {
      if (c < 0 || c >= m.clusterCount || vsClusterRemoved(m, c)) vs.selected.delete(c);
    });
  }

  function vsRecomputeSoftWeights() {
    vs.softWeights.clear();
    const m = editModel;
    if (!m || !vs.selected.size) return;
    vs.selected.forEach((c) => {
      if (c >= 0 && c < m.clusterCount && !vsClusterRemoved(m, c)) {
        vs.softWeights.set(c, 1.0);
      }
    });
    const R = vs.softRadius;
    if (!(R > 1e-6)) return;

    const n = m.clusterCount;
    const cc = m.clusterCenters;
    const dist = new Float32Array(n).fill(Infinity);
    const visited = new Uint8Array(n);
    const heapIdx = [];
    const heapDist = [];

    const push = (idx, d) => {
      let i = heapIdx.length;
      heapIdx.push(idx);
      heapDist.push(d);
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (heapDist[p] <= heapDist[i]) break;
        heapIdx[i] = heapIdx[p];
        heapDist[i] = heapDist[p];
        heapIdx[p] = idx;
        heapDist[p] = d;
        i = p;
      }
    };

    const pop = () => {
      const topIdx = heapIdx[0];
      const topD = heapDist[0];
      const lastIdx = heapIdx.pop();
      const lastD = heapDist.pop();
      if (heapIdx.length > 0) {
        heapIdx[0] = lastIdx;
        heapDist[0] = lastD;
        let i = 0;
        const len = heapIdx.length;
        while (true) {
          let best = i;
          const l = i * 2 + 1;
          const r = i * 2 + 2;
          if (l < len && heapDist[l] < heapDist[best]) best = l;
          if (r < len && heapDist[r] < heapDist[best]) best = r;
          if (best === i) break;
          const ti = heapIdx[i];
          const td = heapDist[i];
          heapIdx[i] = heapIdx[best];
          heapDist[i] = heapDist[best];
          heapIdx[best] = ti;
          heapDist[best] = td;
          i = best;
        }
      }
      return [topIdx, topD];
    };

    vs.selected.forEach((c) => {
      if (c >= 0 && c < n && !vsClusterRemoved(m, c)) {
        dist[c] = 0;
        push(c, 0);
      }
    });

    while (heapIdx.length > 0) {
      const [c, d] = pop();
      if (visited[c]) continue;
      visited[c] = 1;
      if (d > R) break;
      const cx = cc[c * 3], cy = cc[c * 3 + 1], cz = cc[c * 3 + 2];
      const adj = m.clusterAdj[c] || [];
      for (let k = 0; k < adj.length; k++) {
        const nb = adj[k];
        if (visited[nb] || vsClusterRemoved(m, nb)) continue;
        const nbb = nb * 3;
        const edgeLen = Math.hypot(cc[nbb] - cx, cc[nbb + 1] - cy, cc[nbb + 2] - cz);
        const nd = d + edgeLen;
        if (nd < dist[nb] && nd <= R) {
          dist[nb] = nd;
          push(nb, nd);
        }
      }
    }

    for (let c = 0; c < n; c++) {
      if (vs.selected.has(c)) continue;
      const d = dist[c];
      if (d > 0 && d < R) {
        const t = 1 - d / R;
        const w = t * t * (3 - 2 * t);
        if (w > 1e-4) vs.softWeights.set(c, w);
      }
    }
  }

  // ---- 3D Overlays ----
  function vsOverlayRoot() {
    if (!currentGroup) return null;
    if (vs.ov && vs.ov.root.parent === currentGroup) return vs.ov;
    vsDisposeOverlays();
    const root = new THREE.Group();
    root.name = "vertex-select-overlay";
    root.userData.vsOverlay = true;
    currentGroup.add(root);

    const ptsGeo = new THREE.BufferGeometry();
    const ptsMat = new THREE.PointsMaterial({
      size: 7,
      sizeAttenuation: false,
      vertexColors: true,
      depthTest: false,
      transparent: true,
      opacity: 0.96,
    });
    const points = new THREE.Points(ptsGeo, ptsMat);
    points.raycast = () => {};
    points.frustumCulled = false;
    points.renderOrder = 1002;
    points.visible = false;
    points.userData.vsOverlay = true;
    root.add(points);

    const triGeo = new THREE.BufferGeometry();
    const triMat = new THREE.MeshBasicMaterial({
      color: 0x6fe0c0,
      transparent: true,
      opacity: 0.2,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const tris = new THREE.Mesh(triGeo, triMat);
    tris.raycast = () => {};
    tris.frustumCulled = false;
    tris.renderOrder = 6;
    tris.visible = false;
    tris.userData.vsOverlay = true;
    root.add(tris);

    vs.ov = { root, points, tris };
    return vs.ov;
  }

  function vsDisposeOverlays() {
    const ov = vs.ov;
    vs.ov = null;
    if (!ov) return;
    if (ov.root.parent) ov.root.parent.remove(ov.root);
    ov.root.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose();
    });
  }

  function vsSyncGizmo() {
    if (typeof ptSetGizmo !== "function") return;
    const m = editModel;
    if (!vertexSelectActive() || !m || !vs.selected.size || !currentGroup) {
      if (!partModeActive()) ptSetGizmo(null, false);
      return;
    }
    if (!vs.drag || !vs.drag.kind.startsWith("ring-")) {
      ptSetGizmo(vsSelectionCenter(m), true);
    } else if (partTool.gizmo) {
      partTool.gizmo.visible = true;
      ptTick();
    }
  }

  function vsRefresh(onlyPositions = false) {
    const m = editModel;
    const on = vertexSelectActive() && !!m;
    if (!on || !vs.selected.size) {
      if (vs.ov) {
        vs.ov.points.visible = false;
        vs.ov.tris.visible = false;
      }
      if (!partModeActive()) vsSyncGizmo();
      return;
    }
    if (!onlyPositions) {
      vsPruneRemoved();
      vsRecomputeSoftWeights();
    }
    if (!vs.selected.size) {
      if (vs.ov) {
        vs.ov.points.visible = false;
        vs.ov.tris.visible = false;
      }
      vsSyncGizmo();
      return;
    }
    const ov = vsOverlayRoot();
    if (!ov) return;

    const cc = m.clusterCenters;
    const count = vs.softWeights.size;
    const pArr = new Float32Array(count * 3);
    const cArr = new Float32Array(count * 3);
    let idx = 0;
    vs.softWeights.forEach((w, c) => {
      const b = c * 3;
      pArr[idx * 3] = cc[b];
      pArr[idx * 3 + 1] = cc[b + 1];
      pArr[idx * 3 + 2] = cc[b + 2];
      if (vs.selected.has(c)) {
        cArr[idx * 3] = 0.435;
        cArr[idx * 3 + 1] = 0.878;
        cArr[idx * 3 + 2] = 0.753;
      } else {
        // Warm amber-to-dim falloff dots for soft selection neighbors
        cArr[idx * 3] = 0.45 + 0.51 * w;
        cArr[idx * 3 + 1] = 0.22 + 0.42 * w;
        cArr[idx * 3 + 2] = 0.04;
      }
      idx++;
    });

    ov.points.geometry.dispose();
    const pg = new THREE.BufferGeometry();
    pg.setAttribute("position", new THREE.BufferAttribute(pArr, 3));
    pg.setAttribute("color", new THREE.BufferAttribute(cArr, 3));
    ov.points.geometry = pg;
    ov.points.visible = count > 0;

    // Subtle triangle highlight for triangles inside the selection
    const mask = m.removedMask;
    const pos = m.worldPositions;
    const triOut = [];
    for (let i = 0; i < m.triData.length; i++) {
      const t = m.triData[i];
      if (mask && mask[t.gv0] && mask[t.gv1] && mask[t.gv2]) continue;
      if (vs.selected.has(t.c0) && vs.selected.has(t.c1) && vs.selected.has(t.c2)) {
        triOut.push(
          pos[t.gv0 * 3], pos[t.gv0 * 3 + 1], pos[t.gv0 * 3 + 2],
          pos[t.gv1 * 3], pos[t.gv1 * 3 + 1], pos[t.gv1 * 3 + 2],
          pos[t.gv2 * 3], pos[t.gv2 * 3 + 1], pos[t.gv2 * 3 + 2]
        );
      }
    }
    ov.tris.geometry.dispose();
    const tg = new THREE.BufferGeometry();
    tg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(triOut), 3));
    ov.tris.geometry = tg;
    ov.tris.visible = triOut.length > 0;

    vsSyncGizmo();
  }

  // ---- 2D SVG Box / Lasso Overlay ----
  function vsEnsureOverlaySvg() {
    const container = document.getElementById("viewport");
    if (!container) return null;
    if (!vs.svg) {
      if (getComputedStyle(container).position === "static") container.style.position = "relative";
      const ns = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(ns, "svg");
      svg.setAttribute("class", "vs-overlay");
      svg.style.position = "absolute";
      svg.style.inset = "0";
      svg.style.width = "100%";
      svg.style.height = "100%";
      svg.style.pointerEvents = "none";
      svg.style.zIndex = "6";

      const rectEl = document.createElementNS(ns, "rect");
      rectEl.setAttribute("fill", "rgba(111, 224, 192, 0.14)");
      rectEl.setAttribute("stroke", "#6fe0c0");
      rectEl.setAttribute("stroke-width", "1.5");
      rectEl.setAttribute("stroke-dasharray", "5 3");
      rectEl.style.display = "none";

      const lassoEl = document.createElementNS(ns, "polygon");
      lassoEl.setAttribute("fill", "rgba(111, 224, 192, 0.14)");
      lassoEl.setAttribute("stroke", "#6fe0c0");
      lassoEl.setAttribute("stroke-width", "1.5");
      lassoEl.setAttribute("stroke-dasharray", "5 3");
      lassoEl.style.display = "none";

      svg.appendChild(rectEl);
      svg.appendChild(lassoEl);
      container.appendChild(svg);
      vs.svg = svg;
      vs.boxEl = rectEl;
      vs.lassoEl = lassoEl;
    }
    return container;
  }

  function vsDrawMarquee(marquee) {
    const container = vsEnsureOverlaySvg();
    if (!container || !vs.boxEl || !vs.lassoEl) return;
    if (!marquee) {
      vs.boxEl.style.display = "none";
      vs.lassoEl.style.display = "none";
      return;
    }
    const r = container.getBoundingClientRect();
    if (marquee.shape === "lasso") {
      vs.boxEl.style.display = "none";
      const ptsStr = marquee.pts.map((p) => `${(p.x - r.left).toFixed(1)},${(p.y - r.top).toFixed(1)}`).join(" ");
      vs.lassoEl.setAttribute("points", ptsStr);
      vs.lassoEl.style.display = "";
    } else {
      vs.lassoEl.style.display = "none";
      const x = Math.min(marquee.x0, marquee.x1) - r.left;
      const y = Math.min(marquee.y0, marquee.y1) - r.top;
      const w = Math.abs(marquee.x1 - marquee.x0);
      const h = Math.abs(marquee.y1 - marquee.y0);
      vs.boxEl.setAttribute("x", String(x));
      vs.boxEl.setAttribute("y", String(y));
      vs.boxEl.setAttribute("width", String(w));
      vs.boxEl.setAttribute("height", String(h));
      vs.boxEl.style.display = "";
    }
  }

  // ---- Screen-space Hit, Point-in-Polygon & Depth Occlusion ----
  function vsPointInPoly(px, py, pts) {
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const xi = pts[i].x, yi = pts[i].y;
      const xj = pts[j].x, yj = pts[j].y;
      const intersect = ((yi > py) !== (yj > py)) && (px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function vsFindMirrorCluster(m, c, tol) {
    if (!m || c < 0 || c >= m.clusterCount) return -1;
    const cc = m.clusterCenters;
    const b = c * 3;
    const tx = 2 * brush.mirrorPlaneX - cc[b];
    const ty = cc[b + 1];
    const tz = cc[b + 2];
    let best = -1;
    let bestD2 = tol * tol;
    for (let k = 0; k < m.clusterCount; k++) {
      if (vsClusterRemoved(m, k)) continue;
      const kb = k * 3;
      const d2 = (cc[kb] - tx) ** 2 + (cc[kb + 1] - ty) ** 2 + (cc[kb + 2] - tz) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = k;
      }
    }
    return best;
  }

  function vsModelRadius(m) {
    if (!m) return 1;
    const box = new THREE.Box3().setFromArray(m.worldPositions);
    return Math.max(0.1, box.getSize(new THREE.Vector3()).length());
  }

  function vsNdcZToViewDepth(ndcZ) {
    if (!camera) return 0;
    if (camera.isOrthographicCamera) {
      return ((ndcZ + 1) * 0.5) * (camera.far - camera.near) + camera.near;
    }
    const near = camera.near;
    const far = camera.far;
    return (2 * near * far) / Math.max(1e-6, far + near - ndcZ * (far - near));
  }

  function vsBuildDepthBuffer(m, sxArr, syArr, ndcZArr, bx0, by0, bx1, by1) {
    const W = 256;
    const H = 256;
    const zBuf = new Float32Array(W * H).fill(Infinity);
    const spanX = Math.max(1, bx1 - bx0);
    const spanY = Math.max(1, by1 - by0);
    const mask = m.removedMask;
    const tris = m.triData;

    for (let ti = 0; ti < tris.length; ti++) {
      const t = tris[ti];
      if (mask && mask[t.gv0] && mask[t.gv1] && mask[t.gv2]) continue;
      const z0 = ndcZArr[t.c0], z1 = ndcZArr[t.c1], z2 = ndcZArr[t.c2];
      if ((z0 < -1 && z1 < -1 && z2 < -1) || (z0 > 1 && z1 > 1 && z2 > 1)) continue;

      const x0 = ((sxArr[t.c0] - bx0) / spanX) * (W - 1);
      const y0 = ((syArr[t.c0] - by0) / spanY) * (H - 1);
      const x1 = ((sxArr[t.c1] - bx0) / spanX) * (W - 1);
      const y1 = ((syArr[t.c1] - by0) / spanY) * (H - 1);
      const x2 = ((sxArr[t.c2] - bx0) / spanX) * (W - 1);
      const y2 = ((syArr[t.c2] - by0) / spanY) * (H - 1);

      const minPx = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
      const maxPx = Math.min(W - 1, Math.ceil(Math.max(x0, x1, x2)));
      const minPy = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
      const maxPy = Math.min(H - 1, Math.ceil(Math.max(y0, y1, y2)));
      if (maxPx < minPx || maxPy < minPy) continue;

      const area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
      if (Math.abs(area) < 1e-4) continue;
      const invArea = 1 / area;

      for (let py = minPy; py <= maxPy; py++) {
        const cy = py + 0.5;
        for (let px = minPx; px <= maxPx; px++) {
          const cx = px + 0.5;
          const w0 = ((x1 - cx) * (y2 - cy) - (y1 - cy) * (x2 - cx)) * invArea;
          const w1 = ((x2 - cx) * (y0 - cy) - (y2 - cy) * (x0 - cx)) * invArea;
          const w2 = 1 - w0 - w1;
          if (w0 < -0.02 || w1 < -0.02 || w2 < -0.02) continue;
          const z = w0 * z0 + w1 * z1 + w2 * z2;
          const pIdx = py * W + px;
          if (z < zBuf[pIdx]) zBuf[pIdx] = z;
        }
      }
    }
    return { zBuf, W, H, bx0, by0, spanX, spanY };
  }

  function vsClusterVisibleInDepth(db, sx, sy, ndcZ, tolMeters) {
    const gx = Math.round(((sx - db.bx0) / db.spanX) * (db.W - 1));
    const gy = Math.round(((sy - db.by0) / db.spanY) * (db.H - 1));
    let minZ = Infinity;
    for (let dy = -1; dy <= 1; dy++) {
      const py = gy + dy;
      if (py < 0 || py >= db.H) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const px = gx + dx;
        if (px < 0 || px >= db.W) continue;
        const v = db.zBuf[py * db.W + px];
        if (v < minZ) minZ = v;
      }
    }
    if (!Number.isFinite(minZ)) return true;
    const cDepth = vsNdcZToViewDepth(ndcZ);
    const bDepth = vsNdcZToViewDepth(minZ);
    return cDepth <= bDepth + tolMeters;
  }

  function vsApplySelectionMatches(matched, addMode, subMode) {
    const m = editModel;
    if (!m) return;
    if (brush.mirrorX && matched.length > 0) {
      const tol = Math.max(0.025, vsModelRadius(m) * 0.02);
      const extras = [];
      for (let i = 0; i < matched.length; i++) {
        const mc = vsFindMirrorCluster(m, matched[i], tol);
        if (mc >= 0) extras.push(mc);
      }
      for (let i = 0; i < extras.length; i++) matched.push(extras[i]);
    }
    if (subMode) {
      for (let i = 0; i < matched.length; i++) vs.selected.delete(matched[i]);
    } else {
      if (!addMode) vs.selected.clear();
      for (let i = 0; i < matched.length; i++) vs.selected.add(matched[i]);
    }
    vsRefresh();
    vsNotify();
  }

  function vsSelectInRegion(marquee) {
    const m = editModel;
    if (!m || !currentGroup || !camera || !renderer) return;
    currentGroup.updateMatrixWorld(true);
    camera.updateMatrixWorld(true);

    const rect = renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    let minX, maxX, minY, maxY;
    if (marquee.shape === "lasso" && marquee.pts.length >= 3) {
      minX = Infinity; minY = Infinity; maxX = -Infinity; maxY = -Infinity;
      for (let i = 0; i < marquee.pts.length; i++) {
        const p = marquee.pts[i];
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
      }
    } else {
      minX = Math.min(marquee.x0, marquee.x1);
      maxX = Math.max(marquee.x0, marquee.x1);
      minY = Math.min(marquee.y0, marquee.y1);
      maxY = Math.max(marquee.y0, marquee.y1);
    }

    const mvp = new THREE.Matrix4()
      .multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
      .multiply(currentGroup.matrixWorld);
    const n = m.clusterCount;
    const cc = m.clusterCenters;
    const sxArr = new Float32Array(n);
    const syArr = new Float32Array(n);
    const ndcZArr = new Float32Array(n);
    const candidates = [];
    const tmp = new THREE.Vector3();

    for (let c = 0; c < n; c++) {
      tmp.set(cc[c * 3], cc[c * 3 + 1], cc[c * 3 + 2]).applyMatrix4(mvp);
      const sx = rect.left + (tmp.x * 0.5 + 0.5) * rect.width;
      const sy = rect.top + (-tmp.y * 0.5 + 0.5) * rect.height;
      sxArr[c] = sx;
      syArr[c] = sy;
      ndcZArr[c] = tmp.z;
      if (tmp.z < -1 || tmp.z > 1) continue;
      if (sx < minX || sx > maxX || sy < minY || sy > maxY) continue;
      if (vsClusterRemoved(m, c)) continue;
      if (marquee.shape === "lasso" && marquee.pts.length >= 3 && !vsPointInPoly(sx, sy, marquee.pts)) continue;
      candidates.push(c);
    }

    let matched = candidates;
    if (!vs.through && candidates.length > 0) {
      const pad = 6;
      const bx0 = Math.max(rect.left, minX - pad);
      const by0 = Math.max(rect.top, minY - pad);
      const bx1 = Math.min(rect.right, maxX + pad);
      const by1 = Math.min(rect.bottom, maxY + pad);
      const db = vsBuildDepthBuffer(m, sxArr, syArr, ndcZArr, bx0, by0, bx1, by1);
      const tol = Math.max(0.015, vsModelRadius(m) * 0.012);
      matched = [];
      for (let i = 0; i < candidates.length; i++) {
        const c = candidates[i];
        if (vsClusterVisibleInDepth(db, sxArr[c], syArr[c], ndcZArr[c], tol)) {
          matched.push(c);
        }
      }
    }

    vsApplySelectionMatches(matched, marquee.shift, marquee.alt);
  }

  function vsClickSelect(clientX, clientY, shift, alt) {
    const m = editModel;
    if (!m || !currentGroup) return;
    const hit = getHitInfo(clientX, clientY);
    if (!hit || !hit.face) {
      if (!shift && !alt && vs.selected.size > 0) {
        clearVertexSelection();
      }
      return;
    }
    const rec = m.meshRecords.find((r) => r.mesh === hit.object);
    if (!rec) return;
    currentGroup.updateMatrixWorld(true);
    const inv = new THREE.Matrix4().copy(currentGroup.matrixWorld).invert();
    const pLocal = hit.point.clone().applyMatrix4(inv);
    const triCorners = [
      m.vertToCluster[rec.vertexOffset + hit.face.a],
      m.vertToCluster[rec.vertexOffset + hit.face.b],
      m.vertToCluster[rec.vertexOffset + hit.face.c],
    ];
    let bestC = -1;
    let bestD2 = Infinity;
    const cc = m.clusterCenters;
    for (let k = 0; k < 3; k++) {
      const c = triCorners[k];
      if (c < 0 || c >= m.clusterCount || vsClusterRemoved(m, c)) continue;
      const b = c * 3;
      const d2 = (cc[b] - pLocal.x) ** 2 + (cc[b + 1] - pLocal.y) ** 2 + (cc[b + 2] - pLocal.z) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestC = c;
      }
    }
    if (bestC < 0) return;
    if (!shift && !alt && vs.selected.size === 1 && vs.selected.has(bestC)) {
      clearVertexSelection();
      return;
    }
    vsApplySelectionMatches([bestC], shift, alt);
  }

  // ---- Shared Gizmo Drag on Selected Vertices ----
  function vsApplyTransformFrom(fromList, centerLocal, dLocal, rotation, scaleVec) {
    const m = editModel;
    if (!m) return;
    const cc = m.clusterCenters;
    const pt = new THREE.Vector3();
    for (let i = 0; i < fromList.length; i++) {
      const [c, w, x, y, z] = fromList[i];
      pt.set(x, y, z);
      if (scaleVec) {
        pt.sub(centerLocal);
        pt.x *= scaleVec.x;
        pt.y *= scaleVec.y;
        pt.z *= scaleVec.z;
        pt.add(centerLocal);
      }
      if (rotation) {
        pt.sub(centerLocal).applyQuaternion(rotation).add(centerLocal);
      }
      if (dLocal) {
        pt.add(dLocal);
      }
      cc[c * 3] = x + (pt.x - x) * w;
      cc[c * 3 + 1] = y + (pt.y - y) * w;
      cc[c * 3 + 2] = z + (pt.z - z) * w;
    }
    writeClustersToWorldPositions(m);
    syncMeshGeometryAndNormals(m, true);
  }

  function vsStartGizmoDrag(e, kind) {
    const m = editModel;
    const g = ptGetOrCreateGizmo();
    if (!m || !g || !currentGroup || !vs.selected.size) return false;
    vsRecomputeSoftWeights();
    currentGroup.updateMatrixWorld(true);
    const centerLocal = vsSelectionCenter(m);
    const centerWorld = centerLocal.clone().applyMatrix4(currentGroup.matrixWorld);
    const camDir = camera.getWorldDirection(new THREE.Vector3());
    const groupQ = currentGroup.getWorldQuaternion(new THREE.Quaternion());
    const dragKind = kind === "centre" ? "free" : kind;
    let plane;
    let axis = null;
    let scaleDir2 = null;
    let scaleOffset = null;

    if (dragKind === "x" || dragKind === "y" || dragKind === "z") {
      const a = PT_AXES.find((q) => q.id === dragKind);
      axis = new THREE.Vector3(...a.dir).applyQuaternion(groupQ).normalize();
      let n = new THREE.Vector3().crossVectors(axis, new THREE.Vector3().crossVectors(camDir, axis));
      if (n.lengthSq() < 1e-8) n = camDir.clone();
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(n.normalize(), centerWorld);
    } else if (dragKind.startsWith("ring-")) {
      const a = PT_AXES.find((q) => q.id === dragKind.slice(5));
      axis = new THREE.Vector3(...a.dir).applyQuaternion(groupQ).normalize();
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(axis, centerWorld);
    } else if (dragKind.startsWith("scale-")) {
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, centerWorld);
      const cs = ptScreen(centerWorld);
      if (dragKind === "scale-all") {
        scaleOffset = { x: e.clientX - cs.x, y: e.clientY - cs.y };
      } else {
        const a = PT_AXES.find((q) => q.id === dragKind.slice(6));
        const hs = ptScreen(new THREE.Vector3(a.dir[0] * 1.3, a.dir[1] * 1.3, a.dir[2] * 1.3).applyMatrix4(g.matrixWorld));
        const dx = hs.x - cs.x;
        const dy = hs.y - cs.y;
        const len = Math.hypot(dx, dy);
        scaleDir2 = len > 4 ? { x: dx / len, y: dy / len, len } : { x: 1, y: 0, len: 48 };
      }
    } else {
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, centerWorld);
    }

    const start = new THREE.Vector3();
    if (!dragKind.startsWith("scale-") && !partsRay(e.clientX, e.clientY).ray.intersectPlane(plane, start)) return false;
    const cc = m.clusterCenters;
    const from = [];
    vs.softWeights.forEach((w, c) => {
      from.push([c, w, cc[c * 3], cc[c * 3 + 1], cc[c * 3 + 2]]);
    });
    vs.drag = {
      id: e.pointerId,
      kind: dragKind,
      plane,
      axis,
      localAxis: dragKind.startsWith("ring-") ? new THREE.Vector3(...PT_AXES.find((a) => a.id === dragKind.slice(5)).dir) : null,
      start,
      startScreen: { x: e.clientX, y: e.clientY },
      scaleDir2,
      scaleOffset,
      centerLocal,
      centerWorld,
      before: new Float32Array(m.worldPositions),
      from,
      changed: false,
    };
    if (controls) controls.enabled = false;
    const container = document.getElementById("viewport");
    if (container) {
      try {
        container.setPointerCapture(e.pointerId);
      } catch (_) {}
    }
    if (renderer && renderer.domElement && renderer.domElement.style) {
      renderer.domElement.style.cursor = "grabbing";
    }
    g.userData.center = centerLocal.clone();
    return true;
  }

  function vsUpdateGizmoDrag(e) {
    const d = vs.drag;
    const m = editModel;
    if (!d || !m) return;
    if (d.kind.startsWith("scale-")) {
      let f = 1;
      if (d.kind === "scale-all") {
        const ox = d.scaleOffset ? d.scaleOffset.x : 0;
        const oy = d.scaleOffset ? d.scaleOffset.y : 0;
        const olen = Math.hypot(ox, oy);
        const dx = e.clientX - d.startScreen.x;
        const dy = e.clientY - d.startScreen.y;
        const proj = olen >= 8 ? (dx * ox + dy * oy) / olen : dx - dy;
        f = 1 + proj / Math.max(56, olen);
      } else if (d.scaleDir2) {
        const proj = (e.clientX - d.startScreen.x) * d.scaleDir2.x + (e.clientY - d.startScreen.y) * d.scaleDir2.y;
        f = 1 + proj / Math.max(48, d.scaleDir2.len);
      }
      f = Math.max(0.05, Math.min(20, f));
      if (e.shiftKey) f = Math.max(0.05, Math.round(f * 20) / 20);
      const sv = new THREE.Vector3(
        d.kind === "scale-all" || d.kind === "scale-x" ? f : 1,
        d.kind === "scale-all" || d.kind === "scale-y" ? f : 1,
        d.kind === "scale-all" || d.kind === "scale-z" ? f : 1
      );
      vsApplyTransformFrom(d.from, d.centerLocal, null, null, sv);
      d.changed = true;
      vsRefresh(true);
      return;
    }

    const hit = new THREE.Vector3();
    if (!partsRay(e.clientX, e.clientY).ray.intersectPlane(d.plane, hit)) return;
    const inv = new THREE.Matrix4().copy(currentGroup.matrixWorld).invert();
    const toLocalDelta = (w) => d.centerWorld.clone().add(w).applyMatrix4(inv).sub(d.centerWorld.clone().applyMatrix4(inv));
    if (d.kind.startsWith("ring-")) {
      const v0 = d.start.clone().sub(d.centerWorld);
      const v1 = hit.clone().sub(d.centerWorld);
      let ang = Math.atan2(new THREE.Vector3().crossVectors(v0, v1).dot(d.axis), v0.dot(v1));
      if (e.shiftKey) ang = Math.round(ang / (Math.PI / 12)) * (Math.PI / 12);
      vsApplyTransformFrom(d.from, d.centerLocal, null, new THREE.Quaternion().setFromAxisAngle(d.localAxis, ang), null);
      d.changed = true;
    } else {
      let w = hit.clone().sub(d.start);
      if (d.axis) w = d.axis.clone().multiplyScalar(w.dot(d.axis));
      vsApplyTransformFrom(d.from, d.centerLocal, toLocalDelta(w), null, null);
      d.changed = true;
    }
    vsRefresh(true);
  }

  function vsEndGizmoDrag() {
    const d = vs.drag;
    vs.drag = null;
    if (controls) controls.enabled = true;
    if (renderer && renderer.domElement && renderer.domElement.style) {
      renderer.domElement.style.cursor = vertexSelectActive() ? "crosshair" : "";
    }
    const container = document.getElementById("viewport");
    if (d && container) {
      try {
        container.releasePointerCapture(d.id);
      } catch (_) {}
    }
    const m = editModel;
    if (d && d.changed && m) {
      refreshTriangleCache(m);
      if (brush.mirrorX) syncMirrorPlaneGuide(true);
      pushUndoEntry(m, { kind: "sculpt", before: d.before, after: new Float32Array(m.worldPositions) });
      vsRefresh();
      vsNotify();
    }
  }

  // ---- Input Listeners on #viewport (capture phase runs before dom listeners in input.js) ----
  function vsAttach() {
    if (vs.bound || !renderer || !renderer.domElement) return;
    const container = vsEnsureOverlaySvg();
    if (!container) return;
    vs.bound = true;
    const dom = renderer.domElement;

    container.addEventListener(
      "pointerdown",
      (e) => {
        if (mirrorAdjust.adjusting || knife.on) return;
        if (!vertexSelectActive() || e.button !== 0 || spaceHeld || !currentGroup || !editModel) return;
        if (e.target !== dom && !(vs.svg && vs.svg.contains(e.target))) return;

        if (vs.selected.size > 0) {
          const h = ptHandleAt(e.clientX, e.clientY);
          if (h) {
            e.stopImmediatePropagation();
            e.preventDefault();
            vsStartGizmoDrag(e, h);
            return;
          }
        }

        e.stopImmediatePropagation();
        e.preventDefault();
        try {
          container.setPointerCapture(e.pointerId);
        } catch (_) {}
        vs.marquee = {
          id: e.pointerId,
          shape: vs.shape,
          x0: e.clientX,
          y0: e.clientY,
          x1: e.clientX,
          y1: e.clientY,
          pts: [{ x: e.clientX, y: e.clientY }],
          shift: !!e.shiftKey,
          alt: !!e.altKey,
        };
        vsDrawMarquee(vs.marquee);
      },
      { capture: true }
    );

    container.addEventListener(
      "pointermove",
      (e) => {
        if (mirrorAdjust.adjusting || knife.on) return;
        if (vs.drag && vs.drag.id === e.pointerId) {
          e.stopImmediatePropagation();
          vsUpdateGizmoDrag(e);
          return;
        }
        if (vs.marquee && vs.marquee.id === e.pointerId) {
          e.stopImmediatePropagation();
          vs.marquee.x1 = e.clientX;
          vs.marquee.y1 = e.clientY;
          if (vs.marquee.shape === "lasso") {
            const pts = vs.marquee.pts;
            const last = pts[pts.length - 1];
            if (!last || Math.hypot(e.clientX - last.x, e.clientY - last.y) >= 3) {
              pts.push({ x: e.clientX, y: e.clientY });
            }
          }
          vsDrawMarquee(vs.marquee);
          return;
        }
        if (!vertexSelectActive() || e.buttons !== 0 || !editModel) return;
        if (e.target !== dom && !(vs.svg && vs.svg.contains(e.target))) return;
        if (brushRing) brushRing.visible = false;
        const h = vs.selected.size > 0 && !spaceHeld ? ptHandleAt(e.clientX, e.clientY) : null;
        ptHighlightHandle(h);
        if (dom.style) dom.style.cursor = spaceHeld ? "" : h ? "grab" : "crosshair";
        e.stopImmediatePropagation();
      },
      { capture: true }
    );

    const endPointer = (e) => {
      if (vs.drag && vs.drag.id === e.pointerId) {
        e.stopImmediatePropagation();
        vsEndGizmoDrag();
        return;
      }
      if (vs.marquee && vs.marquee.id === e.pointerId) {
        e.stopImmediatePropagation();
        const mq = vs.marquee;
        vs.marquee = null;
        vsDrawMarquee(null);
        try {
          container.releasePointerCapture(e.pointerId);
        } catch (_) {}
        if (Math.hypot(mq.x1 - mq.x0, mq.y1 - mq.y0) < 4 && mq.pts.length < 4) {
          vsClickSelect(e.clientX, e.clientY, mq.shift, mq.alt);
        } else {
          vsSelectInRegion(mq);
        }
      }
    };

    container.addEventListener("pointerup", endPointer, { capture: true });
    container.addEventListener("pointercancel", endPointer, { capture: true });
  }

  // ---- Public API ----
  function setVertexSelectOptions(opts = {}) {
    if (!opts || typeof opts !== "object") return getVertexSelectState();
    if (opts.shape === "box" || opts.shape === "lasso") vs.shape = opts.shape;
    if (opts.through !== undefined) vs.through = !!opts.through;
    if (opts.softRadius !== undefined && Number.isFinite(Number(opts.softRadius))) {
      vs.softRadius = Math.max(0, Math.min(2.0, Number(opts.softRadius)));
    }
    vsRefresh();
    vsNotify();
    return getVertexSelectState();
  }

  function growVertexSelection(steps = 1) {
    const m = editModel;
    if (!m || !vs.selected.size) return getVertexSelectState();
    const s = Math.trunc(Number(steps) || 0);
    if (s === 0) return getVertexSelectState();
    const tol = Math.max(0.025, vsModelRadius(m) * 0.02);

    if (s > 0) {
      for (let step = 0; step < s; step++) {
        const add = [];
        vs.selected.forEach((c) => {
          const adj = m.clusterAdj[c] || [];
          for (let k = 0; k < adj.length; k++) {
            const nb = adj[k];
            if (!vs.selected.has(nb) && !vsClusterRemoved(m, nb)) add.push(nb);
          }
        });
        for (let i = 0; i < add.length; i++) {
          vs.selected.add(add[i]);
          if (brush.mirrorX) {
            const mc = vsFindMirrorCluster(m, add[i], tol);
            if (mc >= 0) vs.selected.add(mc);
          }
        }
      }
    } else {
      for (let step = 0; step < -s; step++) {
        const drop = [];
        vs.selected.forEach((c) => {
          const adj = m.clusterAdj[c] || [];
          for (let k = 0; k < adj.length; k++) {
            if (!vs.selected.has(adj[k])) {
              drop.push(c);
              break;
            }
          }
        });
        for (let i = 0; i < drop.length; i++) vs.selected.delete(drop[i]);
      }
    }

    vsRefresh();
    vsNotify();
    return getVertexSelectState();
  }

  function invertVertexSelection() {
    const m = editModel;
    if (!m) return getVertexSelectState();
    const next = new Set();
    for (let c = 0; c < m.clusterCount; c++) {
      if (!vs.selected.has(c) && !vsClusterRemoved(m, c)) next.add(c);
    }
    vs.selected = next;
    vsRefresh();
    vsNotify();
    return getVertexSelectState();
  }

  function clearVertexSelection() {
    const had = vs.selected.size > 0;
    vs.selected.clear();
    vs.softWeights.clear();
    vsRefresh();
    if (had) vsNotify();
    return getVertexSelectState();
  }

  function deleteSelectedVertices() {
    const m = editModel;
    if (!m || !vs.selected.size) return false;
    const mask = ptRemovedMask(m);
    const before = new Uint8Array(mask);

    let fullTris = 0;
    for (let i = 0; i < m.triData.length; i++) {
      const t = m.triData[i];
      if (mask[t.gv0] && mask[t.gv1] && mask[t.gv2]) continue;
      if (vs.selected.has(t.c0) && vs.selected.has(t.c1) && vs.selected.has(t.c2)) fullTris++;
    }

    let markedAny = false;
    if (fullTris > 0) {
      vs.selected.forEach((c) => {
        if (c < 0 || c >= m.clusterCount) return;
        const members = m.clusterMembersList[c];
        for (let k = 0; k < members.length; k++) {
          if (!mask[members[k]]) markedAny = true;
          mask[members[k]] = 1;
        }
      });
    } else {
      // Fallback for single-vertex / 1-edge selections: mark triangles touching the selection.
      for (let i = 0; i < m.triData.length; i++) {
        const t = m.triData[i];
        if (mask[t.gv0] && mask[t.gv1] && mask[t.gv2]) continue;
        if (vs.selected.has(t.c0) || vs.selected.has(t.c1) || vs.selected.has(t.c2)) {
          [t.c0, t.c1, t.c2].forEach((c) => {
            const members = m.clusterMembersList[c];
            for (let k = 0; k < members.length; k++) {
              if (!mask[members[k]]) markedAny = true;
              mask[members[k]] = 1;
            }
          });
        }
      }
    }

    if (!markedAny) return false;
    vs.selected.clear();
    vs.softWeights.clear();
    ptSyncHidden();
    pushUndoEntry(m, { kind: "remove", before, after: new Uint8Array(mask) });
    ptRefresh();
    ptNotify();
    vsRefresh();
    vsNotify();
    return true;
  }

  function pushSelectedAlongNormals(deltaMeters) {
    const m = editModel;
    const d = Number(deltaMeters);
    if (!m || !vs.selected.size || !Number.isFinite(d) || Math.abs(d) < 1e-7) return false;
    vsRecomputeSoftWeights();
    if (!vs.softWeights.size) return false;

    const before = new Float32Array(m.worldPositions);
    const cc = m.clusterCenters;
    const cn = m.clusterNormals;
    vs.softWeights.forEach((w, c) => {
      const b = c * 3;
      const amt = d * w;
      cc[b] += cn[b] * amt;
      cc[b + 1] += cn[b + 1] * amt;
      cc[b + 2] += cn[b + 2] * amt;
    });
    writeClustersToWorldPositions(m);
    syncMeshGeometryAndNormals(m, true);
    refreshTriangleCache(m);
    if (brush.mirrorX) syncMirrorPlaneGuide(true);
    pushUndoEntry(m, { kind: "sculpt", before, after: new Float32Array(m.worldPositions) });
    vsRefresh();
    vsNotify();
    return true;
  }

  function nudgeSelectedVertices(move, turnDeg, scaleVec) {
    const m = editModel;
    if (!m || !vs.selected.size) return false;
    vsRecomputeSoftWeights();
    if (!vs.softWeights.size) return false;

    const mvArr = Array.isArray(move) ? move.map((v) => Number(v) || 0) : [0, 0, 0];
    const mv = mvArr.some((v) => Math.abs(v) > 1e-7) ? new THREE.Vector3(mvArr[0], mvArr[1], mvArr[2]) : null;
    const angles = Array.isArray(turnDeg) ? turnDeg.map((v) => THREE.MathUtils.degToRad(Number(v) || 0)) : [0, 0, 0];
    const rot = angles.some((v) => Math.abs(v) > 1e-7) ? new THREE.Quaternion().setFromEuler(new THREE.Euler(...angles, "XYZ")) : null;

    let sv = null;
    if (Array.isArray(scaleVec)) {
      sv = new THREE.Vector3(
        Number.isFinite(Number(scaleVec[0])) ? Number(scaleVec[0]) : 1,
        Number.isFinite(Number(scaleVec[1])) ? Number(scaleVec[1]) : 1,
        Number.isFinite(Number(scaleVec[2])) ? Number(scaleVec[2]) : 1
      );
    } else if (scaleVec !== undefined && Number.isFinite(Number(scaleVec))) {
      const s = Number(scaleVec);
      sv = new THREE.Vector3(s, s, s);
    }
    if (sv && Math.abs(sv.x - 1) <= 1e-6 && Math.abs(sv.y - 1) <= 1e-6 && Math.abs(sv.z - 1) <= 1e-6) {
      sv = null;
    }
    if (!mv && !rot && !sv) return false;

    const before = new Float32Array(m.worldPositions);
    const centerLocal = vsSelectionCenter(m);
    const cc = m.clusterCenters;
    const from = [];
    vs.softWeights.forEach((w, c) => {
      from.push([c, w, cc[c * 3], cc[c * 3 + 1], cc[c * 3 + 2]]);
    });
    vsApplyTransformFrom(from, centerLocal, mv, rot, sv);
    refreshTriangleCache(m);
    if (brush.mirrorX) syncMirrorPlaneGuide(true);
    pushUndoEntry(m, { kind: "sculpt", before, after: new Float32Array(m.worldPositions) });
    vsRefresh();
    vsNotify();
    return true;
  }

  function vsModeChanged() {
    vsAttach();
    if (!vertexSelectActive()) {
      if (vs.drag) vsEndGizmoDrag();
      vs.marquee = null;
      vsDrawMarquee(null);
      if (renderer && renderer.domElement && renderer.domElement.style && !partModeActive() && !knife.on) {
        renderer.domElement.style.cursor = "";
      }
    } else if (brushRing) {
      brushRing.visible = false;
    }
    vsRefresh();
    vsNotify();
  }

  function vsAfterLoad() {
    vs.drag = null;
    vs.marquee = null;
    vsDrawMarquee(null);
    vs.selected.clear();
    vs.softWeights.clear();
    vsDisposeOverlays();
    vsAttach();
    vsRefresh();
    vsNotify();
  }

  function vsDispose() {
    vs.drag = null;
    vs.marquee = null;
    vsDrawMarquee(null);
    vs.selected.clear();
    vs.softWeights.clear();
    vsDisposeOverlays();
    if (!partModeActive() && typeof ptSetGizmo === "function") ptSetGizmo(null, false);
  }

  function vsTick() {
    if (vertexSelectActive() && vs.selected.size > 0 && partTool.gizmo && partTool.gizmo.visible) {
      ptTick();
    }
  }

  return {
    vertexSelectActive,
    setVertexSelectOptions,
    getVertexSelectState,
    getVertexSelectMask,
    growVertexSelection,
    invertVertexSelection,
    clearVertexSelection,
    deleteSelectedVertices,
    pushSelectedAlongNormals,
    nudgeSelectedVertices,
    vsModeChanged,
    vsAfterLoad,
    vsDispose,
    vsRefresh,
    vsSyncGizmo,
    vsTick,
  };
})(LiteViewer);
// ==== /CODE-SPLIT ====
