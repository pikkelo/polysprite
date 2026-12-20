  /* ==== GRAB-PART: Grab › Part. One part concept for every model ====
   * A part is a loose piece of the mesh. On a prop whose parts were found (Parts & Motion), the found
   * parts group the pieces (by the bone each vertex follows in the rigged preview) and carry names and
   * roles; anywhere else every loose piece is a part ("Part 1" is the biggest).
   * In Grab's Part mode: click a part to select it (click it again, click empty space or Esc clears it);
   * the others dim a little. The selected part has a gizmo: X / Y / Z arrows move it along an axis, the
   * centre square moves it in the view plane, the colored rings turn it about X / Y / Z. Dragging the part
   * itself moves it too. Every drag is one "sculpt" step in the one history (pending until Apply).
   * Delete hides the part's triangles as a "remove" step (pending: a red dashed ghost until Apply; the
   * engine then drops those triangles, see /mesh/save-edits removed_b64). */
  const partTool = {
    engineParts: [],
    sets: [],
    byId: new Map(),
    clusterPart: null,
    setsFor: null,
    setsKey: "",
    sel: null,
    hover: null,
    ov: null, // { root, sel, selEdges, dim, hover, ghost, ghostEdges }
    gizmo: null,
    handle: null, // hovered gizmo handle
    drag: null,
    down: null,
    bound: false,
    shownFor: "",
  };
  const PT_SEL = 0x6fe0c0;
  const PT_DEL = 0xff6b6b;
  const PT_AXES = [
    { id: "x", dir: [1, 0, 0], color: 0xe5484d },
    { id: "y", dir: [0, 1, 0], color: 0x9bd66f },
    { id: "z", dir: [0, 0, 1], color: 0x3e8bff },
  ];

  function partModeActive() {
    return brush.tool === "sculpt_grab" && brush.grabMode === "part";
  }

  function ptNotify() {
    if (typeof LiteViewer.onPartToolChanged === "function") LiteViewer.onPartToolChanged(getPartToolState());
  }

  function ptRemovedMask(m) {
    if (!m) return null;
    if (!m.removedMask || m.removedMask.length !== m.totalVerts) m.removedMask = new Uint8Array(m.totalVerts);
    return m.removedMask;
  }

  // ---- part sets ----
  function ptBuildSets(force) {
    const m = editModel;
    const key = JSON.stringify(partTool.engineParts.map((p) => [p.id, p.name, p.role, (p.bones || []).join(",")]));
    if (!force && partTool.setsFor === m && partTool.setsKey === key) return partTool.sets;
    partTool.setsFor = m;
    partTool.setsKey = key;
    partTool.sets = [];
    partTool.byId = new Map();
    partTool.clusterPart = null;
    if (!m) return partTool.sets;
    ensureMeshPieces(m);
    const cp = new Int32Array(m.clusterCount).fill(-1);
    let sets = [];
    const eng = partTool.engineParts;
    if (eng.length) {
      const boneToPart = new Map();
      eng.forEach((p, i) => (p.bones || []).forEach((b) => boneToPart.set(b, i)));
      let mapped = 0;
      for (const rec of m.meshRecords) {
        const mesh = rec.mesh;
        if (!mesh.isSkinnedMesh || !mesh.skeleton || !mesh.geometry.attributes.skinIndex) continue;
        const dom = partsDominantBones(mesh);
        for (let i = 0; i < rec.vertexCount; i++) {
          const c = m.vertToCluster[rec.vertexOffset + i];
          if (cp[c] >= 0) continue;
          const b = mesh.skeleton.bones[dom[i]];
          const pi = b ? boneToPart.get(b.name) : undefined;
          if (pi !== undefined) {
            cp[c] = pi;
            mapped++;
          }
        }
      }
      if (mapped) {
        sets = eng.map((p) => ({ id: p.id, name: p.name, role: p.role || "none", clusters: [], tris: [] }));
        // a cluster no bone claims goes with its loose piece
        const pieceSet = new Map();
        for (let c = 0; c < m.clusterCount; c++) if (cp[c] >= 0 && !pieceSet.has(m.pieceOf[c])) pieceSet.set(m.pieceOf[c], cp[c]);
        for (let c = 0; c < m.clusterCount; c++) if (cp[c] < 0) cp[c] = pieceSet.has(m.pieceOf[c]) ? pieceSet.get(m.pieceOf[c]) : 0;
      } else cp.fill(-1);
    }
    if (!sets.length) {
      const order = m.pieceClusters.map((cl, i) => [i, cl.length]).sort((a, b) => b[1] - a[1]);
      const idx = new Map(order.map(([pi], k) => [pi, k]));
      sets = order.map(([pi]) => ({ id: `piece:${pi}`, name: "", role: null, clusters: [], tris: [] }));
      for (let c = 0; c < m.clusterCount; c++) cp[c] = idx.get(m.pieceOf[c]);
    }
    for (let i = 0; i < m.triData.length; i++) {
      const s = cp[m.triData[i].c0];
      if (s >= 0) sets[s].tris.push(i);
    }
    for (let c = 0; c < m.clusterCount; c++) if (cp[c] >= 0) sets[cp[c]].clusters.push(c);
    // vertices left without triangles (a deleted part's, after Apply) are no part
    const keep = sets.map((s) => s.tris.length > 0);
    const remap = new Int32Array(sets.length).fill(-1);
    const out = [];
    sets.forEach((s, i) => {
      if (keep[i]) {
        remap[i] = out.length;
        out.push(s);
      }
    });
    for (let c = 0; c < m.clusterCount; c++) cp[c] = cp[c] >= 0 ? remap[cp[c]] : -1;
    let n = 0;
    out.forEach((s) => {
      if (!s.name) s.name = `Part ${++n}`;
    });
    partTool.sets = out;
    partTool.clusterPart = cp;
    partTool.byId = new Map(out.map((s) => [s.id, s]));
    if (partTool.sel && !partTool.byId.has(partTool.sel)) partTool.sel = null;
    if (partTool.hover && !partTool.byId.has(partTool.hover)) partTool.hover = null;
    return out;
  }

  function ptSetRemoved(set) {
    const mask = editModel && editModel.removedMask;
    if (!mask || !set) return false;
    const t = editModel.triData[set.tris[0]];
    return !!(t && mask[t.gv0] && mask[t.gv1] && mask[t.gv2]);
  }

  function ptCenter(set) {
    const m = editModel;
    const v = new THREE.Vector3();
    if (!m || !set || !set.clusters.length) return v;
    const cc = m.clusterCenters;
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    for (const c of set.clusters) {
      for (let k = 0; k < 3; k++) {
        const x = cc[c * 3 + k];
        if (x < lo[k]) lo[k] = x;
        if (x > hi[k]) hi[k] = x;
      }
    }
    return v.set((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2); // middle of its box
  }

  function ptPartAtHit(hit) {
    const m = editModel;
    if (!m || !hit || !hit.face || !partTool.clusterPart) return null;
    const rec = m.meshRecords.find((r) => r.mesh === hit.object);
    if (!rec) return null;
    const s = partTool.clusterPart[m.vertToCluster[rec.vertexOffset + hit.face.a]];
    return s >= 0 && partTool.sets[s] ? partTool.sets[s].id : null;
  }

  // ---- hidden (pending delete) triangles ----
  function ptSyncHidden() {
    const m = editModel;
    if (!m) return;
    const mask = m.removedMask;
    for (const rec of m.meshRecords) {
      const g = rec.mesh.geometry;
      if (!rec.fullIndex) {
        if (!mask || !mask.some((x) => x)) continue;
        rec.fullIndex = g.index ? g.index.array.slice() : Uint32Array.from({ length: rec.vertexCount }, (_, i) => i);
      }
      const full = rec.fullIndex;
      const off = rec.vertexOffset;
      const out = [];
      for (let t = 0; t + 2 < full.length; t += 3) {
        const a = full[t];
        const b = full[t + 1];
        const c = full[t + 2];
        if (mask && mask[off + a] && mask[off + b] && mask[off + c]) continue;
        out.push(a, b, c);
      }
      const Arr = rec.vertexCount > 65535 ? Uint32Array : Uint16Array;
      g.setIndex(new THREE.BufferAttribute(new Arr(out), 1));
    }
  }

  function ptApplyRemoved(snap) {
    const m = editModel;
    if (!m) return;
    const mask = ptRemovedMask(m);
    if (snap && snap.length === mask.length) mask.set(snap);
    else mask.fill(0);
    ptSyncHidden();
    if (partTool.sel && ptSetRemoved(partTool.byId.get(partTool.sel))) partTool.drag = null;
    ptRefresh();
    ptNotify(); // the list and the options row show it back (or gone)
  }

  // ---- overlays ----
  function ptOverlayRoot() {
    if (!currentGroup) return null;
    if (partTool.ov && partTool.ov.root.parent === currentGroup) return partTool.ov;
    ptDisposeOverlays();
    const root = new THREE.Group();
    root.name = "part-tool";
    currentGroup.add(root);
    const fill = (color, opacity, depthTest) =>
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, depthTest, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
    const mk = (mat, order) => {
      const o = new THREE.Mesh(new THREE.BufferGeometry(), mat);
      o.raycast = () => {};
      o.frustumCulled = false;
      o.renderOrder = order;
      o.visible = false;
      root.add(o);
      return o;
    };
    const lines = (color, order) => {
      const l = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({ color, dashSize: 1, gapSize: 1, depthTest: false, transparent: true }));
      l.raycast = () => {};
      l.frustumCulled = false;
      l.renderOrder = order;
      l.visible = false;
      root.add(l);
      return l;
    };
    partTool.ov = {
      root,
      dim: mk(fill(0x0b0809, 0.32, true), 4),
      hover: mk(fill(PT_SEL, 0.16, true), 5),
      sel: mk(fill(PT_SEL, 0.22, true), 5),
      selEdges: lines(PT_SEL, 7),
      // the selected part's outline: its surface pushed out a little, back faces only (an inverted hull)
      selHull: mk(new THREE.MeshBasicMaterial({ color: PT_SEL, side: THREE.BackSide, depthWrite: false }), 3),
      ghost: mk(fill(0x241216, 0.36, true), 5), // a pending delete: dimmed dark ghost with crisp red dashed edges
      ghostEdges: lines(PT_DEL, 7),
    };
    return partTool.ov;
  }

  function ptDisposeOverlays() {
    const ov = partTool.ov;
    partTool.ov = null;
    if (!ov) return;
    if (ov.root.parent) ov.root.parent.remove(ov.root);
    ov.root.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose();
    });
  }

  function ptFillGeometry(obj, triIdx, filter) {
    const m = editModel;
    const pos = m.worldPositions;
    const out = [];
    for (const i of triIdx) {
      const t = m.triData[i];
      if (filter && !filter(t)) continue;
      out.push(pos[t.gv0 * 3], pos[t.gv0 * 3 + 1], pos[t.gv0 * 3 + 2], pos[t.gv1 * 3], pos[t.gv1 * 3 + 1], pos[t.gv1 * 3 + 2], pos[t.gv2 * 3], pos[t.gv2 * 3 + 1], pos[t.gv2 * 3 + 2]);
    }
    obj.geometry.dispose();
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(out), 3));
    obj.geometry = g;
    obj.visible = out.length > 0;
    return g;
  }

  // The part's surface pushed out along its smoothed normals (welded corners share one normal), drawn
  // back faces only: a solid rim round the part that the part itself hides from the front
  function ptHullGeometry(obj, triIdx, filter, offset) {
    const m = editModel;
    const pos = m.worldPositions;
    const nrm = new Map();
    const P = (v) => new THREE.Vector3(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]);
    const tris = [];
    const e1 = new THREE.Vector3();
    const e2 = new THREE.Vector3();
    for (const i of triIdx) {
      const t = m.triData[i];
      if (filter && !filter(t)) continue;
      tris.push(t);
      const a = P(t.gv0);
      e1.subVectors(P(t.gv1), a);
      e2.subVectors(P(t.gv2), a);
      const fn = e1.clone().cross(e2); // length = 2 x area: area-weighted
      [t.c0, t.c1, t.c2].forEach((c) => {
        const n = nrm.get(c);
        if (n) n.add(fn);
        else nrm.set(c, fn.clone());
      });
    }
    nrm.forEach((n) => n.normalize());
    const out = new Float32Array(tris.length * 9);
    let k = 0;
    tris.forEach((t) => {
      [
        [t.gv0, t.c0],
        [t.gv1, t.c1],
        [t.gv2, t.c2],
      ].forEach(([v, c]) => {
        const n = nrm.get(c);
        out[k++] = pos[v * 3] + n.x * offset;
        out[k++] = pos[v * 3 + 1] + n.y * offset;
        out[k++] = pos[v * 3 + 2] + n.z * offset;
      });
    });
    obj.geometry.dispose();
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(out, 3));
    obj.geometry = g;
    obj.visible = tris.length > 0;
  }

  function ptEdges(lineObj, fillGeo, dash, angle = 28) {
    lineObj.geometry.dispose();
    lineObj.geometry = fillGeo && fillGeo.attributes.position.count ? new THREE.EdgesGeometry(fillGeo, angle) : new THREE.BufferGeometry();
    lineObj.visible = !!(fillGeo && fillGeo.attributes.position.count);
    if (lineObj.visible) {
      lineObj.computeLineDistances();
      lineObj.material.dashSize = dash;
      lineObj.material.gapSize = dash * 0.8;
    }
  }

  function ptModelSize() {
    const m = editModel;
    if (!m) return 1;
    const b = new THREE.Box3().setFromArray(m.worldPositions);
    return b.getSize(new THREE.Vector3()).length() || 1;
  }

  // Redraw the selection, dim, hover and pending-delete ghosts (positions from the edit model)
  function ptRefresh(onlySel) {
    const m = editModel;
    const on = partModeActive() && !partsView.touched.size && !!m;
    const mask = m && m.removedMask;
    const anyRemoved = !!(mask && mask.some((x) => x));
    if (!on && !anyRemoved) {
      if (partTool.ov) Object.values(partTool.ov).forEach((o) => o !== partTool.ov.root && (o.visible = false));
      ptSyncGizmo();
      return;
    }
    ptBuildSets();
    const ov = ptOverlayRoot();
    if (!ov) return;
    const dash = ptModelSize() * 0.012;
    const sel = on ? partTool.byId.get(partTool.sel) : null;
    const removedTri = (t) => !!(mask && mask[t.gv0] && mask[t.gv1] && mask[t.gv2]);
    const shown = (t) => !removedTri(t);
    ov.selEdges.visible = false;
    if (sel) {
      ptFillGeometry(ov.sel, sel.tris, shown);
      ptHullGeometry(ov.selHull, sel.tris, shown, ptModelSize() * 0.006);
    } else {
      ov.sel.visible = false;
      ov.selHull.visible = false;
    }
    if (onlySel) return ptSyncGizmo();
    if (sel) {
      const others = [];
      partTool.sets.forEach((s) => s !== sel && others.push(...s.tris));
      ptFillGeometry(ov.dim, others, shown);
    } else ov.dim.visible = false;
    const hov = on && partTool.hover && partTool.hover !== partTool.sel ? partTool.byId.get(partTool.hover) : null;
    if (hov) ptFillGeometry(ov.hover, hov.tris, shown);
    else ov.hover.visible = false;
    if (anyRemoved) {
      const all = [];
      for (let i = 0; i < m.triData.length; i++) if (removedTri(m.triData[i])) all.push(i);
      const g = ptFillGeometry(ov.ghost, all);
      ptEdges(ov.ghostEdges, g, dash, 25);
      ov.ghostEdges.material.color.setHex(PT_DEL);
    } else {
      ov.ghost.visible = false;
      ov.ghostEdges.visible = false;
    }
    ptSyncGizmo();
  }

  // ---- gizmo ----
  function ptDisposeGizmo() {
    const g = partTool.gizmo;
    partTool.gizmo = null;
    if (!g) return;
    if (g.parent) g.parent.remove(g);
    g.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose();
    });
  }

  function ptBuildGizmo() {
    const g = new THREE.Group();
    g.name = "part-gizmo";
    const mat = (color) => new THREE.MeshBasicMaterial({ color, depthTest: false, depthWrite: false, transparent: true });
    PT_AXES.forEach((a) => {
      const arm = new THREE.Group();
      arm.name = `axis-${a.id}`;
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.8, 8), mat(a.color));
      shaft.position.y = 0.5;
      const head = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.24, 12), mat(a.color));
      head.position.y = 1.0;
      arm.add(shaft, head);
      arm.userData.baseColor = a.color;
      if (a.id === "x") arm.rotation.z = -Math.PI / 2;
      if (a.id === "z") arm.rotation.x = Math.PI / 2;
      g.add(arm);
    });
    PT_AXES.forEach((a) => {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.72, 0.028, 6, 64), mat(a.color));
      if (a.id === "x") ring.rotation.y = Math.PI / 2;
      if (a.id === "y") ring.rotation.x = Math.PI / 2;
      ring.name = `ring-${a.id}`;
      ring.userData.baseColor = a.color;
      g.add(ring);
    });
    PT_AXES.forEach((a) => {
      const sGrp = new THREE.Group();
      sGrp.name = `scale-${a.id}`;
      const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.16, 6), mat(a.color));
      stem.position.y = 1.18;
      const cube = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.13, 0.13), mat(a.color));
      cube.position.y = 1.3;
      sGrp.add(stem, cube);
      sGrp.userData.baseColor = a.color;
      if (a.id === "x") sGrp.rotation.z = -Math.PI / 2;
      if (a.id === "z") sGrp.rotation.x = Math.PI / 2;
      g.add(sGrp);
    });
    const scaleAll = new THREE.Mesh(new THREE.TorusGeometry(0.28, 0.022, 6, 32), mat(0xfbbf24));
    scaleAll.name = "scale-all";
    scaleAll.userData.baseColor = 0xfbbf24;
    g.add(scaleAll);
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.16, 0.16), mat(0xf6ead8));
    box.name = "centre";
    box.userData.baseColor = 0xf6ead8;
    g.add(box);
    g.traverse((o) => (o.renderOrder = 1003));
    g.raycast = () => {};
    return g;
  }

  function ptGetOrCreateGizmo() {
    if (!partTool.gizmo && scene) {
      partTool.gizmo = ptBuildGizmo();
      partTool.gizmo.visible = false;
      scene.add(partTool.gizmo);
    }
    return partTool.gizmo;
  }

  function ptSetGizmo(centerLocal, visible) {
    if (!visible || !centerLocal || !currentGroup) {
      if (partTool.gizmo) partTool.gizmo.visible = false;
      return;
    }
    const g = ptGetOrCreateGizmo();
    if (!g) return;
    g.userData.center = centerLocal.clone();
    g.visible = true;
    ptTick();
  }

  function ptGizmoScale(worldPos) {
    if (!camera) return 0.1;
    const dist = camera.position.distanceTo(worldPos);
    return cameraViewHeight(dist) * 0.1;
  }

  function ptSyncGizmo() {
    if (!partModeActive() && typeof vertexSelectActive === "function" && vertexSelectActive()) {
      if (typeof vsSyncGizmo === "function") vsSyncGizmo();
      return;
    }
    const set = partModeActive() && !partsView.touched.size ? partTool.byId.get(partTool.sel) : null;
    if (!set || !currentGroup || ptSetRemoved(set)) {
      if (partTool.gizmo) partTool.gizmo.visible = false;
      return;
    }
    const g = ptGetOrCreateGizmo();
    if (!g) return;
    if (!partTool.drag || !partTool.drag.kind.startsWith("ring-")) g.userData.center = ptCenter(set);
    g.visible = true;
    ptTick();
  }

  // per frame: the gizmo stays one size on screen and follows the model's turn
  function ptTick() {
    const g = partTool.gizmo;
    if (!g || !g.visible || !currentGroup) return;
    currentGroup.updateMatrixWorld(true);
    const wp = (g.userData.center || new THREE.Vector3()).clone().applyMatrix4(currentGroup.matrixWorld);
    g.position.copy(wp);
    g.quaternion.copy(currentGroup.getWorldQuaternion(new THREE.Quaternion()));
    g.scale.setScalar(ptGizmoScale(wp));
    const scaleAll = g.getObjectByName("scale-all");
    if (scaleAll && camera) {
      scaleAll.quaternion.copy(g.quaternion).invert().multiply(camera.quaternion);
    }
    g.updateMatrixWorld(true);
    const view = camera.isOrthographicCamera ? camera.getWorldDirection(new THREE.Vector3()).negate() : camera.position.clone().sub(wp).normalize();
    PT_AXES.forEach((a) => {
      const normal = new THREE.Vector3(...a.dir).applyQuaternion(g.quaternion);
      // Edge-on rings collapse to a line and cannot define a stable drag plane.
      g.getObjectByName(`ring-${a.id}`).visible = Math.abs(normal.dot(view)) > 0.15;
    });
  }

  function ptRingPoint(axis, angle) {
    const c = Math.cos(angle) * 0.72;
    const s = Math.sin(angle) * 0.72;
    return axis === "x" ? new THREE.Vector3(0, c, s) : axis === "y" ? new THREE.Vector3(c, 0, s) : new THREE.Vector3(c, s, 0);
  }

  function ptScreen(world) {
    const rect = renderer.domElement.getBoundingClientRect();
    const v = world.clone().project(camera);
    return { x: rect.left + (v.x * 0.5 + 0.5) * rect.width, y: rect.top + (-v.y * 0.5 + 0.5) * rect.height, z: v.z };
  }

  function ptSegDist(px, py, a, b) {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const l2 = dx * dx + dy * dy || 1;
    const t = Math.max(0, Math.min(1, ((px - a.x) * dx + (py - a.y) * dy) / l2));
    return Math.hypot(px - (a.x + t * dx), py - (a.y + t * dy));
  }

  // Which gizmo handle is under the cursor: "centre", "scale-all", "scale-x/y/z", "x/y/z", "ring-x/y/z" or null
  function ptHandleAt(x, y) {
    const g = partTool.gizmo;
    if (!g || !g.visible || !camera || !renderer) return null;
    ptTick();
    const toW = (lx, ly, lz) => new THREE.Vector3(lx, ly, lz).applyMatrix4(g.matrixWorld);
    const c = ptScreen(toW(0, 0, 0));
    if (Math.hypot(x - c.x, y - c.y) <= 10) return "centre";
    let best = null;
    let bestD = 10;
    PT_AXES.forEach((a) => {
      const sc = ptScreen(toW(a.dir[0] * 1.3, a.dir[1] * 1.3, a.dir[2] * 1.3));
      const d = Math.hypot(x - sc.x, y - sc.y);
      if (d < bestD) {
        bestD = d;
        best = `scale-${a.id}`;
      }
    });
    if (best) return best;
    const scaleAll = g.getObjectByName("scale-all");
    if (scaleAll && scaleAll.visible) {
      let minRingD = 7;
      let prev = null;
      for (let i = 0; i <= 32; i++) {
        const ang = (i / 32) * Math.PI * 2;
        const lp = new THREE.Vector3(Math.cos(ang) * 0.28, Math.sin(ang) * 0.28, 0).applyMatrix4(scaleAll.matrixWorld);
        const p = ptScreen(lp);
        const d = prev ? ptSegDist(x, y, prev, p) : Infinity;
        if (d < minRingD) {
          minRingD = d;
          best = "scale-all";
        }
        prev = p;
      }
      if (best) return best;
    }
    bestD = 9;
    PT_AXES.forEach((a) => {
      const d = ptSegDist(x, y, ptScreen(toW(a.dir[0] * 0.18, a.dir[1] * 0.18, a.dir[2] * 0.18)), ptScreen(toW(a.dir[0] * 1.12, a.dir[1] * 1.12, a.dir[2] * 1.12)));
      if (d < bestD) {
        bestD = d;
        best = a.id;
      }
    });
    if (best) return best;
    bestD = 8;
    PT_AXES.forEach((a) => {
      if (!g.getObjectByName(`ring-${a.id}`).visible) return;
      let prev = null;
      for (let i = 0; i <= 64; i++) {
        const p = ptScreen(ptRingPoint(a.id, i / 64 * Math.PI * 2).applyMatrix4(g.matrixWorld));
        const d = prev ? ptSegDist(x, y, prev, p) : Infinity;
        if (d < bestD) {
          bestD = d;
          best = `ring-${a.id}`;
        }
        prev = p;
      }
    });
    return best;
  }

  function ptHighlightHandle(h) {
    if (partTool.handle === h) return;
    partTool.handle = h;
    const g = partTool.gizmo;
    if (!g) return;
    g.children.forEach((o) => {
      const id = o.name.startsWith("axis-") ? o.name.slice(5) : o.name;
      const hot = id === h;
      o.traverse((n) => n.material && n.material.color.setHex(hot ? 0xffffff : o.userData.baseColor));
    });
  }

  // ---- drags ----
  function ptStartDrag(e, kind, set, hitWorld) {
    const m = editModel;
    const g = partTool.gizmo;
    currentGroup.updateMatrixWorld(true);
    const centerLocal = ptCenter(set);
    const centerWorld = centerLocal.clone().applyMatrix4(currentGroup.matrixWorld);
    const camDir = camera.getWorldDirection(new THREE.Vector3());
    const groupQ = currentGroup.getWorldQuaternion(new THREE.Quaternion());
    let plane;
    let axis = null;
    let scaleDir2 = null;
    let scaleOffset = null;
    if (kind === "x" || kind === "y" || kind === "z") {
      const a = PT_AXES.find((q) => q.id === kind);
      axis = new THREE.Vector3(...a.dir).applyQuaternion(groupQ).normalize();
      let n = new THREE.Vector3().crossVectors(axis, new THREE.Vector3().crossVectors(camDir, axis));
      if (n.lengthSq() < 1e-8) n = camDir.clone();
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(n.normalize(), centerWorld);
    } else if (kind.startsWith("ring-")) {
      const a = PT_AXES.find((q) => q.id === kind.slice(5));
      axis = new THREE.Vector3(...a.dir).applyQuaternion(groupQ).normalize();
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(axis, centerWorld);
    } else if (kind.startsWith("scale-")) {
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, centerWorld);
      const cs = ptScreen(centerWorld);
      if (kind === "scale-all") {
        scaleOffset = { x: e.clientX - cs.x, y: e.clientY - cs.y };
      } else {
        const a = PT_AXES.find((q) => q.id === kind.slice(6));
        const hs = g ? ptScreen(new THREE.Vector3(a.dir[0] * 1.3, a.dir[1] * 1.3, a.dir[2] * 1.3).applyMatrix4(g.matrixWorld)) : cs;
        const dx = hs.x - cs.x;
        const dy = hs.y - cs.y;
        const len = Math.hypot(dx, dy);
        scaleDir2 = len > 4 ? { x: dx / len, y: dy / len, len } : { x: 1, y: 0, len: 48 };
      }
    } else {
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, hitWorld || centerWorld);
    }
    const start = new THREE.Vector3();
    if (!kind.startsWith("scale-") && !partsRay(e.clientX, e.clientY).ray.intersectPlane(plane, start)) return false;
    const cc = m.clusterCenters;
    partTool.drag = {
      id: e.pointerId,
      kind,
      set,
      plane,
      axis,
      localAxis: kind.startsWith("ring-") ? new THREE.Vector3(...PT_AXES.find((a) => a.id === kind.slice(5)).dir) : null,
      start,
      startScreen: { x: e.clientX, y: e.clientY },
      scaleDir2,
      scaleOffset,
      centerLocal,
      centerWorld,
      before: new Float32Array(m.worldPositions),
      from: set.clusters.map((c) => [c, cc[c * 3], cc[c * 3 + 1], cc[c * 3 + 2]]),
      changed: false,
      label: "",
    };
    if (controls) controls.enabled = false;
    try {
      renderer.domElement.setPointerCapture(e.pointerId);
    } catch (_) {}
    renderer.domElement.style.cursor = "grabbing";
    if (g && kind !== "free") g.userData.center = centerLocal.clone();
    return true;
  }

  function ptMoveClusters(dLocal, rotation, scaleVec) {
    const d = partTool.drag;
    const m = editModel;
    const cc = m.clusterCenters;
    const point = new THREE.Vector3();
    for (const [c, x, y, z] of d.from) {
      if (scaleVec) {
        point.set(x, y, z).sub(d.centerLocal);
        point.x *= scaleVec.x;
        point.y *= scaleVec.y;
        point.z *= scaleVec.z;
        point.add(d.centerLocal);
        cc[c * 3] = point.x;
        cc[c * 3 + 1] = point.y;
        cc[c * 3 + 2] = point.z;
      } else if (rotation) {
        point.set(x, y, z).sub(d.centerLocal).applyQuaternion(rotation).add(d.centerLocal);
        cc[c * 3] = point.x;
        cc[c * 3 + 1] = point.y;
        cc[c * 3 + 2] = point.z;
      } else {
        cc[c * 3] = x + dLocal.x;
        cc[c * 3 + 1] = y + dLocal.y;
        cc[c * 3 + 2] = z + dLocal.z;
      }
    }
    writeClustersToWorldPositions(m);
    syncMeshGeometryAndNormals(m, true);
    d.changed = true;
  }

  function ptUpdateDrag(e) {
    const d = partTool.drag;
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
      ptMoveClusters(null, null, sv);
      d.label = `${Math.round(f * 100)}%`;
      ptRefresh(true);
      ptNotify();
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
      ptMoveClusters(null, new THREE.Quaternion().setFromAxisAngle(d.localAxis, ang));
      d.label = `${Math.round(THREE.MathUtils.radToDeg(ang))}°`;
    } else {
      let w = hit.clone().sub(d.start);
      if (d.axis) w = d.axis.clone().multiplyScalar(w.dot(d.axis));
      const dl = toLocalDelta(w);
      ptMoveClusters(dl, null);
      d.label = `${(w.length() * 100).toFixed(w.length() < 0.1 ? 1 : 0)} cm`;
    }
    ptRefresh(true);
    ptNotify();
  }

  function ptEndDrag() {
    const d = partTool.drag;
    partTool.drag = null;
    if (controls) controls.enabled = true;
    if (renderer) renderer.domElement.style.cursor = "";
    if (!d) return;
    try {
      renderer.domElement.releasePointerCapture(d.id);
    } catch (_) {}
    const m = editModel;
    if (d.changed && m) {
      refreshTriangleCache(m);
      pushUndoEntry(m, { kind: "sculpt", before: d.before, after: new Float32Array(m.worldPositions) });
    }
    ptRefresh();
    ptNotify();
  }

  // ---- input ----
  function ptAttach() {
    if (partTool.bound || !renderer || !renderer.domElement) return;
    partTool.bound = true;
    const dom = renderer.domElement;
    dom.addEventListener(
      "pointerdown",
      (e) => {
        if (mirrorAdjust.adjusting) return;
        if (!partModeActive() || e.button !== 0 || spaceHeld || !currentGroup || !editModel || partTool.drag) return;
        if (partsKnobAt(e.clientX, e.clientY)) return; // the pivot dot (a role that moves) drags itself
        ptBuildSets();
        const h = ptHandleAt(e.clientX, e.clientY);
        const sel = partTool.byId.get(partTool.sel);
        if (h && sel) {
          e.stopImmediatePropagation();
          e.preventDefault();
          ptStartDrag(e, h === "centre" ? "free" : h, sel, null);
          // the centre box sits on the part: a click there (no drag) is a click on the part
          partTool.centreDown = h === "centre" ? { id: e.pointerId, x: e.clientX, y: e.clientY } : null;
          return;
        }
        const hit = getHitInfo(e.clientX, e.clientY);
        const id = ptPartAtHit(hit);
        if (id) {
          e.stopImmediatePropagation(); // a press on a part never turns the view
          e.preventDefault();
          partTool.down = { id: e.pointerId, x: e.clientX, y: e.clientY, part: id, hit: hit.point.clone(), ev: e };
          return;
        }
        partTool.down = { id: e.pointerId, x: e.clientX, y: e.clientY, part: null };
      },
      { capture: true }
    );
    dom.addEventListener(
      "pointermove",
      (e) => {
        if (mirrorAdjust.adjusting) return;
        if (partTool.drag && partTool.drag.id === e.pointerId) {
          e.stopImmediatePropagation();
          const cd = partTool.centreDown;
          if (cd && cd.id === e.pointerId && Math.hypot(e.clientX - cd.x, e.clientY - cd.y) < 5) return; // still a click
          ptUpdateDrag(e);
          return;
        }
        const dn = partTool.down;
        if (dn && dn.id === e.pointerId && dn.part && Math.hypot(e.clientX - dn.x, e.clientY - dn.y) > 4) {
          e.stopImmediatePropagation();
          partTool.down = null;
          const set = partTool.byId.get(dn.part);
          if (!set || ptSetRemoved(set)) return;
          if (partTool.sel !== dn.part) selectToolPart(dn.part, true);
          if (ptStartDrag(dn.ev, "free", set, dn.hit)) ptUpdateDrag(e);
          return;
        }
        if (!partModeActive() || e.buttons !== 0 || !editModel) return;
        const h = ptHandleAt(e.clientX, e.clientY);
        ptHighlightHandle(h);
        const id = h ? null : ptPartAtHit(getHitInfo(e.clientX, e.clientY));
        dom.style.cursor = h ? "grab" : id ? "pointer" : "";
        if (id !== partTool.hover) {
          partTool.hover = id;
          ptRefresh();
          ptNotify();
        }
      },
      { capture: true }
    );
    const up = (e) => {
      if (partTool.drag && partTool.drag.id === e.pointerId) {
        e.stopImmediatePropagation();
        const cd = partTool.centreDown;
        partTool.centreDown = null;
        const click = !!(cd && cd.id === e.pointerId && !partTool.drag.changed);
        ptEndDrag();
        if (click) selectToolPart(null, true); // click the selected part again: let go
        return;
      }
      const dn = partTool.down;
      partTool.down = null;
      if (!dn || dn.id !== e.pointerId || !partModeActive()) return;
      if (Math.hypot(e.clientX - dn.x, e.clientY - dn.y) >= 5) return; // an orbit drag
      // click a part: select it (again: let go); click empty space: let go
      selectToolPart(dn.part && dn.part !== partTool.sel ? dn.part : null, true);
    };
    dom.addEventListener("pointerup", up, { capture: true });
    dom.addEventListener("pointercancel", up, { capture: true });
    dom.addEventListener("pointerleave", () => {
      if (partTool.drag) return;
      ptHighlightHandle(null);
      if (partTool.hover) {
        partTool.hover = null;
        ptRefresh();
        ptNotify();
      }
    });
  }

  // ---- API ----
  // parts: the found parts of a prop ([{id, name, role, bones}]), or [] for loose pieces
  function setPartToolParts(parts) {
    partTool.engineParts = Array.isArray(parts) ? parts.filter((p) => p && p.id) : [];
    ptBuildSets();
    ptRefresh();
    return getPartToolState().parts;
  }

  function selectToolPart(id, fromView) {
    ptBuildSets();
    const next = id && partTool.byId.has(id) ? id : null;
    partTool.sel = next;
    ptRefresh();
    if (fromView && typeof LiteViewer.onPartToolSelect === "function") LiteViewer.onPartToolSelect(next);
    ptNotify();
    return next;
  }

  // Delete: the part's triangles go (pending: one "remove" step)
  function deleteToolPart(id) {
    const m = editModel;
    ptBuildSets();
    const set = partTool.byId.get(id || partTool.sel);
    if (!m || !set || ptSetRemoved(set)) return false;
    const mask = ptRemovedMask(m);
    const before = new Uint8Array(mask);
    for (const c of set.clusters) for (const v of m.clusterMembersList[c]) mask[v] = 1;
    ptSyncHidden();
    pushUndoEntry(m, { kind: "remove", before, after: new Uint8Array(mask) });
    ptRefresh();
    ptNotify();
    return true;
  }

  // Restore: bring a pending-deleted part back (one "remove" step in the undo stack)
  function restoreToolPart(id) {
    const m = editModel;
    ptBuildSets();
    const set = partTool.byId.get(id || partTool.sel);
    if (!m || !set || !ptSetRemoved(set)) return false;
    const mask = ptRemovedMask(m);
    const before = new Uint8Array(mask);
    for (const c of set.clusters) for (const v of m.clusterMembersList[c]) mask[v] = 0;
    ptSyncHidden();
    pushUndoEntry(m, { kind: "remove", before, after: new Uint8Array(mask) });
    ptRefresh();
    ptNotify();
    return true;
  }

  // More › numbers: move (metres), turn (XYZ degrees, model axes), and optional scale ([sx,sy,sz] or s) as one step
  function nudgeToolPart(id, move, turnDeg, scaleVec) {
    const m = editModel;
    ptBuildSets();
    const set = partTool.byId.get(id || partTool.sel);
    if (!m || !set || ptSetRemoved(set)) return false;
    const cc = m.clusterCenters;
    partTool.drag = {
      id: -1, kind: "nudge", set, centerLocal: ptCenter(set), before: new Float32Array(m.worldPositions),
      from: set.clusters.map((c) => [c, cc[c * 3], cc[c * 3 + 1], cc[c * 3 + 2]]), changed: false,
    };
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
    if (sv && (Math.abs(sv.x - 1) > 1e-6 || Math.abs(sv.y - 1) > 1e-6 || Math.abs(sv.z - 1) > 1e-6)) {
      ptMoveClusters(null, null, sv);
      partTool.drag.from = set.clusters.map((c) => [c, cc[c * 3], cc[c * 3 + 1], cc[c * 3 + 2]]);
    }
    const angles = Array.isArray(turnDeg) ? turnDeg.map((v) => THREE.MathUtils.degToRad(Number(v) || 0)) : [0, 0, 0];
    if (angles.some((v) => v)) {
      ptMoveClusters(null, new THREE.Quaternion().setFromEuler(new THREE.Euler(...angles, "XYZ")));
      partTool.drag.from = set.clusters.map((c) => [c, cc[c * 3], cc[c * 3 + 1], cc[c * 3 + 2]]);
    }
    const mv = Array.isArray(move) ? move.map((v) => Number(v) || 0) : [0, 0, 0];
    if (mv.some((v) => v)) ptMoveClusters(new THREE.Vector3(mv[0], mv[1], mv[2]), null);
    const d = partTool.drag;
    partTool.drag = null;
    if (!d.changed) return false;
    refreshTriangleCache(m);
    pushUndoEntry(m, { kind: "sculpt", before: d.before, after: new Float32Array(m.worldPositions) });
    ptRefresh();
    ptNotify();
    return true;
  }

  function ptBasePositions(m) {
    if (!m) return null;
    if (m.sculptBasePositions && m.sculptBasePositions.length === m.worldPositions.length) {
      return m.sculptBasePositions;
    }
    return m.initialWorldPositions || null;
  }

  function ptSetMoved(m, set) {
    const base = ptBasePositions(m);
    if (!m || !set || !base) return false;
    const pos = m.worldPositions;
    for (const c of set.clusters) {
      const members = m.clusterMembersList[c];
      if (!members || !members.length) continue;
      const b = members[0] * 3;
      const dx = pos[b] - base[b];
      const dy = pos[b + 1] - base[b + 1];
      const dz = pos[b + 2] - base[b + 2];
      if (dx * dx + dy * dy + dz * dz > 1e-8) return true;
    }
    return false;
  }

  // Load saved pre-sculpt GLB-local vertex positions so Reset works even after Apply.
  function setSculptBasePositions(rawFloat32) {
    const m = editModel;
    if (!m) return false;
    if (!rawFloat32 || rawFloat32.length !== m.totalVerts * 3) {
      m.sculptBasePositions = null;
      ptNotify();
      return false;
    }
    const out = new Float32Array(m.totalVerts * 3);
    const tmp = new THREE.Vector3();
    for (const rec of m.meshRecords) {
      for (let i = 0; i < rec.vertexCount; i++) {
        const gv = (rec.vertexOffset + i) * 3;
        tmp.set(rawFloat32[gv], rawFloat32[gv + 1], rawFloat32[gv + 2]).applyMatrix4(rec.matWorld);
        out[gv] = tmp.x;
        out[gv + 1] = tmp.y;
        out[gv + 2] = tmp.z;
      }
    }
    m.sculptBasePositions = out;
    if (knife.on && typeof syncKnifeBasePose === "function") syncKnifeBasePose(true);
    ptNotify();
    return true;
  }

  // Reset a single part's movement, rotation and scale back to its original pre-edit position (one undoable step).
  function resetToolPartTransform(id) {
    const m = editModel;
    ptBuildSets();
    const set = partTool.byId.get(id || partTool.sel);
    const base = ptBasePositions(m);
    if (!m || !set || !base || ptSetRemoved(set) || !ptSetMoved(m, set)) return false;
    const before = new Float32Array(m.worldPositions);
    const pos = m.worldPositions;
    const cc = m.clusterCenters;
    for (const c of set.clusters) {
      const members = m.clusterMembersList[c];
      let sx = 0, sy = 0, sz = 0;
      for (let k = 0; k < members.length; k++) {
        const dst = members[k] * 3;
        const bx = base[dst], by = base[dst + 1], bz = base[dst + 2];
        pos[dst] = bx;
        pos[dst + 1] = by;
        pos[dst + 2] = bz;
        sx += bx; sy += by; sz += bz;
      }
      if (members.length > 0) {
        const inv = 1 / members.length;
        cc[c * 3] = sx * inv;
        cc[c * 3 + 1] = sy * inv;
        cc[c * 3 + 2] = sz * inv;
      }
    }
    syncMeshGeometryAndNormals(m, true);
    refreshTriangleCache(m);
    pushUndoEntry(m, { kind: "sculpt", before, after: new Float32Array(m.worldPositions) });
    ptRefresh();
    ptNotify();
    return true;
  }

  function getPartToolState() {
    const sets = editModel ? ptBuildSets() : [];
    const sel = partTool.byId.get(partTool.sel);
    let gizmo = null;
    if (partTool.gizmo && partTool.gizmo.visible && camera && renderer) {
      ptTick();
      const g = partTool.gizmo;
      const rect = renderer.domElement.getBoundingClientRect();
      const s = (lx, ly, lz) => {
        const p = ptScreen(new THREE.Vector3(lx, ly, lz).applyMatrix4(g.matrixWorld));
        return { x: p.x - rect.left, y: p.y - rect.top };
      };
      gizmo = {
        centre: s(0, 0, 0),
        x: s(0.85, 0, 0),
        y: s(0, 0.85, 0),
        z: s(0, 0, 0.85),
        scaleX: s(1.3, 0, 0),
        scaleY: s(0, 1.3, 0),
        scaleZ: s(0, 0, 1.3),
        scaleAll: s(0.28, 0, 0),
      };
    }
    let selScreen = null;
    if (sel && camera && renderer && currentGroup) {
      const rect = renderer.domElement.getBoundingClientRect();
      const p = ptScreen(ptCenter(sel).applyMatrix4(currentGroup.matrixWorld));
      selScreen = { x: p.x - rect.left, y: p.y - rect.top };
    }
    return {
      on: partModeActive(),
      parts: sets.map((s) => ({ id: s.id, name: s.name, role: s.role, removed: ptSetRemoved(s), tris: s.tris.length })),
      found: partTool.engineParts.length > 0 && sets.length > 0 && !String(sets[0].id).startsWith("piece:"),
      sel: partTool.sel,
      selCenter: sel ? ptCenter(sel).toArray() : null,
      selScreen,
      selMoved: !!(sel && !ptSetRemoved(sel) && ptSetMoved(editModel, sel)),
      hover: partTool.hover,
      gizmo,
      dragging: partTool.drag ? partTool.drag.kind : null,
      dragLabel: partTool.drag ? partTool.drag.label : "",
    };
  }

  // screen point (canvas px) of a part's middle, for tests and the hover name
  function partToolScreenOf(id) {
    const set = partTool.byId.get(id);
    if (!set || !camera || !renderer || !currentGroup) return null;
    const rect = renderer.domElement.getBoundingClientRect();
    const p = ptScreen(ptCenter(set).applyMatrix4(currentGroup.matrixWorld));
    return { x: p.x - rect.left, y: p.y - rect.top };
  }

  function ptAfterLoad() {
    knife.showingBasePose = false;
    partTool.drag = null;
    partTool.down = null;
    partTool.setsFor = null;
    ptDisposeOverlays();
    ptAttach();
    ptRefresh();
    if (knife.on && typeof syncKnifeBasePose === "function") syncKnifeBasePose(true);
  }

  function ptDispose() {
    partTool.drag = null;
    partTool.down = null;
    partTool.setsFor = null;
    partTool.sets = [];
    partTool.byId = new Map();
    ptDisposeOverlays();
    ptDisposeGizmo();
  }

  // Grab's mode or the tool changed
  function ptModeChanged() {
    ptAttach();
    if (!partModeActive()) {
      if (partTool.drag) ptEndDrag();
      partTool.hover = null;
      ptHighlightHandle(null);
    }
    ptRefresh();
  }
  /* ==== /GRAB-PART ==== */
