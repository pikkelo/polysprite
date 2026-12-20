  // --- Knife Cut tool ---------------------------------------------------------
  // Left-drag draws a 2D line; the plane swept by the camera rays along that line
  // (bounded by the stroke ends and by depth around the surface hits) is sent to the
  // backend, which removes a thin slab of high-poly faces there and caps the holes.

  function isBoxCut(d) {
    return !!(d && d.kind === "box");
  }

  function isCylCut(d) {
    return !!(d && d.kind === "cylinder");
  }

  function isCsgCut(d) {
    return isBoxCut(d) || isCylCut(d);
  }

  function knifeCutStyle(d, selected, isApplied) {
    if (!isCsgCut(d)) {
      if (isApplied) {
        const on = d && d.enabled !== false;
        return { color: selected ? 0xffe066 : 0xf59e0b, opacity: selected ? 0.45 : on ? 0.22 : 0.07 };
      }
      return { color: selected ? 0xff8a98 : 0xff3d55, opacity: selected ? 0.5 : 0.3 };
    }
    const carve = d.mode === "carve";
    if (isApplied) {
      const on = d.enabled !== false;
      const color = selected ? (carve ? 0xff9494 : 0x9ef0d8) : carve ? 0xf97316 : 0x38bdf8;
      return { color, opacity: selected ? 0.34 : on ? 0.2 : 0.06 };
    }
    return {
      color: selected ? (carve ? 0xff9494 : 0x9ef0d8) : carve ? 0xff5a5a : 0x6fe0c0,
      opacity: selected ? 0.34 : 0.22,
    };
  }

  function ensureKnifeOverlay() {
    const container = document.getElementById("viewport");
    if (!container) return null;
    if (!knife.svg) {
      if (getComputedStyle(container).position === "static") container.style.position = "relative";
      const ns = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(ns, "svg");
      svg.setAttribute("class", "knife-overlay");
      const line = document.createElementNS(ns, "line");
      line.setAttribute("stroke", "#ff4d5e");
      line.setAttribute("stroke-width", "2");
      line.setAttribute("stroke-dasharray", "6 4");
      line.style.display = "none";
      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("stroke-width", "2");
      rect.setAttribute("stroke-dasharray", "6 4");
      rect.style.display = "none";
      const circle = document.createElementNS(ns, "circle");
      circle.setAttribute("stroke-width", "2");
      circle.setAttribute("stroke-dasharray", "6 4");
      circle.style.display = "none";
      svg.append(line, rect, circle);
      container.appendChild(svg);
      knife.svg = svg;
      knife.line = line;
      knife.svgRect = rect;
      knife.svgCircle = circle;
    }
    return container;
  }

  function drawKnifeLine(s) {
    const container = ensureKnifeOverlay();
    if (!container || !knife.line) return;
    knife.line.style.display = "none";
    if (knife.svgRect) knife.svgRect.style.display = "none";
    if (knife.svgCircle) knife.svgCircle.style.display = "none";
    if (!s) return;
    const r = container.getBoundingClientRect();
    const x0 = s.x0 - r.left;
    const y0 = s.y0 - r.top;
    const x1 = s.x1 - r.left;
    const y1 = s.y1 - r.top;
    if (knife.shape === "box" && knife.svgRect) {
      const col = knife.op === "carve" ? "#ff6b6b" : "#6fe0c0";
      const fill = knife.op === "carve" ? "rgba(255,107,107,0.14)" : "rgba(111,224,192,0.14)";
      knife.svgRect.setAttribute("x", String(Math.min(x0, x1)));
      knife.svgRect.setAttribute("y", String(Math.min(y0, y1)));
      knife.svgRect.setAttribute("width", String(Math.max(1, Math.abs(x1 - x0))));
      knife.svgRect.setAttribute("height", String(Math.max(1, Math.abs(y1 - y0))));
      knife.svgRect.setAttribute("stroke", col);
      knife.svgRect.setAttribute("fill", fill);
      knife.svgRect.style.display = "";
      return;
    }
    if (knife.shape === "cylinder" && knife.svgCircle) {
      const col = knife.op === "carve" ? "#ff6b6b" : "#6fe0c0";
      const fill = knife.op === "carve" ? "rgba(255,107,107,0.14)" : "rgba(111,224,192,0.14)";
      knife.svgCircle.setAttribute("cx", String(x0));
      knife.svgCircle.setAttribute("cy", String(y0));
      knife.svgCircle.setAttribute("r", String(Math.max(1, Math.hypot(x1 - x0, y1 - y0))));
      knife.svgCircle.setAttribute("stroke", col);
      knife.svgCircle.setAttribute("fill", fill);
      knife.svgCircle.style.display = "";
      return;
    }
    knife.line.setAttribute("x1", String(x0));
    knife.line.setAttribute("y1", String(y0));
    knife.line.setAttribute("x2", String(x1));
    knife.line.setAttribute("y2", String(y1));
    knife.line.style.display = "";
  }

  function ensureKnifeGroup() {
    if (!knife.group && scene) {
      knife.group = new THREE.Group();
      knife.group.matrixAutoUpdate = false;
      scene.add(knife.group);
    }
    if (knife.group && currentGroup) {
      currentGroup.updateMatrixWorld(true);
      knife.group.matrix.copy(currentGroup.matrixWorld);
      knife.group.matrixWorldNeedsUpdate = true;
    }
    return knife.group;
  }

  function notifyKnifeChanged() {
    syncKnifeGroupVisible();
    if (typeof LiteViewer.onKnifeChanged === "function") LiteViewer.onKnifeChanged(knife.cuts.length);
  }

  function clearKnifeCuts() {
    knife.cuts.forEach((c) => {
      if (c.mesh && knife.group) {
        knife.group.remove(c.mesh);
        disposeObject3D(c.mesh, originalMaterials);
      }
    });
    knife.cuts = [];
    knife.stroke = null;
    drawKnifeLine(null);
    if (knife.selKind === "pending") clearKnifeSelection();
    notifyKnifeChanged();
  }

  function undoKnifeCut() {
    const c = knife.cuts.pop();
    if (c && c.mesh && knife.group) {
      knife.group.remove(c.mesh);
      disposeObject3D(c.mesh, originalMaterials);
    }
    if (knife.selKind === "pending" && knife.selIdx >= knife.cuts.length) {
      if (knife.cuts.length) selectPendingKnifeCut(knife.cuts.length - 1);
      else clearKnifeSelection();
    }
    notifyKnifeChanged();
  }

  function deleteSelectedKnifeCut() {
    if (knife.selKind !== "pending") return false;
    const idx = knife.selIdx;
    const c = knife.cuts[idx];
    if (!c) return false;
    if (c.mesh && knife.group) {
      knife.group.remove(c.mesh);
      disposeObject3D(c.mesh, originalMaterials);
    }
    knife.cuts.splice(idx, 1);
    clearKnifeSelection();
    notifyKnifeChanged();
    return true;
  }

  // Camera + screen rect a knife pick / drag works in: the main viewport by default, or the
  // side-view inset ({ camera, rect } from knifeInsetView()).
  function knifeView(view) {
    return view || { camera, rect: renderer.domElement.getBoundingClientRect() };
  }

  function screenToLocalRay(clientX, clientY, invGroup, view) {
    const v = knifeView(view);
    const rect = v.rect;
    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, v.camera);
    return raycaster.ray.direction.clone().transformDirection(invGroup).normalize();
  }

  function screenToLocalRayFull(clientX, clientY, invGroup, view) {
    const v = knifeView(view);
    const rect = v.rect;
    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, v.camera);
    return {
      origin: raycaster.ray.origin.clone().applyMatrix4(invGroup),
      dir: raycaster.ray.direction.clone().transformDirection(invGroup).normalize(),
    };
  }

  // Pack any 3D rectangle (center M, orthonormal width u & depth v, half-sizes halfW/halfL)
  // into the stored {eye, r0, r1, dmin, dmax} fan format with a distant virtual eye so it is
  // practically a true rectangle while keeping ||r0 x r1|| well above knife3d's 1e-6 threshold.
  function knifeFromRect(M, u, v, halfW, halfL) {
    const MIN_H = 0.0025;
    const w = Math.max(MIN_H, halfW);
    const l = Math.max(MIN_H, halfL);
    let D = Math.max(l * 4, w * 40);
    D = Math.min(D, w * 300);
    D = Math.max(D, l * 1.25);
    const eye = M.clone().addScaledVector(v, -D);
    const r0 = v.clone().multiplyScalar(D).addScaledVector(u, -w).normalize();
    const r1 = v.clone().multiplyScalar(D).addScaledVector(u, w).normalize();
    const cosT = Math.max(0.1, r0.dot(v));
    return {
      eye: eye.toArray(),
      r0: r0.toArray(),
      r1: r1.toArray(),
      dmin: (D - l) / cosT,
      dmax: (D + l) / cosT,
    };
  }

  // Extract a clean orthonormal rectangle frame from any stored cut (fan or rectangle).
  function knifeToRect(data) {
    const cs = knifeCorners(data);
    const M = cs.reduce((a, c) => a.add(c), new THREE.Vector3()).multiplyScalar(0.25);
    const uVec = cs[1].clone().sub(cs[0]).add(cs[2].clone().sub(cs[3]));
    if (uVec.lengthSq() < 1e-12) return null;
    const u = uVec.normalize();
    const nearMid = cs[0].clone().add(cs[1]).multiplyScalar(0.5);
    const farMid = cs[2].clone().add(cs[3]).multiplyScalar(0.5);
    const vRaw = farMid.sub(nearMid);
    const vOrth = vRaw.clone().addScaledVector(u, -vRaw.dot(u));
    if (vOrth.lengthSq() < 1e-12) return null;
    const v = vOrth.normalize();
    const n = u.clone().cross(v).normalize();
    const halfW = (cs[1].distanceTo(cs[0]) + cs[2].distanceTo(cs[3])) * 0.25;
    const halfL = Math.max(0.0025, vRaw.dot(v) * 0.5);
    return { M, u, v, n, halfW: Math.max(0.0025, halfW), halfL, corners: cs };
  }

  // Snap the camera look direction to the nearest world axis for world-aligned Box / Cylinder cuts.
  function cutWorldFrame(invGroup) {
    const camDir = camera.getWorldDirection(new THREE.Vector3()).transformDirection(invGroup).normalize();
    const ax = Math.abs(camDir.x);
    const ay = Math.abs(camDir.y);
    const az = Math.abs(camDir.z);
    let u, v, w;
    if (ax >= ay && ax >= az) {
      w = new THREE.Vector3(1, 0, 0);
      u = new THREE.Vector3(0, 0, 1);
      v = new THREE.Vector3(0, 1, 0);
    } else if (ay >= ax && ay >= az) {
      w = new THREE.Vector3(0, 1, 0);
      u = new THREE.Vector3(1, 0, 0);
      v = new THREE.Vector3(0, 0, 1);
    } else {
      w = new THREE.Vector3(0, 0, 1);
      u = new THREE.Vector3(1, 0, 0);
      v = new THREE.Vector3(0, 1, 0);
    }
    const inwardSign = camDir.dot(w) >= 0 ? 1 : -1;
    return { u, v, w, inwardSign, camDir };
  }

  function finishCsgStroke(s, invGroup) {
    const shape = knife.shape;
    // Find a surface anchor point on the mesh inside the drag
    const probes = shape === "cylinder"
      ? [[s.x0, s.y0], [(s.x0 + s.x1) * 0.5, (s.y0 + s.y1) * 0.5], [s.x1, s.y1]]
      : [
          [(s.x0 + s.x1) * 0.5, (s.y0 + s.y1) * 0.5],
          [s.x0, s.y0],
          [s.x1, s.y1],
          [s.x0, s.y1],
          [s.x1, s.y0],
        ];
    let hit = null;
    for (const [px, py] of probes) {
      hit = getHitInfo(px, py);
      if (hit) break;
    }
    if (!hit) return null;
    const hitLocal = hit.point.clone().applyMatrix4(invGroup);
    const { u, v, w, inwardSign } = cutWorldFrame(invGroup);
    const dragPlane = new THREE.Plane().setFromNormalAndCoplanarPoint(w, hitLocal);
    const r0 = screenToLocalRayFull(s.x0, s.y0, invGroup);
    const r1 = screenToLocalRayFull(s.x1, s.y1, invGroup);
    const p0 = new THREE.Ray(r0.origin, r0.dir).intersectPlane(dragPlane, new THREE.Vector3());
    const p1 = new THREE.Ray(r1.origin, r1.dir).intersectPlane(dragPlane, new THREE.Vector3());
    if (!p0 || !p1) return null;

    const depth = Math.max(0.04, knife.depth);
    const frontLead = 0.025;
    const halfW = (depth + frontLead) * 0.5;
    const wShift = inwardSign * (depth - frontLead) * 0.5;

    if (shape === "box") {
      const u0 = p0.dot(u), u1 = p1.dot(u);
      const v0 = p0.dot(v), v1 = p1.dot(v);
      const halfU = Math.max(0.015, Math.abs(u1 - u0) * 0.5);
      const halfV = Math.max(0.015, Math.abs(v1 - v0) * 0.5);
      const center = new THREE.Vector3()
        .addScaledVector(u, (u0 + u1) * 0.5)
        .addScaledVector(v, (v0 + v1) * 0.5)
        .addScaledVector(w, hitLocal.dot(w) + wShift);
      // Map (halfU, halfV, halfW) cleanly onto world [X, Y, Z]
      const half = [
        Math.abs(u.x) * halfU + Math.abs(v.x) * halfV + Math.abs(w.x) * halfW,
        Math.abs(u.y) * halfU + Math.abs(v.y) * halfV + Math.abs(w.y) * halfW,
        Math.abs(u.z) * halfU + Math.abs(v.z) * halfV + Math.abs(w.z) * halfW,
      ];
      return {
        kind: "box",
        mode: knife.op === "carve" ? "carve" : "separate",
        center: center.toArray(),
        half,
        axis_u: [1, 0, 0],
        axis_v: [0, 1, 0],
        axis_w: [0, 0, 1],
        mirror_x: !!knife.mirrorX,
      };
    }

    // Cylinder: center at p0 on the drawing plane, radius = |p1 - p0|, axis = world w
    const radius = Math.max(0.015, p1.distanceTo(p0));
    const center = p0.clone().addScaledVector(w, wShift);
    return {
      kind: "cylinder",
      mode: knife.op === "carve" ? "carve" : "separate",
      center: center.toArray(),
      axis: w.toArray(),
      radius,
      half_height: halfW,
      mirror_x: !!knife.mirrorX,
    };
  }

  function finishKnifeStroke(s) {
    if (!currentGroup || !camera || !renderer) return "no_model";
    if (Math.hypot(s.x1 - s.x0, s.y1 - s.y0) < 6) return "too_short";
    currentGroup.updateMatrixWorld(true);
    const invGroup = new THREE.Matrix4().copy(currentGroup.matrixWorld).invert();
    let data;

    if (knife.shape === "box" || knife.shape === "cylinder") {
      data = finishCsgStroke(s, invGroup);
      if (!data) return "missed";
    } else if (camera.isOrthographicCamera) {
      const ray0 = screenToLocalRayFull(s.x0, s.y0, invGroup);
      const ray1 = screenToLocalRayFull(s.x1, s.y1, invGroup);
      const dir = ray0.dir;
      const midOrig = ray0.origin.clone().add(ray1.origin).multiplyScalar(0.5);
      let tMin = Infinity;
      let tMax = -Infinity;
      const N = 40;
      for (let i = 0; i <= N; i++) {
        const t = i / N;
        const hit = getHitInfo(s.x0 + (s.x1 - s.x0) * t, s.y0 + (s.y1 - s.y0) * t);
        if (!hit) continue;
        const pLocal = hit.point.clone().applyMatrix4(invGroup);
        const proj = pLocal.sub(midOrig).dot(dir);
        tMin = Math.min(tMin, proj);
        tMax = Math.max(tMax, proj);
      }
      if (!isFinite(tMin)) return "missed";
      const tNear = tMin - 0.03;
      const tFar = tMax + Math.max(0.01, knife.depth);
      const tMid = (tNear + tFar) * 0.5;
      const p0 = ray0.origin.clone().addScaledVector(dir, tMid);
      const p1 = ray1.origin.clone().addScaledVector(dir, tMid);
      const uVec = p1.clone().sub(p0);
      if (uVec.lengthSq() < 1e-10) return "too_short";
      const u = uVec.clone().normalize();
      const v = dir.clone().addScaledVector(u, -dir.dot(u)).normalize();
      const M = p0.clone().add(p1).multiplyScalar(0.5);
      data = knifeFromRect(M, u, v, uVec.length() * 0.5, (tFar - tNear) * 0.5);
    } else {
      const camEye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld).applyMatrix4(invGroup);
      const r0 = screenToLocalRay(s.x0, s.y0, invGroup);
      const r1 = screenToLocalRay(s.x1, s.y1, invGroup);

      // Sample the stroke to find where it crosses the mesh surface
      let dMin = Infinity;
      let dMax = -Infinity;
      const N = 40;
      for (let i = 0; i <= N; i++) {
        const t = i / N;
        const hit = getHitInfo(s.x0 + (s.x1 - s.x0) * t, s.y0 + (s.y1 - s.y0) * t);
        if (!hit) continue;
        const d = hit.point.clone().applyMatrix4(invGroup).distanceTo(camEye);
        dMin = Math.min(dMin, d);
        dMax = Math.max(dMax, d);
      }
      if (!isFinite(dMin)) return "missed";

      const dNear = Math.max(0, dMin - 0.03);
      const dFar = dMax + Math.max(0.01, knife.depth);
      const dMid = (dNear + dFar) * 0.5;
      const vVec = r0.clone().add(r1);
      const uVec = r1.clone().sub(r0);
      if (vVec.lengthSq() < 1e-10 || uVec.lengthSq() < 1e-10) return "too_short";
      const v = vVec.normalize();
      const u = uVec.normalize();
      const p0 = camEye.clone().addScaledVector(r0, dMid);
      const p1 = camEye.clone().addScaledVector(r1, dMid);
      const M = p0.clone().add(p1).multiplyScalar(0.5);
      const halfW = p1.distanceTo(p0) * 0.5;
      const halfL = Math.max(0.005, (dFar - dNear) * 0.5 * Math.max(0.1, r0.dot(v)));
      data = knifeFromRect(M, u, v, halfW, halfL);
    }
    const st = knifeCutStyle(data, true, false);
    const mesh = makeKnifePlaneMesh(data, st.color, st.opacity);
    const grp = ensureKnifeGroup();
    if (grp) grp.add(mesh);

    knife.cuts.push({ mesh, data });
    selectPendingKnifeCut(knife.cuts.length - 1); // fine-tune it right away
    notifyKnifeChanged();
    return "ok";
  }

  // Corner order: 0 = r0 near, 1 = r1 near, 2 = r1 far, 3 = r0 far.
  function knifeCorners(data) {
    const eye = new THREE.Vector3().fromArray(data.eye);
    const r0 = new THREE.Vector3().fromArray(data.r0).normalize();
    const r1 = new THREE.Vector3().fromArray(data.r1).normalize();
    return [
      eye.clone().addScaledVector(r0, data.dmin),
      eye.clone().addScaledVector(r1, data.dmin),
      eye.clone().addScaledVector(r1, data.dmax),
      eye.clone().addScaledVector(r0, data.dmax),
    ];
  }

  function knifePlanePositions(data) {
    const c = knifeCorners(data);
    return new Float32Array([
      ...c[0].toArray(), ...c[1].toArray(), ...c[2].toArray(),
      ...c[0].toArray(), ...c[2].toArray(), ...c[3].toArray(),
    ]);
  }

  function buildCsgGeometry(data) {
    if (isBoxCut(data)) {
      const h = data.half || [0.1, 0.1, 0.1];
      const geo = new THREE.BoxGeometry(Math.max(0.005, h[0]) * 2, Math.max(0.005, h[1]) * 2, Math.max(0.005, h[2]) * 2);
      const u = new THREE.Vector3().fromArray(data.axis_u || [1, 0, 0]).normalize();
      const v = new THREE.Vector3().fromArray(data.axis_v || [0, 1, 0]).normalize();
      const w = new THREE.Vector3().fromArray(data.axis_w || [0, 0, 1]).normalize();
      const m = new THREE.Matrix4().makeBasis(u, v, w);
      const c = data.center || [0, 0, 0];
      m.setPosition(c[0], c[1], c[2]);
      geo.applyMatrix4(m);
      return geo;
    }
    const r = Math.max(0.005, Number(data.radius || 0.1));
    const hh = Math.max(0.005, Number(data.half_height || 0.1));
    const geo = new THREE.CylinderGeometry(r, r, hh * 2, 24);
    const ax = new THREE.Vector3().fromArray(data.axis || [0, 0, 1]).normalize();
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), ax);
    const c = data.center || [0, 0, 0];
    const m = new THREE.Matrix4().compose(new THREE.Vector3(c[0], c[1], c[2]), q, new THREE.Vector3(1, 1, 1));
    geo.applyMatrix4(m);
    return geo;
  }

  function csgPerpBasis(ax) {
    const ref = Math.abs(ax.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const pu = new THREE.Vector3().crossVectors(ax, ref).normalize();
    const pv = new THREE.Vector3().crossVectors(ax, pu).normalize();
    return [pu, pv];
  }

  function csgHandleMeta(data) {
    if (isBoxCut(data)) {
      const c = new THREE.Vector3().fromArray(data.center || [0, 0, 0]);
      const h = data.half || [0.1, 0.1, 0.1];
      const axes = [
        new THREE.Vector3().fromArray(data.axis_u || [1, 0, 0]).normalize(),
        new THREE.Vector3().fromArray(data.axis_v || [0, 1, 0]).normalize(),
        new THREE.Vector3().fromArray(data.axis_w || [0, 0, 1]).normalize(),
      ];
      const out = [];
      for (let a = 0; a < 3; a++) {
        out.push({ pos: c.clone().addScaledVector(axes[a], h[a]), axis: axes[a], sign: 1, axisIdx: a, kind: "boxFace" });
        out.push({ pos: c.clone().addScaledVector(axes[a], -h[a]), axis: axes[a], sign: -1, axisIdx: a, kind: "boxFace" });
      }
      return out;
    }
    if (isCylCut(data)) {
      const c = new THREE.Vector3().fromArray(data.center || [0, 0, 0]);
      const ax = new THREE.Vector3().fromArray(data.axis || [0, 0, 1]).normalize();
      const r = Math.max(0.005, Number(data.radius || 0.1));
      const hh = Math.max(0.005, Number(data.half_height || 0.1));
      const [pu, pv] = csgPerpBasis(ax);
      return [
        { pos: c.clone().addScaledVector(ax, hh), axis: ax, sign: 1, kind: "cylCap" },
        { pos: c.clone().addScaledVector(ax, -hh), axis: ax, sign: -1, kind: "cylCap" },
        { pos: c.clone().addScaledVector(pu, r), axis: pu, sign: 1, kind: "cylRad" },
        { pos: c.clone().addScaledVector(pu, -r), axis: pu, sign: -1, kind: "cylRad" },
        { pos: c.clone().addScaledVector(pv, r), axis: pv, sign: 1, kind: "cylRad" },
        { pos: c.clone().addScaledVector(pv, -r), axis: pv, sign: -1, kind: "cylRad" },
      ];
    }
    return [];
  }

  function knifeHandlePositions(data) {
    return isCsgCut(data) ? csgHandleMeta(data).map((h) => h.pos) : knifeCorners(data);
  }

  function updateCsgMeshStyle(mesh, data, color, opacity) {
    if (!mesh) return;
    mesh.material.color.setHex(color);
    mesh.material.opacity = opacity;
    const edge = mesh.userData.edgeMesh;
    if (edge && edge.material) {
      edge.material.color.setHex(color);
      edge.material.opacity = data.enabled === false ? 0.25 : 0.92;
    }
    const mir = mesh.userData.mirrorMesh;
    const mirEdge = mesh.userData.mirrorEdge;
    const showMir = !!(data && data.mirror_x && data.center && Math.abs(data.center[0]) > 1e-4);
    if (mir) {
      mir.visible = showMir;
      mir.material.color.setHex(color);
      mir.material.opacity = opacity * 0.65;
    }
    if (mirEdge && mirEdge.material) {
      mirEdge.material.color.setHex(color);
      mirEdge.material.opacity = data.enabled === false ? 0.18 : 0.55;
    }
  }

  function makeKnifePlaneMesh(data, color, opacity) {
    if (isCsgCut(data)) {
      const geo = buildCsgGeometry(data);
      const mat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = 10;
      const edgeGeo = new THREE.EdgesGeometry(geo);
      const edgeMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.92, depthTest: false, depthWrite: false });
      const edge = new THREE.LineSegments(edgeGeo, edgeMat);
      edge.renderOrder = 11;
      mesh.add(edge);
      mesh.userData.edgeMesh = edge;

      // X-mirrored ghost preview (scaled -1 on X in GLB-local space; ignored by non-recursive raycast)
      const mirMat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: opacity * 0.65,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const mir = new THREE.Mesh(geo, mirMat);
      mir.scale.set(-1, 1, 1);
      mir.renderOrder = 10;
      const mirEdgeMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.55, depthTest: false, depthWrite: false });
      const mirEdge = new THREE.LineSegments(edgeGeo, mirEdgeMat);
      mirEdge.renderOrder = 11;
      mir.add(mirEdge);
      mesh.add(mir);
      mesh.userData.mirrorMesh = mir;
      mesh.userData.mirrorEdge = mirEdge;
      updateCsgMeshStyle(mesh, data, color, opacity);
      return mesh;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(knifePlanePositions(data), 3));
    const mat = new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.renderOrder = 10;
    // ONE-EDIT-MODEL: an outline on the same geometry, so a cut seen edge-on (from the angle it was
    // drawn) still shows as a line on the model, also outside the Cut tool
    const edge = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: 0.9, depthTest: false }));
    edge.renderOrder = 11;
    mesh.add(edge);
    return mesh;
  }

  function notifyKnifeSelChanged() {
    if (typeof LiteViewer.onKnifeSelectionChanged === "function") {
      LiteViewer.onKnifeSelectionChanged(getSelectedKnifeInfo());
    }
  }

  // Already-applied cuts (editable list owned by app.js): amber (planes) or mode-tinted (CSG),
  // dimmed when disabled, bright when selected.
  function setAppliedKnifeCuts(list, selectedIdx = -1) {
    (knife.applied || []).forEach((m) => {
      if (knife.group) knife.group.remove(m);
      disposeObject3D(m, originalMaterials);
    });
    knife.applied = [];
    const keepPending = selectedIdx < 0 && knife.selKind === "pending" && !!knife.cuts[knife.selIdx];
    if (!keepPending) clearKnifeSelection();
    const grp = ensureKnifeGroup();
    if (!grp || !Array.isArray(list)) return;
    list.forEach((data, i) => {
      const sel = i === selectedIdx;
      const st = knifeCutStyle(data, sel, true);
      const mesh = makeKnifePlaneMesh(data, st.color, st.opacity);
      grp.add(mesh);
      knife.applied.push(mesh);
    });
    syncKnifeGroupVisible();
    if (selectedIdx >= 0 && selectedIdx < list.length) {
      knife.selKind = "applied";
      knife.selIdx = selectedIdx;
      knife.selData = JSON.parse(JSON.stringify(list[selectedIdx]));
      buildKnifeHandles();
      notifyKnifeSelChanged();
    }
    stylePendingKnifeCuts();
  }

  function clearKnifeSelection() {
    const had = !!knife.selKind;
    removeKnifeHandles();
    knife.drag = null;
    knife.selKind = null;
    knife.selIdx = -1;
    knife.selData = null;
    stylePendingKnifeCuts();
    if (had) {
      notifyEditStateChanged();
      notifyKnifeSelChanged();
    }
  }

  function hasKnifeCutSelection() {
    return !!knife.selKind;
  }

  // Select a newly drawn (not yet applied) cut for corner / depth tweaking.
  function selectPendingKnifeCut(i) {
    const c = knife.cuts[i];
    if (!c) return clearKnifeSelection();
    const hadApplied = knife.selKind === "applied";
    clearKnifeSelection();
    knife.selKind = "pending";
    knife.selIdx = i;
    knife.selData = JSON.parse(JSON.stringify(c.data));
    buildKnifeHandles();
    stylePendingKnifeCuts();
    notifyEditStateChanged();
    notifyKnifeSelChanged();
    if (hadApplied && typeof LiteViewer.onKnifeAppliedPicked === "function") LiteViewer.onKnifeAppliedPicked(-1);
  }

  function stylePendingKnifeCuts() {
    knife.cuts.forEach((c, i) => {
      if (!c.mesh) return;
      const sel = knife.selKind === "pending" && i === knife.selIdx;
      const st = knifeCutStyle(c.data, sel, false);
      if (isCsgCut(c.data)) {
        updateCsgMeshStyle(c.mesh, c.data, st.color, st.opacity);
      } else {
        c.mesh.material.color.setHex(st.color);
        c.mesh.material.opacity = st.opacity;
      }
    });
  }

  function selectedKnifeMesh() {
    if (knife.selKind === "pending") return (knife.cuts[knife.selIdx] || {}).mesh || null;
    if (knife.selKind === "applied") return knife.applied[knife.selIdx] || null;
    return null;
  }

  function buildKnifeHandles() {
    removeKnifeHandles();
    const grp = ensureKnifeGroup();
    if (!grp || !knife.selData) return;
    const nHandles = isCsgCut(knife.selData) ? 6 : 4;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nHandles * 3), 3));
    const mat = new THREE.PointsMaterial({
      color: 0xffffff,
      size: 11,
      sizeAttenuation: false,
      depthTest: false,
      transparent: true,
    });
    knife.handles = new THREE.Points(geo, mat);
    knife.handles.renderOrder = 12;
    knife.handles.frustumCulled = false;
    grp.add(knife.handles);
    // Edge outline of the selected plane cut, plus the hovered / dragged handle or edge in yellow.
    // Drawn over the model (no depth test) so they read in the main view and the side-view inset.
    const lineMat = (color, opacity) =>
      new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthTest: false, depthWrite: false });
    if (!isCsgCut(knife.selData)) {
      const outGeo = new THREE.BufferGeometry();
      outGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(12), 3));
      knife.outline = new THREE.LineLoop(outGeo, lineMat(0xffffff, 0.7));
      knife.outline.renderOrder = 11;
      knife.outline.frustumCulled = false;
      grp.add(knife.outline);
      // In-plane rotation handle (stem + mint dot sticking out of the near edge midpoint): drag to
      // spin the cut around its normal axis (Shift snaps to 15° steps).
      const rStemGeo = new THREE.BufferGeometry();
      rStemGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
      const rStem = new THREE.Line(rStemGeo, lineMat(0x6fe0c0, 0.85));
      rStem.renderOrder = 11;
      rStem.frustumCulled = false;
      const rDotGeo = new THREE.BufferGeometry();
      rDotGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
      const rDot = new THREE.Points(
        rDotGeo,
        new THREE.PointsMaterial({ color: 0x6fe0c0, size: 13, sizeAttenuation: false, depthTest: false, transparent: true })
      );
      rDot.renderOrder = 12;
      rDot.frustumCulled = false;
      knife.rotHandle = { stem: rStem, dot: rDot };
      grp.add(rStem, rDot);
    }
    const hEdgeGeo = new THREE.BufferGeometry();
    hEdgeGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    const hEdge = new THREE.Line(hEdgeGeo, lineMat(0xffe066, 1));
    const hPtGeo = new THREE.BufferGeometry();
    hPtGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
    const hPt = new THREE.Points(
      hPtGeo,
      new THREE.PointsMaterial({ color: 0xffe066, size: 15, sizeAttenuation: false, depthTest: false, transparent: true })
    );
    [hEdge, hPt].forEach((o) => {
      o.renderOrder = 13;
      o.frustumCulled = false;
      o.visible = false;
    });
    knife.hoverMark = { edge: hEdge, point: hPt };
    grp.add(hEdge, hPt);
    syncSelectedKnifeGeometry();
  }

  function knifeRotHandlePoints(data) {
    if (isCsgCut(data)) return null;
    const r = knifeToRect(data);
    if (!r) return null;
    const base = r.M.clone().addScaledVector(r.v, -r.halfL);
    const stem = Math.max(0.05, Math.min(0.2, Math.max(r.halfW, r.halfL) * 0.32));
    const tip = base.clone().addScaledVector(r.v, -stem);
    return { base, tip, rect: r };
  }

  // Highlight the selected cut's corner/handle, edge, or rotate handle under the cursor.
  function setKnifeHover(corner = -1, edge = -1, rot = false) {
    knife.hover = { corner, edge, rot: !!rot };
    syncKnifeHoverMark();
  }

  function syncKnifeHoverMark() {
    const hm = knife.hoverMark;
    if (!hm) return;
    const h = knife.hover || { corner: -1, edge: -1, rot: false };
    const isCsg = isCsgCut(knife.selData);
    hm.point.visible = !!knife.selData && ((!isCsg && h.rot) || h.corner >= 0);
    hm.edge.visible = !!knife.selData && !isCsg && !h.rot && h.corner < 0 && h.edge >= 0;
    if (!knife.selData) return;
    const pts = knifeHandlePositions(knife.selData);
    if (hm.point.visible) {
      const a = hm.point.geometry.getAttribute("position");
      if (!isCsg && h.rot) {
        const rh = knifeRotHandlePoints(knife.selData);
        if (rh) a.setXYZ(0, rh.tip.x, rh.tip.y, rh.tip.z);
        else hm.point.visible = false;
      } else if (pts[h.corner]) {
        a.setXYZ(0, pts[h.corner].x, pts[h.corner].y, pts[h.corner].z);
      } else {
        hm.point.visible = false;
      }
      a.needsUpdate = true;
    }
    if (hm.edge.visible) {
      const a = hm.edge.geometry.getAttribute("position");
      const p = pts[h.edge];
      const q = pts[(h.edge + 1) % 4];
      a.setXYZ(0, p.x, p.y, p.z);
      a.setXYZ(1, q.x, q.y, q.z);
      a.needsUpdate = true;
    }
  }

  // Is any knife cut plane (pending or applied) under the cursor?
  function knifePlaneAt(clientX, clientY) {
    if (!knife.group || !camera || !renderer) return false;
    const rect = renderer.domElement.getBoundingClientRect();
    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, camera);
    knife.group.updateMatrixWorld(true);
    const meshes = [...knife.cuts.map((c) => c.mesh), ...(knife.applied || [])].filter(Boolean);
    return meshes.some((m) => raycaster.intersectObject(m, false).length > 0);
  }

  // Hover highlight for a cut-list row (applied cut index, or -1 to clear).
  function hoverAppliedKnifeCut(idx = -1) {
    (knife.applied || []).forEach((m, i) => {
      const mat = m && m.material;
      if (!mat) return;
      if (m.userData.baseColor === undefined) {
        m.userData.baseColor = mat.color ? mat.color.getHex() : 0xf59e0b;
        m.userData.baseOpacity = mat.opacity;
      }
      const hot = i === idx;
      if (mat.color) mat.color.setHex(hot ? 0x7dd3fc : m.userData.baseColor);
      mat.opacity = hot ? Math.max(0.5, m.userData.baseOpacity) : m.userData.baseOpacity;
      mat.needsUpdate = true;
    });
  }

  // A click (not a drag) in knife mode: select the cut plane under the cursor, or deselect.
  function pickKnifeCutAt(clientX, clientY) {
    if (!knife.group || !camera || !renderer) return;
    const rect = renderer.domElement.getBoundingClientRect();
    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, camera);
    knife.group.updateMatrixWorld(true);
    let best = null;
    const test = (mesh, kind, i) => {
      if (!mesh) return;
      const hit = raycaster.intersectObject(mesh, false)[0];
      if (hit && (!best || hit.distance < best.distance)) best = { distance: hit.distance, kind, i };
    };
    knife.cuts.forEach((c, i) => test(c.mesh, "pending", i));
    knife.applied.forEach((m, i) => test(m, "applied", i));
    if (best && best.kind === "pending") return selectPendingKnifeCut(best.i);
    if (best && best.kind === "applied") {
      if (typeof LiteViewer.onKnifeAppliedPicked === "function") LiteViewer.onKnifeAppliedPicked(best.i);
      return;
    }
    const hadApplied = knife.selKind === "applied";
    clearKnifeSelection();
    if (hadApplied && typeof LiteViewer.onKnifeAppliedPicked === "function") LiteViewer.onKnifeAppliedPicked(-1);
  }

  function removeKnifeHandles() {
    if (knife.handles) {
      if (knife.group) knife.group.remove(knife.handles);
      disposeObject3D(knife.handles, originalMaterials);
      knife.handles = null;
    }
    const extra = [
      knife.outline,
      knife.rotHandle && knife.rotHandle.stem,
      knife.rotHandle && knife.rotHandle.dot,
      knife.hoverMark && knife.hoverMark.edge,
      knife.hoverMark && knife.hoverMark.point,
    ];
    extra.forEach((o) => {
      if (!o) return;
      if (knife.group) knife.group.remove(o);
      disposeObject3D(o, originalMaterials);
    });
    knife.outline = null;
    knife.rotHandle = null;
    knife.hoverMark = null;
    knife.hover = null;
  }

  // Push knife.selData into the selected mesh + handles (live drag preview).
  function syncSelectedKnifeGeometry() {
    const d = knife.selData;
    const mesh = selectedKnifeMesh();
    if (!d) return;
    if (isCsgCut(d)) {
      if (mesh) {
        const oldGeo = mesh.geometry;
        const newGeo = buildCsgGeometry(d);
        mesh.geometry = newGeo;
        const edge = mesh.userData.edgeMesh;
        const newEdgeGeo = new THREE.EdgesGeometry(newGeo);
        if (edge) {
          const oldEdgeGeo = edge.geometry;
          edge.geometry = newEdgeGeo;
          if (oldEdgeGeo) oldEdgeGeo.dispose();
        }
        const mir = mesh.userData.mirrorMesh;
        if (mir) mir.geometry = newGeo;
        const mirEdge = mesh.userData.mirrorEdge;
        if (mirEdge) mirEdge.geometry = newEdgeGeo;
        if (oldGeo) oldGeo.dispose();
        const st = knifeCutStyle(d, true, knife.selKind === "applied");
        updateCsgMeshStyle(mesh, d, st.color, st.opacity);
      }
      if (knife.handles) {
        const attr = knife.handles.geometry.getAttribute("position");
        knifeHandlePositions(d).forEach((p, i) => attr.setXYZ(i, p.x, p.y, p.z));
        attr.needsUpdate = true;
      }
      if (knife.hoverMark) syncKnifeHoverMark();
      return;
    }
    if (mesh) {
      const attr = mesh.geometry.getAttribute("position");
      attr.array.set(knifePlanePositions(d));
      attr.needsUpdate = true;
      mesh.geometry.computeBoundingSphere();
      mesh.geometry.computeBoundingBox();
    }
    if (knife.handles) {
      const attr = knife.handles.geometry.getAttribute("position");
      knifeCorners(d).forEach((c, i) => attr.setXYZ(i, c.x, c.y, c.z));
      attr.needsUpdate = true;
    }
    if (knife.outline) {
      const attr = knife.outline.geometry.getAttribute("position");
      knifeCorners(d).forEach((c, i) => attr.setXYZ(i, c.x, c.y, c.z));
      attr.needsUpdate = true;
    }
    if (knife.rotHandle) {
      const rh = knifeRotHandlePoints(d);
      if (rh) {
        const sa = knife.rotHandle.stem.geometry.getAttribute("position");
        sa.setXYZ(0, rh.base.x, rh.base.y, rh.base.z);
        sa.setXYZ(1, rh.tip.x, rh.tip.y, rh.tip.z);
        sa.needsUpdate = true;
        const da = knife.rotHandle.dot.geometry.getAttribute("position");
        da.setXYZ(0, rh.tip.x, rh.tip.y, rh.tip.z);
        da.needsUpdate = true;
        knife.rotHandle.stem.visible = true;
        knife.rotHandle.dot.visible = true;
      } else {
        knife.rotHandle.stem.visible = false;
        knife.rotHandle.dot.visible = false;
      }
    }
    if (knife.hoverMark) syncKnifeHoverMark();
  }

  function knifeLocalFrame(view) {
    const cam = knifeView(view).camera;
    currentGroup.updateMatrixWorld(true);
    const inv = new THREE.Matrix4().copy(currentGroup.matrixWorld).invert();
    const camPos = new THREE.Vector3().setFromMatrixPosition(cam.matrixWorld).applyMatrix4(inv);
    return { inv, camPos };
  }

  // Hit-test the selected cut's in-plane rotation handle (mint dot off the near edge).
  function pickKnifeRotHandle(clientX, clientY, radiusPx = 13, view) {
    if (!knife.selData || !camera || !renderer || !currentGroup) return false;
    const rh = knifeRotHandlePoints(knife.selData);
    if (!rh) return false;
    const { camera: cam, rect } = knifeView(view);
    currentGroup.updateMatrixWorld(true);
    const p = rh.tip.clone().applyMatrix4(currentGroup.matrixWorld).project(cam);
    if (p.z > 1 || p.z < -1) return false;
    const sx = rect.left + ((p.x + 1) / 2) * rect.width;
    const sy = rect.top + ((1 - p.y) / 2) * rect.height;
    return Math.hypot(sx - clientX, sy - clientY) < radiusPx;
  }

  // Index of the selected cut's corner or CSG face/rim handle under the cursor (screen-space pick), or -1.
  function pickKnifeCorner(clientX, clientY, radiusPx = 12, view) {
    if (!knife.selData || !camera || !renderer || !currentGroup) return -1;
    const { camera: cam, rect } = knifeView(view);
    currentGroup.updateMatrixWorld(true);
    let best = -1;
    let bestD = radiusPx;
    let bestZ = Infinity;
    knifeHandlePositions(knife.selData).forEach((c, i) => {
      const p = c.clone().applyMatrix4(currentGroup.matrixWorld).project(cam);
      if (p.z > 1 || p.z < -1) return;
      const sx = rect.left + ((p.x + 1) / 2) * rect.width;
      const sy = rect.top + ((1 - p.y) / 2) * rect.height;
      const d = Math.hypot(sx - clientX, sy - clientY);
      if (d < radiusPx && (d < bestD - 2 || (Math.abs(d - bestD) <= 2 && p.z < bestZ))) {
        bestD = d;
        bestZ = p.z;
        best = i;
      }
    });
    return best;
  }

  // Point on the selected cut's plane or CSG mesh under the cursor (local space), or null.
  function pickKnifePlane(clientX, clientY, view) {
    const mesh = selectedKnifeMesh();
    if (!mesh || !knife.group) return null;
    const { camera: cam, rect } = knifeView(view);
    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, cam);
    knife.group.updateMatrixWorld(true);
    const hit = raycaster.intersectObject(mesh, false)[0];
    if (!hit) return null;
    return hit.point.clone().applyMatrix4(new THREE.Matrix4().copy(currentGroup.matrixWorld).invert());
  }

  // Index of the selected cut's edge under the cursor, or -1.
  // Edge order: 0 = near (corners 0-1), 1 = r1 side (1-2), 2 = far (2-3), 3 = r0 side (3-0).
  function pickKnifeEdge(clientX, clientY, radiusPx = 9, view) {
    if (!knife.selData || isCsgCut(knife.selData) || !camera || !renderer || !currentGroup) return -1;
    const { camera: cam, rect } = knifeView(view);
    currentGroup.updateMatrixWorld(true);
    const pts = knifeCorners(knife.selData).map((c) => {
      const p = c.clone().applyMatrix4(currentGroup.matrixWorld).project(cam);
      return p.z > 1 || p.z < -1
        ? null
        : { x: rect.left + ((p.x + 1) / 2) * rect.width, y: rect.top + ((1 - p.y) / 2) * rect.height };
    });
    let best = -1;
    let bestD = radiusPx;
    for (let i = 0; i < 4; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % 4];
      if (!a || !b) continue;
      const vx = b.x - a.x;
      const vy = b.y - a.y;
      const L2 = vx * vx + vy * vy;
      if (L2 < 1) continue;
      const t = Math.max(0, Math.min(1, ((clientX - a.x) * vx + (clientY - a.y) * vy) / L2));
      const d = Math.hypot(a.x + t * vx - clientX, a.y + t * vy - clientY);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  }

  // Cut-plane (through eye, spanned by r0/r1) of a cut, in local space.
  function knifeCutPlane(data) {
    const eye = new THREE.Vector3().fromArray(data.eye);
    const r0 = new THREE.Vector3().fromArray(data.r0).normalize();
    const r1 = new THREE.Vector3().fromArray(data.r1).normalize();
    const n = r0.cross(r1);
    if (n.lengthSq() < 1e-12) return null;
    return new THREE.Plane().setFromNormalAndCoplanarPoint(n.normalize(), eye);
  }

  // Mouse ray -> point inside the cut's own plane. Intersects the cut plane directly when it is
  // seen at a usable angle; near edge-on, uses the camera-facing drag plane and projects the
  // result into the cut plane so the handle still only moves within the plane.
  function knifeInPlanePoint(ray, dr) {
    const cut = dr.cutPlane;
    if (!cut) return ray.intersectPlane(dr.plane, new THREE.Vector3());
    if (Math.abs(cut.normal.dot(ray.direction)) > 0.15) {
      const P = ray.intersectPlane(cut, new THREE.Vector3());
      if (P) return P;
    }
    const Q = ray.intersectPlane(dr.plane, new THREE.Vector3());
    return Q ? cut.projectPoint(Q, new THREE.Vector3()) : null;
  }

  // `view` (optional): the side-view inset's { camera, rect }; the drag then raycasts from it.
  function beginKnifeEditDrag(e, view) {
    if (!knife.selData || !currentGroup || !camera) return false;
    const start = JSON.parse(JSON.stringify(knife.selData));
    const { inv } = knifeLocalFrame(view);
    const cam = knifeView(view).camera;
    const camDir = cam.getWorldDirection(new THREE.Vector3()).transformDirection(inv).normalize();

    if (isCsgCut(start)) {
      const handleIdx = pickKnifeCorner(e.clientX, e.clientY, 13, view);
      if (handleIdx >= 0) {
        const meta = csgHandleMeta(start)[handleIdx];
        if (!meta) return false;
        knife.drag = {
          id: e.pointerId,
          kind: "csg_handle",
          corner: handleIdx,
          meta,
          start,
          view,
          plane: new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, meta.pos),
        };
        return true;
      }
      const hit = pickKnifePlane(e.clientX, e.clientY, view);
      if (hit) {
        knife.drag = {
          id: e.pointerId,
          kind: "csg_move",
          start,
          view,
          anchor: hit,
          plane: new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, hit),
        };
        return true;
      }
      return false;
    }

    const rot = pickKnifeRotHandle(e.clientX, e.clientY, 13, view);
    const corner = rot ? -1 : pickKnifeCorner(e.clientX, e.clientY, 12, view);
    const edge = rot || corner >= 0 ? -1 : pickKnifeEdge(e.clientX, e.clientY, 9, view);
    const rect0 = knifeToRect(start);
    if (!rect0) return false;

    if (rot) {
      const cutPlane = knifeCutPlane(start);
      const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, rect0.M);
      const fullRay = screenToLocalRayFull(e.clientX, e.clientY, inv, view);
      const hit0 = knifeInPlanePoint(new THREE.Ray(fullRay.origin, fullRay.dir), { cutPlane, plane });
      const startVec = hit0 ? hit0.clone().sub(rect0.M) : rect0.v.clone().negate();
      if (startVec.lengthSq() < 1e-10) startVec.copy(rect0.v).negate();
      startVec.normalize();
      knife.drag = {
        id: e.pointerId,
        kind: "rotate",
        start,
        rect0,
        view,
        plane,
        cutPlane,
        startVec,
      };
      return true;
    }
    if (corner >= 0 || edge >= 0) {
      const cs = rect0.corners;
      const ref = corner >= 0 ? cs[corner] : cs[edge].clone().add(cs[(edge + 1) % 4]).multiplyScalar(0.5);
      // Main view: corners and edges move freely in 3D (reorienting and resizing the plane with the
      // opposite corner/edge pinned); Shift keeps the drag flat in the cut's own plane. Side view is
      // face-on, so every handle stays flat in the cut's plane there.
      const inPlane = !!(view || e.shiftKey);
      knife.drag = {
        id: e.pointerId,
        kind: corner >= 0 ? "corner" : "edge",
        corner,
        edge,
        start,
        rect0,
        view,
        inPlane,
        plane: new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, ref),
        cutPlane: inPlane ? knifeCutPlane(start) : null,
      };
      return true;
    }
    const hit = pickKnifePlane(e.clientX, e.clientY, view);
    if (hit) {
      // Dragging the plane body translates the whole cut rigidly (in 3D in the main view, or in-plane in the side view).
      const inPlane = !!(view || e.shiftKey);
      knife.drag = {
        id: e.pointerId,
        kind: "move",
        start,
        view,
        anchor: hit,
        plane: new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, hit),
        cutPlane: inPlane ? knifeCutPlane(start) : null,
      };
      return true;
    }
    return false;
  }

  function updateKnifeEditDrag(e) {
    const dr = knife.drag;
    if (!dr) return;
    const { inv } = knifeLocalFrame(dr.view);
    const fullRay = screenToLocalRayFull(e.clientX, e.clientY, inv, dr.view);
    const ray = new THREE.Ray(fullRay.origin, fullRay.dir);
    const s = dr.start;
    const MIN_SPAN = 0.005;
    let d = null;

    if (dr.kind === "csg_move") {
      const P = ray.intersectPlane(dr.plane, new THREE.Vector3());
      if (!P) return;
      const delta = P.clone().sub(dr.anchor);
      d = JSON.parse(JSON.stringify(s));
      d.center = [s.center[0] + delta.x, s.center[1] + delta.y, s.center[2] + delta.z];
    } else if (dr.kind === "csg_handle") {
      const P = ray.intersectPlane(dr.plane, new THREE.Vector3());
      if (!P) return;
      const m = dr.meta;
      d = JSON.parse(JSON.stringify(s));
      const c0 = new THREE.Vector3().fromArray(s.center);
      if (m.kind === "boxFace") {
        const deltaAxis = P.clone().sub(m.pos).dot(m.axis) * m.sign;
        const oldH = s.half[m.axisIdx];
        if (e.shiftKey) {
          d.half[m.axisIdx] = Math.max(0.01, oldH + deltaAxis);
        } else {
          const newH = Math.max(0.01, oldH + deltaAxis * 0.5);
          const shift = (newH - oldH) * m.sign;
          d.half[m.axisIdx] = newH;
          d.center = c0.addScaledVector(m.axis, shift).toArray();
        }
      } else if (m.kind === "cylCap") {
        const deltaAxis = P.clone().sub(m.pos).dot(m.axis) * m.sign;
        const oldH = s.half_height;
        if (e.shiftKey) {
          d.half_height = Math.max(0.01, oldH + deltaAxis);
        } else {
          const newH = Math.max(0.01, oldH + deltaAxis * 0.5);
          const shift = (newH - oldH) * m.sign;
          d.half_height = newH;
          d.center = c0.addScaledVector(m.axis, shift).toArray();
        }
      } else if (m.kind === "cylRad") {
        const ax = new THREE.Vector3().fromArray(s.axis || [0, 0, 1]).normalize();
        const rel = P.clone().sub(c0);
        rel.addScaledVector(ax, -rel.dot(ax));
        d.radius = Math.max(0.01, rel.length());
      }
    } else if (dr.kind === "rotate") {
      const P = knifeInPlanePoint(ray, dr);
      if (!P) return;
      const r = dr.rect0;
      const cur = P.clone().sub(r.M);
      cur.addScaledVector(r.n, -cur.dot(r.n));
      if (cur.lengthSq() < 1e-10) return;
      cur.normalize();
      const cross = dr.startVec.clone().cross(cur);
      let angle = Math.atan2(cross.dot(r.n), Math.max(-1, Math.min(1, dr.startVec.dot(cur))));
      if (e.shiftKey) {
        const step = Math.PI / 12; // 15 deg snap
        angle = Math.round(angle / step) * step;
      }
      const u1 = r.u.clone().applyAxisAngle(r.n, angle).normalize();
      const v1 = r.v.clone().applyAxisAngle(r.n, angle).normalize();
      d = knifeFromRect(r.M, u1, v1, r.halfW, r.halfL);
    } else if (dr.kind === "corner") {
      const P = knifeInPlanePoint(ray, dr);
      if (!P) return;
      const r = dr.rect0;
      const su = dr.corner === 1 || dr.corner === 2 ? 1 : -1;
      const sv = dr.corner === 2 || dr.corner === 3 ? 1 : -1;
      // Adjacent corners across width (adjU) and depth (adjV): together with P they define the new
      // plane in 3D (pivoting smoothly around the adjU-adjV diagonal so both pitch and roll respond
      // freely even on a thin cut), while in-plane drags keep the old plane with opposite corner pinned.
      const adjU = r.M.clone().addScaledVector(r.u, -su * r.halfW).addScaledVector(r.v, sv * r.halfL);
      const adjV = r.M.clone().addScaledVector(r.u, su * r.halfW).addScaledVector(r.v, -sv * r.halfL);
      const a = adjU.clone().sub(P);
      const b = adjV.clone().sub(P);
      let u1 = r.u.clone();
      let v1 = r.v.clone();
      if (!dr.inPlane) {
        const nRaw = a.clone().cross(b);
        if (nRaw.lengthSq() < 1e-10) return;
        const n1 = nRaw.normalize();
        if (n1.dot(r.n) < 0) n1.negate();
        const q = new THREE.Quaternion().setFromUnitVectors(r.n, n1);
        u1.applyQuaternion(q).normalize();
        v1.applyQuaternion(q).normalize();
      }
      const spanU = Math.max(MIN_SPAN, a.dot(u1) * -su);
      const spanV = Math.max(MIN_SPAN, b.dot(v1) * -sv);
      const M1 = P.clone().addScaledVector(u1, -su * spanU * 0.5).addScaledVector(v1, -sv * spanV * 0.5);
      d = knifeFromRect(M1, u1, v1, spanU * 0.5, spanV * 0.5);
    } else if (dr.kind === "edge") {
      const P = knifeInPlanePoint(ray, dr);
      if (!P) return;
      const r = dr.rect0;
      if (dr.edge === 0 || dr.edge === 2) {
        // Near (0) or far (2) edge: opposite edge stays pinned as a hinge along u.
        const sv = dr.edge === 2 ? 1 : -1;
        const oppMid = r.M.clone().addScaledVector(r.v, -sv * r.halfL);
        const rel = P.clone().sub(oppMid);
        const perp = rel.addScaledVector(r.u, -rel.dot(r.u));
        let v1 = r.v.clone();
        let spanV;
        if (dr.inPlane) {
          spanV = Math.max(MIN_SPAN, perp.dot(r.v) * sv);
        } else {
          spanV = perp.length();
          if (spanV < MIN_SPAN) return;
          v1 = perp.clone().multiplyScalar(sv / spanV);
        }
        const M1 = oppMid.clone().addScaledVector(v1, sv * spanV * 0.5);
        d = knifeFromRect(M1, r.u, v1, r.halfW, spanV * 0.5);
      } else {
        // Right (1) or left (3) edge: opposite side edge stays pinned as a hinge along v.
        const su = dr.edge === 1 ? 1 : -1;
        const oppMid = r.M.clone().addScaledVector(r.u, -su * r.halfW);
        const rel = P.clone().sub(oppMid);
        const perp = rel.addScaledVector(r.v, -rel.dot(r.v));
        let u1 = r.u.clone();
        let spanU;
        if (dr.inPlane) {
          spanU = Math.max(MIN_SPAN, perp.dot(r.u) * su);
        } else {
          spanU = perp.length();
          if (spanU < MIN_SPAN) return;
          u1 = perp.clone().multiplyScalar(su / spanU);
        }
        const M1 = oppMid.clone().addScaledVector(u1, su * spanU * 0.5);
        d = knifeFromRect(M1, u1, r.v, spanU * 0.5, r.halfL);
      }
    } else {
      const P = knifeInPlanePoint(ray, dr);
      if (!P) return;
      const delta = P.clone().sub(dr.anchor);
      d = JSON.parse(JSON.stringify(s));
      d.eye = [s.eye[0] + delta.x, s.eye[1] + delta.y, s.eye[2] + delta.z];
    }
    if (!d) return;
    knife.selData = d;
    dr.moved = true;
    syncSelectedKnifeGeometry();
  }

  function endKnifeEditDrag() {
    const dr = knife.drag;
    knife.drag = null;
    if (!dr || !dr.moved || !knife.selData) return;
    if (knife.selKind === "pending") {
      const c = knife.cuts[knife.selIdx];
      if (c) c.data = JSON.parse(JSON.stringify(knife.selData));
      notifyKnifeChanged();
    } else if (typeof LiteViewer.onKnifeCutEdited === "function") {
      LiteViewer.onKnifeCutEdited(knife.selIdx, JSON.parse(JSON.stringify(knife.selData)));
    }
  }

  // While Cut mode is active, display and raycast the un-moved base geometry (where the SDF carve
  // actually applies) without altering editModel.worldPositions or pending edits.
  function syncKnifeBasePose(active) {
    const m = editModel;
    if (!m) {
      knife.showingBasePose = false;
      return;
    }
    const base = typeof ptBasePositions === "function" ? ptBasePositions(m) : m.initialWorldPositions;
    if (active && base) {
      if (typeof resetPartTest === "function") resetPartTest();
      syncMeshGeometryAndNormals(m, true, base);
      refreshTriangleCache(m, base);
      knife.showingBasePose = true;
    } else if (knife.showingBasePose) {
      syncMeshGeometryAndNormals(m, true);
      refreshTriangleCache(m);
      knife.showingBasePose = false;
    }
  }

  function setKnifeMode(on) {
    knife.on = !!on;
    if (knife.on) {
      if (brush.tool !== "orbit") setEditTool("orbit");
      holdAnimationForTool("knife"); // ANIM-PAUSE: cuts need the rest pose (the app is told)
      state.turntable = false;
      syncKnifeBasePose(true);
      ensureKnifeOverlay();
      ensureKnifeGroup();
    } else {
      knife.stroke = null;
      drawKnifeLine(null);
      clearKnifeSelection();
      syncKnifeBasePose(false);
    }
    syncKnifeGroupVisible();
    if (renderer && renderer.domElement && renderer.domElement.style) {
      renderer.domElement.style.cursor = knife.on ? "crosshair" : "";
    }
    return knife.on;
  }

  // ONE-EDIT-MODEL: drawn (not applied) lines stay visible outside the Cut tool, like any pending edit
  function syncKnifeGroupVisible() {
    if (knife.group) knife.group.visible = knife.on || knife.cuts.length > 0 || (knife.applied || []).length > 0;
  }

  // ONE-EDIT-MODEL: the drawn lines as plain data (for the one history) and back
  function getPendingKnifeState() {
    return knife.cuts.map((c) => ({ data: JSON.parse(JSON.stringify(c.data)), suggested: c.suggested || null }));
  }

  function setPendingKnifeCuts(list) {
    const grp = ensureKnifeGroup();
    const selIdx = knife.selKind === "pending" ? knife.selIdx : -1;
    knife.cuts.forEach((c) => {
      if (c.mesh && knife.group) knife.group.remove(c.mesh);
      if (c.mesh) disposeObject3D(c.mesh, originalMaterials);
    });
    if (knife.selKind === "pending") clearKnifeSelection();
    knife.cuts = [];
    (Array.isArray(list) ? list : []).forEach((s) => {
      if (!s || !s.data) return;
      const data = JSON.parse(JSON.stringify(s.data));
      const st = knifeCutStyle(data, false, false);
      const mesh = makeKnifePlaneMesh(data, st.color, st.opacity);
      if (grp) grp.add(mesh);
      knife.cuts.push(s.suggested ? { mesh, data, suggested: String(s.suggested) } : { mesh, data });
    });
    if (knife.on && selIdx >= 0 && selIdx < knife.cuts.length) selectPendingKnifeCut(selIdx);
    stylePendingKnifeCuts();
    syncKnifeGroupVisible();
    notifyKnifeChanged();
  }

  // Esc: a selected cut (drawn or applied) is let go first
  function clearKnifeCutSelection() {
    if (!knife.selKind) return false;
    const wasApplied = knife.selKind === "applied";
    clearKnifeSelection();
    if (wasApplied && typeof LiteViewer.onKnifeAppliedPicked === "function") LiteViewer.onKnifeAppliedPicked(-1);
    return true;
  }

  function setKnifeOptions(opts = {}) {
    if (!opts) return;
    if (Number.isFinite(opts.depth)) knife.depth = Math.max(0.01, Math.min(1.5, opts.depth));
    if (opts.shape === "plane" || opts.shape === "box" || opts.shape === "cylinder") knife.shape = opts.shape;
    if (opts.op === "separate" || opts.op === "carve") knife.op = opts.op;
    if (typeof opts.mirrorX === "boolean") knife.mirrorX = opts.mirrorX;
  }

  function getSelectedKnifeInfo() {
    if (!knife.selKind || !knife.selData) return null;
    return { kind: knife.selKind, idx: knife.selIdx, data: JSON.parse(JSON.stringify(knife.selData)) };
  }

  // Update mode / mirror_x on the currently selected CSG cut (pending or applied) live in the viewport.
  function updateSelectedKnifeProps(patch = {}) {
    if (!knife.selKind || !knife.selData || !isCsgCut(knife.selData)) return false;
    let changed = false;
    if ((patch.mode === "separate" || patch.mode === "carve") && knife.selData.mode !== patch.mode) {
      knife.selData.mode = patch.mode;
      changed = true;
    }
    if (typeof patch.mirror_x === "boolean" && !!knife.selData.mirror_x !== patch.mirror_x) {
      knife.selData.mirror_x = patch.mirror_x;
      changed = true;
    }
    if (!changed) return false;
    syncSelectedKnifeGeometry();
    if (knife.selKind === "pending") {
      const c = knife.cuts[knife.selIdx];
      if (c) c.data = JSON.parse(JSON.stringify(knife.selData));
      stylePendingKnifeCuts();
      notifyKnifeChanged();
    } else if (typeof LiteViewer.onKnifeCutEdited === "function") {
      LiteViewer.onKnifeCutEdited(knife.selIdx, JSON.parse(JSON.stringify(knife.selData)));
    }
    return true;
  }

  function getKnifeCuts() {
    return knife.cuts.map((c) => c.data);
  }

  /* ==== SUGGEST-CUTS ==== */
  // Suggested cuts (Parts card) are ordinary pending knife cuts tagged with their suggestion id,
  // so they draw like drawn lines and the knife's corner / edge / depth handles edit them.
  function setSuggestedKnifeCuts(list) {
    const grp = ensureKnifeGroup();
    const keep = [];
    knife.cuts.forEach((c) => {
      if (c.suggested) {
        if (c.mesh && knife.group) knife.group.remove(c.mesh);
        if (c.mesh) disposeObject3D(c.mesh, originalMaterials);
      } else keep.push(c);
    });
    if (knife.selKind === "pending") clearKnifeSelection();
    knife.cuts = keep;
    (Array.isArray(list) ? list : []).forEach((s) => {
      if (!s || !s.data) return;
      const data = JSON.parse(JSON.stringify(s.data));
      const st = knifeCutStyle(data, false, false);
      const mesh = makeKnifePlaneMesh(data, st.color, st.opacity);
      if (grp) grp.add(mesh);
      knife.cuts.push({ mesh, data, suggested: String(s.id) });
    });
    stylePendingKnifeCuts();
    notifyKnifeChanged();
  }

  function getSuggestedKnifeCuts() {
    return knife.cuts.filter((c) => c.suggested).map((c) => ({ id: c.suggested, data: JSON.parse(JSON.stringify(c.data)) }));
  }

  function selectSuggestedKnifeCut(id) {
    const i = knife.cuts.findIndex((c) => c.suggested === String(id));
    if (i >= 0) selectPendingKnifeCut(i);
    else if (knife.selKind === "pending") clearKnifeSelection();
  }
  /* ==== /SUGGEST-CUTS ==== */

  /* ==== KNIFE-INSET ==== */
  // Side view (backlog #34; CUT-SPLIT, 3D layout step 4). A cut plane holds the camera it was drawn
  // from, so in that view it is a line and its corners overlap. While a cut is selected in the Cut
  // tool the view splits in half: the main view moves into the left half (the camera's frustum is
  // shifted with setViewOffset, so the model keeps its size and picks keep using the whole canvas),
  // and the right half shows the model from a second camera looking along the plane's normal, so the
  // quad is seen face-on. The right half is a second, scissored render pass of the same canvas; its
  // corners / edges / plane drag with the same in-plane logic as the main view (beginKnifeEditDrag
  // with the side view's view); a drag on empty space there turns the main view, as in the left half.
  // The split slides in and out (the divider and the main view move together), nothing jumps.
  const KNIFE_SPLIT_SECS = 0.18;

  // Camera pose for the inset, all in GLB-local space.
  //   mainPos: main camera position. The inset sits on the main camera's side of the plane; when the
  //     main view is near edge-on (|cos| <= 0.1) the previous side (opts.prevSign) is kept, and the
  //     first time the side towards opts.tieDir (main camera's right) is used: "orbit right 90°".
  //   Up: opts.up (model up) laid into the plane; for a near-horizontal cut opts.viewDir (main camera
  //     forward), else the cut's mid-ray, so what is farther from the viewer is at the top.
  //   Framing: the quad's half-extents x opts.margin, at least opts.minHalf, divided by opts.zoom.
  //     opts.clear = { centre, radius } (model bounds) keeps the camera outside the model; the
  //     field of view then narrows to keep the framing (opts.fixedFov keeps opts.fov instead and
  //     backs off).
  // Returns { eye, target, up, right, back, dist, fov, sign, faceOn } or null (degenerate cut).
  // faceOn = |cos| between the plane normal and the main camera direction (1 = main view face-on).
  function knifeInsetPose(data, mainPos, opts = {}) {
    if (isCsgCut(data)) {
      const centre = new THREE.Vector3().fromArray(data.center || [0, 0, 0]);
      const toMain = mainPos.clone().sub(centre);
      const tie = opts.tieDir ? opts.tieDir.clone().normalize() : new THREE.Vector3(1, 0, 0);
      let n;
      if (isCylCut(data)) {
        const ax = new THREE.Vector3().fromArray(data.axis || [0, 0, 1]).normalize();
        // Side camera looks perpendicular to the cylinder axis so depth / end-caps show broadside.
        n = tie.clone().addScaledVector(ax, -tie.dot(ax));
        if (n.lengthSq() < 0.05) {
          const fallback = Math.abs(ax.z) < 0.8 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
          n = fallback.addScaledVector(ax, -fallback.dot(ax));
        }
        n.normalize();
      } else {
        // World-aligned side view perpendicular to the main view (snapped to tieDir's dominant world axis).
        const ax = Math.abs(tie.x), ay = Math.abs(tie.y), az = Math.abs(tie.z);
        n = ax >= ay && ax >= az ? new THREE.Vector3(1, 0, 0) : ay >= ax && ay >= az ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
      }
      const sign = opts.prevSign === 1 || opts.prevSign === -1 ? opts.prevSign : tie.dot(n) < 0 ? -1 : 1;
      const back = n.clone().multiplyScalar(sign);
      let up = (opts.up ? opts.up.clone() : new THREE.Vector3(0, 1, 0)).normalize().projectOnPlane(back);
      if (up.lengthSq() < 0.1) up = new THREE.Vector3(0, 0, 1).projectOnPlane(back);
      if (up.lengthSq() < 1e-10) up = new THREE.Vector3(1, 0, 0).projectOnPlane(back);
      up.normalize();
      const right = new THREE.Vector3().crossVectors(up, back).normalize();
      let hx = 0;
      let hy = 0;
      knifeHandlePositions(data).forEach((c) => {
        const d = c.clone().sub(centre);
        hx = Math.max(hx, Math.abs(d.dot(right)));
        hy = Math.max(hy, Math.abs(d.dot(up)));
      });
      const margin = opts.margin || 1.6;
      const minHalf = opts.minHalf || 0.08;
      const zoom = opts.zoom || 1;
      hx = Math.max(hx * margin, minHalf) / zoom;
      hy = Math.max(hy * margin, minHalf) / zoom;
      const aspect = opts.aspect || 4 / 3;
      const half = Math.max(hy, hx / aspect);
      const fov0 = opts.fov || 35;
      let dist = half / Math.tan((fov0 * Math.PI) / 360);
      let fov = fov0;
      if (opts.clear && opts.clear.centre && opts.clear.radius > 0) {
        const outside = back.dot(opts.clear.centre.clone().sub(centre)) + opts.clear.radius * 1.05;
        if (outside > dist) {
          dist = outside;
          if (!opts.fixedFov) fov = (Math.atan(half / dist) * 360) / Math.PI;
        }
      }
      const eye = centre.clone().addScaledVector(back, dist);
      const len = toMain.length();
      const cosMain = len > 1e-9 ? back.dot(toMain) / len : 0;
      return { eye, target: centre, up, right, back, dist, fov, sign, faceOn: Math.abs(cosMain) };
    }
    const cut = knifeCutPlane(data);
    if (!cut) return null;
    const C = knifeCorners(data);
    const centre = C.reduce((a, c) => a.add(c), new THREE.Vector3()).multiplyScalar(0.25);
    const n = cut.normal.clone();
    const toMain = mainPos.clone().sub(centre);
    const len = toMain.length();
    const cosMain = len > 1e-9 ? n.dot(toMain) / len : 0;
    let sign = opts.prevSign === 1 || opts.prevSign === -1 ? opts.prevSign : 0;
    if (!sign || Math.abs(cosMain) > 0.1) {
      if (Math.abs(cosMain) > 0.02) sign = cosMain > 0 ? 1 : -1;
      else if (!sign) sign = opts.tieDir && n.dot(opts.tieDir) < 0 ? -1 : 1;
    }
    const back = n.multiplyScalar(sign); // centre -> inset camera
    let up = (opts.up ? opts.up.clone() : new THREE.Vector3(0, 1, 0)).normalize().projectOnPlane(back);
    if (up.lengthSq() < 0.1) {
      // Plane within ~18° of horizontal (a top / bottom view): "up" in the image points away from
      // the main camera (opts.viewDir, its forward), else away from the drawing camera.
      up = opts.viewDir ? opts.viewDir.clone().projectOnPlane(back) : new THREE.Vector3();
      if (up.lengthSq() < 0.01) {
        up = new THREE.Vector3().fromArray(data.r0).normalize().add(new THREE.Vector3().fromArray(data.r1).normalize());
        up.projectOnPlane(back);
      }
      if (up.lengthSq() < 1e-10) up = new THREE.Vector3(1, 0, 0).projectOnPlane(back);
    }
    up.normalize();
    const right = new THREE.Vector3().crossVectors(up, back).normalize();
    let hx = 0;
    let hy = 0;
    C.forEach((c) => {
      const d = c.clone().sub(centre);
      hx = Math.max(hx, Math.abs(d.dot(right)));
      hy = Math.max(hy, Math.abs(d.dot(up)));
    });
    const margin = opts.margin || 1.3;
    const minHalf = opts.minHalf || 0.05;
    const zoom = opts.zoom || 1;
    hx = Math.max(hx * margin, minHalf) / zoom;
    hy = Math.max(hy * margin, minHalf) / zoom;
    const aspect = opts.aspect || 4 / 3;
    const half = Math.max(hy, hx / aspect); // vertical half-size that fits both
    const fov0 = opts.fov || 35;
    let dist = half / Math.tan((fov0 * Math.PI) / 360);
    let fov = fov0;
    if (opts.clear && opts.clear.centre && opts.clear.radius > 0) {
      const outside = back.dot(opts.clear.centre.clone().sub(centre)) + opts.clear.radius * 1.05;
      if (outside > dist) {
        dist = outside;
        if (!opts.fixedFov) fov = (Math.atan(half / dist) * 360) / Math.PI;
      }
    }
    const eye = centre.clone().addScaledVector(back, dist);
    return { eye, target: centre, up, right, back, dist, fov, sign, faceOn: Math.abs(cosMain) };
  }

  // Model bounds in GLB-local space (cached per loaded model).
  function knifeModelBounds() {
    const ins = knife.inset;
    if (!ins || !currentGroup) return null;
    if (ins.boundsFor === currentGroup) return ins.bounds;
    currentGroup.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(currentGroup);
    ins.boundsFor = currentGroup;
    ins.bounds = null;
    if (box.isEmpty()) return null;
    box.applyMatrix4(new THREE.Matrix4().copy(currentGroup.matrixWorld).invert());
    const sph = box.getBoundingSphere(new THREE.Sphere());
    ins.bounds = { centre: sph.center, radius: sph.radius };
    return ins.bounds;
  }

  function ensureKnifeInset() {
    if (knife.inset && knife.inset.el) return knife.inset;
    const container = document.getElementById("viewport");
    if (!container) return null;
    const el = document.createElement("div");
    el.className = "knife-inset knife-split";
    el.hidden = true;
    el.innerHTML =
      '<div class="knife-inset-head">' +
      '<span class="knife-inset-title">Side view</span>' +
      '<button type="button" class="hud-btn knife-inset-slice active" title="Crop the model at the cut plane">Slice</button>' +
      '<button type="button" class="hud-btn knife-inset-flip" title="Look from the other side of the cut">Flip</button>' +
      "</div>" +
      '<div class="knife-inset-view"></div>';
    container.appendChild(el);
    const view = el.querySelector(".knife-inset-view");
    const titleEl = el.querySelector(".knife-inset-title");
    const sliceBtn = el.querySelector(".knife-inset-slice");
    const ins = {
      el,
      view,
      titleEl,
      cam: new THREE.PerspectiveCamera(35, 4 / 3, 0.01, 100),
      shown: false,
      t: 0, // CUT-SPLIT: 0 = no split .. 1 = split in half
      tAt: 0,
      offKey: "",
      sign: 0,
      slice: true,
      flipped: false,
      sliceDist: 0,
      zoom: 1,
      bg: new THREE.Color(0x1b1719),
      boundsFor: null,
      bounds: null,
      cap: null,
    };
    knife.inset = ins;
    syncKnifeInsetLook();
    sliceBtn.addEventListener("click", () => {
      ins.slice = !ins.slice;
      sliceBtn.classList.toggle("active", ins.slice);
    });
    el.querySelector(".knife-inset-flip").addEventListener("click", () => {
      ins.flipped = !ins.flipped;
      if (ins.sign) ins.sign = -ins.sign;
    });

    const ownDrag = (e) => knife.drag && knife.drag.id === e.pointerId && knife.drag.view && knife.drag.view.inset;
    view.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      if (!knife.on || knife.drag) return;
      const v = knifeInsetView();
      if (!v) return;
      if (e.button !== 0 || !beginKnifeEditDrag(e, v)) {
        knifeSplitOrbit(e); // as in the left half: drag empty space to turn, right-drag to pan
        return;
      }
      try {
        view.setPointerCapture(e.pointerId);
      } catch (_) {}
      const dr = knife.drag;
      setKnifeHover(dr.kind === "corner" || dr.kind === "csg_handle" ? dr.corner : -1, dr.kind === "edge" ? dr.edge : -1, dr.kind === "rotate");
      view.style.cursor = "grabbing";
    });
    view.addEventListener("pointermove", (e) => {
      if (ownDrag(e)) {
        updateKnifeEditDrag(e);
        return;
      }
      if (e.buttons !== 0 || knife.drag) return;
      const v = knifeInsetView();
      if (!v) return;
      const rot = pickKnifeRotHandle(e.clientX, e.clientY, 13, v);
      const corner = rot ? -1 : pickKnifeCorner(e.clientX, e.clientY, 12, v);
      const edge = rot || corner >= 0 ? -1 : pickKnifeEdge(e.clientX, e.clientY, 9, v);
      setKnifeHover(corner, edge, rot);
      view.style.cursor = rot || edge >= 0 ? "grab" : corner >= 0 || pickKnifePlane(e.clientX, e.clientY, v) ? "move" : "default";
    });
    const end = (e) => {
      if (!ownDrag(e)) return;
      try {
        view.releasePointerCapture(e.pointerId);
      } catch (_) {}
      endKnifeEditDrag();
      view.style.cursor = "";
      setKnifeHover(-1, -1);
    };
    view.addEventListener("pointerup", end);
    view.addEventListener("pointercancel", end);
    view.addEventListener("pointerleave", () => {
      if (!knife.drag) setKnifeHover(-1, -1);
    });
    view.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        ins.zoom = Math.max(0.4, Math.min(8, ins.zoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
      },
      { passive: false }
    );
    view.addEventListener("dblclick", () => {
      ins.zoom = 1;
    });
    view.addEventListener("contextmenu", (e) => e.preventDefault());
    return ins;
  }

  // CUT-SPLIT: a press on empty space in the side view goes to the main view's orbit controls (they
  // follow the pointer on the document), so turning works the same in both halves. A click without
  // a drag lets the cut go, as a click on empty space does in the left half.
  function knifeSplitOrbit(e) {
    if (!renderer || !controls) return;
    const down = { x: e.clientX, y: e.clientY };
    if (e.button === 0) {
      const up = (u) => {
        document.removeEventListener("pointerup", up, true);
        if (u.pointerId === e.pointerId && Math.hypot(u.clientX - down.x, u.clientY - down.y) < 5) clearKnifeSelection();
      };
      document.addEventListener("pointerup", up, true);
    }
    knife.splitForward = true;
    try {
      renderer.domElement.dispatchEvent(
        new PointerEvent("pointerdown", {
          bubbles: true,
          cancelable: true,
          pointerId: e.pointerId,
          pointerType: e.pointerType || "mouse",
          button: e.button,
          buttons: e.buttons,
          clientX: e.clientX,
          clientY: e.clientY,
          screenX: e.screenX,
          screenY: e.screenY,
          ctrlKey: e.ctrlKey,
          shiftKey: e.shiftKey,
          altKey: e.altKey,
          metaKey: e.metaKey,
        })
      );
    } finally {
      knife.splitForward = false;
    }
  }

  // The inset's { camera, rect } for picks / drags, or null while it is hidden.
  function knifeInsetView() {
    const ins = knife.inset;
    if (!ins || !ins.shown) return null;
    return { camera: ins.cam, rect: ins.view.getBoundingClientRect(), inset: true };
  }

  function syncKnifeInsetLook() {
    const ins = knife.inset;
    if (ins) ins.bg.setStyle(getComputedStyle(ins.el).getPropertyValue("--knife-inset-bg").trim());
  }

  function showKnifeInset(on) {
    const ins = knife.inset;
    if (!ins || ins.shown === on) return;
    ins.shown = on;
    ins.el.hidden = !on;
    if (!on) {
      ins.zoom = 1;
      ins.flipped = false;
      if (knife.drag && knife.drag.view && knife.drag.view.inset) endKnifeEditDrag();
    }
  }

  // CUT-SPLIT: the main camera's frustum shifted by a quarter of the canvas at t = 1, so the model sits
  // in the middle of the left half at the same size
  function knifeSplitOffset(t) {
    const ins = knife.inset;
    if (!camera || !renderer || !ins) return;
    const size = renderer.getSize(new THREE.Vector2());
    const key = t > 0 ? `${size.x}x${size.y}@${t.toFixed(4)}` : "";
    if (key === ins.offKey) return;
    ins.offKey = key;
    if (t > 0) camera.setViewOffset(size.x, size.y, (size.x * t) / 4, 0, size.x, size.y);
    else camera.clearViewOffset();
  }

  // Name the direction a side-view camera looks from (model space: +Z Front, +X Right, +Y Top).
  function knifeViewDirName(back) {
    if (!back) return "";
    const b = back.clone().normalize();
    if (b.y > 0.72) return "Top";
    if (b.y < -0.72) return "Under";
    const az = ((THREE.MathUtils.radToDeg(Math.atan2(b.x, b.z)) % 360) + 360) % 360;
    const names = ["Front", "Front-right", "Right", "Back-right", "Back", "Back-left", "Left", "Front-left"];
    return names[Math.round(az / 45) % 8];
  }

  // Per frame, before the main render: slide the split in or out, aim the side camera. Returns true
  // when the side view should render.
  function updateKnifeInset() {
    const want = knife.on && !!knife.selData && !!currentGroup && !!camera && !!renderer && !!knife.group && knife.group.visible;
    if (!want && !knife.inset) return false;
    const ins = ensureKnifeInset();
    if (!ins) return false;
    const vpRect = renderer.domElement.getBoundingClientRect();
    const fits = vpRect.width >= 480 && vpRect.height >= 320;
    const goal = want && fits ? 1 : 0;
    const now = performance.now();
    const dt = ins.tAt ? Math.min(0.1, (now - ins.tAt) / 1000) : 0;
    ins.tAt = now;
    if (ins.t !== goal) {
      const step = dt / KNIFE_SPLIT_SECS;
      ins.t = goal > ins.t ? Math.min(goal, ins.t + step) : Math.max(goal, ins.t - step);
      if (!dt) ins.t = goal > ins.t ? Math.min(goal, 0.001) : ins.t; // first frame: start moving next frame
    }
    const e = ins.t < 0.5 ? 2 * ins.t * ins.t : 1 - Math.pow(-2 * ins.t + 2, 2) / 2; // ease in-out
    knifeSplitOffset(e);
    if (ins.t <= 0) {
      showKnifeInset(false);
      ins.tAt = goal ? ins.tAt : 0;
      return false;
    }
    // the right half, wiped in from the right edge with the divider
    ins.el.style.clipPath = e < 1 ? `inset(0 0 0 ${((1 - e) * 100).toFixed(2)}%)` : "";
    ins.ease = e;
    showKnifeInset(true);
    if (!want) return true; // sliding out: keep the last side camera
    // A drag that started in the side view keeps its camera still under the cursor
    if (knife.drag && knife.drag.view && knife.drag.view.inset) return true;
    currentGroup.updateMatrixWorld(true);
    const M = currentGroup.matrixWorld;
    const inv = new THREE.Matrix4().copy(M).invert();
    const mainPos = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld).applyMatrix4(inv);
    const tieDir = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0).transformDirection(inv);
    const up = new THREE.Vector3(0, 1, 0).transformDirection(inv);
    const viewDir = camera.getWorldDirection(new THREE.Vector3()).transformDirection(inv);
    const bounds = knifeModelBounds();
    const r = ins.view.getBoundingClientRect();
    const aspect = r.width > 0 && r.height > 0 ? r.width / r.height : 1;
    const pose = knifeInsetPose(knife.selData, mainPos, {
      prevSign: ins.sign ? (ins.flipped ? -ins.sign : ins.sign) : 0,
      tieDir,
      up,
      viewDir,
      aspect,
      zoom: ins.zoom,
      margin: 1.6,
      minHalf: bounds ? bounds.radius * 0.25 : 0.05,
      clear: bounds,
    });
    if (!pose) return true;
    let sign = pose.sign;
    let eyeLocal = pose.eye;
    let upLocal = pose.up;
    let backLocal = pose.back;
    if (ins.flipped) {
      sign = -sign;
      backLocal = pose.back.clone().negate();
      eyeLocal = pose.target.clone().addScaledVector(backLocal, pose.dist);
    }
    ins.sign = sign;
    if (ins.titleEl) {
      const dirName = knifeViewDirName(backLocal);
      const label = dirName ? `Side view · ${dirName}` : "Side view";
      if (ins.titleEl.textContent !== label) ins.titleEl.textContent = label;
    }
    const scale = new THREE.Vector3().setFromMatrixScale(M);
    const s = Math.max(scale.x, scale.y, scale.z) || 1;
    ins.sliceDist = pose.dist * s;
    const cam = ins.cam;
    cam.position.copy(eyeLocal).applyMatrix4(M);
    cam.up.copy(upLocal).transformDirection(M);
    cam.lookAt(pose.target.clone().applyMatrix4(M));
    cam.fov = pose.fov;
    cam.aspect = aspect;
    cam.near = Math.max(0.001, pose.dist * s * 0.01);
    cam.far = pose.dist * s + (bounds ? bounds.radius * s * 4 : 10) + 5;
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld(true);
    return true;
  }

  // Crisp pixel-art diagonal hatch cap + stencil-writing materials for the sliced cross-section.
  function ensureKnifeSliceCap() {
    const ins = knife.inset;
    if (!ins) return null;
    if (ins.cap) return ins.cap;
    const cv = document.createElement("canvas");
    cv.width = 8;
    cv.height = 8;
    const ctx = cv.getContext("2d");
    ctx.fillStyle = "#2b2126";
    ctx.fillRect(0, 0, 8, 8);
    ctx.fillStyle = "#b57c63";
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        const d = (x + y) & 7;
        if (d === 0 || d === 1) ctx.fillRect(x, y, 1, 1);
      }
    }
    const tex = new THREE.CanvasTexture(cv);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.magFilter = THREE.NearestFilter;
    tex.minFilter = THREE.NearestFilter;
    tex.generateMipmaps = false;
    tex.encoding = THREE.sRGBEncoding;

    const mkStencil = (side, zPass, skinning) =>
      new THREE.MeshBasicMaterial({
        side,
        skinning,
        colorWrite: false,
        depthWrite: false,
        depthTest: false,
        stencilWrite: true,
        stencilRef: 0,
        stencilFunc: THREE.AlwaysStencilFunc,
        stencilFail: THREE.KeepStencilOp,
        stencilZFail: THREE.KeepStencilOp,
        stencilZPass: zPass,
      });

    const capMat = new THREE.MeshBasicMaterial({
      map: tex,
      depthTest: false,
      depthWrite: false,
      stencilWrite: true,
      stencilRef: 0,
      stencilFunc: THREE.NotEqualStencilFunc,
      stencilFail: THREE.KeepStencilOp,
      stencilZFail: THREE.KeepStencilOp,
      stencilZPass: THREE.KeepStencilOp,
    });
    const capScene = new THREE.Scene();
    const capMesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), capMat);
    capMesh.frustumCulled = false;
    capScene.add(capMesh);
    const capCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    ins.cap = {
      tex,
      capScene,
      capCam,
      back: mkStencil(THREE.BackSide, THREE.IncrementWrapStencilOp, false),
      front: mkStencil(THREE.FrontSide, THREE.DecrementWrapStencilOp, false),
      backSkin: mkStencil(THREE.BackSide, THREE.IncrementWrapStencilOp, true),
      frontSkin: mkStencil(THREE.FrontSide, THREE.DecrementWrapStencilOp, true),
    };
    return ins.cap;
  }

  // Second render pass into the inset's rectangle (scissor + viewport on the same renderer).
  function renderKnifeInset() {
    const ins = knife.inset;
    if (!ins || !ins.shown) return;
    const cRect = renderer.domElement.getBoundingClientRect();
    const r = ins.view.getBoundingClientRect();
    const x = r.left - cRect.left;
    const y = cRect.bottom - r.bottom;
    if (r.width < 8 || r.height < 8) return;
    const shown = r.width * (ins.ease == null ? 1 : ins.ease); // CUT-SPLIT: the part wiped in so far
    if (shown < 1) return;
    const size = renderer.getSize(new THREE.Vector2());
    const prevColor = renderer.getClearColor(new THREE.Color());
    const prevAlpha = renderer.getClearAlpha();
    const prevAuto = renderer.autoClear;
    const mesh = selectedKnifeMesh();
    const prevDepth = mesh ? mesh.material.depthTest : true;
    if (mesh) mesh.material.depthTest = false;
    const doSlice = !!(ins.slice && ins.sliceDist > 0.005 && currentGroup);
    const fullNear = ins.cam.near;
    try {
      renderer.setScissorTest(true);
      renderer.setScissor(x + r.width - shown, y, shown, r.height);
      renderer.setViewport(x, y, r.width, r.height);
      renderer.setClearColor(ins.bg, 1);
      renderer.clear(true, true, true);
      renderer.autoClear = false;
      if (!doSlice) {
        renderer.render(scene, ins.cam);
      } else {
        const cap = ensureKnifeSliceCap();
        const knifeVis = knife.group ? knife.group.visible : false;
        const savedVis = [];
        const savedMats = [];
        try {
          // 1) Slice the scene at the exact cut plane (hardware near-plane clip).
          ins.cam.near = ins.sliceDist;
          ins.cam.updateProjectionMatrix();
          if (knife.group) knife.group.visible = false;
          renderer.render(scene, ins.cam);

          // 2) Populate the stencil buffer with the sliced mesh's exact interior cross-section.
          if (cap) {
            scene.children.forEach((ch) => {
              if (ch !== currentGroup && !ch.isLight && ch.visible) {
                savedVis.push(ch);
                ch.visible = false;
              }
            });
            currentGroup.traverse((node) => {
              if (!node.isMesh || !node.visible || node.userData.partsOverlay) return;
              savedMats.push([node, node.material, !!node.isSkinnedMesh]);
            });
            savedMats.forEach(([node, , skin]) => {
              node.material = skin ? cap.backSkin : cap.back;
            });
            renderer.render(scene, ins.cam);
            savedMats.forEach(([node, , skin]) => {
              node.material = skin ? cap.frontSkin : cap.front;
            });
            renderer.render(scene, ins.cam);
            savedMats.forEach(([node, mat]) => {
              node.material = mat;
            });
            savedMats.length = 0;

            // 3) Draw the diagonal striped cap only where stencil != 0.
            cap.tex.repeat.set(r.width / 16, r.height / 16);
            renderer.render(cap.capScene, cap.capCam);
          }

          // 4) Draw the cut quad and handles unclipped on top of the hatched cross-section.
          ins.cam.near = fullNear;
          ins.cam.updateProjectionMatrix();
          if (knife.group && knifeVis) {
            const hiddenForKnife = [];
            scene.children.forEach((ch) => {
              if (ch !== knife.group && ch.visible) {
                hiddenForKnife.push(ch);
                ch.visible = false;
              }
            });
            knife.group.visible = true;
            try {
              renderer.render(scene, ins.cam);
            } finally {
              hiddenForKnife.forEach((ch) => (ch.visible = true));
            }
          }
        } finally {
          savedMats.forEach(([node, mat]) => {
            node.material = mat;
          });
          savedVis.forEach((ch) => (ch.visible = true));
          if (knife.group) knife.group.visible = knifeVis;
          ins.cam.near = fullNear;
          ins.cam.updateProjectionMatrix();
        }
      }
    } finally {
      if (mesh) mesh.material.depthTest = prevDepth;
      renderer.autoClear = prevAuto;
      renderer.setClearColor(prevColor, prevAlpha);
      renderer.setScissorTest(false);
      renderer.setViewport(0, 0, size.x, size.y);
    }
  }
  /* ==== /KNIFE-INSET ==== */

