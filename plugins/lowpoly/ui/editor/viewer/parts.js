  /* ==== PROPS-PARTS: part highlight, live test rotation and pivot gizmo (Props mode) ==== */
  // Works on the skinned prop preview (one bone per part, named after the part). The app feeds
  // the part list with setPartsData(); the viewer keeps selection / gizmo across model reloads.
  const partsView = {
    parts: [],
    byId: new Map(),
    hover: null,
    selected: [],
    primary: null,
    gizmoOn: false,
    overlays: [],
    gizmo: null,
    drag: null,
    touched: new Map(), // bone -> {q, p} rest copies for the test rotation
    listeners: false,
    pickEnabled: false,
    down: null,
  };
  const PARTS_COLOR_SEL = 0xffc94a;
  const PARTS_COLOR_HOVER = 0x6bc2ff;

  function partsSkinnedMeshes() {
    const out = [];
    if (!currentGroup) return out;
    currentGroup.traverse((n) => {
      if (n.isSkinnedMesh && !n.userData.partsOverlay && n.skeleton) out.push(n);
    });
    return out;
  }

  function partsBone(name) {
    if (!name) return null;
    for (const m of partsSkinnedMeshes()) {
      const b = m.skeleton.bones.find((x) => x.name === name);
      if (b) return b;
    }
    return null;
  }

  function partsDominantBones(mesh) {
    if (mesh.userData.partsDominant) return mesh.userData.partsDominant;
    const si = mesh.geometry.attributes.skinIndex;
    const sw = mesh.geometry.attributes.skinWeight;
    const n = si ? si.count : 0;
    const dom = new Int16Array(n);
    for (let i = 0; i < n; i++) {
      let best = 0;
      let bw = -1;
      for (let k = 0; k < 4; k++) {
        const w = sw.getComponent ? sw.getComponent(i, k) : sw.array[i * 4 + k];
        if (w > bw) {
          bw = w;
          best = si.getComponent ? si.getComponent(i, k) : si.array[i * 4 + k];
        }
      }
      dom[i] = best;
    }
    mesh.userData.partsDominant = dom;
    return dom;
  }

  function partsBoneNames(ids) {
    const names = new Set();
    for (const id of ids) {
      const p = partsView.byId.get(id);
      if (p && Array.isArray(p.bones)) p.bones.forEach((b) => names.add(b));
    }
    return names;
  }

  function partsClearOverlays() {
    for (const ov of partsView.overlays) {
      if (ov.parent) ov.parent.remove(ov);
      if (ov.material) ov.material.dispose();
    }
    partsView.overlays = [];
  }

  function partsAddOverlay(ids, color, opacity) {
    const names = partsBoneNames(ids);
    if (!names.size) return;
    for (const mesh of partsSkinnedMeshes()) {
      const bones = mesh.skeleton.bones;
      const want = new Set();
      bones.forEach((b, i) => {
        if (names.has(b.name)) want.add(i);
      });
      if (!want.size) continue;
      const dom = partsDominantBones(mesh);
      const g = mesh.geometry;
      const idx = g.index ? g.index.array : null;
      const triCount = idx ? idx.length / 3 : g.attributes.position.count / 3;
      const out = [];
      for (let t = 0; t < triCount; t++) {
        const a = idx ? idx[t * 3] : t * 3;
        const b = idx ? idx[t * 3 + 1] : t * 3 + 1;
        const c = idx ? idx[t * 3 + 2] : t * 3 + 2;
        if (want.has(dom[a]) && want.has(dom[b]) && want.has(dom[c])) out.push(a, b, c);
      }
      if (!out.length) continue;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", g.attributes.position);
      geo.setAttribute("skinIndex", g.attributes.skinIndex);
      geo.setAttribute("skinWeight", g.attributes.skinWeight);
      const maxIdx = out.reduce((m, v) => (v > m ? v : m), 0);
      geo.setIndex(new THREE.BufferAttribute(maxIdx > 65535 ? new Uint32Array(out) : new Uint16Array(out), 1));
      const mat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity,
        depthWrite: false,
        skinning: true, // three r128
        polygonOffset: true,
        polygonOffsetFactor: -2,
        polygonOffsetUnits: -2,
      });
      const ov = new THREE.SkinnedMesh(geo, mat);
      ov.userData.partsOverlay = true;
      ov.frustumCulled = false;
      ov.renderOrder = 6;
      ov.position.copy(mesh.position);
      ov.quaternion.copy(mesh.quaternion);
      ov.scale.copy(mesh.scale);
      mesh.parent.add(ov);
      ov.bindMode = mesh.bindMode;
      ov.bind(mesh.skeleton, mesh.bindMatrix);
      partsView.overlays.push(ov);
    }
  }

  function partsRefreshOverlays() {
    partsClearOverlays();
    if (partsView.touched.size || !currentGroup || !partsView.parts.length) return;
    const sel = partsView.selected.filter((id) => partsView.byId.has(id));
    if (sel.length) partsAddOverlay(sel, PARTS_COLOR_SEL, 0.42);
    if (partsView.hover && !sel.includes(partsView.hover)) partsAddOverlay([partsView.hover], PARTS_COLOR_HOVER, 0.38);
  }

  function partsModelSize() {
    if (!currentGroup) return 1;
    const box = new THREE.Box3().setFromObject(currentGroup);
    if (box.isEmpty()) return 1;
    return box.getSize(new THREE.Vector3()).length() || 1;
  }

  function partsDisposeGizmo() {
    if (!partsView.gizmo) return;
    scene.remove(partsView.gizmo);
    partsView.gizmo.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose();
    });
    partsView.gizmo = null;
  }

  function partsBuildGizmo() {
    partsDisposeGizmo();
    const p = partsView.byId.get(partsView.primary);
    if (partsView.touched.size || !partsView.gizmoOn || !p || !currentGroup) return;
    const size = partsModelSize();
    const g = new THREE.Group();
    g.renderOrder = 1000;
    const onTop = (m) => {
      m.depthTest = false;
      m.depthWrite = false;
      m.transparent = true;
      return m;
    };
    const r = Math.max(size * 0.012, 0.004);
    const knob = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 8), onTop(new THREE.MeshBasicMaterial({ color: PARTS_COLOR_SEL })));
    knob.renderOrder = 1002;
    knob.name = "partsPivotKnob";
    const ringR = r * 3.2;
    const ring = new THREE.Mesh(new THREE.TorusGeometry(ringR, r * 0.22, 6, 32), onTop(new THREE.MeshBasicMaterial({ color: 0xff8a4c, opacity: 0.9 })));
    ring.renderOrder = 1001;
    const len = Math.max(size * 0.22, r * 8);
    const axisGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, -len, 0), new THREE.Vector3(0, len, 0)]);
    const axisLine = new THREE.Line(axisGeo, onTop(new THREE.LineBasicMaterial({ color: 0xff8a4c })));
    axisLine.renderOrder = 1001;
    const cone = new THREE.Mesh(new THREE.ConeGeometry(r * 0.9, r * 3, 10), onTop(new THREE.MeshBasicMaterial({ color: 0xff8a4c })));
    cone.position.set(0, len, 0);
    cone.renderOrder = 1001;
    // Ring lies in the plane perpendicular to the axis (local Y of the axis frame).
    ring.rotation.x = Math.PI / 2;
    const axisFrame = new THREE.Group();
    axisFrame.name = "partsAxisFrame";
    axisFrame.add(axisLine, cone, ring);
    g.add(axisFrame, knob);
    scene.add(g);
    partsView.gizmo = g;
    partsTick();
  }

  // Pivot (GLB space) and axis (GLB space) of a part right now: from its bone if the model has one.
  function partsCurrentFrame(p) {
    const bone = partsBone(p.bones && p.bones[0]);
    const pos = new THREE.Vector3();
    const axis = new THREE.Vector3();
    if (bone) {
      bone.getWorldPosition(pos);
      const la = p.bone_axis_local || p.axis || [0, 1, 0];
      const q = new THREE.Quaternion();
      bone.getWorldQuaternion(q);
      axis.set(la[0], la[1], la[2]).applyQuaternion(q).normalize();
      return { pos, axis, bone };
    }
    pos.set(p.pivot[0], p.pivot[1], p.pivot[2]);
    if (currentGroup) currentGroup.localToWorld(pos);
    axis.set(p.axis[0], p.axis[1], p.axis[2]);
    if (currentGroup) axis.applyQuaternion(currentGroup.getWorldQuaternion(new THREE.Quaternion())).normalize();
    return { pos, axis, bone: null };
  }

  function partsTick() {
    const g = partsView.gizmo;
    const p = partsView.byId.get(partsView.primary);
    if (!g || !p) return;
    if (partsView.drag) return; // the drag writes the knob position itself
    const fr = partsCurrentFrame(p);
    g.position.copy(fr.pos);
    const frame = g.getObjectByName("partsAxisFrame");
    if (frame) frame.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), fr.axis);
  }

  function partsAfterLoad() {
    partsView.touched.clear();
    partsView.drag = null;
    ptAfterLoad(); // GRAB-PART
    if (!partsView.parts.length) return;
    partsRefreshOverlays();
    partsBuildGizmo();
    partsAttachListeners();
  }

  function partsDisposeView() {
    ptDispose(); // GRAB-PART
    partsClearOverlays();
    partsDisposeGizmo();
    partsView.touched.clear();
    partsView.drag = null;
  }

  function setPartsData(parts) {
    partsView.parts = Array.isArray(parts) ? parts : [];
    partsView.byId = new Map(partsView.parts.map((p) => [p.id, p]));
    partsView.selected = partsView.selected.filter((id) => partsView.byId.has(id));
    if (partsView.primary && !partsView.byId.has(partsView.primary)) partsView.primary = null;
    partsRefreshOverlays();
    partsBuildGizmo();
    partsAttachListeners();
  }

  function setPartSelection(ids, primary) {
    partsView.selected = (Array.isArray(ids) ? ids : ids ? [ids] : []).filter((id) => partsView.byId.has(id));
    partsView.primary = primary !== undefined ? primary : partsView.selected[0] || null;
    partsRefreshOverlays();
    partsBuildGizmo();
  }

  function setPartHover(id) {
    const next = id && partsView.byId.has(id) ? id : null;
    if (next === partsView.hover) return;
    partsView.hover = next;
    partsRefreshOverlays();
  }

  function setPartGizmo(on) {
    partsView.gizmoOn = !!on;
    partsBuildGizmo();
  }

  function setPartPicking(on) {
    partsView.pickEnabled = !!on;
    partsAttachListeners();
  }

  function partsRestore(bone) {
    const t = partsView.touched.get(bone);
    if (!t) return;
    bone.quaternion.copy(t.q);
    bone.position.copy(t.p);
  }

  function partsEnsureRestPose() {
    if (mixer && activeAction) {
      playAnimation("bind");
      notifyAnimationState("parts-bind"); // ANIM-PAUSE
      if (typeof LiteViewer.onPartsStoppedAnimation === "function") LiteViewer.onPartsStoppedAnimation();
    }
  }

  // Rotate the part's bone by `deg` about its axis (degrees). null / 0 restores the rest pose.
  function setPartTestAngle(id, deg) {
    const p = partsView.byId.get(id);
    const bone = p ? partsBone(p.bones && p.bones[0]) : null;
    if (!bone) return false;
    if (!deg) {
      resetPartTest();
      return true;
    }
    partsEnsureRestPose();
    if (!partsView.touched.has(bone)) {
      partsView.touched.set(bone, { q: bone.quaternion.clone(), p: bone.position.clone() });
      partsClearOverlays();
      partsDisposeGizmo();
      ptRefresh();
    }
    const rest = partsView.touched.get(bone);
    const la = p.bone_axis_local || [0, 1, 0];
    const dq = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(la[0], la[1], la[2]).normalize(), THREE.MathUtils.degToRad(Number(deg) || 0));
    bone.quaternion.copy(rest.q).multiply(dq);
    bone.updateMatrixWorld(true);
    return true;
  }

  function resetPartTest() {
    if (!partsView.touched.size) return;
    for (const bone of partsView.touched.keys()) partsRestore(bone);
    partsView.touched.clear();
    ptRefresh();
    partsRefreshOverlays();
    partsBuildGizmo();
    if (currentGroup) currentGroup.updateMatrixWorld(true);
  }

  function partsScreenOf(world) {
    const rect = renderer.domElement.getBoundingClientRect();
    const v = world.clone().project(camera);
    return { x: rect.left + (v.x * 0.5 + 0.5) * rect.width, y: rect.top + (-v.y * 0.5 + 0.5) * rect.height, z: v.z };
  }

  function partsRay(clientX, clientY) {
    const rect = renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    const rc = new THREE.Raycaster();
    rc.setFromCamera(ndc, camera);
    return rc;
  }

  function partsPickAt(clientX, clientY) {
    if (!currentGroup) return null;
    const rc = partsRay(clientX, clientY);
    const meshes = partsSkinnedMeshes();
    const hits = rc.intersectObjects(meshes, false);
    if (!hits.length || !hits[0].face) return null;
    const mesh = hits[0].object;
    const dom = partsDominantBones(mesh);
    const boneName = mesh.skeleton.bones[dom[hits[0].face.a]] ? mesh.skeleton.bones[dom[hits[0].face.a]].name : null;
    const part = partsView.parts.find((p) => Array.isArray(p.bones) && p.bones.includes(boneName));
    return part ? part.id : null;
  }

  function partsAttachListeners() {
    if (partsView.listeners || !renderer || !renderer.domElement) return;
    partsView.listeners = true;
    const dom = renderer.domElement;
    dom.addEventListener(
      "pointerdown",
      (e) => {
        if (mirrorAdjust.adjusting) return;
        if (e.button !== 0 || knife.on || (brush.tool !== "orbit" && !partModeActive()) || !partsView.parts.length) return;
        const p = partsView.byId.get(partsView.primary);
        if (partsView.gizmo && p) {
          const fr = partsCurrentFrame(p);
          const s = partsScreenOf(fr.pos);
          if (Math.hypot(e.clientX - s.x, e.clientY - s.y) <= 12 && s.z < 1) {
            e.stopImmediatePropagation();
            e.preventDefault();
            try {
              dom.setPointerCapture(e.pointerId);
            } catch (_) {}
            resetPartTest();
            partsEnsureRestPose();
            // Slide in the plane perpendicular to the rotation axis (moving a pivot along its own axis
            // changes nothing); fall back to the screen plane when that plane is seen edge-on.
            const view = new THREE.Vector3();
            camera.getWorldDirection(view);
            const normal = Math.abs(fr.axis.dot(view)) > 0.3 ? fr.axis.clone() : view;
            partsView.drag = {
              id: p.id,
              pointerId: e.pointerId,
              plane: new THREE.Plane().setFromNormalAndCoplanarPoint(normal, fr.pos.clone()),
              start: fr.pos.clone(),
              bone: fr.bone,
              last: fr.pos.clone(),
            };
            if (controls) controls.enabled = false;
            dom.style.cursor = "grabbing";
            return;
          }
        }
        if (partsView.pickEnabled) partsView.down = { x: e.clientX, y: e.clientY, id: e.pointerId };
      },
      { capture: true }
    );
    dom.addEventListener(
      "pointermove",
      (e) => {
        if (mirrorAdjust.adjusting) return;
        const d = partsView.drag;
        if (!d || d.pointerId !== e.pointerId) {
          if (!d && partsView.gizmo && e.buttons === 0 && (brush.tool === "orbit" || partModeActive()) && !knife.on) {
            const p = partsView.byId.get(partsView.primary);
            if (p) {
              const s = partsScreenOf(partsCurrentFrame(p).pos);
              const over = Math.hypot(e.clientX - s.x, e.clientY - s.y) <= 12;
              if (over) dom.style.cursor = "grab";
              else if (dom.style.cursor === "grab") dom.style.cursor = "";
            }
          }
          return;
        }
        e.stopImmediatePropagation();
        const hit = new THREE.Vector3();
        if (!partsRay(e.clientX, e.clientY).ray.intersectPlane(d.plane, hit)) return;
        d.last.copy(hit);
        partsView.gizmo.position.copy(hit);
        // Live preview: move the bone head, keep its children where they are, rebind in place.
        if (d.bone) {
          const kids = d.bone.children.filter((c) => c.isBone);
          const kidWorld = kids.map((c) => c.getWorldPosition(new THREE.Vector3()));
          const parentObj = d.bone.parent;
          const local = parentObj ? parentObj.worldToLocal(hit.clone()) : hit.clone();
          d.bone.position.copy(local);
          d.bone.updateMatrixWorld(true);
          kids.forEach((c, i) => {
            c.position.copy(d.bone.worldToLocal(kidWorld[i].clone()));
          });
          d.bone.updateMatrixWorld(true);
          for (const m of partsSkinnedMeshes()) m.skeleton.calculateInverses();
        }
      },
      { capture: true }
    );
    const end = (e) => {
      const d = partsView.drag;
      if (d && d.pointerId === e.pointerId) {
        e.stopImmediatePropagation();
        try {
          dom.releasePointerCapture(e.pointerId);
        } catch (_) {}
        partsView.drag = null;
        if (controls) controls.enabled = true;
        dom.style.cursor = "";
        const moved = d.last.distanceTo(d.start) > 1e-6;
        if (moved && typeof LiteViewer.onPartPivotDragged === "function") {
          const glb = currentGroup ? currentGroup.worldToLocal(d.last.clone()) : d.last.clone();
          LiteViewer.onPartPivotDragged(d.id, [glb.x, glb.y, glb.z]);
        }
        return;
      }
      const dn = partsView.down;
      partsView.down = null;
      if (dn && dn.id === e.pointerId && Math.hypot(e.clientX - dn.x, e.clientY - dn.y) < 5 && partsView.pickEnabled) {
        const id = partsPickAt(e.clientX, e.clientY);
        if (typeof LiteViewer.onPartPicked === "function") LiteViewer.onPartPicked(id, { additive: e.ctrlKey || e.metaKey || e.shiftKey });
      }
    };
    dom.addEventListener("pointerup", end, { capture: true });
    dom.addEventListener("pointercancel", end, { capture: true });
  }

  // GRAB-PART: the pivot dot is under the cursor (it drags itself, before Part mode's own handles)
  function partsKnobAt(x, y) {
    const p = partsView.byId.get(partsView.primary);
    if (!partsView.gizmo || !p || !camera || !renderer) return false;
    const s = partsScreenOf(partsCurrentFrame(p).pos);
    return Math.hypot(x - s.x, y - s.y) <= 12 && s.z < 1;
  }

  function getPartsViewState() {
    const p = partsView.byId.get(partsView.primary);
    let gizmoScreen = null;
    if (partsView.gizmo && p && camera && renderer) {
      const s = partsScreenOf(partsCurrentFrame(p).pos);
      gizmoScreen = { x: s.x, y: s.y };
    }
    return {
      parts: partsView.parts.length,
      selected: partsView.selected.slice(),
      primary: partsView.primary,
      hover: partsView.hover,
      overlays: partsView.overlays.length,
      gizmo: !!partsView.gizmo,
      gizmoScreen,
      testing: partsView.touched.size,
    };
  }

