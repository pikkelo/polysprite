  /* ==== WEIGHT-PAINT ==== */
  // Weights tool (H): touch up the auto-rig's skin weights. Works on the paused, posed mesh: the hit
  // is mapped to bind space by hitToBindSpace (ANIM-PAUSE), so you scrub to the frame that looks
  // broken, paint, and the skinned mesh follows live (skinIndex / skinWeight are edited in place).
  // Rows stay glTF-legal after every dab: at most 4 influences, the weakest pruned, the rest
  // renormalised (taken from / given to the other unlocked bones proportionally). Locked bones keep
  // their weight. Brush modes: add / subtract / replace (towards Value) / smooth (every bone with the
  // neighbours: the joint-collapse fix) / blur (only the picked bone, 2 rings: a softer seam) /
  // part (click: the whole connected piece to the bone, e.g. a hat onto Head). Mirror X paints the
  // L <-> R bone on the other side. Heatmap: the picked bone's weight, blue 0 -> red 1, texture dimmed.
  // Save Edits sends the changed rows (exportWeights) to /mesh/weights/save: the engine keeps them as
  // per-vertex overrides (weight_fixes.npz) and re-applies them after every re-rig.
  const weightHeatmapUniform = { value: 0.0 };
  const WP_MAX_INF = 4;
  const WP_EPS = 1e-4;
  const WP_DAB_SPACING = 0.3;
  const WP_SMOOTH_SEED_W = 0.5; // WEIGHTS-POLISH: Smooth keeps support (weightpaint.SMOOTH_SEED_W)
  let wpSmoothMax = null; // WEIGHTS-POLISH: scratch row for wpNeighbourMean's maxOut
  const WP_FRIENDLY = {
    Hips: "Hips", Spine: "Spine", Spine1: "Spine 2", Spine2: "Chest", Neck: "Neck", Head: "Head",
    Shoulder: "Shoulder", Arm: "UpperArm", ForeArm: "Forearm", Hand: "Hand",
    UpLeg: "Thigh", Leg: "Shin", Foot: "Foot", ToeBase: "Toe",
  };
  const WP_MODE_COLORS = { add: 0xef4444, subtract: 0x3b82f6, replace: 0xfacc15, smooth: 0x22c55e, blur: 0x2dd4bf, part: 0xe879f9 };
  const wpState = {
    sel: -1,
    selName: null, // kept across reloads (Save Edits reloads the mesh)
    mode: "add",
    value: 0.5,
    lockedNames: new Set(),
    flex: { on: false, t: 0, bone: null, base: null, last: null, axis: new THREE.Vector3(0, 0, 1), amp: 0.6 },
    markers: null,
    selMarker: null,
    hoverKey: "",
    partKey: "", // WEIGHTS-POLISH: what the Part hover preview shows now
  };
  // BUGBASH-F11: New / Load starts another project: forget the bone pick and locks kept across reloads
  function resetWeightPaintSession() {
    wpState.selName = null;
    wpState.lockedNames.clear();
  }
  const _wpQ = new THREE.Quaternion();
  const _wpV = new THREE.Vector3();
  const _wpA = new THREE.Vector3();
  const _wpB = new THREE.Vector3();
  const _wpC = new THREE.Vector3();

  function wpToken(name) {
    return String(name || "").replace(/^.*[:|]/, "").replace(/^mixamorig[0-9_]*/i, "");
  }

  function wpSideOf(tok) {
    if (/^Left/.test(tok) || /[._\-]L$/i.test(tok) || /_l$/.test(tok)) return "L";
    if (/^Right/.test(tok) || /[._\-]R$/i.test(tok) || /_r$/.test(tok)) return "R";
    return "";
  }

  function wpLabel(name) {
    let tok = wpToken(name);
    const m = /^(Left|Right)(.+)$/.exec(tok);
    let side = "";
    if (m) {
      side = m[1] === "Left" ? ".L" : ".R";
      tok = m[2];
    }
    return (WP_FRIENDLY[tok] || tok) + side;
  }

  function wpMirrorName(name) {
    const s = String(name || "");
    if (/Left/.test(s)) return s.replace("Left", "Right");
    if (/Right/.test(s)) return s.replace("Right", "Left");
    if (/left/.test(s)) return s.replace("left", "right");
    if (/right/.test(s)) return s.replace("right", "left");
    const m = /([._\-\s])([LRlr])$/.exec(s);
    if (m) return s.slice(0, m.index + 1) + { L: "R", R: "L", l: "r", r: "l" }[m[2]];
    return s;
  }

  function wpGroupOf(name) {
    const tok = wpToken(name);
    const side = wpSideOf(tok);
    const t = tok.replace(/^(Left|Right)/, "");
    if (/^(Head|Neck|Eye|Jaw)/i.test(t)) return "head";
    if (/(Shoulder|Arm|Hand|Thumb|Index|Middle|Ring|Pinky|Finger)/i.test(t)) return side ? "arm" + side : "extra";
    if (/(UpLeg|Leg|Foot|Toe)/i.test(t)) return side ? "leg" + side : "extra";
    if (/^(Hips|Spine|Chest|Pelvis|Root)/i.test(t)) return "body";
    return "extra";
  }

  // Build model.wp from the skinned mesh records: global J / W rows (the geometry's skinIndex /
  // skinWeight become views into them), bone table, heat attribute.
  function wpAttachModel(model) {
    wpDetach();
    if (!model || !model.meshRecords) return;
    let skeleton = null;
    for (const rec of model.meshRecords) {
      if (rec.mesh && rec.mesh.isSkinnedMesh && rec.mesh.skeleton && rec.mesh.geometry.attributes.skinIndex) {
        skeleton = rec.mesh.skeleton;
        break;
      }
    }
    if (!skeleton || !skeleton.bones || !skeleton.bones.length) {
      model.wp = null;
      return;
    }
    const N = model.totalVerts;
    const J = new Uint16Array(N * 4);
    const W = new Float32Array(N * 4);
    const paintable = new Uint8Array(N);
    const recs = [];
    for (const rec of model.meshRecords) {
      const g = rec.mesh && rec.mesh.geometry;
      const si = g && g.attributes.skinIndex;
      const sw = g && g.attributes.skinWeight;
      const ok = !!(rec.mesh.isSkinnedMesh && rec.mesh.skeleton && si && sw &&
        (rec.mesh.skeleton === skeleton || rec.mesh.skeleton.bones.length === skeleton.bones.length));
      const off = rec.vertexOffset;
      if (ok) {
        for (let i = 0; i < rec.vertexCount; i++) {
          const b = (off + i) * 4;
          J[b] = si.getX(i); J[b + 1] = si.getY(i); J[b + 2] = si.getZ(i); J[b + 3] = si.getW(i);
          W[b] = sw.getX(i); W[b + 1] = sw.getY(i); W[b + 2] = sw.getZ(i); W[b + 3] = sw.getW(i);
          paintable[off + i] = 1;
        }
        // views into the global rows: a write to J / W is the attribute's data (needsUpdate uploads it)
        const jAttr = new THREE.BufferAttribute(J.subarray(off * 4, (off + rec.vertexCount) * 4), 4);
        const wAttr = new THREE.BufferAttribute(W.subarray(off * 4, (off + rec.vertexCount) * 4), 4);
        g.setAttribute("skinIndex", jAttr);
        g.setAttribute("skinWeight", wAttr);
        recs.push({ rec, jAttr, wAttr });
      }
      if (g) {
        const heat = new THREE.BufferAttribute(new Float32Array(rec.vertexCount), 1);
        g.setAttribute("_wheat", heat);
        rec.wpHeat = heat;
        // WEIGHTS-POLISH: Part hover preview (1 = the click would take this vertex)
        const selA = new THREE.BufferAttribute(new Float32Array(rec.vertexCount), 1);
        g.setAttribute("_wsel", selA);
        rec.wpSel = selA;
      }
    }
    const bones = skeleton.bones.map((bone, i) => ({
      idx: i,
      bone,
      name: bone.name,
      label: wpLabel(bone.name),
      group: wpGroupOf(bone.name),
      side: wpSideOf(wpToken(bone.name)),
      parent: skeleton.bones.indexOf(bone.parent),
      mirror: i,
    }));
    const byName = new Map(bones.map((b) => [b.name, b.idx]));
    for (const b of bones) {
      const m = byName.get(wpMirrorName(b.name));
      b.mirror = m === undefined ? b.idx : m;
    }
    // Bind-pose joint positions (from the inverse bind matrices, independent of the current pose)
    const bindPos = skeleton.boneInverses.map((inv) => new THREE.Vector3().setFromMatrixPosition(new THREE.Matrix4().copy(inv).invert()));
    const bindQuat = skeleton.boneInverses.map((inv) => {
      const m = new THREE.Matrix4().copy(inv).invert();
      const q = new THREE.Quaternion();
      m.decompose(new THREE.Vector3(), q, new THREE.Vector3());
      return q;
    });
    for (const b of bones) {
      const kids = bones.filter((k) => k.parent === b.idx);
      let dir = null;
      if (kids.length) dir = bindPos[kids[0].idx].clone().sub(bindPos[b.idx]);
      else if (b.parent >= 0) dir = bindPos[b.idx].clone().sub(bindPos[b.parent]);
      if (!dir || dir.lengthSq() < 1e-10) dir = new THREE.Vector3(0, 1, 0);
      dir.normalize();
      // arms swing up / down in the front plane, everything else bends forward / back
      const axisWorld = Math.abs(dir.x) > 0.6 ? new THREE.Vector3(0, 0, dir.x > 0 ? 1 : -1) : new THREE.Vector3(1, 0, 0);
      b.flexAxis = axisWorld.applyQuaternion(bindQuat[b.idx].clone().invert()).normalize();
      b.hasKids = kids.length > 0;
    }
    model.wp = {
      skeleton, bones, J, W, paintable, recs,
      initJ: new Uint16Array(J),
      initW: new Float32Array(W),
      locked: new Set(),
    };
    for (const b of bones) if (wpState.lockedNames.has(b.name)) model.wp.locked.add(b.idx);
    let sel = wpState.selName ? byName.get(wpState.selName) : undefined;
    if (sel === undefined) {
      const arm = bones.find((b) => /LeftArm$/.test(b.name)) || bones.find((b) => b.group === "armL");
      sel = arm ? arm.idx : 0;
    }
    wpState.sel = sel;
    wpState.selName = bones[sel] ? bones[sel].name : null;
    wpBuildMarkers(model);
    wpWriteHeat(model);
    wpNotifyBone();
  }

  function wpDetach() {
    wpStopFlex();
    for (const key of ["markers", "selMarker"]) {
      const obj = wpState[key];
      if (obj) {
        if (scene) scene.remove(obj);
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) obj.material.dispose();
        wpState[key] = null;
      }
    }
    wpState.hoverKey = "";
    wpState.partKey = ""; // WEIGHTS-POLISH
  }

  function wpReady(model = editModel) {
    return !!(model && model.wp && model.wp.bones.length);
  }

  // Joint markers: one square per bone at its posed head (color = side), the picked one framed white.
  function wpBuildMarkers(model) {
    if (!scene || !wpReady(model)) return;
    const n = model.wp.bones.length;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    const col = new Float32Array(n * 3);
    const tint = { L: [0.22, 0.74, 0.97], R: [0.98, 0.44, 0.52], "": [0.98, 0.75, 0.14] };
    model.wp.bones.forEach((b, i) => {
      const c = b.group === "extra" ? [0.78, 0.52, 0.98] : tint[b.side] || tint[""];
      col.set(c, i * 3);
    });
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const pts = new THREE.Points(g, new THREE.PointsMaterial({ size: 9, sizeAttenuation: false, vertexColors: true, depthTest: false, depthWrite: false, transparent: true }));
    pts.renderOrder = 1001;
    pts.frustumCulled = false;
    const sg = new THREE.BufferGeometry();
    sg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
    const sel = new THREE.Points(sg, new THREE.PointsMaterial({ size: 15, sizeAttenuation: false, color: 0xffffff, depthTest: false, depthWrite: false, transparent: true }));
    sel.renderOrder = 1000;
    sel.frustumCulled = false;
    pts.visible = sel.visible = brush.tool === "weights";
    scene.add(pts);
    scene.add(sel);
    wpState.markers = pts;
    wpState.selMarker = sel;
  }

  function wpSyncMarkers() {
    const model = editModel;
    const on = brush.tool === "weights" && wpReady(model);
    if (wpState.markers) wpState.markers.visible = on;
    if (wpState.selMarker) wpState.selMarker.visible = on && wpState.sel >= 0;
    if (!on || !wpState.markers) return;
    const pa = wpState.markers.geometry.attributes.position;
    model.wp.bones.forEach((b, i) => {
      b.bone.getWorldPosition(_wpV);
      pa.setXYZ(i, _wpV.x, _wpV.y, _wpV.z);
    });
    pa.needsUpdate = true;
    if (wpState.sel >= 0 && wpState.selMarker) {
      const sp = wpState.selMarker.geometry.attributes.position;
      sp.setXYZ(0, pa.getX(wpState.sel), pa.getY(wpState.sel), pa.getZ(wpState.sel));
      sp.needsUpdate = true;
    }
  }

  // Per frame: flex the picked bone on top of the paused pose, keep the markers on the joints.
  function wpTick(dt) {
    const f = wpState.flex;
    if (f.on && f.bone) {
      // the mixer rewrites animated bones every frame: what it wrote is the pose to flex around
      if (!f.last || !f.bone.quaternion.equals(f.last)) f.base = f.bone.quaternion.clone();
      f.t += dt;
      const ang = Math.sin(f.t * Math.PI * 2 * 0.55) * f.amp;
      f.bone.quaternion.copy(f.base).multiply(_wpQ.setFromAxisAngle(f.axis, ang));
      if (!f.last) f.last = new THREE.Quaternion();
      f.last.copy(f.bone.quaternion);
    }
    if (brush.tool === "weights") wpSyncMarkers();
  }

  function wpStopFlex() {
    const f = wpState.flex;
    if (f.bone && f.last && f.base && f.bone.quaternion.equals(f.last)) f.bone.quaternion.copy(f.base);
    f.on = false;
    f.bone = null;
    f.base = null;
    f.last = null;
  }

  function setWeightFlex(on) {
    const model = editModel;
    wpStopFlex();
    if (!on || !wpReady(model) || wpState.sel < 0) {
      wpNotifyBone();
      return false;
    }
    const b = model.wp.bones[wpState.sel];
    const f = wpState.flex;
    f.on = true;
    f.t = 0;
    f.bone = b.bone;
    f.axis.copy(b.flexAxis || new THREE.Vector3(1, 0, 0));
    f.amp = /Head|Neck/i.test(b.name) ? 0.45 : 0.65;
    wpNotifyBone();
    return true;
  }

  function wpNotifyBone() {
    if (typeof LiteViewer.onWeightBoneChanged === "function") LiteViewer.onWeightBoneChanged(getWeightInfo());
  }

  function getWeightInfo() {
    const model = editModel;
    const ready = wpReady(model);
    const b = ready && wpState.sel >= 0 ? model.wp.bones[wpState.sel] : null;
    return {
      ready,
      sel: ready ? wpState.sel : -1,
      label: b ? b.label : null,
      name: b ? b.name : null,
      locked: !!(b && model.wp.locked.has(b.idx)),
      lockedCount: ready ? model.wp.locked.size : 0,
      flex: !!wpState.flex.on,
      mode: wpState.mode,
      value: wpState.value,
      changedVerts: ready ? wpChangedCount(model) : 0,
    };
  }

  function getWeightBones() {
    const model = editModel;
    if (!wpReady(model)) return [];
    const rect = renderer && camera ? renderer.domElement.getBoundingClientRect() : null;
    return model.wp.bones.map((b) => {
      let screen = null; // posed joint in client px (agents / tests aim the brush with it)
      if (rect) {
        b.bone.getWorldPosition(_wpV);
        _wpV.project(camera);
        if (_wpV.z <= 1) screen = { x: rect.left + (_wpV.x * 0.5 + 0.5) * rect.width, y: rect.top + (-_wpV.y * 0.5 + 0.5) * rect.height };
      }
      return {
        idx: b.idx, name: b.name, label: b.label, group: b.group, side: b.side, parent: b.parent, mirror: b.mirror,
        locked: model.wp.locked.has(b.idx), screen,
      };
    });
  }

  function selectWeightBone(idx) {
    const model = editModel;
    if (!wpReady(model)) return false;
    const i = Number(idx);
    if (!(i >= 0 && i < model.wp.bones.length)) return false;
    const flexOn = wpState.flex.on;
    wpState.sel = i;
    wpState.selName = model.wp.bones[i].name;
    wpWriteHeat(model);
    if (flexOn) setWeightFlex(true);
    else wpNotifyBone();
    return true;
  }

  function toggleWeightLock(idx = wpState.sel) {
    const model = editModel;
    if (!wpReady(model) || idx < 0) return false;
    const b = model.wp.bones[idx];
    if (!b) return false;
    if (model.wp.locked.has(idx)) {
      model.wp.locked.delete(idx);
      wpState.lockedNames.delete(b.name);
    } else {
      model.wp.locked.add(idx);
      wpState.lockedNames.add(b.name);
    }
    wpNotifyBone();
    return model.wp.locked.has(idx);
  }

  function setWeightOptions(opts = {}) {
    if (opts && ["add", "subtract", "replace", "smooth", "blur", "part"].includes(opts.mode)) wpState.mode = opts.mode;
    if (wpState.mode !== "part") wpClearPartPreview(); // WEIGHTS-POLISH
    if (opts && opts.value !== undefined && Number.isFinite(Number(opts.value))) wpState.value = Math.max(0, Math.min(1, Number(opts.value)));
    if (brush.tool === "weights" && brushRing && brushRing.material) brushRing.material.color.setHex(WP_MODE_COLORS[wpState.mode] || 0xef4444);
    return getWeightInfo();
  }

  // Heat attribute: the picked bone's weight per vertex (+ its mirror twin while Mirror X is on).
  function wpWriteHeat(model) {
    if (!wpReady(model)) return;
    const { J, W, bones } = model.wp;
    const sel = wpState.sel;
    const mir = brush.mirrorX && sel >= 0 ? bones[sel].mirror : -1;
    for (const rec of model.meshRecords) {
      const heat = rec.wpHeat;
      if (!heat) continue;
      const a = heat.array;
      for (let i = 0; i < rec.vertexCount; i++) {
        const b = (rec.vertexOffset + i) * 4;
        let h = 0;
        for (let k = 0; k < WP_MAX_INF; k++) {
          const j = J[b + k];
          if (j === sel || (mir >= 0 && mir !== sel && j === mir)) h += W[b + k];
        }
        a[i] = Math.min(1, h);
      }
      heat.needsUpdate = true;
    }
  }

  function wpMarkRows(model) {
    for (const r of model.wp.recs) {
      r.jAttr.needsUpdate = true;
      r.wAttr.needsUpdate = true;
    }
  }

  function wpReadDense(model, c, out) {
    out.fill(0);
    const v = model.clusterMembersList[c][0] * 4;
    const { J, W } = model.wp;
    for (let k = 0; k < WP_MAX_INF; k++) if (W[v + k] > 0) out[J[v + k]] += W[v + k];
    return out;
  }

  // Dense row -> top 4 influences, renormalised, written to every vertex of the weld cluster.
  function wpWriteDense(model, c, d) {
    const { J, W, locked } = model.wp;
    const top = [];
    let remaining = 1;
    for (let i = 0; i < d.length; i++) {
      if (locked.has(i)) {
        if (d[i] <= 0) continue;
        remaining -= d[i];
      } else if (d[i] < WP_EPS) continue;
      top.push(i);
    }
    // Reserve slots for locked influences before trimming and scaling the others.
    if (top.length > WP_MAX_INF) top.sort((a, b) => Number(locked.has(b)) - Number(locked.has(a)) || d[b] - d[a]);
    top.length = Math.min(top.length, WP_MAX_INF);
    let sum = 0;
    for (const i of top) if (!locked.has(i)) sum += d[i];
    if (sum <= 1e-9 || remaining <= 0) return false;
    top.sort((a, b) => d[b] - d[a]);
    for (const v of model.clusterMembersList[c]) {
      const b = v * 4;
      for (let k = 0; k < WP_MAX_INF; k++) {
        if (k < top.length) {
          J[b + k] = top[k];
          W[b + k] = locked.has(top[k]) ? d[top[k]] : d[top[k]] * remaining / sum;
        } else {
          J[b + k] = 0;
          W[b + k] = 0;
        }
      }
    }
    return true;
  }

  function wpFallbackBone(model, b) {
    const { bones, locked } = model.wp;
    let p = bones[b] ? bones[b].parent : -1;
    while (p >= 0 && locked.has(p)) p = bones[p].parent;
    if (p >= 0) return p;
    const kid = bones.find((k) => k.parent === b && !locked.has(k.idx));
    return kid ? kid.idx : -1;
  }

  // Set bone b to `target`; the other unlocked bones share the rest in proportion; locked bones stay.
  function wpSetChannel(model, d, b, target) {
    const locked = model.wp.locked;
    let lockedSum = 0;
    let others = 0;
    for (let i = 0; i < d.length; i++) {
      if (i === b) continue;
      if (locked.has(i)) lockedSum += d[i];
      else others += d[i];
    }
    let t = Math.max(0, Math.min(1 - lockedSum, target));
    const rest = Math.max(0, 1 - lockedSum - t);
    if (others > 1e-9) {
      const s = rest / others;
      for (let i = 0; i < d.length; i++) if (i !== b && !locked.has(i)) d[i] *= s;
    } else if (rest > 1e-6) {
      const fb = wpFallbackBone(model, b);
      if (fb >= 0 && fb !== b) d[fb] += rest;
      else t += rest;
    }
    d[b] = t;
  }

  // WEIGHTS-POLISH: `maxOut` (optional) gets each bone's strongest weight among the neighbours
  function wpNeighbourMean(model, c, rings, scratch, out, maxOut = null) {
    out.fill(0);
    if (maxOut) maxOut.fill(0);
    const seen = new Set([c]);
    let frontier = [c];
    let n = 0;
    for (let r = 0; r < rings; r++) {
      const next = [];
      for (const f of frontier) {
        const adj = model.clusterAdj[f] || [];
        for (const nb of adj) {
          if (seen.has(nb)) continue;
          seen.add(nb);
          next.push(nb);
          if (!model.wp.paintable[model.clusterMembersList[nb][0]]) continue;
          wpReadDense(model, nb, scratch);
          for (let i = 0; i < out.length; i++) out[i] += scratch[i];
          if (maxOut) for (let i = 0; i < out.length; i++) if (scratch[i] > maxOut[i]) maxOut[i] = scratch[i];
          n++;
        }
      }
      frontier = next;
    }
    if (n > 0) for (let i = 0; i < out.length; i++) out[i] /= n;
    return n;
  }

  // New dense row of cluster c for one dab (rate 0..1 already includes falloff and strength).
  function wpOpRow(model, c, mode, b, rate, d, tmpA, tmpB) {
    const locked = model.wp.locked;
    if (mode === "smooth") {
      // WEIGHTS-POLISH: support-preserving. A bone only gains weight on a row that has it already
      // or that touches a row where it leads (>= WP_SMOOTH_SEED_W): a hard seam still softens by
      // a ring, but repeated dabs no longer creep a bone ring by ring over the body (the agent
      // tools' smoothing does the same)
      if (!wpSmoothMax || wpSmoothMax.length !== d.length) wpSmoothMax = new Float32Array(d.length);
      if (!wpNeighbourMean(model, c, 1, tmpA, tmpB, wpSmoothMax)) return false;
      let lockedSum = 0;
      let free = 0;
      for (let i = 0; i < d.length; i++) {
        if (locked.has(i)) {
          lockedSum += d[i];
          continue;
        }
        if (d[i] > WP_EPS || wpSmoothMax[i] >= WP_SMOOTH_SEED_W) d[i] += (tmpB[i] - d[i]) * rate;
        free += d[i];
      }
      const rest = Math.max(0, 1 - lockedSum);
      if (free > 1e-9) for (let i = 0; i < d.length; i++) if (!locked.has(i)) d[i] *= rest / free;
      return true;
    }
    if (locked.has(b)) return false;
    let target = d[b];
    if (mode === "add") target = d[b] + (1 - d[b]) * rate;
    else if (mode === "subtract") target = d[b] * (1 - rate);
    else if (mode === "replace") target = d[b] + (wpState.value - d[b]) * rate;
    else if (mode === "blur") {
      if (!wpNeighbourMean(model, c, 2, tmpA, tmpB)) return false;
      target = d[b] + (tmpB[b] - d[b]) * rate;
    }
    if (Math.abs(target - d[b]) < 1e-5) return false;
    const before = d[b];
    wpSetChannel(model, d, b, target);
    return d[b] !== before;
  }

  function wpModeOf(e, stroke) {
    if (e && e.shiftKey) return "smooth";
    if (e && e.ctrlKey) return "subtract";
    return stroke ? stroke.baseMode : wpState.mode;
  }

  // One dab at pLocal (bind space); Mirror X reflects the dab across the selected X plane with the mirror bone.
  function wpDab(model, stroke, pLocal, radius, mode) {
    const { bones } = model.wp;
    const b = stroke.bone;
    const centres = [[pLocal.x, pLocal.y, pLocal.z, b]];
    const mb = bones[b] ? bones[b].mirror : b;
    if (brush.mirrorX && (mb !== b || Math.abs(pLocal.x - brush.mirrorPlaneX) > radius * 0.25)) centres.push([2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z, mb]);
    const nb = bones.length;
    const d = new Float32Array(nb);
    const tA = new Float32Array(nb);
    const tB = new Float32Array(nb);
    const r2 = radius * radius;
    const k = mode === "smooth" ? 0.6 : mode === "blur" ? 0.5 : 0.3;
    const C = model.clusterCenters;
    let changed = false;
    for (const [x, y, z, bone] of centres) {
      const pending = [];
      for (let c = 0; c < model.clusterCount; c++) {
        const dx = C[c * 3] - x;
        const dy = C[c * 3 + 1] - y;
        const dz = C[c * 3 + 2] - z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= r2) continue;
        if (!model.wp.paintable[model.clusterMembersList[c][0]]) continue;
        const f = computeBrushFalloff(d2, r2, brush.softness) * brush.strength;
        if (f <= 1e-4) continue;
        wpReadDense(model, c, d);
        if (wpOpRow(model, c, mode, bone, Math.min(1, f * k), d, tA, tB)) pending.push([c, new Float32Array(d)]);
      }
      // smooth / blur read the neighbours' rows: write after the whole dab is computed
      for (const [c, row] of pending) if (wpWriteDense(model, c, row)) changed = true;
    }
    if (changed) {
      wpMarkRows(model);
      wpWriteHeat(model);
    }
    return changed;
  }

  // Part mode: the connected piece under the click (weld clusters) fully to the bone.
  // Part mode: the loose piece (connected island) under the click, all of it to `bone`. A piece that
  // is most of the mesh (the body itself: hair and head are often welded to it) is refused.
  const WP_PART_MAX_FRAC = 0.35;
  function wpIsland(model, startCluster) {
    if (startCluster < 0) return [];
    const seen = new Uint8Array(model.clusterCount);
    const stack = [startCluster];
    const out = [];
    seen[startCluster] = 1;
    while (stack.length) {
      const c = stack.pop();
      if (model.wp.paintable[model.clusterMembersList[c][0]]) out.push(c);
      for (const nb of model.clusterAdj[c] || []) {
        if (!seen[nb]) {
          seen[nb] = 1;
          stack.push(nb);
        }
      }
    }
    return out;
  }

  function wpPartTooBig(model, island) {
    let total = 0;
    for (let c = 0; c < model.clusterCount; c++) if (model.wp.paintable[model.clusterMembersList[c][0]]) total++;
    return island.length > Math.max(8, total * WP_PART_MAX_FRAC);
  }

  function wpAssignIsland(model, island, bone) {
    const d = new Float32Array(model.wp.bones.length);
    let changed = false;
    for (const c of island) {
      wpReadDense(model, c, d);
      if (wpOpRow(model, c, "add", bone, 1, d) && wpWriteDense(model, c, d)) changed = true;
    }
    return changed;
  }

  /* ==== WEIGHTS-POLISH: Part on a welded mesh ==== */
  // Generated characters are one welded surface, so a hat / hair / tail is not a loose piece. Then
  // Part takes the same-colored surface under the click inside the brush sphere: from the triangle
  // under the cursor it grows over shared edges while the texture color stays close to the
  // neighbour triangle (WP_PART_TAU) and to the region's mean so far (WP_PART_TAU_MEAN). Creases
  // were tried first and separate nothing on a ~3k-triangle mesh; color picks hair, tails, capes and
  // blades well. The brush size is the reach; the hover highlight shows the piece before the click.
  // Same walk as engine weightpaint.color_region (agent tool assign_weights whole_parts).
  const WP_PART_TAU = 48;
  const WP_PART_TAU_MEAN = 70;
  const WP_PART_BARY = [[1 / 3, 1 / 3, 1 / 3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]];

  function wpTriTopology(model) {
    if (model.wpTriTopo) return model.wpTriTopo;
    const tris = model.triData || [];
    const n = tris.length;
    const nc = model.clusterCount;
    const edges = new Map();
    const nbrs = Array.from({ length: n }, () => []);
    const byCluster = Array.from({ length: nc }, () => []);
    for (let t = 0; t < n; t++) {
      const T = tris[t];
      const cs = [T.c0, T.c1, T.c2];
      for (const c of new Set(cs)) byCluster[c].push(t);
      for (let k = 0; k < 3; k++) {
        const a = cs[k];
        const b = cs[(k + 1) % 3];
        if (a === b) continue;
        const key = a < b ? a * nc + b : b * nc + a;
        const list = edges.get(key);
        if (list) list.push(t);
        else edges.set(key, [t]);
      }
    }
    for (const list of edges.values()) for (const x of list) for (const y of list) if (x !== y) nbrs[x].push(y);
    model.wpTriTopo = { nbrs, byCluster };
    return model.wpTriTopo;
  }

  // Mean texel of a triangle (4 samples), from the live texture (paint edits included); null without UVs.
  function wpTriColor(model, t) {
    const T = model.triData[t];
    const img = model.liveImageData;
    if (!T || !T.hasUV || !img) return null;
    const W = model.texWidth;
    const H = model.texHeight;
    const out = [0, 0, 0];
    for (const [a, b, c] of WP_PART_BARY) {
      const x = ((Math.floor(a * T.u0 + b * T.u1 + c * T.u2) % W) + W) % W;
      const y = ((Math.floor(a * T.v0 + b * T.v1 + c * T.v2) % H) + H) % H;
      const i = (y * W + x) * 4;
      out[0] += img.data[i];
      out[1] += img.data[i + 1];
      out[2] += img.data[i + 2];
    }
    return [out[0] / 4, out[1] / 4, out[2] / 4];
  }

  function wpTriCentre(model, t) {
    const T = model.triData[t];
    const C = model.clusterCenters;
    return [
      (C[T.c0 * 3] + C[T.c1 * 3] + C[T.c2 * 3]) / 3,
      (C[T.c0 * 3 + 1] + C[T.c1 * 3 + 1] + C[T.c2 * 3 + 1]) / 3,
      (C[T.c0 * 3 + 2] + C[T.c1 * 3 + 2] + C[T.c2 * 3 + 2]) / 3,
    ];
  }

  function wpColorRegion(model, seedCluster, p, radius) {
    const { nbrs, byCluster } = wpTriTopology(model);
    const seeds = byCluster[seedCluster] || [];
    if (!seeds.length) return [seedCluster];
    const r2 = radius * radius;
    const d2 = (q) => (q[0] - p.x) ** 2 + (q[1] - p.y) ** 2 + (q[2] - p.z) ** 2;
    let seed = seeds[0];
    let best = Infinity;
    for (const t of seeds) {
      const dd = d2(wpTriCentre(model, t));
      if (dd < best) {
        best = dd;
        seed = t;
      }
    }
    const cols = new Map();
    const colOf = (t) => {
      if (!cols.has(t)) cols.set(t, wpTriColor(model, t));
      return cols.get(t);
    };
    const haveCol = !!colOf(seed);
    const seen = new Uint8Array(model.triData.length);
    seen[seed] = 1;
    const region = [seed];
    const stack = [seed];
    const sum = haveCol ? colOf(seed).slice() : null;
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    while (stack.length) {
      const f = stack.pop();
      for (const h of nbrs[f]) {
        if (seen[h]) continue;
        seen[h] = 1;
        if (d2(wpTriCentre(model, h)) > r2) continue;
        if (haveCol) {
          const ch = colOf(h);
          if (!ch) continue;
          const n = region.length;
          if (dist(ch, colOf(f)) > WP_PART_TAU || dist(ch, [sum[0] / n, sum[1] / n, sum[2] / n]) > WP_PART_TAU_MEAN) continue;
          sum[0] += ch[0];
          sum[1] += ch[1];
          sum[2] += ch[2];
        }
        region.push(h);
        stack.push(h);
      }
    }
    const mark = new Uint8Array(model.clusterCount);
    const out = [];
    for (const t of region) {
      const T = model.triData[t];
      for (const c of [T.c0, T.c1, T.c2]) {
        if (mark[c]) continue;
        mark[c] = 1;
        if (model.wp.paintable[model.clusterMembersList[c][0]]) out.push(c);
      }
    }
    return out;
  }

  // The clusters Part takes at p: a loose piece whole (old behaviour), else the colored region.
  function wpPartSelection(model, p, radius) {
    const start = wpNearestCluster(model, p);
    if (start < 0) return null;
    const island = wpIsland(model, start);
    if (!wpPartTooBig(model, island)) return { clusters: island, kind: "piece" };
    return { clusters: wpColorRegion(model, start, p, radius), kind: "region" };
  }

  // [selection, bone] for a click at pLocal (+ the mirror side with Mirror X).
  function wpPartJobs(model, pLocal, radius, bone) {
    const mb = model.wp.bones[bone] ? model.wp.bones[bone].mirror : bone;
    const jobs = [[wpPartSelection(model, pLocal, radius), bone]];
    if (brush.mirrorX && (mb !== bone || Math.abs(pLocal.x - brush.mirrorPlaneX) > radius * 0.25)) {
      jobs.push([wpPartSelection(model, new THREE.Vector3(2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z), radius), mb]);
    }
    return jobs;
  }

  // Hover preview: the clusters a click would take, tinted (attribute _wsel, see wpPatchShader).
  function wpWriteSelection(model, clusters) {
    let any = false;
    for (const rec of model.meshRecords) if (rec.wpSel) rec.wpSel.array.fill(0);
    const recOf = (v) => model.meshRecords.find((r) => v >= r.vertexOffset && v < r.vertexOffset + r.vertexCount);
    for (const c of clusters || []) {
      for (const v of model.clusterMembersList[c]) {
        const rec = recOf(v);
        if (rec && rec.wpSel) {
          rec.wpSel.array[v - rec.vertexOffset] = 1;
          any = true;
        }
      }
    }
    for (const rec of model.meshRecords) if (rec.wpSel) rec.wpSel.needsUpdate = true;
    return any;
  }

  function wpClearPartPreview(model = editModel) {
    if (!wpState.partKey) return;
    wpState.partKey = "";
    if (model && model.meshRecords) wpWriteSelection(model, []);
  }

  function wpPartPreview(hit) {
    const model = editModel;
    if (brush.tool !== "weights" || wpState.mode !== "part" || !hit || !wpReady(model) || wpState.sel < 0) {
      wpClearPartPreview(model);
      return;
    }
    const { pLocal } = hitToGlbSpace(hit);
    const radius = Math.max(0.004, computeWorldBrushRadius(hit.distance));
    const start = wpNearestCluster(model, pLocal);
    const key = `${start}|${radius.toFixed(4)}|${brush.mirrorX ? 1 : 0}|${brush.mirrorPlaneX}|${wpState.sel}`;
    if (key === wpState.partKey) return;
    wpState.partKey = key;
    const clusters = [];
    for (const [sel] of wpPartJobs(model, pLocal, radius, wpState.sel)) if (sel) clusters.push(...sel.clusters);
    wpWriteSelection(model, clusters);
  }
  /* ==== /WEIGHTS-POLISH ==== */

  function wpNearestCluster(model, p) {
    let best = -1;
    let bestD = Infinity;
    const C = model.clusterCenters;
    for (let c = 0; c < model.clusterCount; c++) {
      const d2 = (C[c * 3] - p.x) ** 2 + (C[c * 3 + 1] - p.y) ** 2 + (C[c * 3 + 2] - p.z) ** 2;
      if (d2 < bestD) {
        bestD = d2;
        best = c;
      }
    }
    return best;
  }

  // Vertex of the hit triangle nearest the cursor on the posed surface.
  function wpHitVertex(model, hit) {
    const obj = hit && hit.object;
    const rec = obj && model.meshRecords.find((r) => r.mesh === obj);
    if (!rec || !hit.face) return -1;
    const pos = obj.geometry.attributes.position;
    const { a, b, c } = hit.face;
    _wpA.fromBufferAttribute(pos, a);
    _wpB.fromBufferAttribute(pos, b);
    _wpC.fromBufferAttribute(pos, c);
    if (obj.isSkinnedMesh && typeof obj.boneTransform === "function") {
      obj.boneTransform(a, _wpA);
      obj.boneTransform(b, _wpB);
      obj.boneTransform(c, _wpC);
    }
    _wpV.copy(hit.point).applyMatrix4(new THREE.Matrix4().copy(obj.matrixWorld).invert());
    const da = _wpV.distanceToSquared(_wpA);
    const db = _wpV.distanceToSquared(_wpB);
    const dc = _wpV.distanceToSquared(_wpC);
    const li = da <= db && da <= dc ? a : db <= dc ? b : c;
    return rec.vertexOffset + li;
  }

  function wpRowOf(model, v) {
    const { J, W, bones } = model.wp;
    const out = [];
    for (let k = 0; k < WP_MAX_INF; k++) {
      const w = W[v * 4 + k];
      if (w > 0.005) out.push({ idx: J[v * 4 + k], label: bones[J[v * 4 + k]] ? bones[J[v * 4 + k]].label : "?", w });
    }
    out.sort((x, y) => y.w - x.w);
    return out;
  }

  function wpHover(hit, e) {
    wpPartPreview(hit); // WEIGHTS-POLISH: what a Part click would take
    if (typeof LiteViewer.onWeightHover !== "function") return;
    const model = editModel;
    if (brush.tool !== "weights" || !hit || !wpReady(model)) {
      if (wpState.hoverKey) {
        wpState.hoverKey = "";
        LiteViewer.onWeightHover(null);
      }
      return;
    }
    const v = wpHitVertex(model, hit);
    if (v < 0 || !model.wp.paintable[v]) return;
    const row = wpRowOf(model, v);
    const text = row.map((r) => `${r.label} ${r.w.toFixed(2)}`).join(", ");
    wpState.hoverKey = text;
    LiteViewer.onWeightHover({ text, row, clientX: e ? e.clientX : 0, clientY: e ? e.clientY : 0 });
  }

  // Screen-space pick of a joint marker (within 9 px): its bone index, else -1.
  function wpMarkerAt(clientX, clientY) {
    const model = editModel;
    if (!wpReady(model) || !renderer || !camera || brush.tool !== "weights") return -1;
    const rect = renderer.domElement.getBoundingClientRect();
    let best = -1;
    let bestD = 81;
    model.wp.bones.forEach((b, i) => {
      b.bone.getWorldPosition(_wpV);
      _wpV.project(camera);
      if (_wpV.z > 1) return;
      const sx = rect.left + (_wpV.x * 0.5 + 0.5) * rect.width;
      const sy = rect.top + (-_wpV.y * 0.5 + 0.5) * rect.height;
      const d2 = (sx - clientX) ** 2 + (sy - clientY) ** 2;
      if (d2 < bestD) {
        bestD = d2;
        best = i;
      }
    });
    return best;
  }

  function wpMessage(text) {
    if (typeof LiteViewer.onEditMessage === "function") LiteViewer.onEditMessage(text);
  }

  function wpBeginStroke(model, hit, e) {
    if (!wpReady(model)) {
      wpMessage("Run Auto-Rig first.");
      return null;
    }
    if (e.altKey) {
      const v = wpHitVertex(model, hit);
      const row = v >= 0 ? wpRowOf(model, v) : [];
      if (row.length) selectWeightBone(row[0].idx);
      return null;
    }
    if (wpState.sel < 0) {
      wpMessage("Pick a bone first: click a joint square, the bone list, or Alt+click the surface.");
      return null;
    }
    const stroke = {
      kind: "weights",
      bone: wpState.sel,
      baseMode: wpState.mode,
      beforeJ: new Uint16Array(model.wp.J),
      beforeW: new Float32Array(model.wp.W),
      last: null,
      radius: 0,
      changed: false,
    };
    const mode = wpModeOf(e, stroke);
    if (model.wp.locked.has(stroke.bone) && mode !== "smooth") {
      wpMessage(`${model.wp.bones[stroke.bone].label} is locked: unlock it to paint it.`);
      return null;
    }
    if (mode === "part") {
      // WEIGHTS-POLISH: a loose piece whole; on a welded body the same-colored surface inside the
      // brush (wpPartSelection, previewed on hover)
      const { pLocal } = hitToGlbSpace(hit);
      const radius = Math.max(0.004, computeWorldBrushRadius(hit.distance));
      const jobs = wpPartJobs(model, pLocal, radius, stroke.bone);
      let ch = false;
      let verts = 0;
      for (const [sel, bone] of jobs) {
        if (!sel || !sel.clusters.length) continue;
        ch = wpAssignIsland(model, sel.clusters, bone) || ch;
        for (const c of sel.clusters) verts += model.clusterMembersList[c].length;
      }
      if (ch) {
        wpMarkRows(model);
        wpWriteHeat(model);
        if (jobs.some(([sel]) => sel && sel.kind === "region")) {
          wpMessage(`Part: ${verts} vertices of that piece to ${model.wp.bones[stroke.bone].label} (same color, inside the brush: a bigger brush reaches further).`);
        }
      } else {
        wpMessage(`That piece already moves only with ${model.wp.bones[stroke.bone].label}.`);
      }
      stroke.changed = ch;
      stroke.done = true;
      return stroke;
    }
    stroke.radius = Math.max(0.004, computeWorldBrushRadius(hit.distance));
    const { pLocal } = hitToGlbSpace(hit);
    stroke.last = pLocal.clone();
    stroke.changed = wpDab(model, stroke, pLocal, stroke.radius, mode) || stroke.changed;
    return stroke;
  }

  function wpStrokeMove(model, stroke, hit, e) {
    if (stroke.done) return;
    const { pLocal } = hitToGlbSpace(hit);
    const mode = wpModeOf(e, stroke);
    const step = stroke.radius * WP_DAB_SPACING;
    const from = stroke.last || pLocal;
    const dist = from.distanceTo(pLocal);
    if (dist < step) return;
    // dabs along the segment, so a fast drag leaves no gaps
    const n = Math.min(24, Math.floor(dist / step));
    for (let i = 1; i <= n; i++) {
      const p = from.clone().lerp(pLocal, i / n);
      if (wpDab(model, stroke, p, stroke.radius, mode)) stroke.changed = true;
    }
    stroke.last = pLocal.clone();
    wpHover(hit, e);
  }

  function wpFinishStroke(model, stroke) {
    if (!wpReady(model) || !stroke.changed) return;
    pushUndoEntry(model, {
      kind: "weights",
      before: { J: stroke.beforeJ, W: stroke.beforeW },
      after: { J: new Uint16Array(model.wp.J), W: new Float32Array(model.wp.W) },
    });
    wpNotifyBone();
  }

  function wpApplySnapshot(model, snap) {
    if (!wpReady(model) || !snap) return;
    model.wp.J.set(snap.J);
    model.wp.W.set(snap.W);
    wpMarkRows(model);
    wpWriteHeat(model);
    wpNotifyBone();
  }

  // One-click: smooth the picked bone's weights over its whole area (+ its mirror with Mirror X).
  function smoothWeightBone(passes = 4) {
    const model = editModel;
    if (!wpReady(model) || wpState.sel < 0) return false;
    const before = { J: new Uint16Array(model.wp.J), W: new Float32Array(model.wp.W) };
    const targets = [wpState.sel];
    const mb = model.wp.bones[wpState.sel].mirror;
    if (brush.mirrorX && mb !== wpState.sel) targets.push(mb);
    const nb = model.wp.bones.length;
    const d = new Float32Array(nb);
    const tA = new Float32Array(nb);
    const tB = new Float32Array(nb);
    let changed = false;
    for (const b of targets) {
      if (model.wp.locked.has(b)) continue;
      // area = clusters where the bone has weight now, plus one ring: fixed for all passes, so the
      // seam softens without the bone creeping a ring further over the body on every pass
      const area = new Uint8Array(model.clusterCount);
      for (let c = 0; c < model.clusterCount; c++) {
        if (!model.wp.paintable[model.clusterMembersList[c][0]]) continue;
        if (wpReadDense(model, c, d)[b] > WP_EPS) {
          area[c] = 1;
          for (const n of model.clusterAdj[c] || []) area[n] = 1;
        }
      }
      for (let it = 0; it < passes; it++) {
        const pending = [];
        for (let c = 0; c < model.clusterCount; c++) {
          if (!area[c] || !model.wp.paintable[model.clusterMembersList[c][0]]) continue;
          wpReadDense(model, c, d);
          if (!wpNeighbourMean(model, c, 1, tA, tB)) continue;
          const target = d[b] + (tB[b] - d[b]) * 0.5;
          if (Math.abs(target - d[b]) < 1e-5) continue;
          wpSetChannel(model, d, b, target);
          pending.push([c, new Float32Array(d)]);
        }
        for (const [c, row] of pending) if (wpWriteDense(model, c, row)) changed = true;
      }
    }
    if (!changed) return false;
    wpMarkRows(model);
    wpWriteHeat(model);
    pushUndoEntry(model, { kind: "weights", before, after: { J: new Uint16Array(model.wp.J), W: new Float32Array(model.wp.W) } });
    wpNotifyBone();
    return true;
  }

  function wpChangedVerts(model) {
    const { J, W, initJ, initW, paintable } = model.wp;
    const out = [];
    for (let v = 0; v < model.totalVerts; v++) {
      if (!paintable[v]) continue;
      const b = v * 4;
      for (let k = 0; k < WP_MAX_INF; k++) {
        if (J[b + k] !== initJ[b + k] || Math.abs(W[b + k] - initW[b + k]) > 1e-6) {
          out.push(v);
          break;
        }
      }
    }
    return out;
  }

  function wpChangedCount(model) {
    return wpReady(model) ? wpChangedVerts(model).length : 0;
  }

  function wpBytesToB64(u8) {
    let binary = "";
    for (let i = 0; i < u8.length; i += 0x8000) binary += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(binary);
  }

  // Rows that differ from the loaded rigged.glb, for /mesh/weights/save (joints index getWeightBones()).
  function exportWeights() {
    const model = editModel;
    if (!wpReady(model)) return null;
    const verts = wpChangedVerts(model);
    if (!verts.length) return null;
    const vidx = new Int32Array(verts);
    const j = new Uint16Array(verts.length * 4);
    const w = new Float32Array(verts.length * 4);
    verts.forEach((v, r) => {
      j.set(model.wp.J.subarray(v * 4, v * 4 + 4), r * 4);
      w.set(model.wp.W.subarray(v * 4, v * 4 + 4), r * 4);
    });
    return {
      vertexCount: model.totalVerts,
      count: verts.length,
      bones: model.wp.bones.map((b) => b.name),
      vidxB64: wpBytesToB64(new Uint8Array(vidx.buffer)),
      jointsB64: wpBytesToB64(new Uint8Array(j.buffer)),
      weightsB64: wpBytesToB64(new Uint8Array(w.buffer)),
    };
  }

  // Vertex attribute _wheat (0..1) -> heat color over the dimmed texture while the Weights tool is on.
  function wpPatchShader(shader) {
    shader.uniforms.uWeightHeatmap = weightHeatmapUniform;
    if (!shader.vertexShader.includes("vWHeat")) {
      // WEIGHTS-POLISH: _wsel = Part hover preview
      shader.vertexShader =
        "attribute float _wheat;\nattribute float _wsel;\nvarying float vWHeat;\nvarying float vWSel;\n" +
        shader.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\nvWHeat = _wheat;\nvWSel = _wsel;");
    }
    if (!shader.fragmentShader.includes("uWeightHeatmap")) {
      shader.fragmentShader =
        "uniform float uWeightHeatmap;\nvarying float vWHeat;\nvarying float vWSel;\n" +
        shader.fragmentShader.replace(
          "#include <dithering_fragment>",
          "#include <dithering_fragment>\n" +
            "if (uWeightHeatmap > 0.5) {\n" +
            "  float wh = clamp(vWHeat, 0.0, 1.0);\n" +
            "  vec3 wc = mix(vec3(0.10, 0.16, 0.62), vec3(0.10, 0.72, 0.96), smoothstep(0.0, 0.25, wh));\n" +
            "  wc = mix(wc, vec3(0.24, 0.86, 0.32), smoothstep(0.25, 0.5, wh));\n" +
            "  wc = mix(wc, vec3(0.98, 0.86, 0.16), smoothstep(0.5, 0.75, wh));\n" +
            "  wc = mix(wc, vec3(0.94, 0.20, 0.12), smoothstep(0.75, 1.0, wh));\n" +
            "  float wLum = dot(gl_FragColor.rgb, vec3(0.299, 0.587, 0.114));\n" +
            "  vec3 wDim = vec3(wLum) * 0.7 + 0.06;\n" +
            "  gl_FragColor.rgb = mix(wDim, wc, wh > 0.002 ? 0.78 : 0.38);\n" +
            "  if (vWSel > 0.5) gl_FragColor.rgb = mix(gl_FragColor.rgb, vec3(0.91, 0.47, 0.98), 0.62);\n" + // WEIGHTS-POLISH
            "}"
        );
    }
  }
  /* ==== /WEIGHT-PAINT ==== */

