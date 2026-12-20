  // --- Interactive 3D Joint Gizmos (Mixamo 22 Skeleton Tuning) ---

  function floatArraysEqual(a, b, eps = 1e-6) {
    if (!a || !b || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (Math.abs(a[i] - b[i]) > eps) return false;
    }
    return true;
  }

  // A rig replacement changes binding only, preserving the edit model and its one Undo history.
  // The preview GLB has already supplied canonical geometry with the same vertex order.
  function setRigBinding(binding, info = {}, animations = currentClips) {
    if (!editModel || !currentGroup) return false;
    const root = currentGroup.children[0];
    if (!root) return false;
    if (mixer) mixer.stopAllAction();
    activeAction = null;
    state.currentAnimation = "bind";
    const oldBones = [];
    root.traverse(o => { if (o.isBone && !o.parent?.isBone) oldBones.push(o); });
    for (const b of oldBones) b.parent?.remove(b);
    const oldSkeletons = new Set(editModel.meshRecords.map(r => r.mesh.skeleton).filter(Boolean));
    let skeleton = null;
    if (binding) {
      const bones = binding.bones.map((name, i) => {
        const b = new THREE.Bone();
        b.name = THREE.PropertyBinding.sanitizeNodeName(name);
        const p = binding.parents[i];
        b.position.fromArray(binding.joint_positions[i]);
        if (p >= 0) b.position.sub(new THREE.Vector3().fromArray(binding.joint_positions[p]));
        return b;
      });
      bones.forEach((b, i) => { const p = binding.parents[i]; (p >= 0 ? bones[p] : root).add(b); });
      const inverses = binding.joint_positions.map(p => new THREE.Matrix4().makeTranslation(-p[0], -p[1], -p[2]));
      skeleton = new THREE.Skeleton(bones, inverses);
    }
    for (const rec of editModel.meshRecords) {
      const mesh = rec.mesh, g = mesh.geometry;
      if (binding) {
        Object.setPrototypeOf(mesh, THREE.SkinnedMesh.prototype);
        mesh.isSkinnedMesh = true;
        mesh.bindMode = "attached";
        mesh.bindMatrix = new THREE.Matrix4();
        mesh.bindMatrixInverse = new THREE.Matrix4();
        const start = rec.vertexOffset, end = start + rec.vertexCount;
        g.setAttribute("skinIndex", new THREE.BufferAttribute(new Uint16Array(binding.joints.slice(start, end).flat()), 4));
        g.setAttribute("skinWeight", new THREE.BufferAttribute(new Float32Array(binding.weights.slice(start, end).flat()), 4));
        mesh.bind(skeleton, new THREE.Matrix4());
      } else {
        mesh.isSkinnedMesh = false;
        Object.setPrototypeOf(mesh, THREE.Mesh.prototype);
        mesh.skeleton = null;
      }
      for (const m of (Array.isArray(mesh.material) ? mesh.material : [mesh.material])) {
        m.skinning = !!binding;
        m.needsUpdate = true;
      }
      const original = originalMaterials.get(mesh);
      if (original) { original.skinning = !!binding; original.needsUpdate = true; }
    }
    for (const sk of oldSkeletons) sk.dispose?.();
    if (skeletonHelper) {
      scene.remove(skeletonHelper); skeletonHelper.geometry.dispose(); skeletonHelper.material.dispose(); skeletonHelper = null;
    }
    if (binding) {
      skeletonHelper = new THREE.SkeletonHelper(root);
      skeletonHelper.material.depthTest = false;
      skeletonHelper.renderOrder = 999;
      skeletonHelper.visible = state.skeletonVisible && brush.tool !== "joints";
      scene.add(skeletonHelper);
    }
    currentClips = animations;
    mixer = binding && currentClips.length ? new THREE.AnimationMixer(root) : null;
    if (mixer) mixer.timeScale = state.animSpeed;
    wpAttachModel(editModel);
    rebuildOutlineMeshes();
    setJointsData(binding ? { ...binding, ...info } : null, true);
    currentGroup.updateMatrixWorld(true);
    applyMaterialState();
    notifyEditStateChanged();
    return true;
  }

  function getJointColorHex(boneName) {
    const name = String(boneName || "");
    if (name.startsWith("Left") || name.includes("Left")) return 0x38bdf8;
    if (name.startsWith("Right") || name.includes("Right")) return 0xfb7185;
    return 0xfbbf24;
  }

  function findMirrorJointIndex(idx) {
    if (!jointState || idx < 0 || idx >= jointState.bones.length) return -1;
    const name = String(jointState.bones[idx] || "");
    let mirrorName = null;
    if (name.startsWith("Left")) {
      mirrorName = "Right" + name.slice(4);
    } else if (name.startsWith("Right")) {
      mirrorName = "Left" + name.slice(5);
    } else if (name.includes("Left")) {
      mirrorName = name.replace("Left", "Right");
    } else if (name.includes("Right")) {
      mirrorName = name.replace("Right", "Left");
    }
    if (!mirrorName) return -1;
    return jointState.bones.indexOf(mirrorName);
  }

  function computeJointSphereRadius() {
    if (!jointState || !jointState.currentPositions || jointState.currentPositions.length < 3) {
      return 0.022;
    }
    const p = jointState.currentPositions;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 1; i < p.length; i += 3) {
      if (p[i] < minY) minY = p[i];
      if (p[i] > maxY) maxY = p[i];
    }
    const span = Number.isFinite(maxY - minY) ? maxY - minY : 1.8;
    return Math.max(0.008, Math.min(0.05, Math.max(0.5, span) * 0.0125));
  }

  function syncJointGizmoTransform() {
    if (!jointGizmoGroup || !currentGroup) return;
    jointGizmoGroup.position.copy(currentGroup.position);
    jointGizmoGroup.quaternion.copy(currentGroup.quaternion);
    jointGizmoGroup.scale.copy(currentGroup.scale);
    jointGizmoGroup.updateMatrixWorld(true);
  }

  function disposeJointGizmos() {
    const wasHovered = hoveredJointIdx !== -1;
    hoveredJointIdx = -1;
    activeJointIdx = -1;
    if (wasHovered && typeof LiteViewer.onJointHover === "function") {
      LiteViewer.onJointHover(null);
    }
    if (jointGizmoGroup) {
      if (scene) scene.remove(jointGizmoGroup);
      if (jointState) {
        if (jointState.sphereGeo && typeof jointState.sphereGeo.dispose === "function") {
          jointState.sphereGeo.dispose();
        }
        if (Array.isArray(jointState.spheres)) {
          for (const s of jointState.spheres) {
            if (s.material && typeof s.material.dispose === "function") s.material.dispose();
          }
        }
        if (jointState.lineGeo && typeof jointState.lineGeo.dispose === "function") {
          jointState.lineGeo.dispose();
        }
        if (jointState.lineMat && typeof jointState.lineMat.dispose === "function") {
          jointState.lineMat.dispose();
        }
      }
      jointGizmoGroup = null;
    }
    jointState = null;
  }

  function updateJointGizmos() {
    if (!jointState) return;
    const p = jointState.currentPositions;
    const N = jointState.bones.length;
    const baseRadius = jointState.baseRadius || 0.022;

    if (jointState.spheres && jointState.spheres.length === N) {
      for (let i = 0; i < N; i++) {
        const s = jointState.spheres[i];
        const b = i * 3;
        s.position.set(p[b], p[b + 1], p[b + 2]);
        const isHot = i === hoveredJointIdx || i === activeJointIdx;
        s.scale.setScalar(isHot ? baseRadius * 1.35 : baseRadius);
        if (s.material && s.material.color) {
          s.material.color.setHex(isHot ? 0xfef08a : s.userData.baseColor);
        }
      }
    }

    if (jointState.linePosAttr && jointState.bonePairs) {
      const arr = jointState.linePosAttr.array;
      const pairs = jointState.bonePairs;
      for (let k = 0; k < pairs.length; k++) {
        const [pIdx, cIdx] = pairs[k];
        const pb = pIdx * 3;
        const cb = cIdx * 3;
        const dst = k * 6;
        arr[dst] = p[pb];
        arr[dst + 1] = p[pb + 1];
        arr[dst + 2] = p[pb + 2];
        arr[dst + 3] = p[cb];
        arr[dst + 4] = p[cb + 1];
        arr[dst + 5] = p[cb + 2];
      }
      jointState.linePosAttr.needsUpdate = true;
      if (jointState.lineGeo && typeof jointState.lineGeo.computeBoundingSphere === "function") {
        jointState.lineGeo.computeBoundingSphere();
      }
    }

    if (jointGizmoGroup) {
      jointGizmoGroup.visible = brush.tool === "joints";
      syncJointGizmoTransform();
    }
  }

  function fillPosFloat32(src, count) {
    const out = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const pt = src[i];
      if (!pt || pt.length < 3) continue;
      out[i * 3] = Number(pt[0]) || 0;
      out[i * 3 + 1] = Number(pt[1]) || 0;
      out[i * 3 + 2] = Number(pt[2]) || 0;
    }
    return out;
  }

  function setJointsData(data, replace = false) {
    // ONE-EDIT-MODEL: back in Joints on the same model: keep the moved joints and their history
    if (
      jointState && editModel && jointState.model === editModel && jointGizmoGroup && data && Array.isArray(data.bones) &&
      data.bones.length === jointState.bones.length &&
      !replace && data.bones.every((b, i) => String(b || `Bone_${i}`) === jointState.bones[i])
    ) {
      updateJointGizmos();
      notifyEditStateChanged();
      return true;
    }
    if (editModel) {
      editModel.undoStack = editModel.undoStack.filter((e) => e.kind !== "joints");
      editModel.redoStack = editModel.redoStack.filter((e) => e.kind !== "joints");
      editModel.permanentlyDirtyJoints = false;
    }
    disposeJointGizmos();

    if (
      !data ||
      !Array.isArray(data.bones) ||
      !Array.isArray(data.joint_positions) ||
      data.bones.length === 0 ||
      data.joint_positions.length !== data.bones.length
    ) {
      notifyEditStateChanged();
      return false;
    }

    const N = data.bones.length;
    const bones = data.bones.map((b, idx) => String(b || `Bone_${idx}`));
    const parents = Array.isArray(data.parents) && data.parents.length === N
      ? data.parents.map((p) => (Number.isInteger(Number(p)) ? Number(p) : -1))
      : new Array(N).fill(-1);

    const currentPositions = fillPosFloat32(data.joint_positions, N);
    const initialPositions = new Float32Array(currentPositions);
    const hasAuto = Array.isArray(data.auto_joint_positions) && data.auto_joint_positions.length === N;
    const autoPositions = hasAuto
      ? fillPosFloat32(data.auto_joint_positions, N)
      : new Float32Array(currentPositions);

    const bonePairs = [];
    for (let i = 0; i < N; i++) {
      const pIdx = parents[i];
      if (pIdx >= 0 && pIdx < N && pIdx !== i) {
        bonePairs.push([pIdx, i]);
      }
    }

    jointState = {
      model: editModel, // ONE-EDIT-MODEL
      bones,
      parents,
      currentPositions,
      initialPositions,
      autoPositions,
      bonePairs,
      baseRadius: 0.022,
      spheres: [],
      sphereGeo: null,
      lineGeo: null,
      lineMat: null,
      linePosAttr: null,
    };
    jointState.baseRadius = computeJointSphereRadius();

    if (
      scene &&
      typeof THREE.SphereGeometry === "function" &&
      typeof THREE.LineSegments === "function"
    ) {
      jointGizmoGroup = new THREE.Group();
      jointGizmoGroup.visible = brush.tool === "joints";

      if (bonePairs.length > 0) {
        const linePosArr = new Float32Array(bonePairs.length * 6);
        const lineGeo = new THREE.BufferGeometry();
        const linePosAttr = new THREE.BufferAttribute(linePosArr, 3);
        lineGeo.setAttribute("position", linePosAttr);
        const lineMat = new THREE.LineBasicMaterial({
          color: 0xe2e8f0,
          depthTest: false,
          depthWrite: false,
          transparent: true,
          opacity: 0.85,
        });
        const boneLines = new THREE.LineSegments(lineGeo, lineMat);
        boneLines.renderOrder = 1000;
        boneLines.frustumCulled = false;
        jointGizmoGroup.add(boneLines);
        jointState.lineGeo = lineGeo;
        jointState.lineMat = lineMat;
        jointState.linePosAttr = linePosAttr;
      }

      // Low-poly octahedra (no smooth spheres): on-theme for a PS1 tool and crisp at any size.
      const sphereGeo =
        typeof THREE.OctahedronGeometry === "function" ? new THREE.OctahedronGeometry(1.25, 0) : new THREE.SphereGeometry(1, 4, 2);
      jointState.sphereGeo = sphereGeo;
      for (let i = 0; i < N; i++) {
        const baseColor = getJointColorHex(bones[i]);
        const mat = new THREE.MeshBasicMaterial({
          color: baseColor,
          depthTest: false,
          depthWrite: false,
          transparent: true,
          opacity: 0.95,
        });
        const sphere = new THREE.Mesh(sphereGeo, mat);
        sphere.renderOrder = 1001;
        sphere.frustumCulled = false;
        sphere.userData = { jointIndex: i, boneName: bones[i], baseColor };
        jointGizmoGroup.add(sphere);
        jointState.spheres.push(sphere);
      }

      scene.add(jointGizmoGroup);
    }

    updateJointGizmos();
    notifyEditStateChanged();
    return true;
  }

  function seedFallbackJointsFromSkeleton(group, orderedBones) {
    if (!group || !Array.isArray(orderedBones) || orderedBones.length === 0) return;
    group.updateMatrixWorld(true);
    const invGroup = new THREE.Matrix4().copy(group.matrixWorld).invert();
    const boneIndexMap = new Map();
    orderedBones.forEach((b, idx) => boneIndexMap.set(b, idx));

    const bones = [];
    const parents = [];
    const joint_positions = [];
    const tmp = new THREE.Vector3();

    for (let i = 0; i < orderedBones.length; i++) {
      const b = orderedBones[i];
      bones.push(b.name || `Bone_${i}`);
      const pIdx = b.parent && boneIndexMap.has(b.parent) ? boneIndexMap.get(b.parent) : -1;
      parents.push(pIdx);
      tmp.setFromMatrixPosition(b.matrixWorld).applyMatrix4(invGroup);
      joint_positions.push([tmp.x, tmp.y, tmp.z]);
    }
    setJointsData({
      bones,
      parents,
      joint_positions,
      auto_joint_positions: joint_positions,
    });
  }

  function getJointPositions() {
    if (!jointState || !jointState.currentPositions) return null;
    const p = jointState.currentPositions;
    const N = jointState.bones.length;
    const out = new Array(N);
    for (let i = 0; i < N; i++) {
      const b = i * 3;
      out[i] = [p[b], p[b + 1], p[b + 2]];
    }
    return out;
  }

  function applyJointSnapshot(posArray) {
    if (!jointState || !posArray || posArray.length !== jointState.currentPositions.length) return;
    jointState.currentPositions.set(posArray);
    updateJointGizmos();
  }

  function resetJointsToAuto() {
    if (!jointState || !jointState.autoPositions) return false;
    const before = new Float32Array(jointState.currentPositions);
    const after = new Float32Array(jointState.autoPositions);
    const changed = !floatArraysEqual(before, after, 1e-6);
    jointState.currentPositions.set(after);
    updateJointGizmos();
    if (editModel && changed) {
      pushUndoEntry(editModel, {
        kind: "joints",
        before,
        after,
      });
    } else {
      notifyEditStateChanged();
    }
    return true;
  }

  function getJointHitInfo(clientX, clientY) {
    if (
      !renderer ||
      !camera ||
      !jointGizmoGroup ||
      !jointGizmoGroup.visible ||
      !jointState ||
      !jointState.spheres ||
      jointState.spheres.length === 0
    ) {
      return null;
    }
    const rect = renderer.domElement.getBoundingClientRect
      ? renderer.domElement.getBoundingClientRect()
      : { left: 0, top: 0, width: 800, height: 600 };
    if (rect.width <= 0 || rect.height <= 0) return null;

    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(pointerNdc, camera);
    jointGizmoGroup.updateMatrixWorld(true);
    const hits = raycaster.intersectObjects(jointState.spheres, false);
    if (hits && hits.length > 0) {
      const h = hits[0];
      const idx = h.object && h.object.userData ? h.object.userData.jointIndex : -1;
      if (idx >= 0) return { hit: h, idx };
    }
    return null;
  }

