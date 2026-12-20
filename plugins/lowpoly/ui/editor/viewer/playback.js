  // --- Existing Camera, Animation & Material Controls ---

  function setSkeletonVisible(visible) {
    state.skeletonVisible = !!visible;
    if (skeletonHelper) skeletonHelper.visible = state.skeletonVisible && brush.tool !== "joints";
    return state.skeletonVisible;
  }

  function forEachRefLayer(fn) {
    if (baseOverlayState && baseOverlayState.group) fn(baseOverlayState);
    if (layeredOutfits) {
      layeredOutfits.forEach((entry) => {
        if (entry && entry.group) fn(entry);
      });
    }
  }
  function _clearPreviewClip(mixerInst, holder) {
    if (holder && holder._previewClip && mixerInst) {
      // Clips share bindings the mixer doesn't count, so dropping one clip alone breaks the others' next play.
      mixerInst.stopAllAction();
      mixerInst.uncacheRoot(mixerInst.getRoot());
      holder._previewClip = null;
    }
  }

  function _resetAllPoses() {
    if (currentGroup) {
      currentGroup.position.set(0, 0, 0);
      resetSkinnedPose(currentGroup);
    }
    forEachRefLayer((layer) => {
      if (layer.group) {
        layer.group.position.set(0, 0, 0);
        resetSkinnedPose(layer.group);
      }
    });
    if (typeof updateContactShadow === "function") updateContactShadow();
  }

  function playAnimation(clipName) {
    const name = clipName || "bind";
    if (brush.tool === "joints" && name !== "bind") return false;
    const wasPreview = !!state._previewActive;
    state._previewActive = false;
    state._prevAnimBeforePreview = null;
    state._prevSteppedBeforePreview = null;
    state._activeClipData = null;
    state._currentClipLabel = null;
    state.animInPlace = false;
    _clearPreviewClip(mixer, state);
    forEachRefLayer((layer) => _clearPreviewClip(layer.mixer, layer));
    state.currentAnimation = name;

    if (!clipName || name === "bind") {
      if (mixer) mixer.stopAllAction();
      activeAction = null;
      forEachRefLayer((layer) => {
        if (layer.mixer) layer.mixer.stopAllAction();
        layer.action = null;
      });
      _resetAllPoses();
      notifyAnimationState("clip");
      return true;
    }

    if (!mixer || currentClips.length === 0) return false;
    const clip =
      currentClips.find((c) => c.name === name) ||
      THREE.AnimationClip.findByName(currentClips, name);
    if (!clip) return false;

    const nextAction = mixer.clipAction(clip);
    nextAction.reset();
    nextAction.setLoop(state.animLoop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
    nextAction.clampWhenFinished = true;
    nextAction.enabled = true;
    state.animPaused = false;

    if (!wasPreview && activeAction && activeAction !== nextAction) {
      nextAction.play();
      activeAction.crossFadeTo(nextAction, 0.2, false);
    } else {
      mixer.stopAllAction();
      _resetAllPoses();
      nextAction.play();
      mixer.update(0);
    }
    activeAction = nextAction;
    forEachRefLayer((layer) => syncRefLayerToPlayback(layer));
    notifyAnimationState("clip");
    return true;
  }

  function setAnimationSpeed(speed) {
    const s = Number.isFinite(Number(speed)) ? Math.max(0, Number(speed)) : 1.0;
    state.animSpeed = s;
    if (mixer) mixer.timeScale = s;
    forEachRefLayer((layer) => {
      if (layer.mixer) layer.mixer.timeScale = s;
    });
    return s;
  }

  // --- Playback transport (UX-B): pause, scrub, frame step, loop ---
  function setAnimationPaused(paused) {
    state.animPaused = !!paused;
    // A finished one-shot clip restarts when played again.
    if (!state.animPaused && activeAction && !state.animLoop) {
      const dur = activeAction.getClip().duration;
      if (activeAction.time >= dur - 1e-3) {
        activeAction.reset();
        activeAction.play();
      }
      forEachRefLayer((layer) => {
        if (layer.action) {
          const ldur = layer.action.getClip().duration;
          if (layer.action.time >= ldur - 1e-3) {
            layer.action.reset();
            layer.action.play();
          }
        }
      });
    }
    return state.animPaused;
  }

  function setAnimationLoop(loop) {
    state.animLoop = !!loop;
    if (activeAction) {
      activeAction.setLoop(state.animLoop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
      activeAction.clampWhenFinished = true;
      if (state.animLoop) activeAction.paused = false;
    }
    forEachRefLayer((layer) => {
      if (layer.action) {
        layer.action.setLoop(state.animLoop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
        layer.action.clampWhenFinished = true;
        if (state.animLoop) layer.action.paused = false;
      }
    });
    return state.animLoop;
  }

  // Jump to `t` seconds in the current clip (clamped). Ends any cross-fade so the pose is exact.
  function seekAnimation(t) {
    const res = seekClipAction(mixer, activeAction, t);
    forEachRefLayer((layer) => {
      if (layer.mixer && layer.action) seekClipAction(layer.mixer, layer.action, t);
    });
    return res;
  }

  function setAnimationSteppedFps(fps) {
    const n = fps ? Math.round(Number(fps)) : 0;
    state.animSteppedFps = n >= 1 && n <= 60 ? n : null;
    state.animStepAccum = 0;
    return state.animSteppedFps;
  }

  function playClipData(clipData) {
    if (!currentGroup || brush.tool === "joints") return false;
    if (!mixer) {
      const root = currentGroup.children[0] || currentGroup;
      mixer = new THREE.AnimationMixer(root);
      mixer.timeScale = state.animSpeed;
    }
    const threeClip = buildClip(currentGroup, clipData);
    if (!threeClip) return false;
    if (!state._previewActive) {
      state._prevAnimBeforePreview = state.currentAnimation || "bind";
      state._prevSteppedBeforePreview = state.animSteppedFps || null;
      state._previewActive = true;
    }
    state.currentAnimation = String(clipData.id || clipData.name || "__preview__");
    state._currentClipLabel = String(clipData.name || clipData.id || "Preview");
    state._activeClipData = clipData;
    state.animInPlace = !!clipData.in_place;
    setAnimationSteppedFps(clipData.stepped_fps || null);
    const loop = clipData.loop !== undefined ? !!clipData.loop : state.animLoop;
    state.animLoop = loop;
    state.animPaused = false;
    mixer.stopAllAction();
    _clearPreviewClip(mixer, state);
    forEachRefLayer((layer) => {
      if (layer.mixer) layer.mixer.stopAllAction();
      _clearPreviewClip(layer.mixer, layer);
      layer.action = null;
    });
    _resetAllPoses();

    state._previewClip = threeClip;
    const act = mixer.clipAction(threeClip);
    act.reset();
    act.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
    act.clampWhenFinished = true;
    act.enabled = true;
    act.play();
    mixer.update(0);
    activeAction = act;

    forEachRefLayer((layer) => {
      if (!layer.group) return;
      if (!layer.mixer) {
        const lroot = layer.group.children[0] || layer.group;
        layer.mixer = new THREE.AnimationMixer(lroot);
        layer.mixer.timeScale = state.animSpeed;
      }
      const lclip = buildClip(layer.group, clipData);
      if (lclip) {
        layer._previewClip = lclip;
        const lact = layer.mixer.clipAction(lclip);
        lact.reset();
        lact.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
        lact.clampWhenFinished = true;
        lact.enabled = true;
        lact.play();
        layer.mixer.update(0);
        layer.action = lact;
      }
    });
    notifyAnimationState(clipData.id ? "clip" : "preview");
    return true;
  }

  // `clipData` gives the tracks of a clip playing from the model, which moves only as it was baked.
  function setAnimationInPlace(inPlace, clipData = state._activeClipData) {
    state.animInPlace = !!inPlace;
    if (clipData && currentGroup) {
      const wasPaused = state.animPaused;
      const curTime = activeAction ? activeAction.time : 0;
      const updated = { ...clipData, in_place: state.animInPlace, loop: state.animLoop, stepped_fps: state.animSteppedFps };
      if (playClipData(updated)) {
        if (wasPaused) setAnimationPaused(true);
        seekAnimation(curTime);
      }
    }
    return state.animInPlace;
  }

  function stopClipData() {
    if (!state._previewActive) {
      if (state.currentAnimation === "bind") _resetAllPoses();
      return true;
    }
    const prev = state._prevAnimBeforePreview || "bind";
    const prevStep = state._prevSteppedBeforePreview || null;
    state._previewActive = false;
    state._prevAnimBeforePreview = null;
    state._prevSteppedBeforePreview = null;
    state._activeClipData = null;
    state._currentClipLabel = null;
    state.animInPlace = false;
    _clearPreviewClip(mixer, state);
    forEachRefLayer((layer) => _clearPreviewClip(layer.mixer, layer));
    setAnimationSteppedFps(prevStep);
    return playAnimation(prev);
  }

  function getAnimationState() {
    const clip = activeAction ? activeAction.getClip() : null;
    return {
      clip: state.currentAnimation,
      clipId: state._activeClipData?.id || null, // set while a saved clip's own tracks play
      label: state._currentClipLabel || state.currentAnimation,
      preview: !!state._previewActive,
      inPlace: !!state.animInPlace,
      playing: !!clip && !state.animPaused,
      paused: state.animPaused,
      loop: state.animLoop,
      speed: state.animSpeed,
      steppedFps: state.animSteppedFps || null,
      time: activeAction ? activeAction.time : 0,
      duration: clip ? clip.duration : 0,
    };
  }

  function propPartCount() {
    // partsView is declared further down; guard against use before its declaration runs.
    try { return partsView.parts.length; } catch (e) { return 0; }
  }

  function resetCamera() {
    if (!camera || !controls) return;
    const fovRad = THREE.MathUtils.degToRad(cameraFovDeg());
    const aspect = cameraAspect();
    if (currentGroup) {
      currentGroup.rotation.y = 0;
      if (ghostGroup) ghostGroup.rotation.y = 0;
      if (layeredOutfits) {
        layeredOutfits.forEach((entry) => {
          if (entry && entry.group) entry.group.rotation.y = 0;
        });
      }
      const box = new THREE.Box3().setFromObject(currentGroup);
      if (!box.isEmpty()) {
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        const isPropView = typeof document !== "undefined" && document.body && document.body.classList.contains("kind-prop");
        if (isPropView) {
          // Props: fit the bounding sphere in both the vertical and the horizontal field of view,
          // with room for moving parts (an opened lid, a raised barrel) and a slightly raised view.
          const radius = Math.max(size.length() * 0.5, 0.15) * (propPartCount() > 1 ? 1.3 : 1.0);
          const hFov = 2 * Math.atan(Math.tan(fovRad * 0.5) * Math.max(aspect, 0.3));
          const dist = radius / Math.tan(Math.min(fovRad, hFov) * 0.5);
          const dir = new THREE.Vector3(0, 0.32, 1).normalize();
          // Lids, barrels and antennas mostly move upwards: aim a little above the centre.
          if (propPartCount() > 1) center.y += size.y * 0.15;
          camera.position.copy(center).addScaledVector(dir, dist);
          controls.target.copy(center);
          if (camera.isOrthographicCamera) {
            syncOrthoFrustum(dist * Math.tan(fovRad * 0.5), dist);
          } else {
            camera.near = Math.max(0.005, dist * 0.002);
            camera.far = Math.max(200, dist * 50);
            camera.updateProjectionMatrix();
          }
          controls.update();
          return;
        }
        const maxDim = Math.max(size.x, size.y, size.z, 0.5);
        const dist = ((maxDim * 0.5) / Math.tan(fovRad * 0.5)) * 1.45;
        camera.position.set(center.x, center.y + size.y * 0.08, center.z + dist);
        controls.target.copy(center);
        if (camera.isOrthographicCamera) {
          syncOrthoFrustum(dist * Math.tan(fovRad * 0.5), dist);
        } else {
          camera.near = Math.max(0.005, dist * 0.002);
          camera.far = Math.max(200, dist * 50);
          camera.updateProjectionMatrix();
        }
        controls.update();
        return;
      }
    }
    camera.position.set(0, 1.05, 3.1);
    controls.target.set(0, 0.9, 0);
    if (camera.isOrthographicCamera) syncOrthoFrustum(3.1 * Math.tan(fovRad * 0.5), 3.1);
    controls.update();
  }

  function setPs1Mode(enabled) {
    state.ps1 = !!enabled;
    ps1SnapUniform.value = state.ps1 ? 140.0 : 0.0;
    if (renderer) {
      if (renderer.domElement && renderer.domElement.style) {
        renderer.domElement.style.imageRendering = state.ps1 ? "pixelated" : "";
      }
      resize();
    }
    applyMaterialState();
    return state.ps1;
  }

  function setWiggleEnabled(enabled) {
    state.wiggle = !!enabled;
    wiggleActiveUniform.value = state.wiggle ? 1.0 : 0.0;
    if (!state.wiggle) {
      resetWigglePhysicsState();
    }
    return state.wiggle;
  }

  function toggle(key) {
    const k = key === "nearest" ? "nearestFilter" : key;
    if (k === "ps1") {
      return setPs1Mode(!state.ps1);
    }
    if (k === "ortho") {
      return setOrthoMode(!state.ortho);
    }
    if (k === "wiggle") {
      return setWiggleEnabled(!state.wiggle);
    }
    state[k] = !state[k];
    if (k === "nearestFilter") state.nearestFilterPinned = true;
    if (k === "showGrid" && gridHelper) {
      gridHelper.visible = state.showGrid;
    } else if (k === "skeletonVisible") {
      setSkeletonVisible(state.skeletonVisible);
    } else if (k !== "turntable") {
      applyMaterialState();
    }
    return state[k];
  }

  function setOption(key, val) {
    const k = key === "nearest" ? "nearestFilter" : key;
    if (k === "animSpeed") {
      setAnimationSpeed(val);
      return;
    }
    if (k === "ps1") {
      setPs1Mode(val);
      return;
    }
    if (k === "ortho") {
      setOrthoMode(val);
      return;
    }
    if (k === "wiggle") {
      setWiggleEnabled(val);
      return;
    }
    state[k] = !!val;
    if (k === "nearestFilter") state.nearestFilterPinned = true;
    if (k === "showGrid" && gridHelper) {
      gridHelper.visible = state.showGrid;
    } else if (k === "skeletonVisible") {
      setSkeletonVisible(state.skeletonVisible);
    } else if (k !== "turntable") {
      applyMaterialState();
    }
  }

  function setWireframe(enabled) {
    state.wireframe = !!enabled;
    applyMaterialState();
    return state.wireframe;
  }

