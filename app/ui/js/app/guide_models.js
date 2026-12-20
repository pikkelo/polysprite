/* Real, self-contained guide assets. No project state or generation calls. */
const GuideModels = (() => {
  const active = new Set();

  const MODELS = {
    frog: {
      url: "/static/vendor/guide/models/frog.glb",
      wire: true,
      modelPos: [0.2, 0, 0.08],
      wirePos: [-0.38, 0.08, -0.18],
      wireScale: 0.88,
      yaw: -5,
      pitch: 4,
      fit: 0.72,
    },
    courier: {
      url: "/static/vendor/guide/models/courier.glb",
      overlay: "rig",
      clipPattern: /walk/i,
      speed: 0.8,
      seek: 0.2,
      yaw: -40,
      pitch: 4,
      fit: 0.8,
    },
    tank: {
      url: "/static/vendor/guide/models/tank.glb",
      wire: true,
      modelPos: [0.68, -0.14, 0.36],
      wirePos: [-1.72, 0.48, -0.96],
      wireScale: 0.82,
      yaw: 35,
      pitch: 14,
      fit: 0.78,
    },
    chest: {
      url: "/static/vendor/guide/models/chest.glb",
      overlay: "hinge",
      clipPattern: /open/i,
      pingPong: true,
      speed: 0.55,
      seek: 0.55,
      fitSeek: 0.95,
      yaw: -36,
      pitch: 18,
      fit: 0.94,
    },
  };

  function close() {
    for (const item of active) {
      if (item.cleanup) item.cleanup();
      item.stage.dispose();
      item.el.querySelector("img").hidden = false;
      delete item.el.dataset.ready;
      delete item.el.dataset.dragging;
    }
    active.clear();
  }

  function rigOverlay(actor) {
    const box = new THREE.Box3().setFromObject(actor.root);
    const height = box.getSize(new THREE.Vector3()).y;
    const material = new THREE.MeshBasicMaterial({ color: 0x3adbd2, depthTest: false, depthWrite: false });
    const sphere = new THREE.SphereGeometry(1, 8, 6);
    const cylinder = new THREE.CylinderGeometry(1, 1, 1, 6);
    const up = new THREE.Vector3(0, 1, 0);
    for (const bone of Object.values(actor.bonesByName)) {
      // Use the learned skeleton's real joints and parent-child connections.
      const children = bone.children.filter(child => child.isBone);
      const joint = new THREE.Mesh(sphere, material);
      joint.scale.setScalar(height * 0.012);
      joint.renderOrder = 999;
      bone.add(joint);
      for (const child of children) {
        const direction = child.position.clone();
        const length = direction.length();
        if (length < 0.00001) continue;
        const link = new THREE.Mesh(cylinder, material);
        link.position.copy(direction).multiplyScalar(0.5);
        link.quaternion.setFromUnitVectors(up, direction.divideScalar(length));
        link.scale.set(height * 0.005, length, height * 0.005);
        link.renderOrder = 998;
        bone.add(link);
      }
    }
  }

  function hingeOverlay(actor) {
    const lid = actor.bonesByName.Lid
      || Object.values(actor.bonesByName).find(b => b.name !== "Root" && b.name !== "Base");
    if (!lid) return;
    const box = new THREE.Box3().setFromObject(actor.root);
    const size = box.getSize(new THREE.Vector3());
    const span = Math.max(size.x, size.y, size.z) || 1;
    const material = new THREE.MeshBasicMaterial({ color: 0x3adbd2, depthTest: false, depthWrite: false });

    // Hinge pin along the real lid bone's X axis with end-cap pivot dots.
    const halfWidth = size.x * 0.46;
    const pin = new THREE.Mesh(new THREE.CylinderGeometry(span * 0.0055, span * 0.0055, halfWidth * 2, 8), material);
    pin.rotation.z = Math.PI / 2;
    pin.renderOrder = 998;
    lid.add(pin);

    const sphere = new THREE.SphereGeometry(span * 0.02, 10, 8);
    for (const side of [-1, 1]) {
      const cap = new THREE.Mesh(sphere, material);
      cap.position.set(side * halfWidth, 0, 0);
      cap.renderOrder = 999;
      lid.add(cap);
    }

    // Motion arc anchored to the base bone, showing the lid's swing range.
    const anchor = lid.parent || actor.root;
    const arcGroup = new THREE.Group();
    arcGroup.position.copy(lid.position);
    const arcRadius = size.z * 0.8;
    const startAngle = 0.14;
    const sweep = (56 * Math.PI) / 180;
    const arcX = halfWidth * 1.32;
    const arc = new THREE.Mesh(new THREE.TorusGeometry(arcRadius, span * 0.0075, 6, 20, sweep), material);
    // Torus lies in XY; rotate into YZ so angle 0 points along +Z and sweeps upward toward +Y.
    arc.rotation.y = -Math.PI / 2;
    arc.rotation.x = -startAngle;
    arc.position.x = arcX;
    arc.renderOrder = 998;
    arcGroup.add(arc);

    const coneGeo = new THREE.ConeGeometry(span * 0.02, span * 0.05, 8);
    for (const end of [
      { angle: startAngle, dir: -1 },
      { angle: startAngle + sweep, dir: 1 },
    ]) {
      const tip = new THREE.Mesh(coneGeo, material);
      tip.position.set(
        arcX,
        Math.sin(end.angle) * arcRadius,
        Math.cos(end.angle) * arcRadius,
      );
      const tangent = new THREE.Vector3(0, Math.cos(end.angle) * end.dir, -Math.sin(end.angle) * end.dir).normalize();
      tip.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
      tip.renderOrder = 999;
      arcGroup.add(tip);
    }
    anchor.add(arcGroup);
  }

  function enableCameraRotation(item) {
    const { stage, el } = item;
    const controls = stage.controls;
    controls.enablePan = false;
    controls.enableZoom = false;
    controls.enableDamping = false;
    controls.rotateSpeed = 0.5;
    stage.canvas.title = "Drag to rotate";
    const home = stage.setCamera({});
    let idleTimer = null;
    let returning = null;
    const stopReturn = () => {
      clearTimeout(idleTimer);
      idleTimer = null;
      returning = null;
    };
    const start = () => {
      stopReturn();
      el.dataset.dragging = "true";
      stage.resume();
    };
    const end = () => {
      delete el.dataset.dragging;
      stage.renderNow();
      stopReturn();
      idleTimer = setTimeout(() => {
        if (!active.has(item)) return;
        if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
          stage.setCamera(home);
          stage.renderNow();
          return;
        }
        const from = stage.setCamera({});
        returning = {
          from,
          yawDelta: ((home.yaw - from.yaw + 540) % 360) - 180,
          started: performance.now(),
        };
        stage.resume();
      }, 3000);
    };
    controls.addEventListener("start", start);
    controls.addEventListener("end", end);
    const removeHook = stage.onBeforeRender(() => {
      if (!returning) return;
      const t = Math.min(1, (performance.now() - returning.started) / 650);
      const eased = 1 - (1 - t) ** 3;
      stage.setCamera({
        ...home,
        yaw: returning.from.yaw + returning.yawDelta * eased,
        pitch: returning.from.pitch + (home.pitch - returning.from.pitch) * eased,
      });
      if (t === 1) returning = null;
    });
    item.cleanup = () => {
      stopReturn();
      removeHook();
      controls.removeEventListener("start", start);
      controls.removeEventListener("end", end);
    };
  }

  function enablePairRotation(item) {
    const { stage, el } = item;
    const canvas = stage.canvas;
    const actors = [stage.getActor("model"), stage.getActor("wire")].map(actor => ({
      group: actor.group, home: actor.group.rotation.y,
    }));
    canvas.title = "Drag to rotate";
    canvas.style.touchAction = "none";
    let angle = 0;
    let pointer = null;
    let idleTimer = null;
    let returning = null;
    const rotate = value => {
      angle = value;
      for (const actor of actors) actor.group.rotation.y = actor.home + value;
    };
    const stopReturn = () => {
      clearTimeout(idleTimer);
      returning = null;
      stage.suspend();
    };
    const start = event => {
      if (event.button !== 0 || pointer) return;
      event.preventDefault();
      stopReturn();
      pointer = { id: event.pointerId, x: event.clientX, angle };
      canvas.setPointerCapture(event.pointerId);
      el.dataset.dragging = "true";
    };
    const move = event => {
      if (!pointer || pointer.id !== event.pointerId) return;
      rotate(pointer.angle + (event.clientX - pointer.x) * Math.PI / canvas.clientWidth);
      stage.renderNow();
    };
    const end = event => {
      if (!pointer || pointer.id !== event.pointerId) return;
      pointer = null;
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
      delete el.dataset.dragging;
      idleTimer = setTimeout(() => {
        if (!active.has(item)) return;
        if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
          rotate(0);
          stage.renderNow();
          return;
        }
        // Return along the shortest turn, even after several full rotations.
        const turn = Math.PI * 2;
        const from = ((angle + Math.PI) % turn + turn) % turn - Math.PI;
        returning = { from, started: performance.now() };
        stage.resume();
      }, 3000);
    };
    canvas.addEventListener("pointerdown", start);
    canvas.addEventListener("pointermove", move);
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("lostpointercapture", end);
    const removeHook = stage.onBeforeRender(() => {
      if (!returning) return;
      const t = Math.min(1, (performance.now() - returning.started) / 650);
      rotate(returning.from * (1 - t) ** 3);
      if (t === 1) {
        returning = null;
        stage.suspend();
      }
    });
    item.cleanup = () => {
      stopReturn();
      removeHook();
      canvas.removeEventListener("pointerdown", start);
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerup", end);
      canvas.removeEventListener("pointercancel", end);
      canvas.removeEventListener("lostpointercapture", end);
      if (pointer && canvas.hasPointerCapture(pointer.id)) canvas.releasePointerCapture(pointer.id);
    };
  }

  async function mount(el) {
    const spec = MODELS[el.dataset.guideModel];
    if (!spec) return;
    const isWire = !!spec.wire;
    let stage;
    try {
      stage = new Stage3D(el, {
        ortho: true, orbit: !isWire, showGrid: false, contactShadow: false, backdrop: "transparent",
        unlit: true, nearest: true, wiggle: false, preserveDrawingBuffer: true,
        // A one-pixel GPU line resolves to half a CSS pixel in the small wireframe preview.
        pixelHeight: isWire ? 256 : 0,
      });
    } catch (_) { return; }
    stage.suspend();
    const item = { el, stage };
    active.add(item);
    if (isWire) stage.canvas.style.imageRendering = "auto";
    try {
      const actor = await stage.addActor("model", spec.url, { position: spec.modelPos || [0, 0, 0] });
      if (!active.has(item)) return;
      if (isWire) {
        const wire = await stage.addActor("wire", spec.url, { position: spec.wirePos, scale: spec.wireScale });
        if (!active.has(item)) return;
        const material = new THREE.MeshBasicMaterial({ color: 0xf1d9c4, wireframe: true, transparent: true, opacity: 0.42 });
        const depth = new THREE.MeshBasicMaterial({ colorWrite: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
        for (const mesh of wire.meshes) {
          mesh.material = material;
          // Hide the back-facing edges with the same mesh's depth, keeping a readable wireframe.
          mesh.add(new THREE.Mesh(mesh.geometry, depth));
        }
      } else {
        const clip = actor.clips.find(name => spec.clipPattern.test(name)) || actor.clips[0];
        if (clip) {
          const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
          stage.playClip("model", clip, { paused: reduced, speed: spec.speed, pingPong: !!spec.pingPong });
          stage.seekClip("model", spec.seek, { normalized: true });
        }
        if (spec.overlay === "rig") rigOverlay(actor);
        else if (spec.overlay === "hinge") hingeOverlay(actor);
      }
      stage.scene.background = null;
      stage.renderer.setClearColor(0x000000, 0);
      stage.setCamera({ yaw: spec.yaw, pitch: spec.pitch });
      if (spec.fitSeek !== undefined) stage.seekClip("model", spec.fitSeek, { normalized: true });
      stage.fitView(spec.fit);
      if (spec.fitSeek !== undefined) stage.seekClip("model", spec.seek, { normalized: true });
      if (isWire) enablePairRotation(item);
      else enableCameraRotation(item);
      stage.renderNow();
      el.querySelector("img").hidden = true;
      el.dataset.ready = "true";
      if (!isWire) stage.resume();
    } catch (error) {
      // The rendered model image remains available when WebGL cannot be created/loaded.
      stage.dispose();
      active.delete(item);
    }
  }

  function open(root) {
    for (const el of root.querySelectorAll(".guide-model")) {
      if (!el._psStage3d) mount(el);
    }
  }
  return { open, close };
})();
