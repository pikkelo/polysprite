/* ==== STAGE-3D: window.Stage3D ====
   Instantiable Three.js 3D viewport for extra screens, plugin workbenches, split-views and multi-actor
   scenes. Shares procedural floor, backdrop, contact-shadow, PS1 vertex-snap, wiggle physics, material
   and GLB helpers with the studio's view through `ViewKit` (viewer/kit.js) while keeping independent state,
   scene, camera, controls and WebGLRenderer per Stage3D instance. Needs only three.min.js, OrbitControls.js,
   GLTFLoader.js and viewer/kit.js, so it also loads on its own (a plugin page). */

(function () {
  "use strict";

  // Inside sandboxed "3d" plugin frames (`connect-src 'none'`), THREE.ImageBitmapLoader's default
  // `fetch(blobUrl)` violates CSP. Decode blob:/data: textures through <img> (allowed by `img-src`)
  // and `createImageBitmap`, keeping `connect-src 'none'` locked down.
  if (
    typeof THREE !== "undefined" &&
    THREE.ImageBitmapLoader &&
    THREE.ImageBitmapLoader.prototype &&
    typeof THREE.ImageBitmapLoader.prototype.load === "function" &&
    !THREE.ImageBitmapLoader.prototype._psNoFetchBlob
  ) {
    const origLoad = THREE.ImageBitmapLoader.prototype.load;
    THREE.ImageBitmapLoader.prototype._psNoFetchBlob = true;
    THREE.ImageBitmapLoader.prototype.load = function (url, onLoad, onProgress, onError) {
      let resolved = url === undefined ? "" : String(url);
      if (this.path !== undefined) resolved = this.path + resolved;
      if (this.manager && typeof this.manager.resolveURL === "function") {
        resolved = this.manager.resolveURL(resolved);
      }
      if (!/^(?:blob|data):/i.test(resolved) || typeof Image === "undefined") {
        return origLoad.call(this, url, onLoad, onProgress, onError);
      }
      const manager = this.manager;
      const cache = THREE.Cache;
      if (cache && typeof cache.get === "function") {
        const cached = cache.get(resolved);
        if (cached !== undefined) {
          if (manager && typeof manager.itemStart === "function") manager.itemStart(resolved);
          setTimeout(() => {
            if (onLoad) onLoad(cached);
            if (manager && typeof manager.itemEnd === "function") manager.itemEnd(resolved);
          }, 0);
          return cached;
        }
      }
      if (manager && typeof manager.itemStart === "function") manager.itemStart(resolved);
      const opts = Object.assign({}, this.options || {}, { colorSpaceConversion: "none" });
      const img = new Image();
      const finish = (bitmap) => {
        if (cache && typeof cache.add === "function") cache.add(resolved, bitmap);
        if (onLoad) onLoad(bitmap);
        if (manager && typeof manager.itemEnd === "function") manager.itemEnd(resolved);
      };
      img.onload = () => {
        if (typeof createImageBitmap === "function") {
          createImageBitmap(img, opts).then(finish, () => finish(img));
        } else {
          finish(img);
        }
      };
      img.onerror = (err) => {
        if (onError) onError(err);
        if (manager && typeof manager.itemError === "function") manager.itemError(resolved);
        if (manager && typeof manager.itemEnd === "function") manager.itemEnd(resolved);
      };
      img.src = resolved;
      return undefined;
    };
  }

  function kit() {
    if (typeof ViewKit === "undefined") {
      throw new Error("Stage3D requires viewer/kit.js (ViewKit) to be loaded first.");
    }
    return ViewKit;
  }

  function readVec3(v, out) {
    if (Array.isArray(v) && v.length >= 3) {
      out.set(Number(v[0]) || 0, Number(v[1]) || 0, Number(v[2]) || 0);
      return true;
    }
    if (v && typeof v === "object" && ("x" in v || "y" in v || "z" in v)) {
      out.set(Number(v.x) || 0, Number(v.y) || 0, Number(v.z) || 0);
      return true;
    }
    return false;
  }

  function defaultBackdrop() {
    if (typeof document !== "undefined" && document.documentElement) {
      return document.documentElement.dataset.backdrop || "workshop";
    }
    return "workshop";
  }

  const LIVE_STAGES = new Set();

  function Stage3D(container, opts = {}) {
    if (!(this instanceof Stage3D)) return new Stage3D(container, opts);
    const K = kit();

    const isEl =
      container &&
      ((typeof HTMLElement !== "undefined" && container instanceof HTMLElement) ||
        (typeof container === "object" && typeof container.appendChild === "function"));
    const el = isEl ? container : document.createElement("div");
    if (el._psStage3d && el._psStage3d !== this && !el._psStage3d._disposed) {
      try {
        el._psStage3d.dispose();
      } catch (_) {}
    }
    if (el.classList && typeof el.classList.add === "function") el.classList.add("ps-stage3d");
    if (!el.style) el.style = {};
    if (!el.dataset) el.dataset = {};
    if (!container) {
      el.style.width = "100%";
      el.style.height = "100%";
      el.style.minHeight = "220px";
      el.style.flex = "1 1 auto";
    }
    if (!el.style.position) {
      let pos = "";
      try {
        pos = el.isConnected ? getComputedStyle(el).position : "";
      } catch (_) {}
      if (!pos || pos === "static") el.style.position = "relative";
    }
    if (!el.style.overflow) el.style.overflow = "hidden";

    this.el = el;
    this.container = el;
    el._psStage3d = this;
    this._disposed = false;
    this._suspended = false;
    LIVE_STAGES.add(this);
    this._actors = new Map(); // id -> actor record
    this._loadTokens = new Map(); // id -> number
    this._lastFloorSize = 0;
    this._beforeRenderHooks = new Map(); // fn -> { strikes: number }
    this._afterRenderHooks = new Map(); // fn -> { strikes: number }
    this._surfaceStrokes = new Set(); // active surfaceStroke handles
    this._hookViewport = new THREE.Vector4();
    this._hookScissor = new THREE.Vector4();
    this._raycaster = new THREE.Raycaster();
    this._viewRT = null;
    this._viewRTSize = [0, 0];
    this._viewPixels = null;
    this._viewFlip = null;

    const explicitNearest =
      opts.nearestFilter !== undefined ? !!opts.nearestFilter : opts.nearest !== undefined ? !!opts.nearest : null;
    this._autoNearest = explicitNearest === null;
    this._options = {
      unlit: opts.unlit !== undefined ? !!opts.unlit : true,
      nearestFilter: explicitNearest !== null ? explicitNearest : false,
      wireframe: !!opts.wireframe,
      flatShading: !!opts.flatShading,
      ps1: !!opts.ps1,
      wiggle: opts.wiggle !== undefined ? !!opts.wiggle : true,
      turntable: !!opts.turntable,
      showGrid: opts.showGrid !== undefined ? !!opts.showGrid : true,
      backdrop: opts.backdrop || defaultBackdrop(),
      contactShadow: opts.contactShadow !== undefined ? !!opts.contactShadow : true,
      ortho: !!opts.ortho,
      pixelHeight: Number(opts.pixelHeight) > 0 ? Math.round(Number(opts.pixelHeight)) : 0,
    };

    this._fov = Number(opts.fov) > 0 ? Number(opts.fov) : 42;
    this._ps1SnapUniform = { value: this._options.ps1 ? 140.0 : 0.0 };

    const initW = Math.max(1, el.clientWidth || Number(opts.width) || 320);
    const initH = Math.max(1, el.clientHeight || Number(opts.height) || 240);
    const aspect = initW / initH;

    this.scene = new THREE.Scene();
    this.scene.background = null;
    this._clock = new THREE.Clock();

    this._target = new THREE.Vector3(0, 0.9, 0);
    this._perspCamera = new THREE.PerspectiveCamera(this._fov, aspect, 0.01, 500);
    this._perspCamera.position.set(0, 1.05, 3.1);
    const initHalfH = 3.1 * Math.tan(THREE.MathUtils.degToRad(this._fov) * 0.5);
    this._orthoCamera = new THREE.OrthographicCamera(
      -initHalfH * aspect,
      initHalfH * aspect,
      initHalfH,
      -initHalfH,
      -200,
      500
    );
    this._orthoCamera.position.copy(this._perspCamera.position);
    this.camera = this._options.ortho ? this._orthoCamera : this._perspCamera;
    this.camera.lookAt(this._target);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      stencil: false,
      preserveDrawingBuffer: !!opts.preserveDrawingBuffer,
    });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(this._effectivePixelRatio(initH));
    this.renderer.setSize(initW, initH, false);
    this.renderer.outputEncoding = THREE.sRGBEncoding;

    this.canvas = this.renderer.domElement;
    this.canvas.style.position = "absolute";
    this.canvas.style.inset = "0";
    this.canvas.style.display = "block";
    this.canvas.style.width = "100%";
    this.canvas.style.height = "100%";
    if (this._options.ps1 || this._options.pixelHeight > 0) this.canvas.style.imageRendering = "pixelated";
    el.appendChild(this.canvas);

    this.controls = null;
    if (opts.orbit !== false && typeof THREE.OrbitControls === "function") {
      this.controls = new THREE.OrbitControls(this.camera, this.canvas);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.08;
      this.controls.target.copy(this._target);
      this.controls.update();
    }

    const look = K.resolveBackdropLook(this._options.backdrop);
    this._lights = K.createStudioLights(this.scene, look.rim);

    this._gridHelper = new THREE.Group();
    this._gridHelper.position.y = 0;
    this._gridHelper.visible = this._options.showGrid;
    this.scene.add(this._gridHelper);

    this._shadowGroup = new THREE.Group();
    this._shadowGroup.visible = this._options.contactShadow;
    this.scene.add(this._shadowGroup);

    this._actorRoot = new THREE.Group();
    this.scene.add(this._actorRoot);

    this._applyBackdropAndFloor(true);
    if (opts.camera && typeof opts.camera === "object") {
      this.setCamera(opts.camera);
    }

    this._onWinResize = () => this.resize();
    if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      window.addEventListener("resize", this._onWinResize);
    }
    this._ro = null;
    if (typeof ResizeObserver === "function") {
      this._ro = new ResizeObserver(() => this.resize());
      this._ro.observe(el);
    }

    this._onKeyDown = null;
    this._unbindCameraHotkeys = null;
    if (opts.captureKeys) {
      if (el.tabIndex < 0) el.tabIndex = 0;
      this._unbindCameraHotkeys = K.bindCameraHotkeys(el, {
        front: () => this.setCamera({ pitch: 0, yaw: 0 }),
        back: () => this.setCamera({ pitch: 0, yaw: 180 }),
        right: () => this.setCamera({ pitch: 0, yaw: 90 }),
        left: () => this.setCamera({ pitch: 0, yaw: 270 }),
        top: () => this.setCamera({ pitch: 89.9, yaw: 0 }),
        bottom: () => this.setCamera({ pitch: -89.9, yaw: 180 }),
        toggleOrtho: () => this.setCamera({ ortho: !this._options.ortho }),
        camera: () => this.fitView(),
        fit: () => this.fitView(),
        reset: () => this.fitView(),
        orbitStep: (dYaw, dPitch) => this.controls && K.orbitStep(this.controls, dYaw, dPitch),
        enabled: () => !this._disposed,
      });
      this._onKeyDown = (e) => this._handleKeyDown(e);
      if (typeof el.addEventListener === "function") el.addEventListener("keydown", this._onKeyDown);
    }

    this._rafId = 0;
    this._tick = () => {
      if (this._disposed || this._suspended) {
        this._rafId = 0;
        return;
      }
      this._rafId = requestAnimationFrame(this._tick);
      this._stepFrame();
    };
    this._rafId = requestAnimationFrame(this._tick);
  }

  Stage3D.prototype._effectivePixelRatio = function (viewH) {
    const ph = Number(this._options && this._options.pixelHeight) || 0;
    if (ph > 0 && viewH > 0) {
      return Math.max(0.05, Math.min(2, ph / viewH));
    }
    if (this._options && this._options.ps1) return 0.45;
    return Math.min((typeof window !== "undefined" && window.devicePixelRatio) || 1, 2);
  };

  Stage3D.prototype._handleKeyDown = function (e) {
    if (this._disposed || e.defaultPrevented || e.altKey || e.metaKey) return;
    const t = e.target;
    if (t && t !== this.el && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
    if (e.key === ".") {
      e.preventDefault();
      this.fitView();
    } else if (e.key === " " && !e.ctrlKey) {
      e.preventDefault();
      this._actors.forEach((a) => {
        if (a.activeAction) a.animPaused = !a.animPaused;
      });
    }
  };

  Stage3D.prototype._sceneBounds = function () {
    const box = new THREE.Box3();
    if (!this._actors.size) return box;
    this._actorRoot.updateMatrixWorld(true);
    this._actors.forEach((a) => {
      if (a.group && a.group.visible) box.expandByObject(a.group);
    });
    return box;
  };

  Stage3D.prototype._applyBackdropAndFloor = function (forceFloor = false) {
    if (this._disposed) return;
    const K = kit();
    const bd = this._options.backdrop;
    const look = K.resolveBackdropLook(bd);
    this.el.dataset.backdrop = bd;
    if (bd === "none" || bd === "transparent") {
      this.el.style.background = "transparent";
    } else {
      this.el.style.background = look.bg;
    }
    if (this._lights && this._lights.rim) {
      this._lights.rim.color = K.linColor(look.rim);
    }
    const size = K.computeBoundsFloorSize(this._sceneBounds());
    if (forceFloor || Math.abs(size - this._lastFloorSize) > 1e-3) {
      this._lastFloorSize = size;
      K.buildFloorInto(this._gridHelper, size, look, this.renderer);
    }
    this._actors.forEach((a) => {
      if (a.shadow && a.shadow.material) a.shadow.material.opacity = look.shadow;
    });
  };

  Stage3D.prototype._updateActorShadow = function (actor) {
    if (!actor || !actor.shadow) return;
    if (actor.attachedTo || !actor.group || !actor.group.visible) {
      actor.shadow.visible = false;
      return;
    }
    actor.group.updateMatrixWorld(true);
    kit().fitContactShadow(actor.shadow, new THREE.Box3().setFromObject(actor.group));
  };

  Stage3D.prototype._applyActorMaterials = function (actor) {
    if (!actor || !actor.root) return;
    const useNearest = !!(
      this._options.ps1 ||
      this._options.nearestFilter ||
      (this._autoNearest && actor.hasEmbeddedNearest)
    );
    const matOpts = {
      unlit: this._options.unlit,
      hasRealTexture: actor.hadEmbeddedMap,
      nearestFilter: useNearest,
      ps1: this._options.ps1,
      wireframe: this._options.wireframe,
      flatShading: this._options.flatShading,
      noTexture: false,
      forceTransparent: false,
      forceOpacity: 1.0,
      uniforms: actor.wiggleRig.uniforms,
      extraPatchFn: null,
      cacheTag: "stage3d_ps1_wiggle_v1",
    };
    const K = kit();
    actor.root.traverse((node) => {
      K.applyMeshMaterialMode(node, actor.origMaterials, matOpts);
      if (node && node.isMesh && !node.userData.partsOverlay && !node.userData.isOutline && actor.materialPatches && actor.materialPatches.size) {
        actor.materialPatches.forEach((patchFn) => {
          try {
            patchFn(node.material, node, actor);
          } catch (err) {
            console.warn("[Stage3D] patchActorMaterial error:", err);
          }
        });
      }
    });
  };

  Stage3D.prototype.patchActorMaterial = function (actorId, patchFn) {
    const actor = this._actors.get(String(actorId || ""));
    if (!actor) return () => {};
    if (!actor.materialPatches) actor.materialPatches = new Set();
    if (patchFn === null || patchFn === undefined) {
      actor.materialPatches.clear();
      this._applyActorMaterials(actor);
      return () => {};
    }
    if (typeof patchFn !== "function") {
      throw new Error("Stage3D.patchActorMaterial: patchFn must be a function or null");
    }
    actor.materialPatches.add(patchFn);
    this._applyActorMaterials(actor);
    return () => {
      if (!actor.materialPatches || !actor.materialPatches.delete(patchFn)) return;
      if (!this._disposed && this._actors.get(actor.id) === actor) {
        this._applyActorMaterials(actor);
      }
    };
  };

  Stage3D.prototype._applyAttachment = function (actor, attachSpec) {
    if (!actor) return;
    const K = kit();
    if (!attachSpec || !attachSpec.actorId || !attachSpec.bone) {
      actor.attachedTo = null;
      actor.attachSpec = null;
      if (actor.group.parent !== this._actorRoot) {
        this._actorRoot.add(actor.group);
      }
      return;
    }
    actor.attachSpec = {
      actorId: String(attachSpec.actorId),
      bone: String(attachSpec.bone),
      offset: Array.isArray(attachSpec.offset) ? attachSpec.offset.slice(0, 3) : null,
      rotation: Array.isArray(attachSpec.rotation) ? attachSpec.rotation.slice(0, 3) : null,
    };
    const parentActor = this._actors.get(actor.attachSpec.actorId);
    const boneNode = parentActor ? K.findNamedBone(parentActor.bones, actor.attachSpec.bone) : null;
    if (boneNode) {
      boneNode.add(actor.group);
      actor.attachedTo = { actorId: parentActor.id, bone: boneNode.name };
    } else {
      if (actor.group.parent !== this._actorRoot) this._actorRoot.add(actor.group);
      actor.attachedTo = null;
    }
    if (actor.attachSpec.offset) {
      readVec3(actor.attachSpec.offset, actor.group.position);
    }
    if (actor.attachSpec.rotation) {
      const r = actor.attachSpec.rotation;
      actor.group.rotation.set(Number(r[0]) || 0, Number(r[1]) || 0, Number(r[2]) || 0);
    }
  };

  Stage3D.prototype._rebindDependents = function (parentId) {
    this._actors.forEach((child) => {
      if (child.attachSpec && child.attachSpec.actorId === parentId) {
        this._applyAttachment(child, child.attachSpec);
        this._updateActorShadow(child);
      }
    });
  };

  Stage3D.prototype.addActor = async function (id, srcOrArrayBuffer, opts = {}) {
    const actorId = String(id || "").trim();
    if (!actorId) throw new Error("Stage3D.addActor: id is required");
    if (this._disposed) throw new Error("Stage3D.addActor: stage is disposed");

    const K = kit();
    const token = (this._loadTokens.get(actorId) || 0) + 1;
    this._loadTokens.set(actorId, token);

    const src = typeof srcOrArrayBuffer === "string" ? await Stage3D.fetchBytes(srcOrArrayBuffer) : srcOrArrayBuffer;
    if (this._disposed || this._loadTokens.get(actorId) !== token) return null;
    const gltf = await K.loadGltfSource(src);
    if (this._disposed || this._loadTokens.get(actorId) !== token) {
      K.disposeObject3D(gltf.scene, null);
      return null;
    }

    if (this._actors.has(actorId)) {
      this._removeActorInternal(actorId, true);
    }

    const root = gltf.scene;
    const group = new THREE.Group();
    group.name = `actor:${actorId}`;
    group.add(root);

    const origMaterials = new WeakMap();
    const parsed = K.inspectGltfScene(root, origMaterials, { ensureWiggle: true });
    const wiggleRig = K.createWiggleRig(this._ps1SnapUniform);
    wiggleRig.uniforms.uWiggleActive.value = this._options.wiggle ? 1.0 : 0.0;
    if (parsed.boneCount > 0) {
      const wb = K.findWiggleBones(parsed.orderedBones);
      wiggleRig.phys.headBone = wb.headBone;
      wiggleRig.phys.hipsBone = wb.hipsBone;
    }

    const clips = Array.isArray(gltf.animations) ? gltf.animations : [];
    const mixer = clips.length > 0 ? new THREE.AnimationMixer(root) : null;
    const look = K.resolveBackdropLook(this._options.backdrop);
    const shadow = K.createContactShadow(look.shadow);
    this._shadowGroup.add(shadow);

    const meshes = [];
    root.traverse((node) => {
      if (node && node.isMesh) meshes.push(node);
    });
    const bonesByName = {};
    parsed.orderedBones.forEach((b) => {
      if (b && b.name && !bonesByName[b.name]) bonesByName[b.name] = b;
    });

    const actor = {
      id: actorId,
      name: typeof opts.name === "string" && opts.name.trim() ? opts.name.trim() : actorId,
      meta: opts.meta && typeof opts.meta === "object" ? { ...opts.meta } : {},
      group,
      root,
      meshes,
      origMaterials,
      verts: parsed.verts,
      tris: parsed.tris,
      hasEmbeddedNearest: parsed.hasEmbeddedNearest,
      hadEmbeddedMap: parsed.hadEmbeddedMap,
      boneCount: parsed.boneCount,
      bones: parsed.orderedBones,
      bonesByName,
      wiggleVerts: parsed.activeWiggleVerts,
      wiggleRig,
      clips,
      mixer,
      activeAction: null,
      dataClip: null, // the clip playing from data, to drop when the next one plays
      currentClip: "bind",
      animSpeed: 1.0,
      animLoop: true,
      animPaused: false,
      shadow,
      attachSpec: null,
      attachedTo: null,
      materialPatches: new Set(),
    };

    this._actorRoot.add(group);
    this._actors.set(actorId, actor);

    this._applyActorMaterials(actor);
    this.setActorTransform(actorId, opts);
    this._rebindDependents(actorId);
    this._actorRoot.updateMatrixWorld(true);
    this._updateActorShadow(actor);
    this._applyBackdropAndFloor(false);

    if (opts.fit) this.fitView(typeof opts.fit === "number" ? opts.fit : undefined);
    return this.getActor(actorId);
  };

  Stage3D.prototype._removeActorInternal = function (actorId, keepDependentsSpec) {
    const actor = this._actors.get(actorId);
    if (!actor) return false;
    const K = kit();

    // Detach any child actors parented onto this actor's bones before disposing its hierarchy.
    this._actors.forEach((child) => {
      if (child !== actor && child.attachedTo && child.attachedTo.actorId === actorId) {
        this._actorRoot.add(child.group);
        child.attachedTo = null;
        if (!keepDependentsSpec) child.attachSpec = null;
        this._updateActorShadow(child);
      }
    });

    if (actor.mixer) {
      actor.mixer.stopAllAction();
      actor.mixer.uncacheRoot(actor.root);
      actor.mixer = null;
    }
    actor.activeAction = null;

    if (actor.shadow) {
      if (actor.shadow.parent) actor.shadow.parent.remove(actor.shadow);
      K.disposeObject3D(actor.shadow, null);
      actor.shadow = null;
    }

    if (actor.group) {
      if (actor.group.parent) actor.group.parent.remove(actor.group);
      K.disposeObject3D(actor.group, actor.origMaterials);
      actor.group = null;
    }
    this._actors.delete(actorId);
    return true;
  };

  Stage3D.prototype.removeActor = function (id) {
    const actorId = String(id || "");
    this._loadTokens.set(actorId, (this._loadTokens.get(actorId) || 0) + 1);
    const ok = this._removeActorInternal(actorId, false);
    if (ok && !this._disposed) this._applyBackdropAndFloor(false);
    return ok;
  };

  Stage3D.prototype.clearActors = function () {
    for (const id of Array.from(this._actors.keys())) {
      this._loadTokens.set(id, (this._loadTokens.get(id) || 0) + 1);
      this._removeActorInternal(id, false);
    }
    this._actorRoot.rotation.set(0, 0, 0);
    if (!this._disposed) this._applyBackdropAndFloor(false);
  };

  Stage3D.prototype.getActor = function (id) {
    const a = this._actors.get(String(id || ""));
    if (!a) return null;
    a.group.updateMatrixWorld(true);
    const wp = new THREE.Vector3();
    a.group.getWorldPosition(wp);
    return {
      id: a.id,
      name: a.name || a.id,
      object: a.group,
      visible: !!(a.group && a.group.visible),
      meta: a.meta ? { ...a.meta } : {},
      group: a.group,
      root: a.root,
      meshes: a.meshes ? a.meshes.slice() : [],
      verts: a.verts,
      tris: a.tris,
      hasRig: a.boneCount > 0,
      boneCount: a.boneCount,
      bones: a.bones.map((b) => b.name),
      bonesByName: a.bonesByName ? { ...a.bonesByName } : {},
      clips: a.clips.map((c) => c.name),
      hasWiggle: a.wiggleVerts > 0,
      wiggleVerts: a.wiggleVerts,
      position: [a.group.position.x, a.group.position.y, a.group.position.z],
      worldPosition: [wp.x, wp.y, wp.z],
      rotationY: a.group.rotation.y,
      scale: a.group.scale.x,
      attachedTo: a.attachedTo ? { ...a.attachedTo } : null,
      clip: a.currentClip,
    };
  };

  Stage3D.prototype.listActors = function () {
    const out = [];
    for (const id of this._actors.keys()) {
      const desc = this.getActor(id);
      if (desc) out.push(desc);
    }
    return out;
  };

  Stage3D.prototype.pickActor = function (clientX, clientY) {
    if (this._disposed || !this.camera || !this.canvas || !this._actors.size) return null;
    if (typeof this.canvas.getBoundingClientRect !== "function") return null;
    const rect = this.canvas.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return null;

    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1
    );
    const rc = this._raycaster || (this._raycaster = new THREE.Raycaster());
    rc.setFromCamera(ndc, this.camera);

    const groupToId = new Map();
    this._actors.forEach((rec, id) => {
      if (rec.group && rec.group.visible) groupToId.set(rec.group, id);
    });
    if (!groupToId.size) return null;

    // Raycast top-level actor groups only so attached child actors aren't tested twice;
    // walking up from hit.object still resolves the innermost attached actor first.
    const roots = [];
    groupToId.forEach((_, grp) => {
      let nested = false;
      let p = grp.parent;
      while (p) {
        if (groupToId.has(p)) {
          nested = true;
          break;
        }
        p = p.parent;
      }
      if (!nested) roots.push(grp);
    });

    this._actorRoot.updateMatrixWorld(true);
    const hits = rc.intersectObjects(roots, true) || [];
    for (let i = 0; i < hits.length; i++) {
      const hit = hits[i];
      if (!hit || !hit.object) continue;
      let cur = hit.object;
      let hidden = false;
      let pickedId = null;
      while (cur) {
        if (cur.visible === false) {
          hidden = true;
          break;
        }
        if (pickedId === null && groupToId.has(cur)) {
          pickedId = groupToId.get(cur);
        }
        cur = cur.parent;
      }
      if (hidden || pickedId === null) continue;

      let normal = null;
      if (hit.face && hit.face.normal && typeof hit.face.normal.clone === "function") {
        normal = hit.face.normal.clone();
        if (hit.object.matrixWorld && typeof normal.transformDirection === "function") {
          normal.transformDirection(hit.object.matrixWorld).normalize();
        }
      } else if (hit.normal) {
        normal = typeof hit.normal.clone === "function" ? hit.normal.clone() : hit.normal;
      }

      return {
        id: pickedId,
        actor: this.getActor(pickedId),
        point: hit.point && typeof hit.point.clone === "function" ? hit.point.clone() : null,
        normal,
        distance: Number.isFinite(hit.distance) ? hit.distance : 0,
        mesh: hit.object,
      };
    }
    return null;
  };

  Stage3D.prototype.raycastSurface = function (clientX, clientY, opts = {}) {
    if (this._disposed || !this.camera || !this.canvas) return null;
    if (typeof this.canvas.getBoundingClientRect !== "function") return null;
    const rect = this.canvas.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return null;

    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1
    );
    const rc = this._raycaster || (this._raycaster = new THREE.Raycaster());
    rc.setFromCamera(ndc, this.camera);

    const o = opts && typeof opts === "object" ? opts : {};
    const includeHidden = !!o.includeHidden;
    const groupToId = new Map();
    const roots = [];

    if (Array.isArray(o.objects) && o.objects.length) {
      this._actors.forEach((rec, id) => {
        if (rec.group) groupToId.set(rec.group, id);
      });
      for (const obj of o.objects) {
        if (obj) roots.push(obj);
      }
    } else {
      const wantedIds = o.actorId
        ? new Set([String(o.actorId)])
        : Array.isArray(o.actorIds)
          ? new Set(o.actorIds.map(String))
          : null;
      this._actors.forEach((rec, id) => {
        if (!rec.group) return;
        if (!includeHidden && !rec.group.visible) return;
        if (wantedIds && !wantedIds.has(id)) return;
        groupToId.set(rec.group, id);
      });
      if (!groupToId.size) return null;
      groupToId.forEach((_, grp) => {
        let nested = false;
        let p = grp.parent;
        while (p) {
          if (groupToId.has(p)) {
            nested = true;
            break;
          }
          p = p.parent;
        }
        if (!nested) roots.push(grp);
      });
    }
    if (!roots.length) return null;

    this._actorRoot.updateMatrixWorld(true);
    // Keep posed SkinnedMesh skeletons synchronized before raycasting.
    for (const r of roots) {
      if (typeof r.traverse === "function") {
        r.traverse((n) => {
          if (n && n.isSkinnedMesh && n.skeleton && typeof n.skeleton.update === "function") {
            n.skeleton.update();
          }
        });
      }
    }

    const hits = rc.intersectObjects(roots, true) || [];
    const K = kit();
    for (let i = 0; i < hits.length; i++) {
      const hit = hits[i];
      if (!hit || !hit.object || !hit.object.isMesh) continue;
      if (hit.object.userData && (hit.object.userData.partsOverlay || hit.object.userData.isOutline)) continue;

      let cur = hit.object;
      let hidden = false;
      let pickedId = null;
      while (cur) {
        if (!includeHidden && cur.visible === false) {
          hidden = true;
          break;
        }
        if (pickedId === null && groupToId.has(cur)) {
          pickedId = groupToId.get(cur);
        }
        cur = cur.parent;
      }
      if (hidden) continue;
      if (!Array.isArray(o.objects) && pickedId === null) continue;

      const surfaceHit = K.computeSurfaceHit(hit, pickedId);
      if (!surfaceHit) continue;
      if (typeof o.filter === "function" && !o.filter(surfaceHit, hit)) continue;
      return surfaceHit;
    }
    return null;
  };

  Stage3D.prototype.surfaceStroke = function (opts = {}) {
    const o = opts && typeof opts === "object" ? opts : {};
    const canvas = this.canvas;
    if (!canvas || typeof canvas.addEventListener !== "function") {
      return { setActive() {}, isActive: () => false, destroy() {} };
    }

    let active = o.active !== undefined ? !!o.active : true;
    let destroyed = false;
    let spaceHeld = false;
    let stroke = null;
    let suppressMouseDown = false;
    const button = o.button !== undefined ? Number(o.button) : 0;
    const requireHit = o.requireHit !== false;

    const getRaycastOpts = () => {
      if (o.raycastOpts && typeof o.raycastOpts === "object") return o.raycastOpts;
      const rc = {};
      if (o.actorId !== undefined) rc.actorId = o.actorId;
      if (o.actorIds !== undefined) rc.actorIds = o.actorIds;
      if (o.objects !== undefined) rc.objects = o.objects;
      if (o.filter !== undefined) rc.filter = o.filter;
      return rc;
    };

    const matchesModifiers = (e) => {
      if (typeof o.match === "function") return !!o.match(e);
      const mods = o.modifiers;
      if (!mods || typeof mods !== "object") return true;
      if (mods.shift !== undefined && !!e.shiftKey !== !!mods.shift) return false;
      if (mods.ctrl !== undefined && !!e.ctrlKey !== !!mods.ctrl) return false;
      if (mods.alt !== undefined && !!e.altKey !== !!mods.alt) return false;
      if (mods.meta !== undefined && !!e.metaKey !== !!mods.meta) return false;
      return true;
    };

    const isEditable = (target) => {
      if (!target || !target.tagName) return false;
      if (target.isContentEditable) return true;
      return /^(INPUT|TEXTAREA|SELECT)$/.test(String(target.tagName).toUpperCase());
    };

    const restoreOrbit = () => {
      if (stroke && stroke.savedControlsEnabled !== null && this.controls) {
        this.controls.enabled = stroke.savedControlsEnabled;
      }
    };

    const onKeyDown = (e) => {
      if ((e.code === "Space" || e.key === " ") && !isEditable(e.target)) spaceHeld = true;
    };
    const onKeyUp = (e) => {
      if (e.code === "Space" || e.key === " ") spaceHeld = false;
    };
    const onBlur = () => {
      spaceHeld = false;
      suppressMouseDown = false;
      if (stroke) {
        const last = stroke.lastHit;
        restoreOrbit();
        stroke = null;
        if (typeof o.onEnd === "function") o.onEnd(last, null);
      }
    };

    const onMouseDown = (e) => {
      if (suppressMouseDown && e.button === button) {
        suppressMouseDown = false;
        if (typeof e.stopPropagation === "function") e.stopPropagation();
        if (typeof e.preventDefault === "function") e.preventDefault();
      }
    };

    const onPointerDown = (e) => {
      if (destroyed || this._disposed || !active || spaceHeld) return;
      if (e.button !== button || !matchesModifiers(e)) return;
      const hit = this.raycastSurface(e.clientX, e.clientY, getRaycastOpts());
      if (requireHit && !hit) return;

      if (typeof o.onStart === "function") {
        const keep = o.onStart(hit, e);
        if (keep === false) return;
      }

      suppressMouseDown = true;
      if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
      else if (typeof e.stopPropagation === "function") e.stopPropagation();
      if (typeof e.preventDefault === "function") e.preventDefault();

      if (typeof canvas.setPointerCapture === "function" && e.pointerId !== undefined) {
        try {
          canvas.setPointerCapture(e.pointerId);
        } catch (_) {}
      }
      const savedControlsEnabled = this.controls ? !!this.controls.enabled : null;
      if (this.controls) this.controls.enabled = false;
      stroke = {
        id: e.pointerId,
        lastHit: hit,
        savedControlsEnabled,
      };
    };

    const onPointerMove = (e) => {
      if (destroyed || this._disposed) return;
      if (stroke) {
        if (stroke.id !== undefined && e.pointerId !== undefined && stroke.id !== e.pointerId) return;
        const hit = this.raycastSurface(e.clientX, e.clientY, getRaycastOpts());
        if (hit) stroke.lastHit = hit;
        if (typeof o.onMove === "function") o.onMove(hit, e);
        return;
      }
      if (active && !spaceHeld && typeof o.onHover === "function" && e.target === canvas) {
        const hit = this.raycastSurface(e.clientX, e.clientY, getRaycastOpts());
        o.onHover(hit, e);
      }
    };

    const finish = (e) => {
      if (!stroke) return;
      if (stroke.id !== undefined && e && e.pointerId !== undefined && stroke.id !== e.pointerId) return;
      const st = stroke;
      restoreOrbit();
      stroke = null;
      suppressMouseDown = false;
      if (typeof canvas.releasePointerCapture === "function" && st.id !== undefined) {
        try {
          canvas.releasePointerCapture(st.id);
        } catch (_) {}
      }
      if (typeof o.onEnd === "function") o.onEnd(st.lastHit, e);
    };

    canvas.addEventListener("pointerdown", onPointerDown, true);
    canvas.addEventListener("mousedown", onMouseDown, true);
    if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      window.addEventListener("pointermove", onPointerMove);
      window.addEventListener("pointerup", finish);
      window.addEventListener("pointercancel", finish);
      window.addEventListener("keydown", onKeyDown);
      window.addEventListener("keyup", onKeyUp);
      window.addEventListener("blur", onBlur);
    }

    const handle = {
      setActive(on) {
        active = !!on;
        if (!active && stroke) finish(null);
      },
      isActive: () => active && !destroyed,
      destroy: () => {
        if (destroyed) return;
        destroyed = true;
        if (stroke) {
          restoreOrbit();
          stroke = null;
        }
        suppressMouseDown = false;
        canvas.removeEventListener("pointerdown", onPointerDown, true);
        canvas.removeEventListener("mousedown", onMouseDown, true);
        if (typeof window !== "undefined" && typeof window.removeEventListener === "function") {
          window.removeEventListener("pointermove", onPointerMove);
          window.removeEventListener("pointerup", finish);
          window.removeEventListener("pointercancel", finish);
          window.removeEventListener("keydown", onKeyDown);
          window.removeEventListener("keyup", onKeyUp);
          window.removeEventListener("blur", onBlur);
        }
        if (this._surfaceStrokes) this._surfaceStrokes.delete(handle);
      },
    };
    if (this._surfaceStrokes) this._surfaceStrokes.add(handle);
    return handle;
  };

  Stage3D.prototype.setActorTransform = function (id, opts = {}) {
    const a = this._actors.get(String(id || ""));
    if (!a || !a.group) return false;
    if (opts.name !== undefined) {
      const nextName = String(opts.name || "").trim();
      if (nextName) a.name = nextName;
    }
    if (opts.meta && typeof opts.meta === "object") {
      a.meta = { ...a.meta, ...opts.meta };
    }
    if (opts.visible !== undefined) {
      a.group.visible = !!opts.visible;
    }
    if ("attachTo" in opts) {
      this._applyAttachment(a, opts.attachTo);
    }
    if (opts.position !== undefined) {
      readVec3(opts.position, a.group.position);
    }
    if (opts.rotation !== undefined && Array.isArray(opts.rotation) && opts.rotation.length >= 3) {
      a.group.rotation.set(
        Number(opts.rotation[0]) || 0,
        Number(opts.rotation[1]) || 0,
        Number(opts.rotation[2]) || 0
      );
    } else if (opts.rotationY !== undefined) {
      a.group.rotation.y = Number(opts.rotationY) || 0;
    }
    if (opts.scale !== undefined) {
      if (Array.isArray(opts.scale) && opts.scale.length >= 3) {
        a.group.scale.set(
          Number(opts.scale[0]) || 1,
          Number(opts.scale[1]) || 1,
          Number(opts.scale[2]) || 1
        );
      } else {
        const s = Number(opts.scale);
        if (Number.isFinite(s) && s > 0) a.group.scale.setScalar(s);
      }
    }
    a.group.updateMatrixWorld(true);
    this._updateActorShadow(a);
    this._applyBackdropAndFloor(false);
    return true;
  };

  Stage3D.prototype.listBones = function (id) {
    const a = this._actors.get(String(id || ""));
    return a ? a.bones.map((b) => b.name) : [];
  };

  Stage3D.prototype.listClips = function (id) {
    const a = this._actors.get(String(id || ""));
    return a ? a.clips.map((c) => c.name) : [];
  };

  /** Plays a clip of the actor's model by its name, or one that isn't in the model from its data. */
  Stage3D.prototype.playClip = function (id, wanted, opts = {}) {
    const a = this._actors.get(String(id || ""));
    if (!a) return false;
    const K = kit();
    const data = wanted && typeof wanted === "object" ? wanted : null;

    if (opts.speed !== undefined) {
      const s = Number(opts.speed);
      a.animSpeed = Number.isFinite(s) ? Math.max(0, s) : 1.0;
      if (a.mixer) a.mixer.timeScale = a.animSpeed;
    }
    const loop = opts.loop ?? data?.loop;
    if (loop !== undefined) a.animLoop = !!loop;
    if (opts.paused !== undefined) a.animPaused = !!opts.paused;

    if (!wanted || wanted === "bind") {
      a.currentClip = "bind";
      if (a.mixer) a.mixer.stopAllAction();
      a.activeAction = null;
      K.resetSkinnedPose(a.group);
      this._actorRoot.updateMatrixWorld(true);
      this._updateActorShadow(a);
      return true;
    }

    const clip = data ? K.buildClip(a.root, data) : a.clips.find((c) => c.name === wanted);
    if (!clip) return false;
    a.mixer ||= new THREE.AnimationMixer(a.root);
    if (a.dataClip) {
      // Clips share bindings the mixer doesn't count, so dropping one clip alone breaks the others' next play.
      a.mixer.stopAllAction();
      a.mixer.uncacheRoot(a.root);
    }
    a.dataClip = data && clip;

    a.currentClip = clip.name;
    a.mixer.timeScale = a.animSpeed;
    const action = a.mixer.clipAction(clip);
    a.mixer.stopAllAction();
    action.reset();
    action.setLoop(opts.pingPong ? THREE.LoopPingPong : a.animLoop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
    action.clampWhenFinished = true;
    action.enabled = true;
    action.setEffectiveWeight(1);
    action.play();
    a.activeAction = action;
    if (opts.paused === undefined) a.animPaused = false;
    a.mixer.update(0);
    this._actorRoot.updateMatrixWorld(true);
    this._updateActorShadow(a);
    return true;
  };

  Stage3D.prototype.seekClip = function (id, timeSec, opts = {}) {
    const a = this._actors.get(String(id || ""));
    if (!a) return null;
    if (!a.activeAction && a.clips.length) this.playClip(id, a.clips[0].name, { paused: true });
    if (!a.activeAction) return null;
    const dur = a.activeAction.getClip().duration || 0;
    const raw = Number(timeSec) || 0;
    const targetSec = opts && opts.normalized ? Math.max(0, Math.min(1, raw)) * dur : raw;
    const prevScale = a.mixer.timeScale;
    if (prevScale === 0) a.mixer.timeScale = 1;
    const time = kit().seekClipAction(a.mixer, a.activeAction, targetSec);
    a.mixer.timeScale = prevScale;
    this._actorRoot.updateMatrixWorld(true);
    this._updateActorShadow(a);
    return time;
  };

  Stage3D.prototype.stepFrame = function (id, fps = 24, deltaFrames = 1) {
    const a = this._actors.get(String(id || ""));
    if (!a) return null;
    if (!a.activeAction && a.clips.length) this.playClip(id, a.clips[0].name, { paused: true });
    if (!a.activeAction) return null;
    a.animPaused = true;
    const dur = a.activeAction.getClip().duration || 0;
    const stepSec = (Number(deltaFrames) || 0) / Math.max(1, Number(fps) || 24);
    let next = (a.activeAction.time || 0) + stepSec;
    if (a.animLoop && dur > 1e-6) {
      next = ((next % dur) + dur) % dur;
    } else {
      next = Math.max(0, Math.min(dur, next));
    }
    return this.seekClip(id, next);
  };

  Stage3D.prototype.getClipState = function (id) {
    const a = this._actors.get(String(id || ""));
    if (!a) return null;
    const clip = a.activeAction ? a.activeAction.getClip() : null;
    return {
      clip: a.currentClip,
      playing: !!clip && !a.animPaused,
      paused: a.animPaused,
      loop: a.animLoop,
      speed: a.animSpeed,
      time: a.activeAction ? a.activeAction.time : 0,
      duration: clip ? clip.duration : 0,
    };
  };

  Stage3D.prototype._aspect = function () {
    const w = Math.max(1, this.el.clientWidth || this.canvas.width || 1);
    const h = Math.max(1, this.el.clientHeight || this.canvas.height || 1);
    return Math.max(0.2, w / h);
  };

  Stage3D.prototype._syncOrthoFrustum = function (halfH, dist = 10) {
    const h = Math.max(1e-3, halfH);
    const aspect = this._aspect();
    this._orthoCamera.top = h;
    this._orthoCamera.bottom = -h;
    this._orthoCamera.left = -h * aspect;
    this._orthoCamera.right = h * aspect;
    this._orthoCamera.zoom = 1;
    this._orthoCamera.near = -Math.max(50, dist * 20);
    this._orthoCamera.far = Math.max(200, dist * 50);
    this._orthoCamera.updateProjectionMatrix();
  };

  Stage3D.prototype._setOrtho = function (enabled) {
    const want = !!enabled;
    if (want === this._options.ortho && this.camera === (want ? this._orthoCamera : this._perspCamera)) {
      return;
    }
    if (this.controls) this._target.copy(this.controls.target);
    const prev = this.camera;
    const offset = prev.position.clone().sub(this._target);
    const dist = Math.max(1e-3, offset.length());
    const dir = offset.clone().divideScalar(dist);
    const tanHalf = Math.tan(THREE.MathUtils.degToRad(this._fov) * 0.5);

    if (want) {
      kit().syncOrtho(this._orthoCamera, this._perspCamera, { target: this._target }, this._aspect());
      this.camera = this._orthoCamera;
    } else {
      const halfH = Math.abs(this._orthoCamera.top) / Math.max(1e-4, this._orthoCamera.zoom || 1);
      const nextDist = Math.max(0.05, halfH / tanHalf);
      this._perspCamera.position.copy(this._target).addScaledVector(dir, nextDist);
      this._perspCamera.up.copy(prev.up);
      this._perspCamera.aspect = this._aspect();
      this._perspCamera.near = Math.max(0.005, nextDist * 0.002);
      this._perspCamera.far = Math.max(200, nextDist * 50);
      this._perspCamera.updateProjectionMatrix();
      this._perspCamera.lookAt(this._target);
      this.camera = this._perspCamera;
    }
    this._options.ortho = want;
    if (this.controls) {
      this.controls.object = this.camera;
      this.controls.target.copy(this._target);
      this.controls.update();
    }
  };

  Stage3D.prototype.setCamera = function (spec = {}) {
    if (this._disposed) return null;
    if (this.controls) this._target.copy(this.controls.target);
    if (spec.target !== undefined) {
      readVec3(spec.target, this._target);
      if (this.controls) this.controls.target.copy(this._target);
    }
    if (spec.ortho !== undefined) {
      this._setOrtho(spec.ortho);
    }

    const offset = this.camera.position.clone().sub(this._target);
    const curDist = Math.max(0.05, offset.length());
    const unit = offset.lengthSq() > 1e-10 ? offset.clone().divideScalar(curDist) : new THREE.Vector3(0, 0.15, 1).normalize();
    const curPitch = THREE.MathUtils.radToDeg(Math.asin(Math.max(-1, Math.min(1, unit.y))));
    const curYaw = THREE.MathUtils.radToDeg(Math.atan2(unit.x, unit.z));

    const hasAngleOrDist = spec.yaw !== undefined || spec.pitch !== undefined || spec.distance !== undefined;
    const yaw = spec.yaw !== undefined ? Number(spec.yaw) || 0 : curYaw;
    const pitch = spec.pitch !== undefined ? Math.max(-89.9, Math.min(89.9, Number(spec.pitch) || 0)) : curPitch;
    const dist = spec.distance !== undefined ? Math.max(0.05, Number(spec.distance) || curDist) : curDist;

    if (hasAngleOrDist || spec.target !== undefined) {
      const dir = kit().paintCamDir(pitch, yaw);
      this.camera.position.copy(this._target).addScaledVector(dir, dist);
      this.camera.up.set(0, 1, 0);
      if (this.camera.isOrthographicCamera) {
        if (spec.distance !== undefined) {
          const halfH = dist * Math.tan(THREE.MathUtils.degToRad(this._fov) * 0.5);
          this._syncOrthoFrustum(halfH, dist);
        }
      } else {
        this.camera.near = Math.max(0.005, dist * 0.002);
        this.camera.far = Math.max(200, dist * 50);
        this.camera.updateProjectionMatrix();
      }
      this.camera.lookAt(this._target);
      if (this.controls) {
        this.controls.target.copy(this._target);
        this.controls.update();
      }
    }

    return {
      ortho: this._options.ortho,
      yaw,
      pitch,
      distance: dist,
      target: [this._target.x, this._target.y, this._target.z],
    };
  };

  Stage3D.prototype.fitView = function (padding = 1.35) {
    if (this._disposed) return null;
    if (this.controls) this._target.copy(this.controls.target);
    const box = this._sceneBounds();
    const fovRad = THREE.MathUtils.degToRad(this._fov);
    const aspect = this._aspect();
    const pad = Number(padding) > 0 ? Number(padding) : 1.35;

    const curDir = this.camera.position.clone().sub(this._target);
    if (curDir.lengthSq() < 1e-8) curDir.set(0, 0.2, 1);
    curDir.normalize();

    if (box.isEmpty()) {
      this._target.set(0, 0.9, 0);
      const dist = 3.1;
      this.camera.position.copy(this._target).addScaledVector(curDir, dist);
      if (this.camera.isOrthographicCamera) {
        this._syncOrthoFrustum(dist * Math.tan(fovRad * 0.5), dist);
      } else {
        this.camera.updateProjectionMatrix();
      }
      this.camera.lookAt(this._target);
      if (this.controls) {
        this.controls.target.copy(this._target);
        this.controls.update();
      }
      return { center: [0, 0.9, 0], distance: dist, radius: 1.0 };
    }

    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = Math.max(size.length() * 0.5, 0.15) * pad;
    const hFov = 2 * Math.atan(Math.tan(fovRad * 0.5) * Math.max(aspect, 0.25));
    const dist = radius / Math.tan(Math.min(fovRad, hFov) * 0.5);

    this._target.copy(center);
    this.camera.position.copy(center).addScaledVector(curDir, dist);
    this.camera.up.set(0, 1, 0);
    if (this.camera.isOrthographicCamera) {
      this._syncOrthoFrustum(dist * Math.tan(fovRad * 0.5), dist);
    } else {
      this.camera.near = Math.max(0.005, dist * 0.002);
      this.camera.far = Math.max(200, dist * 50);
      this.camera.updateProjectionMatrix();
    }
    this.camera.lookAt(center);
    if (this.controls) {
      this.controls.target.copy(center);
      this.controls.update();
    }
    return { center: [center.x, center.y, center.z], distance: dist, radius };
  };

  Stage3D.prototype.setOptions = function (patch = {}) {
    if (this._disposed || !patch || typeof patch !== "object") return { ...this._options };
    const K = kit();
    let needMaterials = false;
    let needBackdrop = false;

    if (patch.nearest !== undefined && patch.nearestFilter === undefined) {
      patch = { ...patch, nearestFilter: patch.nearest };
    }
    if (patch.nearestFilter !== undefined) {
      this._autoNearest = false;
      this._options.nearestFilter = !!patch.nearestFilter;
      needMaterials = true;
    }
    for (const k of ["unlit", "wireframe", "flatShading"]) {
      if (patch[k] !== undefined && this._options[k] !== !!patch[k]) {
        this._options[k] = !!patch[k];
        needMaterials = true;
      }
    }
    if (patch.ps1 !== undefined && this._options.ps1 !== !!patch.ps1) {
      this._options.ps1 = !!patch.ps1;
      this._ps1SnapUniform.value = this._options.ps1 ? 140.0 : 0.0;
      this.canvas.style.imageRendering = this._options.ps1 || this._options.pixelHeight > 0 ? "pixelated" : "";
      this.resize(true);
      needMaterials = true;
    }
    if (patch.pixelHeight !== undefined) {
      const nextPh = Number(patch.pixelHeight) > 0 ? Math.round(Number(patch.pixelHeight)) : 0;
      if (this._options.pixelHeight !== nextPh) {
        this._options.pixelHeight = nextPh;
        this.canvas.style.imageRendering = this._options.ps1 || nextPh > 0 ? "pixelated" : "";
        this.resize(true);
      }
    }
    if (patch.wiggle !== undefined) {
      this._options.wiggle = !!patch.wiggle;
      this._actors.forEach((a) => {
        a.wiggleRig.uniforms.uWiggleActive.value = this._options.wiggle ? 1.0 : 0.0;
        if (!this._options.wiggle) K.resetWiggleRig(a.wiggleRig);
      });
    }
    if (patch.turntable !== undefined) {
      this._options.turntable = !!patch.turntable;
    }
    if (patch.showGrid !== undefined) {
      this._options.showGrid = !!patch.showGrid;
      this._gridHelper.visible = this._options.showGrid;
    }
    if (patch.contactShadow !== undefined) {
      this._options.contactShadow = !!patch.contactShadow;
      this._shadowGroup.visible = this._options.contactShadow;
    }
    if (patch.backdrop !== undefined && patch.backdrop !== this._options.backdrop) {
      this._options.backdrop = String(patch.backdrop);
      needBackdrop = true;
    }
    if (patch.ortho !== undefined) {
      this._setOrtho(patch.ortho);
    }

    if (needBackdrop) this._applyBackdropAndFloor(true);
    if (needMaterials) this._actors.forEach((a) => this._applyActorMaterials(a));
    return { ...this._options };
  };

  Stage3D.prototype.getOptions = function () {
    return { ...this._options };
  };

  Stage3D.prototype.resize = function (force = false) {
    if (this._disposed || !this.renderer || !this.camera) return;
    const cw = this.el.clientWidth;
    const ch = this.el.clientHeight;
    if (!cw || !ch) return;
    const w = Math.max(1, cw);
    const h = Math.max(1, ch);
    const aspect = w / h;
    const pr = this._effectivePixelRatio(h);
    if (Math.abs(this.renderer.getPixelRatio() - pr) > 1e-4) {
      this.renderer.setPixelRatio(pr);
      force = true;
    }
    const same = !force && this.canvas.width === Math.round(w * pr) && this.canvas.height === Math.round(h * pr);

    this._perspCamera.aspect = aspect;
    this._perspCamera.updateProjectionMatrix();

    const halfH = Math.abs(this._orthoCamera.top) || 1;
    this._orthoCamera.left = -halfH * aspect;
    this._orthoCamera.right = halfH * aspect;
    this._orthoCamera.updateProjectionMatrix();

    if (same) return;
    this.renderer.setSize(w, h, false);
    this.renderer.render(this.scene, this.camera);
  };

  Stage3D.prototype.onBeforeRender = function (fn) {
    if (typeof fn !== "function") return () => {};
    this._beforeRenderHooks.set(fn, { strikes: 0 });
    return () => {
      this._beforeRenderHooks.delete(fn);
    };
  };

  Stage3D.prototype.onAfterRender = function (fn) {
    if (typeof fn !== "function") return () => {};
    this._afterRenderHooks.set(fn, { strikes: 0 });
    return () => {
      this._afterRenderHooks.delete(fn);
    };
  };

  Stage3D.prototype._runRenderHooks = function (hookMap, dt, phase) {
    if (!hookMap || !hookMap.size || this._disposed || !this.renderer) return;
    for (const [fn, state] of Array.from(hookMap.entries())) {
      if (this._disposed || !this.renderer) return;
      const r = this.renderer;
      const prevTarget = r.getRenderTarget();
      const vp = this._hookViewport;
      const sc = this._hookScissor;
      r.getViewport(vp);
      r.getScissor(sc);
      const prevScissorTest = r.getScissorTest();
      const prevAutoClear = r.autoClear;
      try {
        fn(dt, this);
        state.strikes = 0;
      } catch (err) {
        state.strikes += 1;
        console.warn(`[Stage3D] ${phase} hook error (${state.strikes}/3):`, err);
        if (state.strikes >= 3) {
          hookMap.delete(fn);
          if (typeof toast === "function") {
            toast("A 3D viewport overlay stopped after repeated errors.", true);
          }
        }
      } finally {
        if (this.renderer && !this._disposed) {
          this.renderer.setRenderTarget(prevTarget);
          this.renderer.setViewport(vp);
          this.renderer.setScissor(sc);
          this.renderer.setScissorTest(prevScissorTest);
          this.renderer.autoClear = prevAutoClear;
        }
      }
    }
  };

  Stage3D.prototype._stepFrame = function () {
    if (this._disposed || this._suspended) return;
    if (!this.el || !this.el.isConnected || !this.el.clientWidth || !this.el.clientHeight) return;
    const K = kit();
    const delta = this._clock ? Math.min(this._clock.getDelta(), 0.1) : 0;
    if (this._options.turntable && this._actors.size > 0) {
      this._actorRoot.rotation.y += 0.008;
    }
    this._runRenderHooks(this._beforeRenderHooks, delta, "onBeforeRender");
    this._actors.forEach((a) => {
      if (a.mixer && !a.animPaused) {
        a.mixer.update(delta);
      }
      const rate = a.currentClip !== "bind" ? Math.max(0.35, a.animSpeed) : 1.0;
      K.stepWiggleRig(a.wiggleRig, a.group, delta, this._options.wiggle, rate);
      if (this._options.turntable && !a.attachedTo) {
        this._updateActorShadow(a);
      }
    });
    if (this.controls) {
      this.controls.update();
      this._target.copy(this.controls.target);
    }
    this.renderer.render(this.scene, this.camera);
    this._runRenderHooks(this._afterRenderHooks, delta, "onAfterRender");
  };

  Stage3D.prototype.suspend = function () {
    if (this._disposed || this._suspended) return;
    this._suspended = true;
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = 0;
    }
  };

  Stage3D.prototype.resume = function () {
    if (this._disposed) return;
    this._suspended = false;
    if (this._clock) this._clock.getDelta();
    this.resize();
    if (!this._rafId) {
      this._rafId = requestAnimationFrame(this._tick);
    }
  };

  Stage3D.prototype.isSuspended = function () {
    return !!this._suspended;
  };

  Stage3D.prototype._ensureViewRenderResources = function (w, h) {
    if (!this._viewRT || this._viewRTSize[0] !== w || this._viewRTSize[1] !== h) {
      if (this._viewRT && typeof this._viewRT.dispose === "function") {
        this._viewRT.dispose();
      }
      this._viewRT = new THREE.WebGLRenderTarget(w, h, {
        minFilter: THREE.NearestFilter,
        magFilter: THREE.NearestFilter,
        format: THREE.RGBAFormat,
        type: THREE.UnsignedByteType,
        depthBuffer: true,
        stencilBuffer: false,
      });
      if (this._viewRT.texture && this.renderer && this.renderer.outputEncoding !== undefined) {
        this._viewRT.texture.encoding = this.renderer.outputEncoding;
      }
      this._viewRTSize = [w, h];
      this._viewPixels = new Uint8Array(w * h * 4);
      this._viewFlip = null;
    }
    return { rt: this._viewRT, pixels: this._viewPixels };
  };

  Stage3D.prototype._ensureViewFlipCanvas = function (w, h) {
    if (this._viewFlip && this._viewFlip.w === w && this._viewFlip.h === h) {
      return this._viewFlip;
    }
    if (typeof document === "undefined" || typeof document.createElement !== "function") return null;
    const canvas = document.createElement("canvas");
    if (!canvas || typeof canvas.getContext !== "function") return null;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx || typeof ctx.createImageData !== "function") return null;
    this._viewFlip = { w, h, canvas, ctx, imgData: ctx.createImageData(w, h) };
    return this._viewFlip;
  };

  Stage3D.prototype.renderView = function (camera, targetCanvas, opts = {}) {
    if (this._disposed || !this.renderer || !this.scene) return false;
    const cam = camera || this.camera;
    if (!cam) return false;
    const o = opts && typeof opts === "object" ? opts : {};
    const hideHelpers = o.hideHelpers !== undefined ? !!o.hideHelpers : true;
    const explicitW = Number(o.width) > 0 ? Math.round(Number(o.width)) : 0;
    const explicitH = Number(o.height) > 0 ? Math.round(Number(o.height)) : 0;
    const w = explicitW || (targetCanvas && (targetCanvas.width || targetCanvas.clientWidth)) || (this.canvas && this.canvas.width) || 0;
    const h = explicitH || (targetCanvas && (targetCanvas.height || targetCanvas.clientHeight)) || (this.canvas && this.canvas.height) || 0;
    if (!w || !h) return false;

    const clearColor = o.clearColor !== undefined ? o.clearColor : 0x000000;
    const clearAlpha = o.clearAlpha !== undefined && Number.isFinite(Number(o.clearAlpha)) ? Math.max(0, Math.min(1, Number(o.clearAlpha))) : 0;
    const clearTarget = o.clearTarget !== undefined ? !!o.clearTarget : !o.composite;

    const r = this.renderer;
    const prevTarget = typeof r.getRenderTarget === "function" ? r.getRenderTarget() : null;
    const prevViewport = new THREE.Vector4();
    const prevScissor = new THREE.Vector4();
    if (typeof r.getViewport === "function") r.getViewport(prevViewport);
    if (typeof r.getScissor === "function") r.getScissor(prevScissor);
    const prevScissorTest = typeof r.getScissorTest === "function" ? r.getScissorTest() : false;
    const prevAutoClear = r.autoClear;
    const prevClearColor = typeof r.getClearColor === "function" ? r.getClearColor(new THREE.Color()) : null;
    const prevClearAlpha = typeof r.getClearAlpha === "function" ? r.getClearAlpha() : 0;

    const savedVis = [];
    if (hideHelpers) {
      const hideObj = (obj) => {
        if (!obj || !obj.visible) return;
        savedVis.push([obj, obj.visible]);
        obj.visible = false;
      };
      hideObj(this._gridHelper);
      hideObj(this._shadowGroup);
      if (Array.isArray(this.scene.children)) {
        for (const ch of this.scene.children) {
          if (ch === this._gridHelper || ch === this._shadowGroup || ch === this._actorRoot || ch.isLight) continue;
          if (ch.isHelper || (ch.userData && ch.userData.stageHelper)) hideObj(ch);
        }
      }
    }

    const { rt, pixels } = this._ensureViewRenderResources(w, h);
    try {
      this._actorRoot.updateMatrixWorld(true);
      if (typeof cam.updateMatrixWorld === "function") cam.updateMatrixWorld(true);
      r.setRenderTarget(rt);
      r.setScissorTest(false);
      r.setClearColor(clearColor, clearAlpha);
      r.clear(true, true, false);
      r.render(this.scene, cam);
      r.readRenderTargetPixels(rt, 0, 0, w, h, pixels);
    } finally {
      for (let i = 0; i < savedVis.length; i++) {
        savedVis[i][0].visible = savedVis[i][1];
      }
      if (this.renderer && !this._disposed) {
        r.setRenderTarget(prevTarget);
        if (typeof r.setViewport === "function") r.setViewport(prevViewport);
        if (typeof r.setScissor === "function") r.setScissor(prevScissor);
        if (typeof r.setScissorTest === "function") r.setScissorTest(prevScissorTest);
        r.autoClear = prevAutoClear;
        if (prevClearColor && typeof r.setClearColor === "function") {
          r.setClearColor(prevClearColor, prevClearAlpha);
        }
      }
    }

    if (targetCanvas && typeof targetCanvas.getContext === "function") {
      const dstCtx = targetCanvas.getContext("2d");
      if (dstCtx) {
        if (explicitW && targetCanvas.width !== w) targetCanvas.width = w;
        if (explicitH && targetCanvas.height !== h) targetCanvas.height = h;
        if (!targetCanvas.width) targetCanvas.width = w;
        if (!targetCanvas.height) targetCanvas.height = h;
        const rowBytes = w * 4;
        const flip = this._ensureViewFlipCanvas(w, h);
        if (flip && flip.ctx && flip.imgData && typeof dstCtx.drawImage === "function") {
          const dst = flip.imgData.data;
          for (let y = 0; y < h; y++) {
            const srcOff = (h - 1 - y) * rowBytes;
            dst.set(pixels.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
          }
          flip.ctx.putImageData(flip.imgData, 0, 0);
          if (clearTarget && typeof dstCtx.clearRect === "function") {
            dstCtx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
          }
          dstCtx.imageSmoothingEnabled = false;
          dstCtx.drawImage(flip.canvas, 0, 0, targetCanvas.width, targetCanvas.height);
        } else if (typeof dstCtx.createImageData === "function" && typeof dstCtx.putImageData === "function") {
          const imgData = dstCtx.createImageData(w, h);
          const dst = imgData.data;
          for (let y = 0; y < h; y++) {
            const srcOff = (h - 1 - y) * rowBytes;
            dst.set(pixels.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
          }
          dstCtx.putImageData(imgData, 0, 0);
        }
      }
    }
    return true;
  };

  Stage3D.prototype.renderNow = function () {
    if (this._disposed || !this.renderer || !this.scene || !this.camera) return;
    this._actorRoot.updateMatrixWorld(true);
    if (this.controls) {
      this.controls.update();
      this._target.copy(this.controls.target);
    }
    this.renderer.render(this.scene, this.camera);
    this._runRenderHooks(this._afterRenderHooks, 0, "onAfterRender");
  };

  Stage3D.prototype.toDataURL = function (mimeType = "image/png") {
    if (this._disposed || !this.renderer || !this.canvas) return "";
    this.renderNow();
    return this.canvas.toDataURL(mimeType);
  };

  Stage3D.prototype.dispose = function () {
    if (this._disposed) return;
    this._disposed = true;
    LIVE_STAGES.delete(this);
    this._beforeRenderHooks.clear();
    this._afterRenderHooks.clear();
    if (this._surfaceStrokes) {
      for (const h of Array.from(this._surfaceStrokes)) {
        try {
          h.destroy();
        } catch (_) {}
      }
      this._surfaceStrokes.clear();
    }
    if (this.el && this.el._psStage3d === this) {
      delete this.el._psStage3d;
    }
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = 0;
    }
    if (this._ro) {
      this._ro.disconnect();
      this._ro = null;
    }
    if (this._onWinResize) {
      if (typeof window !== "undefined" && typeof window.removeEventListener === "function") {
        window.removeEventListener("resize", this._onWinResize);
      }
      this._onWinResize = null;
    }
    if (this._unbindCameraHotkeys) {
      this._unbindCameraHotkeys();
      this._unbindCameraHotkeys = null;
    }
    if (this._onKeyDown && this.el) {
      if (typeof this.el.removeEventListener === "function") {
        this.el.removeEventListener("keydown", this._onKeyDown);
      }
      this._onKeyDown = null;
    }
    if (this._viewRT) {
      if (typeof this._viewRT.dispose === "function") this._viewRT.dispose();
      this._viewRT = null;
    }
    this._viewPixels = null;
    this._viewFlip = null;
    if (this.controls) {
      this.controls.dispose();
      this.controls = null;
    }
    this.clearActors();
    const K = kit();
    K.disposeFloorGroup(this._gridHelper);
    if (this.renderer) {
      this.renderer.dispose();
      if (typeof this.renderer.forceContextLoss === "function") {
        this.renderer.forceContextLoss();
      }
      if (this.canvas && this.canvas.parentNode) {
        this.canvas.parentNode.removeChild(this.canvas);
      }
      this.renderer = null;
    }
  };

  Stage3D.disposeIn = function (rootEl) {
    if (!rootEl || (typeof Element !== "undefined" && !(rootEl instanceof Element) && typeof rootEl.contains !== "function")) return 0;
    let count = 0;
    for (const st of Array.from(LIVE_STAGES)) {
      if (st.el && (st.el === rootEl || (typeof rootEl.contains === "function" && rootEl.contains(st.el)))) {
        st.dispose();
        count += 1;
      }
    }
    return count;
  };

  Stage3D.setSuspendedIn = function (rootEl, suspended) {
    if (!rootEl || (typeof Element !== "undefined" && !(rootEl instanceof Element) && typeof rootEl.contains !== "function")) return;
    for (const st of LIVE_STAGES) {
      if (st.el && (st.el === rootEl || (typeof rootEl.contains === "function" && rootEl.contains(st.el)))) {
        if (suspended) st.suspend();
        else st.resume();
      }
    }
  };

  Stage3D.liveCount = function () {
    return LIVE_STAGES.size;
  };

  // How addActor reads a model given by URL: the bytes as an ArrayBuffer. A page that can't fetch
  // (a plugin frame) sets its own.
  Stage3D.fetchBytes = async function (url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Stage3D: couldn't load ${url} (${res.status})`);
    return res.arrayBuffer();
  };

  window.Stage3D = Stage3D;
})();
/* ==== /STAGE-3D ==== */
