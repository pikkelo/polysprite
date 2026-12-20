  function makeBayerMatrix(n) {
    let m = [
      [0, 2],
      [3, 1],
    ];
    for (let sz = 4; sz <= n; sz *= 2) {
      const half = sz >> 1;
      const next = Array.from({ length: sz }, () => new Array(sz));
      for (let y = 0; y < sz; y++) {
        for (let x = 0; x < sz; x++) {
          next[y][x] = 4 * m[y % half][x % half] + m[(y / half) | 0][(x / half) | 0];
        }
      }
      m = next;
    }
    return m;
  }

  const BAYER_MATRICES = {
    "bayer-2": makeBayerMatrix(2),
    "bayer-4": makeBayerMatrix(4),
    "bayer-8": makeBayerMatrix(8),
  };

  function bayerThreshold(px, py, mode) {
    if (!mode || mode === "none") return 0.5;
    const m = BAYER_MATRICES[mode] || BAYER_MATRICES["bayer-4"];
    const n = m.length;
    const ix = ((px % n) + n) % n;
    const iy = ((py % n) + n) % n;
    return (m[iy][ix] + 0.5) / (n * n);
  }

  let spaceHeld = false;
  let pointerListenersAttached = false;
  let activeStroke = null;
  let editModel = null; // Holds mutable paintCanvas, paintTexture, triangles, welded clusters, undo/redo

  function init() {
    const container = document.getElementById("viewport");
    if (!container) return;

    scene = new THREE.Scene();
    // Transparent canvas: the backdrop is CSS (#viewport, --ps-vp-bg), so themes and presets cost nothing per frame.
    scene.background = null;
    clock = new THREE.Clock();

    const initAspect = Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight);
    perspCamera = new THREE.PerspectiveCamera(42, initAspect, 0.01, 500);
    perspCamera.position.set(0, 1.05, 3.1);
    const initHalfH = 3.1 * Math.tan(THREE.MathUtils.degToRad(42) * 0.5);
    orthoCamera = new THREE.OrthographicCamera(
      -initHalfH * initAspect,
      initHalfH * initAspect,
      initHalfH,
      -initHalfH,
      -200,
      500
    );
    orthoCamera.position.copy(perspCamera.position);
    camera = perspCamera;

    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, stencil: true });
    renderer.setClearColor(0x000000, 0);
    const size = canvasSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(size.ratio);
    renderer.setSize(size.w, size.h);
    renderer.outputEncoding = THREE.sRGBEncoding;
    if (state.ps1) renderer.domElement.style.imageRendering = "pixelated";
    container.appendChild(renderer.domElement);

    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.addEventListener("change", keepCameraOutsideMesh);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0.9, 0);
    controls.update();

    const lights = createStudioLights(scene);
    rimLight = lights.rim;

    // Floor at Y = 0 so canonicalized characters stand directly on it: grid or cutting mat, plus
    // red X / blue Z axis lines. Colors come from CSS tokens (applyLook), so themes restyle it.
    gridHelper = new THREE.Group();
    gridHelper.position.y = 0;
    gridHelper.visible = state.showGrid;
    scene.add(gridHelper);
    contactShadow = createContactShadow();
    scene.add(contactShadow);
    applyLook();

    brushRing = createBrushRing();
    scene.add(brushRing);

    attachInputListeners();
    window.addEventListener("resize", resize);
    // The canvas also changes size when the layout around it does (touch-up bar shown or hidden,
    // outfit strip expanded), not only when the window resizes.
    if (typeof ResizeObserver === "function" && container) {
      new ResizeObserver(() => resize()).observe(container);
    }
    animate();
  }

  // Pixel-stepped circle outline (the edge of a rasterised disc, 12 cells across), so the brush
  // footprint reads as round without a smooth anti-aliased curve. Unit radius.
  function steppedCirclePoints(R = 6) {
    const rows = [];
    for (let k = 0; k < 2 * R; k++) {
      const yc = R - k - 0.5;
      rows.push({ top: R - k, bot: R - k - 1, w: Math.max(1, Math.round(Math.sqrt(Math.max(0, R * R - yc * yc)))) });
    }
    const pts = [];
    rows.forEach((r) => {
      pts.push([r.w, r.top], [r.w, r.bot]);
    });
    for (let i = rows.length - 1; i >= 0; i--) {
      pts.push([-rows[i].w, rows[i].bot], [-rows[i].w, rows[i].top]);
    }
    return pts.map(([x, y]) => new THREE.Vector3(x / R, y / R, 0));
  }

  function createBrushRing() {
    const pts = steppedCirclePoints(6);
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      depthTest: false,
      transparent: true,
      opacity: 0.9,
    });
    const ring = new THREE.LineLoop(geo, mat);
    ring.renderOrder = 1000;
    ring.visible = false;
    ring.frustumCulled = false;
    return ring;
  }

  // ---- Look: floor, axis lines, rim light and contact shadow, read from CSS custom properties
  // (--ps-vp-*) so the theme / backdrop preset restyles the viewport. Call applyLook() after a change.

  function cssVar(name, fallback) {
    try {
      const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    } catch (_) {
      return fallback;
    }
  }

  function computeFloorSize() {
    if (!currentGroup) return 3.0;
    return computeBoundsFloorSize(new THREE.Box3().setFromObject(currentGroup));
  }

  function syncFloorToModel() {
    if (!gridHelper) return;
    const next = computeFloorSize();
    if (Math.abs(next - lastFloorSize) > 1e-3) applyLook();
  }

  function applyLook() {
    if (!gridHelper) return;
    const size = computeFloorSize();
    lastFloorSize = size;
    const look = {
      floor: cssVar("--ps-vp-floor", "grid"),
      mat: cssVar("--ps-vp-mat", "#2f5d4c"),
      grid2: cssVar("--ps-vp-grid-2", "#3c6e5b"),
      grid: cssVar("--ps-vp-grid", "#38bdf8"),
      gridAlpha: parseFloat(cssVar("--ps-vp-grid-alpha", "0.65")) || 0.65,
      axisX: cssVar("--ps-vp-axis-x", "#e5484d"),
      axisZ: cssVar("--ps-vp-axis-z", "#3e8bff"),
      rim: cssVar("--ps-vp-rim", "#ffffff"),
      shadow: parseFloat(cssVar("--ps-vp-shadow", "0.55")) || 0.55,
    };
    buildFloorInto(gridHelper, size, look, renderer);
    if (rimLight) rimLight.color = linColor(look.rim);
    if (contactShadow) contactShadow.material.opacity = look.shadow;
    syncKnifeInsetLook();
  }

  function updateContactShadow() {
    contactShadowFor = currentGroup;
    if (!contactShadow) return;
    if (!currentGroup) {
      contactShadow.visible = false;
      return;
    }
    fitContactShadow(contactShadow, new THREE.Box3().setFromObject(currentGroup));
  }

  // A small palette of the displayed character's colors (most common first), for the "Boxed!"
  // confetti. Uses the edit model's palette when touch-up is ready, else samples the texture.
  function getDisplayPalette(max = 12) {
    try {
      const pal = getModelPalette();
      if (pal && pal.length) return pal.slice(0, max);
    } catch (_) {}
    let img = null;
    if (currentGroup) {
      currentGroup.traverse((o) => {
        if (img || !o.isMesh) return;
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        mats.forEach((m) => {
          if (!img && m && m.map && m.map.image && m.map.image.width) img = m.map.image;
        });
      });
    }
    if (!img) return [];
    try {
      const S = 48;
      const cv = document.createElement("canvas");
      cv.width = cv.height = S;
      const g = cv.getContext("2d");
      g.imageSmoothingEnabled = false;
      g.drawImage(img, 0, 0, S, S);
      const d = g.getImageData(0, 0, S, S).data;
      const counts = new Map();
      for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] < 128) continue;
        const key = ((d[i] >> 3) << 10) | ((d[i + 1] >> 3) << 5) | (d[i + 2] >> 3);
        const e = counts.get(key) || { n: 0, r: d[i], g: d[i + 1], b: d[i + 2] };
        e.n++;
        counts.set(key, e);
      }
      return Array.from(counts.values())
        .sort((a, b) => b.n - a.n)
        .slice(0, max)
        .map((e) => rgbToHex(e.r, e.g, e.b));
    } catch (_) {
      return [];
    }
  }

  /* ==== CAM-PREVIEW: extra paint cameras are picked by sight ====
   * Paint-camera angles (engine convention, three.js y-up, front +Z): the camera sits at
   * (sin(az)·cos(el), sin(el), cos(az)·cos(el)) from the model centre, looking at it, orthographic
   * (paintCamDir, viewer/kit.js). */

  // The main view's angle in the same convention (the model's own turn is taken out)
  function getViewAngles() {
    if (!camera || !controls) return null;
    const d = camera.position.clone().sub(controls.target);
    if (d.lengthSq() < 1e-12) return null;
    d.normalize();
    const turn = currentGroup ? currentGroup.rotation.y : 0;
    d.applyAxisAngle(new THREE.Vector3(0, 1, 0), -turn);
    const elevation = THREE.MathUtils.radToDeg(Math.asin(Math.max(-1, Math.min(1, d.y))));
    let azimuth = THREE.MathUtils.radToDeg(Math.atan2(d.x, d.z));
    if (azimuth < 0) azimuth += 360;
    return { elevation, azimuth };
  }

  // A small picture of what a paint camera at (elev, azim) sees: the model only, no floor or helpers.
  // -> PNG data URL, or "" with no model.
  function renderCameraPreview(elev, azim, size = 128) {
    if (!renderer || !scene || !currentGroup) return "";
    const px = Math.max(16, Math.min(512, Math.round(size)));
    const box = new THREE.Box3().setFromObject(currentGroup);
    if (box.isEmpty()) return "";
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const r = Math.max(1e-3, sphere.radius) * 1.04;
    const cam = new THREE.OrthographicCamera(-r, r, r, -r, 0.01, r * 8);
    const dir = paintCamDir(elev, azim).applyAxisAngle(new THREE.Vector3(0, 1, 0), currentGroup.rotation.y);
    cam.position.copy(sphere.center).addScaledVector(dir, r * 3);
    if (Math.abs(dir.y) > 0.999) cam.up.set(0, 0, dir.y > 0 ? -1 : 1); // straight down / up: front at the bottom / top
    cam.lookAt(sphere.center);
    cam.updateMatrixWorld(true);
    const rt = new THREE.WebGLRenderTarget(px, px);
    rt.texture.encoding = THREE.sRGBEncoding; // same colors as the main view
    const hidden = [];
    for (const ch of scene.children) {
      if (ch !== currentGroup && !ch.isLight && ch.visible) {
        ch.visible = false;
        hidden.push(ch);
      }
    }
    const prevTarget = renderer.getRenderTarget();
    const prevColor = renderer.getClearColor(new THREE.Color());
    const prevAlpha = renderer.getClearAlpha();
    const buf = new Uint8Array(px * px * 4);
    try {
      renderer.setRenderTarget(rt);
      renderer.setClearColor(0x000000, 0);
      renderer.clear(true, true, false);
      lightWithout(() => renderer.render(scene, cam));
      renderer.readRenderTargetPixels(rt, 0, 0, px, px, buf);
    } finally {
      renderer.setRenderTarget(prevTarget);
      renderer.setClearColor(prevColor, prevAlpha);
      for (const ch of hidden) ch.visible = true;
      rt.dispose();
    }
    const cv = document.createElement("canvas");
    cv.width = px;
    cv.height = px;
    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(px, px);
    for (let y = 0; y < px; y++) {
      // render targets read bottom-up
      img.data.set(buf.subarray((px - 1 - y) * px * 4, (px - y) * px * 4), y * px * 4);
    }
    ctx.putImageData(img, 0, 0);
    return cv.toDataURL("image/png");
  }
  /* ==== /CAM-PREVIEW ==== */

  function cameraAspect() {
    if (perspCamera && perspCamera.aspect) return perspCamera.aspect;
    const container = document.getElementById("viewport");
    if (container && container.clientHeight > 0) return Math.max(0.3, container.clientWidth / container.clientHeight);
    return 1;
  }

  function cameraFovDeg() {
    return perspCamera ? perspCamera.fov : 42;
  }

  function keepCameraOutsideMesh() {
    if (!currentGroup || !camera.isPerspectiveCamera) return;
    const direction = controls.target.clone().sub(camera.position).normalize();
    const origin = controls.target.clone().addScaledVector(direction, -camera.far);
    const ray = new THREE.Raycaster(origin, direction, 0, camera.far);
    const hit = ray.intersectObject(currentGroup, true).find(h => h.object.isMesh);
    if (!hit) return;
    const clearance = camera.near + cameraViewHeight(camera.near);
    const limit = camera.far - hit.distance + clearance;
    if (camera.position.distanceTo(controls.target) < limit) {
      camera.position.copy(controls.target).addScaledVector(direction, -limit);
    }
  }

  function cameraViewHeight(dist) {
    if (camera && camera.isOrthographicCamera) {
      return Math.abs(camera.top - camera.bottom) / Math.max(1e-4, camera.zoom || 1);
    }
    return 2 * Math.max(1e-4, dist) * Math.tan(THREE.MathUtils.degToRad(cameraFovDeg()) * 0.5);
  }

  function syncOrthoFrustum(halfH, dist = 10) {
    if (!orthoCamera) return;
    const h = Math.max(1e-3, halfH);
    const aspect = cameraAspect();
    orthoCamera.top = h;
    orthoCamera.bottom = -h;
    orthoCamera.left = -h * aspect;
    orthoCamera.right = h * aspect;
    orthoCamera.zoom = 1;
    orthoCamera.near = -Math.max(50, dist * 20);
    orthoCamera.far = Math.max(200, dist * 50);
    orthoCamera.updateProjectionMatrix();
  }

  function setOrthoMode(enabled) {
    const want = !!enabled;
    if (!perspCamera || !orthoCamera || !controls) {
      state.ortho = want;
      return state.ortho;
    }
    if (want === !!state.ortho && camera === (want ? orthoCamera : perspCamera)) return state.ortho;
    const target = controls.target.clone();
    const prev = camera;
    const offset = prev.position.clone().sub(target);
    const dist = Math.max(1e-3, offset.length());
    const dir = offset.clone().divideScalar(dist);
    const tanHalf = Math.tan(THREE.MathUtils.degToRad(cameraFovDeg()) * 0.5);
    const hadView = !!(prev.view && prev.view.enabled);
    if (hadView) prev.clearViewOffset();

    if (want) {
      const halfH = dist * tanHalf;
      orthoCamera.position.copy(prev.position);
      orthoCamera.up.copy(prev.up);
      syncOrthoFrustum(halfH, dist);
      orthoCamera.lookAt(target);
      camera = orthoCamera;
    } else {
      const halfH = Math.abs(orthoCamera.top) / Math.max(1e-4, orthoCamera.zoom || 1);
      const nextDist = Math.max(0.05, halfH / tanHalf);
      perspCamera.position.copy(target).addScaledVector(dir, nextDist);
      perspCamera.up.copy(prev.up);
      perspCamera.aspect = cameraAspect();
      perspCamera.near = Math.max(0.005, nextDist * 0.002);
      perspCamera.far = Math.max(200, nextDist * 50);
      perspCamera.updateProjectionMatrix();
      perspCamera.lookAt(target);
      camera = perspCamera;
    }

    state.ortho = want;
    controls.object = camera;
    controls.update();
    if (knife && knife.inset) knife.inset.offKey = "";
    if (typeof LiteViewer.onProjectionChanged === "function") LiteViewer.onProjectionChanged(state.ortho);
    return state.ortho;
  }

  // Blender-like view snap: keeps current target and zoom distance, looking from (elev, azim) in model space.
  function setCameraView(elev, azim) {
    if (!camera || !controls) return;
    const target = controls.target.clone();
    const dist = Math.max(0.05, camera.position.distanceTo(target));
    const el = Math.max(-89.9, Math.min(89.9, Number(elev) || 0));
    const az = Number(azim) || 0;
    const dir = paintCamDir(el, az);
    const turn = currentGroup ? currentGroup.rotation.y : 0;
    if (turn) dir.applyAxisAngle(new THREE.Vector3(0, 1, 0), turn);
    camera.position.copy(target).addScaledVector(dir, dist);
    camera.up.set(0, 1, 0);
    camera.lookAt(target);
    controls.update();
  }

  function orbitCameraStep(dAzDeg, dElDeg) {
    if (!camera || !controls) return;
    const target = controls.target.clone();
    const offset = camera.position.clone().sub(target);
    if (offset.lengthSq() < 1e-10) return;
    const sph = new THREE.Spherical().setFromVector3(offset);
    sph.theta += THREE.MathUtils.degToRad(Number(dAzDeg) || 0);
    sph.phi = Math.max(0.01, Math.min(Math.PI - 0.01, sph.phi + THREE.MathUtils.degToRad(Number(dElDeg) || 0)));
    offset.setFromSpherical(sph);
    camera.position.copy(target).add(offset);
    camera.lookAt(target);
    controls.update();
  }

  function flipCameraView() {
    if (!camera || !controls) return;
    const target = controls.target.clone();
    const offset = camera.position.clone().sub(target).negate();
    camera.position.copy(target).add(offset);
    camera.lookAt(target);
    controls.update();
  }

  /* ==== CAMERA-API ==== (ps.viewer.camera) Frame a box given in GLB space: its bounding sphere just fits
     the narrower field of view (perspective and flat). The view direction is (elev, azim) as in
     setCameraView, or the current one. Never called by the view itself. */
  function fitCameraToBox(min, max, elev, azim) {
    if (!camera || !controls) return false;
    const lo = new THREE.Vector3().fromArray((min || []).map(Number));
    const hi = new THREE.Vector3().fromArray((max || []).map(Number));
    if (![lo.x, lo.y, lo.z, hi.x, hi.y, hi.z].every(Number.isFinite)) return false;
    const box = new THREE.Box3(lo.clone().min(hi), lo.clone().max(hi));
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const center = sphere.center.clone();
    let radius = sphere.radius;
    if (currentGroup) {
      currentGroup.updateMatrixWorld(true);
      center.applyMatrix4(currentGroup.matrixWorld);
      radius *= currentGroup.matrixWorld.getMaxScaleOnAxis();
    }
    radius = Math.max(1e-3, radius);
    let dir;
    if (elev !== undefined && elev !== null && azim !== undefined && azim !== null) {
      dir = paintCamDir(Math.max(-89.9, Math.min(89.9, Number(elev) || 0)), Number(azim) || 0);
      const turn = currentGroup ? currentGroup.rotation.y : 0;
      if (turn) dir.applyAxisAngle(new THREE.Vector3(0, 1, 0), turn);
    } else {
      dir = camera.position.clone().sub(controls.target);
      if (dir.lengthSq() < 1e-12) dir.set(0, 0, 1);
      dir.normalize();
    }
    const fovRad = THREE.MathUtils.degToRad(cameraFovDeg());
    const aspect = cameraAspect();
    const hFov = 2 * Math.atan(Math.tan(fovRad * 0.5) * aspect);
    const dist = radius / Math.sin(Math.min(fovRad, hFov) * 0.5); // the sphere touches the narrower side
    camera.position.copy(center).addScaledVector(dir, dist);
    controls.target.copy(center);
    camera.up.set(0, 1, 0);
    camera.lookAt(center);
    if (camera.isOrthographicCamera) {
      syncOrthoFrustum(radius * Math.max(1, 1 / aspect), dist);
    } else {
      camera.near = Math.max(0.005, dist * 0.002);
      camera.far = Math.max(200, dist * 50);
      camera.updateProjectionMatrix();
    }
    controls.update();
    return true;
  }

  // The view as the camera API reads it: angles as getViewAngles, the point it turns around (GLB space),
  // its distance and the projection; null with no camera.
  function getCameraState() {
    const angles = getViewAngles();
    if (!angles) return null;
    const target = controls.target.clone();
    if (currentGroup) {
      currentGroup.updateMatrixWorld(true);
      target.applyMatrix4(new THREE.Matrix4().copy(currentGroup.matrixWorld).invert());
    }
    return {
      elevation: angles.elevation,
      azimuth: angles.azimuth,
      target: target.toArray(),
      distance: camera.position.distanceTo(controls.target),
      ortho: !!camera.isOrthographicCamera,
    };
  }
  /* ==== /CAMERA-API ==== */

  // The canvas for a view of w x h. Pixelated draws one pixel over a whole number of screen pixels, and only whole
  // pixels: stretched by a fraction, some squares come out wider than others and a dither pattern loses its grid.
  // The canvas then reaches past the view by a part of a pixel, which the view clips.
  function canvasSize(w, h) {
    const dpr = window.devicePixelRatio || 1;
    if (!state.ps1) return { ratio: Math.min(dpr, 2), w, h };
    const ratio = dpr / Math.round(dpr / 0.45);
    // three.js rounds size x ratio down: the epsilon keeps a rounding error from costing a pixel.
    const whole = (px) => (Math.ceil(px * ratio) / ratio) * (1 + 2 * Number.EPSILON);
    return { ratio, w: whole(w), h: whole(h) };
  }

  function resize() {
    const container = document.getElementById("viewport");
    if (!container || !renderer || !camera) return false;
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    if (!cw || !ch) return false;
    const { ratio, w, h } = canvasSize(cw, ch);
    const aspect = w / h;
    const el = renderer.domElement;
    const same = renderer.getPixelRatio() === ratio && el.width === Math.floor(w * ratio) && el.height === Math.floor(h * ratio);
    if (perspCamera) {
      perspCamera.aspect = aspect;
      perspCamera.updateProjectionMatrix();
    }
    if (orthoCamera) {
      const halfH = Math.abs(orthoCamera.top) || 1;
      orthoCamera.left = -halfH * aspect;
      orthoCamera.right = halfH * aspect;
      orthoCamera.updateProjectionMatrix();
    }
    if (same) return false;
    renderer.setPixelRatio(ratio);
    renderer.setSize(w, h);
    lightSyncSampling(); // the dither squares follow the resolution
    // setSize clears the canvas: draw again now (ResizeObserver runs before paint) so a layout change
    // around the view never shows a blank frame
    if (scene) renderer.render(scene, camera);
    return true;
  }

  function resetWigglePhysicsState() {
    resetWiggleRig(_viewerWiggleRig);
  }

  function stepWigglePhysics(delta) {
    const timeRate = state.currentAnimation !== "bind" ? Math.max(0.35, state.animSpeed) : 1.0;
    stepWiggleRig(_viewerWiggleRig, currentGroup, delta, state.wiggle, timeRate);
  }

  // suspend() stops the render loop (a plugin workbench covers the view); resume() restarts it where it
  // was: the scene, camera, model and playback stay as they are, and the paused time isn't played back.
  let viewerSuspended = false;
  let animFrameId = 0;

  function suspendRender() {
    viewerSuspended = true;
    if (animFrameId) cancelAnimationFrame(animFrameId);
    animFrameId = 0;
  }

  function resumeRender() {
    if (!viewerSuspended) return;
    viewerSuspended = false;
    if (clock) clock.getDelta();
    const didRender = resize();
    if (!didRender && renderer && scene && camera) {
      const container = document.getElementById("viewport");
      if (!container || (container.clientWidth > 0 && container.clientHeight > 0)) {
        const side = typeof updateKnifeInset === "function" ? updateKnifeInset() : false;
        renderer.render(scene, camera);
        if (side && typeof renderKnifeInset === "function") renderKnifeInset();
      }
    }
    if (renderer && !animFrameId) {
      animFrameId = requestAnimationFrame(animate);
    }
  }

  function animate() {
    if (viewerSuspended) {
      animFrameId = 0;
      return;
    }
    animFrameId = requestAnimationFrame(animate);
    const delta = clock ? clock.getDelta() : 0;
    let animDelta = state.animPaused ? 0 : delta;
    if (animDelta > 0 && state.animSteppedFps) {
      const step = 1 / state.animSteppedFps;
      state.animStepAccum = (state.animStepAccum || 0) + animDelta;
      if (state.animStepAccum >= step) {
        const ticks = Math.floor(state.animStepAccum / step);
        animDelta = ticks * step;
        state.animStepAccum -= animDelta;
      } else {
        animDelta = 0;
      }
    }
    if (mixer && animDelta > 0) mixer.update(animDelta);
    if (baseOverlayState.mixer && animDelta > 0) baseOverlayState.mixer.update(animDelta);
    if (animDelta > 0) {
      layeredOutfits.forEach((entry) => {
        if (entry && entry.mixer) entry.mixer.update(animDelta);
      });
    }
    wpTick(delta); // WEIGHT-PAINT: flex preview + joint markers (after the mixer wrote the pose)
    if (state.turntable && currentGroup) {
      currentGroup.rotation.y += 0.008;
      if (ghostGroup) ghostGroup.rotation.y = currentGroup.rotation.y;
      layeredOutfits.forEach((entry) => {
        if (entry && entry.group) entry.group.rotation.y = currentGroup.rotation.y;
      });
    }
    stepWigglePhysics(delta);
    if (contactShadow && contactShadowFor !== currentGroup) updateContactShadow();
    if (jointGizmoGroup && currentGroup) {
      syncJointGizmoTransform();
    }
    if (partsView.gizmo) partsTick(); // PROPS-PARTS: pivot gizmo follows its bone
    if (partTool.gizmo && partTool.gizmo.visible) ptTick(); // GRAB-PART: one size on screen
    if (typeof vsTick === "function") vsTick();
    if (mirrorGuide.group && mirrorGuide.group.visible && currentGroup) {
      mirrorGuide.group.position.copy(currentGroup.position);
      mirrorGuide.group.rotation.copy(currentGroup.rotation);
      mirrorGuide.group.scale.copy(currentGroup.scale);
    }
    if (scaleBanana.rulerSprite && scaleBanana.rulerGroup && scaleBanana.rulerGroup.visible) syncRulerSpriteScale();
    if (controls) controls.update();
    if (typeof LiteViewer.onViewChanged === "function") LiteViewer.onViewChanged(getViewAngles());
    tickMirrorAdjust();
    if (renderer && scene && camera) {
      const side = updateKnifeInset(); // KNIFE-INSET / CUT-SPLIT: shifts the main view first
      renderMainView();
      if (side) renderKnifeInset(); // the selected cut's side view in the right half
    }
  }

  function disposeSkeletonHelper() {
    if (!skeletonHelper) return;
    if (scene) scene.remove(skeletonHelper);
    if (skeletonHelper.geometry) skeletonHelper.geometry.dispose();
    if (skeletonHelper.material) skeletonHelper.material.dispose();
    skeletonHelper = null;
  }

  function disposeLayerMixer(layer) {
    if (!layer || !layer.mixer) return;
    layer.mixer.stopAllAction();
    const root = layer.mixer.getRoot();
    if (root) layer.mixer.uncacheRoot(root);
    layer.mixer = null;
    layer.action = null;
    layer._previewClip = null;
  }

  function resetRefLayerPlayback(layer) {
    if (!layer) return;
    if (layer.mixer) layer.mixer.stopAllAction();
    layer.action = null;
    layer._previewClip = null;
    if (layer.group && typeof resetSkinnedPose === "function") resetSkinnedPose(layer.group);
  }

  function disposeMixer() {
    if (mixer) {
      mixer.stopAllAction();
      const root = mixer.getRoot();
      if (root) mixer.uncacheRoot(root);
      mixer = null;
    }
    activeAction = null;
    currentClips = [];
    state.currentAnimation = "bind";
    state._previewActive = false;
    state._previewClip = null;
    state._activeClipData = null;
    state._currentClipLabel = null;
    state._prevAnimBeforePreview = null;
    state._prevSteppedBeforePreview = null;
    state.animInPlace = false;
    resetRefLayerPlayback(baseOverlayState);
    layeredOutfits.forEach((entry) => resetRefLayerPlayback(entry));
  }

  function clearEditModel() {
    activeStroke = null;
    disposeTexturePreview(); // TEXTURE-PREVIEW
    if (editModel && editModel.paintTexture && typeof editModel.paintTexture.dispose === "function") {
      editModel.paintTexture.dispose();
    }
    editModel = null;
    if (brushRing) brushRing.visible = false;
    notifyEditStateChanged();
  }

  // ==== TEXTURE-PREVIEW ====
  // Live preview of a redrawn atlas (Size & Shading, texture_shading.js): the model shows `source`
  // (a canvas / image with the same atlas layout) instead of its texture until
  // setTexturePreview(null). Nothing is edited or marked dirty; brushes end the preview.
  let tunerPreviewTex = null;

  function disposeTexturePreview() {
    if (tunerPreviewTex && typeof tunerPreviewTex.dispose === "function") tunerPreviewTex.dispose();
    tunerPreviewTex = null;
  }

  function setTexturePreview(source) {
    const m = editModel;
    if (!m || !m.paintTexture || !m.meshRecords) return false;
    if (!source) {
      if (!tunerPreviewTex) return true;
      for (const rec of m.meshRecords) {
        if (rec.stdMat && rec.stdMat.map === tunerPreviewTex) {
          rec.stdMat.map = m.paintTexture;
          rec.stdMat.needsUpdate = true;
        }
      }
      disposeTexturePreview();
      applyMaterialState();
      return true;
    }
    if (!tunerPreviewTex || tunerPreviewTex.image !== source) {
      const old = tunerPreviewTex;
      const ref = m.paintTexture;
      const tex = new THREE.CanvasTexture(source);
      tex.flipY = !!ref.flipY;
      tex.encoding = ref.encoding;
      tex.wrapS = ref.wrapS;
      tex.wrapT = ref.wrapT;
      applyTextureFilter(tex);
      tunerPreviewTex = tex;
      for (const rec of m.meshRecords) {
        if (rec.stdMat) {
          rec.stdMat.map = tex;
          rec.stdMat.needsUpdate = true;
        }
      }
      if (old && typeof old.dispose === "function") old.dispose();
    } else {
      tunerPreviewTex.needsUpdate = true;
    }
    applyMaterialState();
    return true;
  }

  function hasTexturePreview() {
    return !!tunerPreviewTex;
  }

  // Before and after while a preview shows (Size & Shading): the applied texture left of the split
  // (0..1 of the view's width; null: off), or all of it while Space is held.
  let textureCompare = null;

  function setTextureCompare(split) {
    textureCompare = split === null || split === undefined ? null : Math.max(0, Math.min(1, Number(split) || 0));
  }

  function swapPreviewMaps(from, to) {
    for (const rec of editModel.meshRecords) {
      const mats = [rec.stdMat].concat(rec.mesh && rec.mesh.material ? rec.mesh.material : []);
      mats.forEach((mat) => {
        if (mat && mat.map === from) mat.map = to;
      });
    }
    for (const ent of outlineEntries) {
      if (ent.mat && ent.mat.map === from) ent.mat.map = to;
    }
  }

  // ==== 3D-OUTLINE (inverted-hull preview, shared skeleton + live map) ====
  let outlineState = { outline: "none", outline_width: 0.005, outline_color: "#141013" };
  let outlineEntries = [];
  let outlineKey = "";

  function _srgbHexToThreeColor(hex) {
    const c = new THREE.Color(hex || "#141013");
    if (renderer && renderer.outputEncoding === THREE.sRGBEncoding && typeof c.convertSRGBToLinear === "function") {
      c.convertSRGBToLinear();
    }
    return c;
  }

  function _srgbRgbToThreeColor(r, g, b) {
    const c = new THREE.Color(r, g, b);
    if (renderer && renderer.outputEncoding === THREE.sRGBEncoding && typeof c.convertSRGBToLinear === "function") {
      c.convertSRGBToLinear();
    }
    return c;
  }

  function disposeOutlineMeshes() {
    for (const ent of outlineEntries) {
      if (ent.hull && ent.hull.parent) ent.hull.parent.remove(ent.hull);
      if (ent.geo) {
        // Detach shared attributes from the source geometry before disposing our extruded buffer.
        delete ent.geo.attributes.uv;
        delete ent.geo.attributes.skinIndex;
        delete ent.geo.attributes.skinWeight;
        delete ent.geo.attributes._wiggle;
        if (typeof ent.geo.dispose === "function") ent.geo.dispose();
      }
      if (ent.mat) {
        ent.mat.map = null;
        if (typeof ent.mat.dispose === "function") ent.mat.dispose();
      }
    }
    outlineEntries = [];
    outlineKey = "";
  }

  function _buildOutlineGeo(srcGeo, thickness, weldEps) {
    const pos = srcGeo.attributes.position;
    if (!pos || pos.count < 3) return null;
    const nVerts = pos.count;
    const idxAttr = srcGeo.index;
    const rawCount = idxAttr ? idxAttr.count : nVerts;
    const nTris = Math.floor(rawCount / 3);
    if (nTris <= 0) return null;

    const invEps = 1.0 / Math.max(weldEps, 1e-6);
    const bucketOf = new Int32Array(nVerts);
    const bucketMap = new Map();
    let nBuckets = 0;
    for (let i = 0; i < nVerts; i++) {
      const key =
        Math.round(pos.getX(i) * invEps) + "," +
        Math.round(pos.getY(i) * invEps) + "," +
        Math.round(pos.getZ(i) * invEps);
      let bk = bucketMap.get(key);
      if (bk === undefined) {
        bk = nBuckets++;
        bucketMap.set(key, bk);
      }
      bucketOf[i] = bk;
    }

    const nx = new Float64Array(nBuckets);
    const ny = new Float64Array(nBuckets);
    const nz = new Float64Array(nBuckets);
    const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
    const ab = new THREE.Vector3(), ac = new THREE.Vector3();
    const ba = new THREE.Vector3(), bc = new THREE.Vector3();
    const ca = new THREE.Vector3(), cb = new THREE.Vector3();
    const fn = new THREE.Vector3();

    const flipped = nVerts <= 65535 ? new Uint16Array(nTris * 3) : new Uint32Array(nTris * 3);
    for (let t = 0; t < nTris; t++) {
      const i0 = idxAttr ? idxAttr.getX(t * 3) : t * 3;
      const i1 = idxAttr ? idxAttr.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = idxAttr ? idxAttr.getX(t * 3 + 2) : t * 3 + 2;
      flipped[t * 3] = i0;
      flipped[t * 3 + 1] = i2;
      flipped[t * 3 + 2] = i1;

      a.fromBufferAttribute(pos, i0);
      b.fromBufferAttribute(pos, i1);
      c.fromBufferAttribute(pos, i2);
      ab.subVectors(b, a);
      ac.subVectors(c, a);
      fn.crossVectors(ab, ac);
      const len = fn.length();
      if (len < 1e-12) continue;
      fn.divideScalar(len);
      ba.subVectors(a, b);
      bc.subVectors(c, b);
      ca.subVectors(a, c);
      cb.subVectors(b, c);
      const w0 = ab.angleTo(ac) || 0.001;
      const w1 = ba.angleTo(bc) || 0.001;
      const w2 = ca.angleTo(cb) || 0.001;
      const b0 = bucketOf[i0], b1 = bucketOf[i1], b2 = bucketOf[i2];
      nx[b0] += fn.x * w0; ny[b0] += fn.y * w0; nz[b0] += fn.z * w0;
      nx[b1] += fn.x * w1; ny[b1] += fn.y * w1; nz[b1] += fn.z * w1;
      nx[b2] += fn.x * w2; ny[b2] += fn.y * w2; nz[b2] += fn.z * w2;
    }

    for (let k = 0; k < nBuckets; k++) {
      const l = Math.hypot(nx[k], ny[k], nz[k]);
      if (l > 1e-12) { nx[k] /= l; ny[k] /= l; nz[k] /= l; }
    }

    const outPos = new Float32Array(nVerts * 3);
    for (let i = 0; i < nVerts; i++) {
      const bk = bucketOf[i];
      outPos[i * 3] = pos.getX(i) + nx[bk] * thickness;
      outPos[i * 3 + 1] = pos.getY(i) + ny[bk] * thickness;
      outPos[i * 3 + 2] = pos.getZ(i) + nz[bk] * thickness;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(outPos, 3));
    geo.setIndex(new THREE.BufferAttribute(flipped, 1));
    if (srcGeo.attributes.uv) geo.setAttribute("uv", srcGeo.attributes.uv);
    if (srcGeo.attributes.skinIndex) geo.setAttribute("skinIndex", srcGeo.attributes.skinIndex);
    if (srcGeo.attributes._wiggle) geo.setAttribute("_wiggle", srcGeo.attributes._wiggle);
    if (srcGeo.attributes.skinWeight) geo.setAttribute("skinWeight", srcGeo.attributes.skinWeight);
    return geo;
  }

  function _outlineHeight() {
    if (!currentGroup) return 1.0;
    const box = new THREE.Box3();
    const tmp = new THREE.Box3();
    currentGroup.updateMatrixWorld(true);
    currentGroup.traverse((n) => {
      if (!n.isMesh || n.userData?.isOutline || n.userData?.partsOverlay || !n.geometry) return;
      if (!n.geometry.boundingBox) n.geometry.computeBoundingBox();
      if (!n.geometry.boundingBox) return;
      tmp.copy(n.geometry.boundingBox).applyMatrix4(n.matrixWorld);
      box.union(tmp);
    });
    if (box.isEmpty()) return 1.0;
    const h = box.max.y - box.min.y;
    return h > 1e-4 ? h : 1.0;
  }

  function _outlineSourceMap(mesh) {
    if (tunerPreviewTex) return tunerPreviewTex;
    if (editModel && editModel.paintTexture) return editModel.paintTexture;
    const orig = originalMaterials.get(mesh);
    if (orig && orig.map) return orig.map;
    const cur = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    return cur && cur.map ? cur.map : null;
  }

  function syncOutlineMaterials() {
    if (!outlineEntries.length) return;
    const hide = !!state.wireframe || brush.tool === "joints";
    const mode = outlineState.outline;
    const useNearest = !!(state.nearestFilter || state.ps1);
    for (const ent of outlineEntries) {
      ent.hull.visible = !hide;
      if (mode === "black") {
        ent.mat.map = null;
        ent.mat.color.setHex(0x000000);
      } else if (mode === "color") {
        ent.mat.map = null;
        ent.mat.color.copy(_srgbHexToThreeColor(outlineState.outline_color));
      } else if (mode === "darker") {
        const tex = state.noTexture ? null : _outlineSourceMap(ent.mesh);
        ent.mat.map = tex;
        if (tex) {
          applyTextureFilterTo(tex, useNearest);
          ent.mat.color.copy(_srgbRgbToThreeColor(0.26, 0.24, 0.32));
        } else {
          ent.mat.color.copy(_srgbRgbToThreeColor(0.22, 0.20, 0.26));
        }
      }
      ent.mat.needsUpdate = true;
    }
  }

  function rebuildOutlineMeshes() {
    disposeOutlineMeshes();
    if (!currentGroup || outlineState.outline === "none") return;
    const width = Number(outlineState.outline_width) || 0.005;
    if (width <= 0) return;

    const h = _outlineHeight();
    const thickness = h * width;
    const weldEps = Math.max(h * 0.002, 1e-5);
    const sources = [];
    currentGroup.traverse((n) => {
      if (n.isMesh && !n.userData?.isOutline && !n.userData?.partsOverlay && n.geometry && n.parent) {
        sources.push(n);
      }
    });

    for (const mesh of sources) {
      const geo = _buildOutlineGeo(mesh.geometry, thickness, weldEps);
      if (!geo) continue;
      const skinned = !!(mesh.isSkinnedMesh && mesh.skeleton);
      const mat = new THREE.MeshBasicMaterial({
        color: 0x000000,
        side: THREE.FrontSide,
        skinning: skinned,
      });
      attachPs1WiggleShader(mat, _viewerWiggleRig.uniforms);
      const hull = skinned ? new THREE.SkinnedMesh(geo, mat) : new THREE.Mesh(geo, mat);
      if (skinned) {
        hull.bind(mesh.skeleton, mesh.bindMatrix);
        hull.frustumCulled = false;
      }
      hull.position.copy(mesh.position);
      hull.quaternion.copy(mesh.quaternion);
      hull.scale.copy(mesh.scale);
      hull.name = "__polysprite_outline__";
      hull.userData = { isOutline: true };
      hull.raycast = () => {};
      mesh.parent.add(hull);
      outlineEntries.push({ mesh, hull, geo, mat });
    }
    outlineKey = `${width.toFixed(4)}|${sources.length}`;
    syncOutlineMaterials();
  }

  function setOutline(cfg) {
    const next = {
      outline: (cfg && cfg.outline) || "none",
      outline_width: Number(cfg && cfg.outline_width) || 0.005,
      outline_color: (cfg && cfg.outline_color) || "#141013",
    };
    const needRebuild =
      next.outline !== outlineState.outline && (next.outline === "none" || outlineState.outline === "none") ||
      Math.abs(next.outline_width - outlineState.outline_width) > 1e-5 ||
      (next.outline !== "none" && !outlineEntries.length);
    outlineState = next;
    if (next.outline === "none") {
      disposeOutlineMeshes();
    } else if (needRebuild) {
      rebuildOutlineMeshes();
    } else {
      syncOutlineMaterials();
    }
  }
  // ==== /3D-OUTLINE ====

  function renderMainView() {
    const m = editModel;
    if (!tunerPreviewTex || !m || !m.paintTexture || !m.meshRecords || (!spaceHeld && textureCompare === null)) {
      renderer.render(scene, camera);
      return;
    }
    swapPreviewMaps(tunerPreviewTex, m.paintTexture);
    renderer.render(scene, camera);
    swapPreviewMaps(m.paintTexture, tunerPreviewTex);
    if (spaceHeld) return;
    const size = renderer.getSize(new THREE.Vector2());
    const x = Math.round(size.x * textureCompare);
    if (x >= size.x) return;
    renderer.setScissorTest(true);
    renderer.setScissor(x, 0, size.x - x, size.y);
    renderer.render(scene, camera);
    renderer.setScissorTest(false);
  }
  // ==== /TEXTURE-PREVIEW ====

  function clearCurrentModel() {
    disposeOutlineMeshes();
    wpDetach(); // WEIGHT-PAINT
    if (typeof vsDispose === "function") vsDispose();
    clearKnifeCuts();
    setAppliedKnifeCuts([]);
    clearEditModel();
    partsDisposeView(); // PROPS-PARTS
    disposeJointGizmos();
    disposeMixer();
    disposeSkeletonHelper();
    state.doubleSided = null;
    wigglePhys.headBone = null;
    wigglePhys.hipsBone = null;
    resetWigglePhysicsState();
    if (currentGroup) {
      if (scene) scene.remove(currentGroup);
      disposeObject3D(currentGroup, originalMaterials);
      currentGroup = null;
    }
    disposeMirrorGuide();
    mirrorAdjust.boundsFor = null;
    refreshMirrorAdjust();
  }

  function removeGhostGroup() {
    disposeLayerMixer(baseOverlayState);
    const prevOrig = baseOverlayState.origMats;
    baseOverlayState.url = null;
    baseOverlayState.group = null;
    baseOverlayState.clips = [];
    baseOverlayState.origMats = new WeakMap();
    baseOverlayState.promise = null;
    if (!ghostGroup) return;
    if (scene) scene.remove(ghostGroup);
    disposeObject3D(ghostGroup, prevOrig);
    ghostGroup = null;
  }

  function removeLayeredOutfit(id) {
    const entry = layeredOutfits.get(id);
    if (!entry) return;
    layeredOutfits.delete(id);
    disposeLayerMixer(entry);
    if (entry.group) {
      if (scene) scene.remove(entry.group);
      disposeObject3D(entry.group, entry.origMats);
      entry.group = null;
    }
  }

  function clearLayeredOutfits() {
    Array.from(layeredOutfits.keys()).forEach((id) => removeLayeredOutfit(id));
  }

  function clear() {
    modelLoadToken += 1;
    ghostLoadToken += 1;
    clearCurrentModel();
    removeGhostGroup();
    clearLayeredOutfits();
    syncFloorToModel();
    if (scaleBanana.rulerA || scaleBanana.rulerB || scaleBanana.rulerHover) {
      scaleBanana.rulerA = null;
      scaleBanana.rulerB = null;
      scaleBanana.rulerHover = null;
      scaleBanana.pinned = false;
      rebuildScaleRuler();
      if (scaleBanana.on && scaleBanana.kind === "ruler" && typeof LiteViewer.onScaleBananaChanged === "function") {
        LiteViewer.onScaleBananaChanged(getScaleBananaState());
      }
    }
  }

  function applyTextureFilter(tex) {
    applyTextureFilterTo(tex, !!(state.nearestFilter || state.ps1));
  }

  function _viewerExtraShaderPatch(shader) {
    hfPatchShader(shader); // HIDDEN-FILL: hidden-area hover / view tint
    stampPatchShader(shader); // STAMP-LAYERS: the shown stamp layer's tint (Density, plugin masks)
    overlayPatchShader(shader); // TEXTURE-OVERLAY: pictures over the shown texture
    lightPatchShader(shader); // LIGHT-PREVIEW: after the pictures, so they are lit too
    wpPatchShader(shader); // WEIGHT-PAINT: bone weight heatmap
  }

  function applyMaterialState() {
    if (!currentGroup) return;
    const isJointTool = brush.tool === "joints";
    const opts = {
      unlit: state.unlit,
      hasRealTexture: !editModel || editModel.hasRealTexture || !!state.light,
      nearestFilter: state.nearestFilter,
      ps1: state.ps1,
      wireframe: state.wireframe,
      flatShading: state.flatShading,
      noTexture: state.noTexture,
      doubleSided: state.doubleSided,
      forceTransparent: isJointTool,
      forceOpacity: 0.72,
      uniforms: _viewerWiggleRig.uniforms,
      extraPatchFn: _viewerExtraShaderPatch,
      cacheTag: lightCacheTag("ps1_wiggle_v2"),
    };
    lightSyncSampling();
    currentGroup.traverse((node) => applyMeshMaterialMode(node, originalMaterials, opts));
    syncOutlineMaterials();
    if (typeof refreshRefLayersStyle === "function") refreshRefLayersStyle();
  }

  function setDoubleSided(enabled) {
    state.doubleSided = !!enabled;
    applyMaterialState();
    return state.doubleSided;
  }

  // ---- Mirror X surface seam guide (dotted contour projected onto the mesh's adjustable model-X symmetry plane)
  function disposeMirrorGuide() {
    if (!mirrorGuide.group) return;
    if (mirrorGuide.group.parent) mirrorGuide.group.parent.remove(mirrorGuide.group);
    disposeObject3D(mirrorGuide.group, originalMaterials);
    mirrorGuide.group = null;
    mirrorGuide.builtFor = null;
    mirrorGuide.bounds = null;
  }

  function syncMirrorPlaneGuide(forceRebuild = false) {
    if (!scene) return;
    if (!brush.mirrorX || !currentGroup) {
      if (mirrorGuide.group) mirrorGuide.group.visible = false;
      return;
    }
    if (mirrorGuide.group && mirrorGuide.builtFor === currentGroup && !forceRebuild) {
      mirrorGuide.group.position.copy(currentGroup.position);
      mirrorGuide.group.rotation.copy(currentGroup.rotation);
      mirrorGuide.group.scale.copy(currentGroup.scale);
      mirrorGuide.group.visible = true;
      return;
    }
    disposeMirrorGuide();
    currentGroup.updateMatrixWorld(true);
    const invGroup = new THREE.Matrix4().copy(currentGroup.matrixWorld).invert();
    const box = mirrorBindBounds();
    if (box.isEmpty()) return;
    const planeX = brush.mirrorPlaneX;
    const sz = box.getSize(new THREE.Vector3());
    const radius = Math.max(0.1, sz.length() * 0.5);
    const eps = Math.max(0.0015, radius * 0.003);

    const segs = [];
    const toLocal = new THREE.Matrix4();
    const v0 = new THREE.Vector3(), v1 = new THREE.Vector3(), v2 = new THREE.Vector3();
    const e1 = new THREE.Vector3(), e2 = new THREE.Vector3(), norm = new THREE.Vector3();
    const pA = new THREE.Vector3(), pB = new THREE.Vector3();

    const clipEdge = (a, b, out) => {
      const dx = b.x - a.x;
      const t = Math.abs(dx) > 1e-8 ? (planeX - a.x) / dx : 0.5;
      out.set(planeX, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
    };

    currentGroup.traverse((n) => {
      if (!n.isMesh || !n.visible || !n.geometry || !n.geometry.attributes || !n.geometry.attributes.position) return;
      const pos = n.geometry.attributes.position;
      const idx = n.geometry.index;
      toLocal.multiplyMatrices(invGroup, n.matrixWorld);
      const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
      for (let t = 0; t < triCount; t++) {
        const i0 = idx ? idx.getX(t * 3) : t * 3;
        const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
        const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
        v0.fromBufferAttribute(pos, i0).applyMatrix4(toLocal);
        v1.fromBufferAttribute(pos, i1).applyMatrix4(toLocal);
        v2.fromBufferAttribute(pos, i2).applyMatrix4(toLocal);
        const s0 = v0.x >= planeX ? 1 : -1;
        const s1 = v1.x >= planeX ? 1 : -1;
        const s2 = v2.x >= planeX ? 1 : -1;
        if (s0 === s1 && s1 === s2) continue;

        let hits = 0;
        if (s0 !== s1) { clipEdge(v0, v1, hits === 0 ? pA : pB); hits++; }
        if (s1 !== s2) { clipEdge(v1, v2, hits === 0 ? pA : pB); hits++; }
        if (s2 !== s0 && hits < 2) { clipEdge(v2, v0, hits === 0 ? pA : pB); hits++; }
        if (hits < 2 || pA.distanceToSquared(pB) < 1e-10) continue;

        e1.subVectors(v1, v0);
        e2.subVectors(v2, v0);
        norm.crossVectors(e1, e2);
        const nl = norm.length();
        if (nl > 1e-8) norm.multiplyScalar(eps / nl);
        else norm.set(0, 0, 0);

        segs.push([
          pA.x + norm.x, pA.y + norm.y, pA.z + norm.z,
          pB.x + norm.x, pB.y + norm.y, pB.z + norm.z,
        ]);
      }
    });

    const posOut = [];
    const distOut = [];
    if (segs.length > 0) {
      // Chain touching surface segments so dashes flow smoothly across triangle boundaries
      const qKey = (y, z) => `${Math.round(y * 1500)},${Math.round(z * 1500)}`;
      const adj = new Map();
      const addAdj = (k, si, end) => {
        let list = adj.get(k);
        if (!list) { list = []; adj.set(k, list); }
        list.push([si, end]);
      };
      for (let i = 0; i < segs.length; i++) {
        const s = segs[i];
        addAdj(qKey(s[1], s[2]), i, 0);
        addAdj(qKey(s[4], s[5]), i, 1);
      }
      const used = new Uint8Array(segs.length);
      for (let start = 0; start < segs.length; start++) {
        if (used[start]) continue;
        let cur = start;
        let dir = 0; // 0: A->B, 1: B->A
        let acc = 0;
        while (cur >= 0 && !used[cur]) {
          used[cur] = 1;
          const s = segs[cur];
          const ax = dir ? s[3] : s[0], ay = dir ? s[4] : s[1], az = dir ? s[5] : s[2];
          const bx = dir ? s[0] : s[3], by = dir ? s[1] : s[4], bz = dir ? s[2] : s[5];
          const segLen = Math.hypot(bx - ax, by - ay, bz - az);
          posOut.push(ax, ay, az, bx, by, bz);
          distOut.push(acc, acc + segLen);
          acc += segLen;
          const nextList = adj.get(qKey(by, bz)) || [];
          let nxt = -1, nxtDir = 0;
          for (let j = 0; j < nextList.length; j++) {
            const [ni, ne] = nextList[j];
            if (!used[ni]) { nxt = ni; nxtDir = ne; break; }
          }
          cur = nxt;
          dir = nxtDir;
        }
      }
    } else {
      // Fallback when a model has a gap at the mirror plane (e.g. separate left/right parts): dashed center loop
      const minY = box.min.y, maxY = box.max.y;
      const minZ = box.min.z, maxZ = box.max.z;
      const loop = [[planeX, minY, minZ], [planeX, maxY, minZ], [planeX, maxY, maxZ], [planeX, minY, maxZ], [planeX, minY, minZ]];
      let acc = 0;
      for (let i = 0; i < loop.length - 1; i++) {
        const a = loop[i], b = loop[i + 1];
        const segLen = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        posOut.push(a[0], a[1], a[2], b[0], b[1], b[2]);
        distOut.push(acc, acc + segLen);
        acc += segLen;
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(posOut), 3));
    geo.setAttribute("lineDistance", new THREE.BufferAttribute(new Float32Array(distOut), 1));
    const dash = Math.max(0.008, radius * 0.024);
    const mat = new THREE.LineDashedMaterial({
      color: 0x6fe0c0,
      dashSize: dash,
      gapSize: dash * 1.15,
      transparent: true,
      opacity: 0.94,
      depthTest: true,
      depthWrite: false,
    });
    const lines = new THREE.LineSegments(geo, mat);
    lines.renderOrder = 12;
    const grp = new THREE.Group();
    grp.name = "__mirror_x_guide__";
    grp.add(lines);
    grp.position.copy(currentGroup.position);
    grp.rotation.copy(currentGroup.rotation);
    grp.scale.copy(currentGroup.scale);
    scene.add(grp);
    mirrorGuide.group = grp;
    mirrorGuide.builtFor = currentGroup;
    mirrorGuide.bounds = box;
  }

  // ---- Scale references (20 cm banana / 1.70 m human / 3D point-to-point ruler)
  function _addEdgedBox(g, w, h, d, x, y, z, color, rotZ = 0) {
    const geo = new THREE.BoxGeometry(w, h, d);
    const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.65, metalness: 0.05 });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(x, y, z);
    if (rotZ) mesh.rotation.z = rotZ;
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: 0x24130a }));
    edges.position.set(x, y, z);
    if (rotZ) edges.rotation.z = rotZ;
    g.add(mesh, edges);
  }

  // Crisp blocky 20 cm curved yellow banana fallback (until ui/vendor/banana.glb is supplied)
  function buildScaleBananaFallback(sz) {
    const g = new THREE.Group();
    const inner = new THREE.Group();
    _addEdgedBox(inner, 0.068, 0.036, 0.036, -0.056, 0.030, 0, 0xffd84d, -0.34);
    _addEdgedBox(inner, 0.072, 0.042, 0.040, 0, 0.021, 0, 0xffd84d, 0);
    _addEdgedBox(inner, 0.068, 0.036, 0.036, 0.056, 0.030, 0, 0xffd84d, 0.34);
    _addEdgedBox(inner, 0.014, 0.014, 0.014, -0.092, 0.045, 0, 0x5a3a1a, -0.4);
    _addEdgedBox(inner, 0.016, 0.022, 0.014, 0.093, 0.048, 0, 0x5a3a1a, 0.4);
    inner.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(inner);
    const dim = box.getSize(new THREE.Vector3());
    const maxDim = Math.max(dim.x, dim.y, dim.z, 1e-4);
    inner.scale.multiplyScalar(sz / maxDim);
    inner.updateMatrixWorld(true);
    const box2 = new THREE.Box3().setFromObject(inner);
    const ctr = box2.getCenter(new THREE.Vector3());
    inner.position.set(-ctr.x, -box2.min.y, -ctr.z);
    g.add(inner);
    return g;
  }

  // Crisp blocky 1.70 m standing human silhouette (feet at y=0, top of head at y=heightM)
  function buildScaleHumanFallback(heightM) {
    const g = new THREE.Group();
    const s = heightM / 1.7;
    // Legs: 0.00 .. 0.82 m
    _addEdgedBox(g, 0.14 * s, 0.82 * s, 0.16 * s, -0.10 * s, 0.41 * s, 0, 0x4b7485);
    _addEdgedBox(g, 0.14 * s, 0.82 * s, 0.16 * s, 0.10 * s, 0.41 * s, 0, 0x4b7485);
    // Torso: 0.82 .. 1.38 m
    _addEdgedBox(g, 0.36 * s, 0.56 * s, 0.22 * s, 0, 1.10 * s, 0, 0x6fe0c0);
    // Arms: 0.82 .. 1.36 m
    _addEdgedBox(g, 0.11 * s, 0.54 * s, 0.12 * s, -0.255 * s, 1.09 * s, 0, 0x5bc2a5);
    _addEdgedBox(g, 0.11 * s, 0.54 * s, 0.12 * s, 0.255 * s, 1.09 * s, 0, 0x5bc2a5);
    // Neck + Head: 1.38 .. 1.70 m
    _addEdgedBox(g, 0.10 * s, 0.06 * s, 0.10 * s, 0, 1.41 * s, 0, 0xe8c4a0);
    _addEdgedBox(g, 0.22 * s, 0.26 * s, 0.22 * s, 0, 1.57 * s, 0, 0xe8c4a0);
    return g;
  }

  function clearScaleRefChildren() {
    if (!scaleBanana.group) return;
    while (scaleBanana.group.children.length) {
      const ch = scaleBanana.group.children[0];
      scaleBanana.group.remove(ch);
      disposeObject3D(ch, originalMaterials);
    }
  }

  function ensureScaleBananaGroup(kind, sizeM, glbUrl) {
    if (!scene) return null;
    if (!scaleBanana.group) {
      scaleBanana.group = new THREE.Group();
      scaleBanana.group.name = "__scale_banana__";
      scaleBanana.group.visible = false;
      scene.add(scaleBanana.group);
    }
    const wantKey = `${kind}|${sizeM}|${glbUrl || ""}`;
    if (scaleBanana.builtKey === wantKey && scaleBanana.group.children.length) return scaleBanana.group;
    scaleBanana.builtKey = wantKey;
    clearScaleRefChildren();
    scaleBanana.group.add(kind === "human" ? buildScaleHumanFallback(sizeM) : buildScaleBananaFallback(sizeM));

    if (glbUrl && typeof THREE.GLTFLoader === "function") {
      loadEditorGltf(new THREE.GLTFLoader(),
        glbUrl,
        (gltf) => {
          if (!scaleBanana.group || scaleBanana.builtKey !== wantKey) return;
          const root = gltf.scene;
          const box = new THREE.Box3().setFromObject(root);
          const sz = box.getSize(new THREE.Vector3());
          const refDim = kind === "human" ? Math.max(sz.y, 1e-4) : Math.max(sz.x, sz.y, sz.z, 1e-4);
          root.scale.multiplyScalar(sizeM / refDim);
          root.updateMatrixWorld(true);
          const box2 = new THREE.Box3().setFromObject(root);
          const ctr = box2.getCenter(new THREE.Vector3());
          root.position.set(root.position.x - ctr.x, root.position.y - box2.min.y, root.position.z - ctr.z);
          clearScaleRefChildren();
          scaleBanana.group.add(root);
        },
        undefined,
        () => {
          // Keep the procedural fallback cleanly on load failure
        }
      );
    }
    return scaleBanana.group;
  }

  function placeScaleBananaDefault() {
    if (!scaleBanana.group) return;
    const pad = scaleBanana.kind === "human" ? 0.35 : scaleBanana.sizeM * 0.9;
    let x = pad + 0.15;
    let z = 0.15;
    if (currentGroup) {
      const box = new THREE.Box3().setFromObject(currentGroup);
      if (!box.isEmpty()) {
        x = box.max.x + pad;
        z = (box.min.z + box.max.z) * 0.5;
      }
    }
    scaleBanana.group.position.set(x, 0, z);
    scaleBanana.group.rotation.set(0, 0, 0);
  }

  function placeScaleBananaAt(clientX, clientY) {
    if (!scaleBanana.on || !scaleBanana.group || !renderer || !camera) return false;
    const rect = renderer.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return false;
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1
    );
    const rc = new THREE.Raycaster();
    rc.setFromCamera(ndc, camera);
    let placed = false;
    if (currentGroup) {
      const hits = rc.intersectObject(currentGroup, true).filter((h) => h.object && h.object.isMesh && h.object.visible);
      if (hits.length) {
        const hit = hits[0];
        const pt = hit.point.clone();
        if (hit.face && hit.object) {
          const n = hit.face.normal.clone().transformDirection(hit.object.matrixWorld).normalize();
          if (n.y < 0.65) {
            const halfW = scaleBanana.kind === "human" ? 0.22 : scaleBanana.sizeM * 0.5;
            pt.addScaledVector(n, halfW);
            pt.y = scaleBanana.kind === "human" ? 0 : Math.max(0, pt.y - scaleBanana.sizeM * 0.5);
          }
        }
        scaleBanana.group.position.copy(pt);
        placed = true;
      }
    }
    if (!placed) {
      const ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
      const hitG = new THREE.Vector3();
      if (rc.ray.intersectPlane(ground, hitG)) {
        scaleBanana.group.position.set(hitG.x, 0, hitG.z);
        placed = true;
      }
    }
    if (placed && camera) {
      const dx = camera.position.x - scaleBanana.group.position.x;
      const dz = camera.position.z - scaleBanana.group.position.z;
      scaleBanana.group.rotation.set(0, Math.atan2(dx, dz), 0);
      scaleBanana.group.visible = true;
    }
    return placed;
  }

  function pickScaleSurfacePoint(clientX, clientY, refPoint = null) {
    if (!renderer || !camera) return null;
    const rect = renderer.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1
    );
    const rc = new THREE.Raycaster();
    rc.setFromCamera(ndc, camera);
    if (currentGroup) {
      const hits = rc.intersectObject(currentGroup, true).filter((h) => h.object && h.object.isMesh && h.object.visible);
      if (hits.length) return hits[0].point.clone();
    }
    const ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    const hitG = new THREE.Vector3();
    const limit = Math.max(2.5, (lastFloorSize || 3.0) * 0.75);
    if (rc.ray.intersectPlane(ground, hitG) && Math.abs(hitG.x) <= limit && Math.abs(hitG.z) <= limit) {
      return hitG;
    }
    if (refPoint) {
      const camDir = new THREE.Vector3();
      camera.getWorldDirection(camDir);
      const airPlane = new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, refPoint);
      const hitA = new THREE.Vector3();
      if (rc.ray.intersectPlane(airPlane, hitA)) return hitA;
    }
    return rc.ray.intersectPlane(ground, hitG) ? hitG : null;
  }

  function snapRulerAxis(a, b) {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dz = b.z - a.z;
    const ax = Math.abs(dx), ay = Math.abs(dy), az = Math.abs(dz);
    if (ay >= ax && ay >= az) return new THREE.Vector3(a.x, b.y, a.z);
    if (ax >= az) return new THREE.Vector3(b.x, a.y, a.z);
    return new THREE.Vector3(a.x, a.y, b.z);
  }

  function clearScaleRulerChildren() {
    scaleBanana.rulerSprite = null;
    if (!scaleBanana.rulerGroup) return;
    while (scaleBanana.rulerGroup.children.length) {
      const ch = scaleBanana.rulerGroup.children[0];
      scaleBanana.rulerGroup.remove(ch);
      disposeObject3D(ch, originalMaterials);
    }
  }

  function _makeRulerLabelSprite(text) {
    if (typeof document === "undefined" || typeof THREE.Sprite !== "function") return null;
    const cv = document.createElement("canvas");
    const ctx = cv.getContext("2d");
    if (!ctx) return null;
    const font = '700 28px "JetBrains Mono", Consolas, monospace';
    ctx.font = font;
    const tw = Math.ceil(ctx.measureText(text).width);
    const padX = 16;
    const w = Math.max(72, tw + padX * 2);
    const h = 44;
    cv.width = w;
    cv.height = h;
    ctx.fillStyle = "#181212";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#6fe0c0";
    ctx.lineWidth = 4;
    ctx.strokeRect(2, 2, w - 4, h - 4);
    ctx.font = font;
    ctx.fillStyle = "#fff3e0";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, w * 0.5, h * 0.5 + 1);
    const tex = new THREE.CanvasTexture(cv);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.NearestFilter;
    tex.generateMipmaps = false;
    if ("encoding" in tex) tex.encoding = THREE.sRGBEncoding;
    const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false, depthWrite: false, transparent: true });
    const sp = new THREE.Sprite(mat);
    sp.renderOrder = 1001;
    sp.userData = { aspect: w / h };
    return sp;
  }

  function syncRulerSpriteScale() {
    const sp = scaleBanana.rulerSprite;
    if (!sp || !camera || !renderer || !renderer.domElement) return;
    const vh = Math.max(1, renderer.domElement.clientHeight || renderer.domElement.height || 600);
    const pxH = 24;
    let hWorld;
    if (camera.isOrthographicCamera) {
      hWorld = ((camera.top - camera.bottom) / Math.max(1e-4, camera.zoom || 1)) * (pxH / vh);
    } else {
      const dist = Math.max(0.15, camera.position.distanceTo(sp.position));
      const fovRad = THREE.MathUtils.degToRad(camera.fov || 42);
      hWorld = 2 * dist * Math.tan(fovRad * 0.5) * (pxH / vh);
    }
    const aspect = (sp.userData && sp.userData.aspect) || 2.5;
    sp.scale.set(hWorld * aspect, hWorld, 1);
  }

  function _addRulerLines(group, pts, color) {
    if (!pts.length) return;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pts), 3));
    const mat = new THREE.LineBasicMaterial({ color, depthTest: false, depthWrite: false, transparent: true, opacity: 0.96 });
    const lines = new THREE.LineSegments(geo, mat);
    lines.renderOrder = 999;
    group.add(lines);
  }

  function _pushCross(pts, p, r) {
    pts.push(p.x - r, p.y, p.z, p.x + r, p.y, p.z);
    pts.push(p.x, p.y - r, p.z, p.x, p.y + r, p.z);
    pts.push(p.x, p.y, p.z - r, p.x, p.y, p.z + r);
  }

  function rebuildScaleRuler() {
    if (!scene) return;
    if (!scaleBanana.rulerGroup) {
      scaleBanana.rulerGroup = new THREE.Group();
      scaleBanana.rulerGroup.name = "__scale_ruler__";
      scaleBanana.rulerGroup.visible = false;
      scene.add(scaleBanana.rulerGroup);
    }
    clearScaleRulerChildren();
    if (!scaleBanana.on || scaleBanana.kind !== "ruler") {
      scaleBanana.rulerGroup.visible = false;
      return;
    }
    const g = scaleBanana.rulerGroup;
    const a = scaleBanana.rulerA;
    const b = scaleBanana.rulerB;
    const refPt = a || scaleBanana.rulerHover;
    if (!refPt) {
      g.visible = false;
      return;
    }
    const camDist = camera ? Math.max(0.25, camera.position.distanceTo(refPt)) : 2.5;
    const u = Math.max(0.012, camDist * 0.014);

    if (!a) {
      const pts = [];
      _pushCross(pts, scaleBanana.rulerHover, u);
      _addRulerLines(g, pts, 0xf5b878);
      g.visible = true;
      return;
    }

    const end = b || a;
    const dir = new THREE.Vector3().subVectors(end, a);
    const len = dir.length();
    const amberPts = [];
    const whitePts = [];

    const pinMat = new THREE.MeshBasicMaterial({ color: 0xf5b878, depthTest: false, depthWrite: false });
    const pinGeo = new THREE.SphereGeometry(u * 0.42, 8, 6);
    const pinA = new THREE.Mesh(pinGeo, pinMat);
    pinA.position.copy(a);
    pinA.renderOrder = 1000;
    g.add(pinA);

    if (len > 1e-4) {
      const pinB = new THREE.Mesh(pinGeo.clone(), pinMat.clone());
      pinB.position.copy(end);
      pinB.renderOrder = 1000;
      g.add(pinB);

      const unit = dir.clone().divideScalar(len);
      // Crisp 3D ruler beam (always legible on Windows/ANGLE where WebGL lines are 1px)
      const beamR = Math.max(0.0025, u * 0.16);
      const beamGeo = new THREE.CylinderGeometry(beamR, beamR, len, 6, 1);
      const beamMat = new THREE.MeshBasicMaterial({ color: 0x6fe0c0, depthTest: false, depthWrite: false });
      const beam = new THREE.Mesh(beamGeo, beamMat);
      beam.position.addVectors(a, end).multiplyScalar(0.5);
      beam.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), unit);
      beam.renderOrder = 999;
      g.add(beam);

      const viewDir = camera ? new THREE.Vector3().subVectors(camera.position, a).normalize() : new THREE.Vector3(0, 0, 1);
      let perp = new THREE.Vector3().crossVectors(unit, viewDir);
      if (perp.lengthSq() < 1e-4) perp = new THREE.Vector3().crossVectors(unit, new THREE.Vector3(0, 1, 0));
      if (perp.lengthSq() < 1e-4) perp = new THREE.Vector3(1, 0, 0);
      perp.normalize();

      const tickLen = Math.min(Math.max(u * 1.15, len * 0.02), Math.max(u * 2.4, len * 0.14));
      // End-cap bars at A and B
      const cap = tickLen * 1.6;
      amberPts.push(
        a.x - perp.x * cap, a.y - perp.y * cap, a.z - perp.z * cap,
        a.x + perp.x * cap, a.y + perp.y * cap, a.z + perp.z * cap,
        end.x - perp.x * cap, end.y - perp.y * cap, end.z - perp.z * cap,
        end.x + perp.x * cap, end.y + perp.y * cap, end.z + perp.z * cap
      );
      // Graduated metric ticks along A -> B
      const step = len <= 0.5 ? 0.01 : len <= 3.0 ? 0.1 : len <= 15.0 ? 0.5 : 1.0;
      const maxTicks = Math.min(80, Math.floor(len / step));
      for (let i = 1; i <= maxTicks; i++) {
        const d = i * step;
        if (len - d < step * 0.15) break;
        const isMajor = i % 5 === 0;
        const tl = tickLen * (isMajor ? 1.25 : 0.65);
        const px = a.x + unit.x * d;
        const py = a.y + unit.y * d;
        const pz = a.z + unit.z * d;
        const dst = isMajor ? whitePts : amberPts;
        dst.push(
          px - perp.x * tl, py - perp.y * tl, pz - perp.z * tl,
          px + perp.x * tl, py + perp.y * tl, pz + perp.z * tl
        );
      }
      // Crisp 3D label sprite right on the ruler midpoint
      const labelTxt = len < 1 ? `${(len * 100).toFixed(1)} cm` : `${len.toFixed(2)} m`;
      const sp = _makeRulerLabelSprite(labelTxt);
      if (sp) {
        const mid = new THREE.Vector3().addVectors(a, end).multiplyScalar(0.5);
        mid.addScaledVector(perp, Math.max(u * 2.2, tickLen * 2.2));
        sp.position.copy(mid);
        g.add(sp);
        scaleBanana.rulerSprite = sp;
        syncRulerSpriteScale();
      }
    }
    _addRulerLines(g, amberPts, 0xf5b878);
    _addRulerLines(g, whitePts, 0xfff3e0);
    g.visible = true;
  }

  function updateScaleRulerHover(clientX, clientY, shiftKey = false) {
    if (!scaleBanana.on || scaleBanana.kind !== "ruler") return false;
    if (scaleBanana.rulerA && scaleBanana.pinned) return false;
    const pt = pickScaleSurfacePoint(clientX, clientY, scaleBanana.rulerA);
    if (!pt) return false;
    if (!scaleBanana.rulerA) {
      scaleBanana.rulerHover = pt;
    } else {
      scaleBanana.rulerB = shiftKey ? snapRulerAxis(scaleBanana.rulerA, pt) : pt;
    }
    rebuildScaleRuler();
    if (typeof LiteViewer.onScaleBananaChanged === "function") {
      LiteViewer.onScaleBananaChanged(getScaleBananaState());
    }
    return true;
  }

  function clickScaleRuler(clientX, clientY, shiftKey = false) {
    if (!scaleBanana.on || scaleBanana.kind !== "ruler") return false;
    const ref = scaleBanana.rulerA && !scaleBanana.pinned ? scaleBanana.rulerA : null;
    const pt = pickScaleSurfacePoint(clientX, clientY, ref);
    if (!pt) return false;
    if (!scaleBanana.rulerA || scaleBanana.pinned) {
      scaleBanana.rulerA = pt.clone();
      scaleBanana.rulerB = pt.clone();
      scaleBanana.rulerHover = null;
      scaleBanana.pinned = false;
    } else {
      scaleBanana.rulerB = shiftKey ? snapRulerAxis(scaleBanana.rulerA, pt) : pt.clone();
      scaleBanana.pinned = true;
    }
    rebuildScaleRuler();
    if (typeof LiteViewer.onScaleBananaChanged === "function") {
      LiteViewer.onScaleBananaChanged(getScaleBananaState());
    }
    return true;
  }

  function getScaleBananaState() {
    let ruler = null;
    if (scaleBanana.kind === "ruler") {
      const a = scaleBanana.rulerA;
      const b = scaleBanana.rulerB;
      if (a && b) {
        ruler = {
          hasA: true,
          hasB: true,
          dist: a.distanceTo(b),
          dx: Math.abs(b.x - a.x),
          dy: Math.abs(b.y - a.y),
          dz: Math.abs(b.z - a.z),
        };
      } else {
        ruler = { hasA: !!a, hasB: false, dist: 0, dx: 0, dy: 0, dz: 0 };
      }
    }
    return { on: !!scaleBanana.on, kind: scaleBanana.kind, pinned: !!scaleBanana.pinned, sizeM: scaleBanana.sizeM, ruler };
  }

  function setScaleBanana(on, opts = {}) {
    const next = !!on;
    scaleBanana.on = next;
    if (!next) {
      scaleBanana.pinned = false;
      scaleBanana.clickDown = null;
      scaleBanana.rulerA = null;
      scaleBanana.rulerB = null;
      scaleBanana.rulerHover = null;
      if (scaleBanana.group) scaleBanana.group.visible = false;
      rebuildScaleRuler();
    } else {
      const kind = opts && (opts.kind === "human" || opts.kind === "ruler") ? opts.kind : "banana";
      scaleBanana.kind = kind;
      if (kind === "ruler") {
        if (scaleBanana.group) scaleBanana.group.visible = false;
        scaleBanana.pinned = false;
        scaleBanana.rulerA = null;
        scaleBanana.rulerB = null;
        scaleBanana.rulerHover = null;
        rebuildScaleRuler();
      } else {
        scaleBanana.rulerA = null;
        scaleBanana.rulerB = null;
        scaleBanana.rulerHover = null;
        rebuildScaleRuler();
        const sizeM = opts && Number(opts.sizeM) > 0 ? Number(opts.sizeM) : kind === "human" ? 1.7 : 0.2;
        const prevOn = scaleBanana.group && scaleBanana.group.visible;
        scaleBanana.sizeM = sizeM;
        const g = ensureScaleBananaGroup(kind, sizeM, opts && opts.glbUrl ? opts.glbUrl : "");
        if (g) {
          if (!prevOn) placeScaleBananaDefault();
          g.visible = true;
        }
        if (!prevOn) scaleBanana.pinned = false;
      }
    }
    if (typeof LiteViewer.onScaleBananaChanged === "function") {
      LiteViewer.onScaleBananaChanged(getScaleBananaState());
    }
    return getScaleBananaState();
  }

