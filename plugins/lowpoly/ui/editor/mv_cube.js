/* ==== MULTIVIEW-CUBE: interactive 3D cube for both Live Paint/Refine and Multiview Compare ====
 * Maps the six canonical paint views (Front, Right, Back, Left, Top, Under) onto a CSS 3D cube.
 * - MvPreviewCube: dual synced Before/After cubes (or single cube) inside #multiview-preview-overlay.
 * - MvLiveCube: live denoising cube inside #tpose-live-overlay during MV-Paint (1x6 vertical strip)
 *   and Refine (per-view updates with automatic turn to the active face). */
const MvCubeFactory = (() => {
  // Canonical face order matches engine camera_elevs / camera_azims:
  //   0 Front (0,0), 1 Right (0,90), 2 Back (0,180), 3 Left (0,270), 4 Top (90,0), 5 Under (-90,180)
  // Under is rendered by the engine with azim=180 (back at top, -X at right), so its media is
  // rotated 180deg to match the four side faces seamlessly.
  const FACES = [
    { key: "0,0",     id: "front", label: "Front", yaw: 0,    pitch: 0,   normal: [0, 0, 1] },
    { key: "0,90",    id: "right", label: "Right", yaw: -90,  pitch: 0,   normal: [1, 0, 0] },
    { key: "0,180",   id: "back",  label: "Back",  yaw: 180,  pitch: 0,   normal: [0, 0, -1] },
    { key: "0,270",   id: "left",  label: "Left",  yaw: 90,   pitch: 0,   normal: [-1, 0, 0] },
    { key: "90,0",    id: "top",   label: "Top",   yaw: 0,    pitch: -90, normal: [0, -1, 0] },
    { key: "-90,180", id: "under", label: "Under", yaw: 0,    pitch: 90,  normal: [0, 1, 0] },
  ];

  const MIN_ZOOM = 0.65;
  const MAX_ZOOM = 2.4;
  const DEG = Math.PI / 180;

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function wrapDeg(d) {
    const a = ((d + 180) % 360 + 360) % 360 - 180;
    return a === -180 ? 180 : a;
  }

  function camKey(elev, azim) {
    const el = Math.round(Number(elev) || 0);
    const az = ((Math.round((Number(azim) || 0) / 30) * 30) % 360 + 360) % 360;
    if (el >= 90) return "90,0";
    if (el <= -90) return "-90,180";
    return `${el},${az}`;
  }

  // Resolve the view index (into uiState.painted / refined / normals) for each of the 6 cube faces.
  function resolveBaseFaceIndices(paintedCameras, totalCount) {
    const byKey = new Map();
    if (Array.isArray(paintedCameras) && paintedCameras.length) {
      paintedCameras.forEach((cam, idx) => {
        if (!Array.isArray(cam) || cam.length < 2) return;
        const k = camKey(cam[0], cam[1]);
        if (!byKey.has(k)) byKey.set(k, idx);
      });
    }
    return FACES.map((f, fi) => {
      if (byKey.has(f.key)) return byKey.get(f.key);
      return fi < totalCount ? fi : -1;
    });
  }

  function heroPoseForFace(faceIdx) {
    const f = FACES[clamp(faceIdx | 0, 0, 5)];
    if (faceIdx === 4) return { yaw: -22, pitch: -62 }; // Top dominant + Front & Right peeking
    if (faceIdx === 5) return { yaw: -22, pitch: 62 };  // Under dominant + Front & Right peeking
    return { yaw: f.yaw - 24, pitch: -18 };             // Side face dominant + adjacent side & Top
  }

  function create() {
    const hosts = []; // { host, stage, cube, faces: [{ el, img, slice, shade, tag }], zoomPill }
    const st = {
      yaw: -24,
      pitch: -18,
      zoom: 1,
      vyaw: 0,
      vpitch: 0,
      target: null, // { yaw, pitch, zoom }
      autoSpin: false,
      autoSpinSpeed: -18, // deg/sec around Y when gently spinning live
      lastUserInteract: 0,
      dragging: false,
      dragMoved: false,
      downX: 0,
      downY: 0,
      lastX: 0,
      lastY: 0,
      lastT: 0,
      downFace: -1,
      frontFace: 0,
      refiningFace: -1,
      faceViewIndices: [0, 1, 2, 3, 4, 5],
      stripSeq: 0,
      raf: 0,
      lastFrameT: 0,
      ro: null,
      onFrontFaceChange: null,
      onFaceClick: null,
    };

    function buildHost(hostEl) {
      if (!hostEl) return null;
      hostEl.innerHTML = "";
      const stage = document.createElement("div");
      stage.className = "mv-cube-stage";
      const cube = document.createElement("div");
      cube.className = "mv-cube";
      const faceNodes = FACES.map((f, fi) => {
        const el = document.createElement("div");
        el.className = `mv-cube-face mv-cube-face-${f.id} is-empty`;
        el.dataset.face = String(fi);
        const img = document.createElement("img");
        img.alt = `${f.label} view`;
        img.draggable = false;
        img.hidden = true;
        const slice = document.createElement("div");
        slice.className = "mv-cube-slice";
        slice.hidden = true;
        // A refine crop, placed at its spot over the whole view underneath.
        const live = document.createElement("img");
        live.className = "mv-cube-live";
        live.alt = "";
        live.draggable = false;
        live.hidden = true;
        const shade = document.createElement("div");
        shade.className = "mv-cube-shade";
        const tag = document.createElement("span");
        tag.className = "mv-cube-tag";
        tag.textContent = f.label;
        el.append(img, slice, live, shade, tag);
        cube.appendChild(el);
        return { el, img, slice, live, shade, tag };
      });
      stage.appendChild(cube);

      const zoomPill = document.createElement("span");
      zoomPill.className = "inline-zoom-pill mv-cube-zoom-pill";
      zoomPill.title = "Click to reset cube view";
      zoomPill.hidden = true;
      zoomPill.addEventListener("pointerdown", (e) => e.stopPropagation());
      zoomPill.addEventListener("dblclick", (e) => e.stopPropagation());
      zoomPill.addEventListener("click", (e) => {
        e.stopPropagation();
        reset(st.frontFace);
      });

      hostEl.append(stage, zoomPill);
      bindHostEvents(hostEl, stage);
      return { host: hostEl, stage, cube, faces: faceNodes, zoomPill };
    }

    function bindHostEvents(hostEl, stage) {
      stage.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        st.dragging = true;
        st.dragMoved = false;
        st.target = null;
        st.autoSpin = false;
        st.lastUserInteract = performance.now();
        st.vyaw = 0;
        st.vpitch = 0;
        st.downX = st.lastX = e.clientX;
        st.downY = st.lastY = e.clientY;
        st.lastT = performance.now();
        const faceEl = e.target.closest?.(".mv-cube-face");
        st.downFace = faceEl ? Number(faceEl.dataset.face) : -1;
        stage.classList.add("dragging");
        try { stage.setPointerCapture(e.pointerId); } catch (_) {}
      });

      stage.addEventListener("pointermove", (e) => {
        if (!st.dragging) return;
        const now = performance.now();
        st.lastUserInteract = now;
        const dx = e.clientX - st.lastX;
        const dy = e.clientY - st.lastY;
        if (!st.dragMoved && Math.hypot(e.clientX - st.downX, e.clientY - st.downY) > 4) {
          st.dragMoved = true;
        }
        const sens = 0.42 / Math.sqrt(Math.max(0.5, st.zoom));
        const dYaw = dx * sens;
        const dPitch = -dy * sens;
        st.yaw += dYaw;
        st.pitch = clamp(st.pitch + dPitch, -90, 90);
        const dt = Math.max(4, now - st.lastT);
        const norm = 16 / dt;
        st.vyaw = st.vyaw * 0.45 + dYaw * norm * 0.55;
        st.vpitch = st.vpitch * 0.45 + dPitch * norm * 0.55;
        st.lastX = e.clientX;
        st.lastY = e.clientY;
        st.lastT = now;
        renderNow();
      });

      const endDrag = (e) => {
        if (!st.dragging) return;
        st.dragging = false;
        st.lastUserInteract = performance.now();
        stage.classList.remove("dragging");
        try {
          if (stage.hasPointerCapture(e.pointerId)) stage.releasePointerCapture(e.pointerId);
        } catch (_) {}
        const stale = performance.now() - st.lastT > 70;
        if (!st.dragMoved) {
          if (st.downFace >= 0 && st.downFace < FACES.length) {
            focusFace(st.downFace, { tilted: false });
            if (typeof st.onFaceClick === "function") {
              st.onFaceClick(st.downFace, st.faceViewIndices[st.downFace]);
            }
          }
        } else if (!stale && (Math.abs(st.vyaw) > 0.08 || Math.abs(st.vpitch) > 0.08)) {
          st.vyaw = clamp(st.vyaw, -12, 12);
          st.vpitch = clamp(st.vpitch, -10, 10);
          ensureLoop();
        } else {
          st.vyaw = 0;
          st.vpitch = 0;
        }
        st.downFace = -1;
      };
      stage.addEventListener("pointerup", endDrag);
      stage.addEventListener("pointercancel", endDrag);

      hostEl.addEventListener("wheel", (e) => {
        e.preventDefault();
        st.lastUserInteract = performance.now();
        const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
        const next = clamp(st.zoom * factor, MIN_ZOOM, MAX_ZOOM);
        st.zoom = Math.abs(next - 1) < 0.03 ? 1 : next;
        if (st.target) st.target.zoom = st.zoom;
        renderNow();
      }, { passive: false });

      stage.addEventListener("dblclick", (e) => {
        e.preventDefault();
        reset(st.frontFace);
      });
    }

    function renderNow() {
      const ry = st.yaw * DEG;
      const rx = st.pitch * DEG;
      const cy = Math.cos(ry), sy = Math.sin(ry);
      const cx = Math.cos(rx), sx = Math.sin(rx);

      let bestFace = st.frontFace;
      let bestZ = -Infinity;
      const shades = new Array(FACES.length);

      for (let i = 0; i < FACES.length; i++) {
        const [nx, ny, nz] = FACES[i].normal;
        // Matches CSS transform order: rotateX(pitch) rotateY(yaw)
        const z1 = -nx * sy + nz * cy;
        const z2 = ny * sx + z1 * cx;
        if (z2 > bestZ) {
          bestZ = z2;
          bestFace = i;
        }
        shades[i] = z2 > 0 ? clamp((1 - z2) * 0.44, 0, 0.44) : 0.44;
      }

      const xform = `scale3d(${st.zoom.toFixed(4)}, ${st.zoom.toFixed(4)}, ${st.zoom.toFixed(4)}) rotateX(${st.pitch.toFixed(2)}deg) rotateY(${st.yaw.toFixed(2)}deg)`;
      const zoomPct = Math.round(st.zoom * 100);
      const showZoom = zoomPct !== 100;

      for (const h of hosts) {
        if (h.host.hidden) continue;
        h.cube.style.transform = xform;
        for (let i = 0; i < FACES.length; i++) {
          h.faces[i].shade.style.opacity = shades[i].toFixed(3);
          h.faces[i].el.classList.toggle("is-front", i === bestFace);
          h.faces[i].el.classList.toggle("is-refining", i === st.refiningFace);
        }
        h.zoomPill.hidden = !showZoom;
        if (showZoom) h.zoomPill.textContent = `${zoomPct}%`;
      }

      if (bestFace !== st.frontFace) {
        st.frontFace = bestFace;
        if (typeof st.onFrontFaceChange === "function") {
          st.onFrontFaceChange(bestFace, st.faceViewIndices[bestFace]);
        }
      }
    }

    function stepFrame(now) {
      st.raf = 0;
      const dt = st.lastFrameT ? Math.min(48, Math.max(4, now - st.lastFrameT)) : 16;
      st.lastFrameT = now;
      let keepGoing = false;

      if (st.target) {
        const k = 1 - Math.pow(0.0014, dt / 1000);
        const dy = st.target.yaw - st.yaw;
        const dp = st.target.pitch - st.pitch;
        const dz = st.target.zoom - st.zoom;
        if (Math.abs(dy) < 0.08 && Math.abs(dp) < 0.08 && Math.abs(dz) < 0.003) {
          st.yaw = st.target.yaw;
          st.pitch = st.target.pitch;
          st.zoom = st.target.zoom;
          st.target = null;
        } else {
          st.yaw += dy * k;
          st.pitch += dp * k;
          st.zoom += dz * k;
          keepGoing = true;
        }
      } else if (!st.dragging && (Math.abs(st.vyaw) > 0.02 || Math.abs(st.vpitch) > 0.02)) {
        const steps = dt / 16;
        st.yaw += st.vyaw * steps;
        st.pitch = clamp(st.pitch + st.vpitch * steps, -90, 90);
        const decay = Math.pow(0.89, steps);
        st.vyaw *= decay;
        st.vpitch *= decay;
        if (Math.abs(st.pitch) >= 90) st.vpitch = 0;
        if (Math.abs(st.vyaw) > 0.02 || Math.abs(st.vpitch) > 0.02) {
          keepGoing = true;
        } else {
          st.vyaw = 0;
          st.vpitch = 0;
        }
      } else if (!st.dragging && st.autoSpin) {
        st.yaw += st.autoSpinSpeed * (dt / 1000);
        keepGoing = true;
      }

      renderNow();
      if (keepGoing) {
        st.raf = requestAnimationFrame(stepFrame);
      } else {
        st.lastFrameT = 0;
      }
    }

    function ensureLoop() {
      if (st.raf) return;
      st.lastFrameT = 0;
      st.raf = requestAnimationFrame(stepFrame);
    }

    function syncLayout() {
      let minSide = Infinity;
      const visible = [];
      for (const h of hosts) {
        if (h.host.hidden) continue;
        const r = h.host.getBoundingClientRect();
        if (r.width > 10 && r.height > 10) {
          visible.push(h);
          minSide = Math.min(minSide, r.width, r.height);
        }
      }
      if (!visible.length || !Number.isFinite(minSide)) return;
      const cubePx = Math.round(clamp(minSide * 0.56, 140, 380));
      for (const h of visible) {
        h.stage.style.setProperty("--cube-size", `${cubePx}px`);
      }
      renderNow();
    }

    function init(...args) {
      if (hosts.length) return;
      let opts = {};
      let els = args;
      if (args.length && args[args.length - 1] && !(args[args.length - 1] instanceof Element)) {
        opts = args[args.length - 1] || {};
        els = args.slice(0, -1);
      }
      st.onFrontFaceChange = opts.onFrontFaceChange || null;
      st.onFaceClick = opts.onFaceClick || null;
      for (const el of els) {
        const h = buildHost(el);
        if (h) hosts.push(h);
      }
      if (typeof ResizeObserver !== "undefined") {
        st.ro = new ResizeObserver(() => syncLayout());
        for (const h of hosts) st.ro.observe(h.host);
      }
      window.addEventListener("resize", syncLayout);
    }

    function hideLive(f) {
      f.live.hidden = true;
      f.live.removeAttribute("src");
    }

    // frame = [x, y, side] as fractions of the view; the crop may reach past the edges.
    function setHostFaceCrop(h, fi, dataUrl, frame) {
      if (!h || fi < 0 || fi >= FACES.length) return;
      const f = h.faces[fi];
      placeInFace(f.live, fi, frame);
      if (f.live.getAttribute("src") !== dataUrl) f.live.src = dataUrl;
      f.live.hidden = false;
      f.el.classList.remove("is-empty");
    }

    function setHostFaceImg(h, fi, dataUrl) {
      if (!h || fi < 0 || fi >= FACES.length) return;
      const f = h.faces[fi];
      hideLive(f);
      f.slice.hidden = true;
      f.slice.style.backgroundImage = "";
      f.el.style.backgroundColor = "";
      if (dataUrl) {
        if (f.img.getAttribute("src") !== dataUrl) f.img.src = dataUrl;
        f.img.hidden = false;
        f.el.classList.remove("is-empty");
      } else {
        f.img.removeAttribute("src");
        f.img.hidden = true;
        f.el.classList.add("is-empty");
      }
    }

    function populateHost(h, b64List) {
      if (!h) return;
      for (let i = 0; i < FACES.length; i++) {
        const raw = b64List && b64List[i];
        const url = raw ? (/^(?:data|blob):/.test(raw) ? raw : `data:image/png;base64,${raw}`) : null;
        setHostFaceImg(h, i, url);
      }
    }

    function setFaces(beforeB64List, afterB64List, faceViewIndices) {
      st.faceViewIndices = Array.isArray(faceViewIndices) && faceViewIndices.length === 6
        ? faceViewIndices.slice()
        : [0, 1, 2, 3, 4, 5];
      if (hosts.length >= 2) {
        populateHost(hosts[0], beforeB64List);
        populateHost(hosts[1], afterB64List);
      } else if (hosts.length === 1) {
        populateHost(hosts[0], beforeB64List || afterB64List);
      }
    }

    // Update a single face (0..5) with a data URL without disturbing the other 5 faces. With a
    // frame ([x, y, side] fractions), the picture is a crop of the view: it goes over what the face
    // already shows, at that spot, instead of filling the face.
    function setFace(faceIdx, dataUrl, frame = null) {
      const fi = clamp(faceIdx | 0, 0, 5);
      const isCrop = isFrame(frame);
      for (const h of hosts) {
        if (isCrop && dataUrl) setHostFaceCrop(h, fi, dataUrl, frame);
        else setHostFaceImg(h, fi, dataUrl);
      }
    }

    // The cube face (0..5) showing a given view index, or -1 (e.g. an extra camera view).
    function faceForView(viewIdx) {
      return st.faceViewIndices.indexOf(viewIdx);
    }

    // Place el over the part of face fi given by frame ([x, y, side] fractions of the view).
    function placeInFace(el, fi, frame) {
      let [x, y, side] = frame.map(Number);
      if (FACES[fi].id === "under") {
        // the under face is shown turned 180deg, so its frame is mirrored about the centre
        x = 1 - x - side;
        y = 1 - y - side;
      }
      el.style.position = "absolute";
      el.style.left = `${(x * 100).toFixed(3)}%`;
      el.style.top = `${(y * 100).toFixed(3)}%`;
      el.style.width = `${(side * 100).toFixed(3)}%`;
      el.style.height = `${(side * 100).toFixed(3)}%`;
    }

    function isFrame(frame) {
      return Array.isArray(frame) && frame.length === 3 && frame.every((v) => Number.isFinite(Number(v)));
    }

    // Background color of each view in a strip: the median of a thin band along the view's edges, the
    // same fill the engine uses when it puts a zoomed view back into the full frame.
    function stripViewBackgrounds(dataUrl, horizontal) {
      return new Promise((resolve) => {
        const im = new Image();
        im.onload = () => {
          const w = im.naturalWidth;
          const h = im.naturalHeight;
          const vw = horizontal ? Math.floor(w / 6) : w;
          const vh = horizontal ? h : Math.floor(h / 6);
          if (!vw || !vh) return resolve(null);
          const cv = document.createElement("canvas");
          cv.width = w;
          cv.height = h;
          const ctx = cv.getContext("2d", { willReadFrequently: true });
          ctx.drawImage(im, 0, 0);
          const px = ctx.getImageData(0, 0, w, h).data;
          const band = Math.max(2, Math.round(Math.min(vw, vh) * 0.025));
          const median = (a) => {
            a.sort((x, y) => x - y);
            return a[a.length >> 1];
          };
          const out = [];
          for (let v = 0; v < 6; v++) {
            const ox = horizontal ? v * vw : 0;
            const oy = horizontal ? 0 : v * vh;
            const ch = [[], [], []];
            for (let y = 0; y < vh; y++) {
              const edgeRow = y < band || y >= vh - band;
              for (let x = 0; x < vw; x++) {
                if (!edgeRow && x >= band && x < vw - band) continue;
                const k = ((oy + y) * w + ox + x) * 4;
                ch[0].push(px[k]);
                ch[1].push(px[k + 1]);
                ch[2].push(px[k + 2]);
              }
            }
            out.push(`rgb(${median(ch[0])}, ${median(ch[1])}, ${median(ch[2])})`);
          }
          resolve(out);
        };
        im.onerror = () => resolve(null);
        im.src = dataUrl;
      });
    }

    // Slice a 1x6 vertical (or 6x1 horizontal) stacked live diffusion strip directly across all 6 faces.
    // With a frame, each view is a zoomed crop and is drawn at that spot of its face, with the view's own
    // background filling the rest of the face.
    function setStrip(dataUrl, horizontal = false, frame = null) {
      const framed = isFrame(frame);
      const token = ++st.stripSeq;
      if (framed) {
        stripViewBackgrounds(dataUrl, horizontal).then((cols) => {
          if (!cols || token !== st.stripSeq) return;
          for (const h of hosts) {
            for (let i = 0; i < FACES.length; i++) {
              if (!h.faces[i].slice.hidden) h.faces[i].el.style.backgroundColor = cols[i];
            }
          }
        });
      }
      for (const h of hosts) {
        for (let i = 0; i < FACES.length; i++) {
          const f = h.faces[i];
          hideLive(f);
          f.img.hidden = true;
          f.img.removeAttribute("src");
          if (framed) {
            placeInFace(f.slice, i, frame);
          } else {
            f.slice.removeAttribute("style");
            f.el.style.backgroundColor = "";
          }
          f.slice.hidden = false;
          f.slice.style.backgroundImage = `url("${dataUrl}")`;
          if (horizontal) {
            f.slice.style.backgroundSize = "600% 100%";
            f.slice.style.backgroundPosition = `${i * 20}% 0%`;
          } else {
            f.slice.style.backgroundSize = "100% 600%";
            f.slice.style.backgroundPosition = `0% ${i * 20}%`;
          }
          f.el.classList.remove("is-empty");
        }
      }
    }

    function clearFaces() {
      for (const h of hosts) {
        for (let i = 0; i < FACES.length; i++) setHostFaceImg(h, i, null);
      }
    }

    function setRefiningFace(faceIdx) {
      st.refiningFace = faceIdx >= 0 && faceIdx < FACES.length ? faceIdx : -1;
      renderNow();
    }

    function setAutoSpin(on, speed = -18) {
      st.autoSpin = !!on;
      st.autoSpinSpeed = speed;
      if (st.autoSpin) ensureLoop();
    }

    function userInteractedRecently(ms = 3200) {
      return st.dragging || (st.lastUserInteract > 0 && performance.now() - st.lastUserInteract < ms);
    }

    function clearUserInteract() {
      st.lastUserInteract = 0;
    }

    function focusFace(faceIdx, opts = {}) {
      const fi = clamp(faceIdx | 0, 0, 5);
      const pose = opts.tilted ? heroPoseForFace(fi) : { yaw: FACES[fi].yaw, pitch: FACES[fi].pitch };
      const nextZoom = opts.resetZoom ? 1 : st.zoom;
      st.vyaw = 0;
      st.vpitch = 0;
      if (opts.stopSpin !== false) st.autoSpin = false;
      if (opts.instant) {
        st.target = null;
        st.yaw = pose.yaw;
        st.pitch = pose.pitch;
        st.zoom = nextZoom;
        renderNow();
        return;
      }
      const targetYaw = st.yaw + wrapDeg(pose.yaw - st.yaw);
      st.target = { yaw: targetYaw, pitch: pose.pitch, zoom: nextZoom };
      ensureLoop();
    }

    function introToFace(faceIdx) {
      const fi = clamp(faceIdx | 0, 0, 5);
      const hero = heroPoseForFace(fi);
      st.vyaw = 0;
      st.vpitch = 0;
      st.zoom = 1;
      st.yaw = hero.yaw - 18;
      st.pitch = clamp(hero.pitch + 6, -85, 85);
      st.target = { yaw: hero.yaw, pitch: hero.pitch, zoom: 1 };
      renderNow();
      ensureLoop();
    }

    function nudge(dYaw, dPitch) {
      const baseYaw = st.target ? st.target.yaw : st.yaw;
      const basePitch = st.target ? st.target.pitch : st.pitch;
      st.vyaw = 0;
      st.vpitch = 0;
      st.autoSpin = false;
      st.target = {
        yaw: baseYaw + dYaw,
        pitch: clamp(basePitch + dPitch, -90, 90),
        zoom: st.zoom,
      };
      ensureLoop();
    }

    function reset(faceIdx = 0) {
      focusFace(faceIdx, { tilted: true, resetZoom: true });
    }

    function stop() {
      if (st.raf) {
        cancelAnimationFrame(st.raf);
        st.raf = 0;
      }
      st.dragging = false;
      st.autoSpin = false;
      st.target = null;
      st.vyaw = 0;
      st.vpitch = 0;
      st.refiningFace = -1;
      for (const h of hosts) h.stage.classList.remove("dragging");
    }

    function getActiveFace() {
      return st.frontFace;
    }

    return {
      FACES,
      init,
      resolveBaseFaceIndices,
      setFaces,
      setFace,
      faceForView,
      setStrip,
      clearFaces,
      setRefiningFace,
      setAutoSpin,
      userInteractedRecently,
      clearUserInteract,
      focusFace,
      introToFace,
      nudge,
      reset,
      syncLayout,
      stop,
      getActiveFace,
    };
  }

  return { FACES, resolveBaseFaceIndices, create };
})();

const MvPreviewCube = MvCubeFactory.create();
const MvLiveCube = MvCubeFactory.create();
