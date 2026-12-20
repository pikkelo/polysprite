// Polysprite look (Sprite Workshop): art-pixel snapping for crisp nine-slice
// frames at 125 % / 150 % Windows scaling, viewport backdrop presets, job start/finish feedback,
// the "Boxed!" celebration and the first-run / guide extras. Loaded after app.js; it only listens
// to DOM state and two events app.js dispatches ("ps:busy", "ps:exported"), so it never blocks the app.
(function () {
  "use strict";
  const root = document.documentElement;
  const KEYS = {
    backdrop: "polysprite.backdrop",
    celebrate: "polysprite.celebrate",
    sideW2d: "polysprite.sideW.2d",
    sideW3d: "polysprite.sideW.3d",
    outfitW: "polysprite.outfitWidth",
    drawerW: "polysprite.drawerWidth",
  };
  const store = {
    get(k) {
      try {
        return localStorage.getItem(k);
      } catch (_) {
        return null;
      }
    },
    set(k, v) {
      try {
        localStorage.setItem(k, v);
      } catch (_) {}
    },
  };
  const reducedMotion = () => window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (id) => document.getElementById(id);

  // ---- 2. Tile preload + backdrop
  const STATE_TILES = ["btn-hover", "btn-pressed", "btn-focus", "btn-selected", "btn-disabled", "btn-primary-hover",
    "btn-danger-hover", "tab-hover", "inset-focus", "inset-selected", "panel-working", "panel-working-2", "panel-done",
    "thumb-hover", "check-on", "toast-error"];
  function preloadTiles() {
    STATE_TILES.forEach((n) => {
      const img = new Image();
      img.src = `/static/vendor/ui/sprite-workshop/${n}.png`;
    });
  }

  function refreshViewerLook() {
    window.dispatchEvent(new Event("resize"));
  }

  function syncLookControls() {
    const backdrop = root.dataset.backdrop;
    const custom = backdrop.startsWith("#");
    document.querySelectorAll("button[data-backdrop]").forEach((b) => b.classList.toggle("active", b.dataset.backdrop === backdrop));
    $("settings-backdrop-custom").classList.toggle("active", custom);
    const color = $("settings-backdrop-color");
    color.hidden = !custom;
    if (custom) color.value = backdrop;
    const c = $("opt-celebrate");
    if (c) c.checked = store.get(KEYS.celebrate) !== "0";
  }

  function setBackdrop(value) {
    window.psBackdrop.show(value);
    store.set(KEYS.backdrop, root.dataset.backdrop);
    syncLookControls();
    refreshViewerLook();
  }

  window.PolyspriteTheme = { setBackdrop, snapArtPixel, attachResizers, showBoxed: (info) => showBoxed(info || {}) };

  // ---- 3. Job start / finish feedback
  let job = null; // { card, kind, failed }
  let lastJob = { kind: null, endedAt: 0, failed: false };

  document.addEventListener("ps:busy", (e) => {
    const d = e.detail || {};
    if (d.on) {
      if (d.wasBusy && job) return;
      const a = document.activeElement;
      const card = d.kind === "project_load" ? null : (a && a.closest && a.closest(".stage-card")) || null;
      job = { card, kind: d.kind, failed: false };
      if (card) card.classList.add("ps-working");
    } else if (job) {
      const { card, kind, failed } = job;
      lastJob = { kind, endedAt: Date.now(), failed };
      job = null;
      if (card) {
        card.classList.remove("ps-working");
        if (!failed) flashClass(card, "ps-just-done", 1400);
      }
    }
  });

  function flashClass(el, cls, ms) {
    el.classList.remove(cls);
    void el.offsetWidth; // restart the animation
    el.classList.add(cls);
    setTimeout(() => el.classList.remove(cls), ms);
  }

  // A job's error toast: shake the card that ran it
  function watchToasts() {
    const mo = new MutationObserver((muts) => {
      muts.forEach((m) =>
        m.addedNodes.forEach((n) => {
          if (!(n instanceof HTMLElement) || !n.classList.contains("toast") || !n.classList.contains("error")) return;
          if (job) {
            job.failed = true;
            if (job.card) flashClass(job.card, "ps-shake", 300);
          } else if (Date.now() - lastJob.endedAt < 1500) {
            lastJob.failed = true;
          }
        })
      );
    });
    const attach = () => {
      const stack = $("toast-stack");
      if (stack) mo.observe(stack, { childList: true });
      return !!stack;
    };
    if (!attach()) {
      const bodyMo = new MutationObserver(() => {
        if (attach()) bodyMo.disconnect();
      });
      bodyMo.observe(document.body, { childList: true });
    }
  }

  // BOXED-ON-EXPORT: the celebration comes with the export (not when the rig finishes), with the file + folder
  document.addEventListener("ps:exported", (e) => showBoxed((e && e.detail) || {}));

  // ---- 4. Boxed! card + palette confetti
  let boxedEl = null;
  function closeBoxed() {
    if (boxedEl) boxedEl.remove();
    boxedEl = null;
    document.removeEventListener("keydown", onBoxedKey, true);
  }
  function onBoxedKey(e) {
    if (e.key === "Escape" && boxedEl) {
      e.preventDefault();
      e.stopPropagation();
      closeBoxed();
    }
  }

  function statusText(key) {
    const el = $(`step-status-${key}`);
    if (!el || !el.classList.contains("done")) return "";
    return el.textContent.replace(/^\s*✓\s*Done\s*·?\s*/, "").trim();
  }

  function button(label, cls, onClick) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = cls;
    b.textContent = label;
    b.onclick = onClick;
    return b;
  }

  function showBoxed(info = {}) {
    if (store.get(KEYS.celebrate) === "0") return;
    closeBoxed();
    const name = (info.name || (typeof uiState !== "undefined" && uiState.project && uiState.project.name) || "Your asset").trim();
    const card = document.createElement("div");
    card.className = "boxed-card";
    card.setAttribute("role", "dialog");
    card.setAttribute("aria-label", "Export finished");
    const head = document.createElement("div");
    head.className = "boxed-head";
    const mark = document.createElement("div");
    mark.className = "boxed-mark";
    const titles = document.createElement("div");
    const t = document.createElement("div");
    t.className = "boxed-title";
    t.textContent = "Boxed!";
    const sub = document.createElement("div");
    sub.className = "boxed-sub";
    sub.textContent = `${name} is packed and on its way`;
    titles.append(t, sub);
    head.append(mark, titles);
    const stats = document.createElement("div");
    stats.className = "boxed-stats";
    const lines = [statusText("mesh"), statusText("texture"), statusText("rig")].filter(Boolean);
    stats.textContent = lines.length ? lines.join("\n") : "Mesh, texture and rig are done.";
    stats.style.whiteSpace = "pre-line";
    // POLISH-B (B33): name the exported file and where it went
    let fileLine = null;
    if (info.file) {
      fileLine = document.createElement("div");
      fileLine.className = "boxed-file";
      fileLine.textContent = `Saved ${info.file} in ${info.folder || "the exports folder"}`;
      fileLine.title = info.path || "";
    }
    const actions = document.createElement("div");
    actions.className = "boxed-actions";
    if (info.file && typeof window.openAppFolder === "function") {
      actions.appendChild(button("Show in Folder", "small primary", () => window.openAppFolder("exports", info.file))); // POLISH-B (B33)
    }
    actions.appendChild(button("Close", "small", closeBoxed));
    const opt = document.createElement("label");
    opt.className = "boxed-optout";
    opt.title = "Turn this back on in ? Guide";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.onchange = () => {
      store.set(KEYS.celebrate, cb.checked ? "0" : "1");
      syncLookControls();
    };
    opt.append(cb, document.createTextNode("Don't celebrate"));
    actions.appendChild(opt);
    card.append(head, stats, ...(fileLine ? [fileLine] : []), actions);
    document.body.appendChild(card);
    boxedEl = card;
    document.addEventListener("keydown", onBoxedKey, true);
    setTimeout(() => {
      if (boxedEl === card && !card.matches(":hover") && !card.contains(document.activeElement)) closeBoxed();
    }, 12000);
    if (!reducedMotion()) confetti();
  }

  function confetti() {
    const cs = getComputedStyle(root);
    const pal = ["--ps-accent", "--ps-sel", "--ps-ok", "--ps-warn", "--ps-busy", "--ps-paper"]
      .map((v) => cs.getPropertyValue(v).trim())
      .filter(Boolean);
    const stage = $("studio-stage");
    const area = stage && stage.offsetParent ? stage.getBoundingClientRect() : { left: 0, top: 0, width: innerWidth, height: innerHeight };
    const cv = document.createElement("canvas");
    cv.className = "ps-confetti";
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(innerWidth * dpr);
    cv.height = Math.round(innerHeight * dpr);
    document.body.appendChild(cv);
    const g = cv.getContext("2d");
    const px = Math.max(1, Math.round(2 * dpr)); // one art pixel in device px
    const pieces = [];
    const n = 110;
    for (let i = 0; i < n; i++) {
      pieces.push({
        x: (area.left + Math.random() * area.width) * dpr,
        y: (area.top - Math.random() * area.height * 0.4) * dpr,
        vx: (Math.random() - 0.5) * 3 * px,
        vy: (1 + Math.random() * 2.5) * px,
        s: (Math.random() < 0.6 ? 2 : 3) * px,
        c: pal[i % pal.length],
      });
    }
    const t0 = performance.now();
    let lastStep = -1;
    const frame = (now) => {
      const t = now - t0;
      const step = Math.floor(t / 33); // ~30 fps, whole art-pixel moves
      if (step !== lastStep) {
        lastStep = step;
        g.clearRect(0, 0, cv.width, cv.height);
        const keep = t < 1100 ? 1 : Math.max(0, 1 - (t - 1100) / 500);
        pieces.forEach((p, i) => {
          p.vy += 0.35 * px;
          p.x += p.vx;
          p.y += p.vy;
          if (i / n > keep) return;
          g.fillStyle = p.c;
          g.fillRect(Math.round(p.x / px) * px, Math.round(p.y / px) * px, p.s, p.s);
        });
      }
      if (t < 1600) requestAnimationFrame(frame);
      else cv.remove();
    };
    requestAnimationFrame(frame);
  }

  // ---- 5. Guide + first run + look controls
  // ---- 6. Resizable left sidebar (drag border sash; double-click resets to default)
  function clampSideW(px) {
    const maxW = Math.max(300, Math.min(640, Math.floor(window.innerWidth * 0.52)));
    return Math.round(Math.max(260, Math.min(maxW, px)));
  }

  function clampSidebarW(_isSplit, px) {
    return clampSideW(px);
  }

  function applySideW(isSplit, px) {
    const prop = isSplit ? "--ps-side-w-split" : "--ps-side-w";
    if (px == null) {
      root.style.removeProperty(prop);
      return;
    }
    root.style.setProperty(prop, `${clampSideW(px)}px`);
  }

  function bindPanelResizer(sash, key, getWidth, applyWidth, clampWidth, direction = 1) {
    sash.tabIndex = 0;
    const reset = () => {
      store.set(key, "");
      applyWidth(null);
      window.dispatchEvent(new Event("resize"));
    };
    sash.addEventListener("dblclick", reset);
    sash.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home"].includes(event.key)) return;
      event.preventDefault();
      event.stopPropagation();
      if (event.key === "Home") return reset();
      const width = clampWidth(getWidth() + direction * (event.key === "ArrowLeft" ? -10 : 10));
      applyWidth(width);
      store.set(key, String(width));
      window.dispatchEvent(new Event("resize"));
    });
    sash.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      const startX = event.clientX, startWidth = getWidth();
      let width = startWidth;
      sash.classList.add("dragging");
      document.body.classList.add("is-resizing-sidebar");
      try { sash.setPointerCapture(event.pointerId); } catch (_) {}
      const move = (e) => {
        width = clampWidth(startWidth + direction * (e.clientX - startX));
        applyWidth(width);
      };
      const end = () => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", end);
        window.removeEventListener("pointercancel", end);
        sash.classList.remove("dragging");
        document.body.classList.remove("is-resizing-sidebar");
        store.set(key, String(Math.round(width)));
        window.dispatchEvent(new Event("resize"));
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", end);
      window.addEventListener("pointercancel", end);
    });
  }

  function attachSplitResizer(split) {
    if (!(split instanceof Element)) return;
    if (!split.matches(".studio-split, .is-split-screen")) return;
    const sidebar = split.querySelector(":scope > .sidebar, :scope > .ps-region-sidebar");
    if (!sidebar || split.querySelector(":scope > .sidebar-resizer")) return;
    const isSplit = split.classList.contains("is-split-screen");
    const sash = document.createElement("div");
    sash.className = "sidebar-resizer";
    sash.setAttribute("role", "separator");
    sash.setAttribute("aria-orientation", "vertical");
    sash.setAttribute("aria-label", "Resize sidebar");
    sash.title = "Drag to resize panel · Double-click to reset";
    bindPanelResizer(
      sash,
      isSplit ? KEYS.sideW3d : KEYS.sideW2d,
      () => sidebar.getBoundingClientRect().width,
      (width) => applySideW(isSplit, width),
      (width) => clampSidebarW(isSplit, width)
    );
    split.appendChild(sash);
  }

  function attachResizers(scope = document) {
    if (!scope) return;
    if (scope instanceof Element && scope.matches(".studio-split, .is-split-screen")) {
      attachSplitResizer(scope);
    }
    if (typeof scope.querySelectorAll === "function") {
      scope.querySelectorAll(".studio-split, .is-split-screen").forEach(attachSplitResizer);
    }
  }

  function initSidebarResizers() {
    const saved2d = parseInt(store.get(KEYS.sideW2d) || "", 10);
    const savedSplit = parseInt(store.get(KEYS.sideW3d) || "", 10);
    if (Number.isFinite(saved2d)) applySideW(false, saved2d);
    if (Number.isFinite(savedSplit)) applySideW(true, savedSplit);
    attachResizers(document);

    // Observe dynamically created split / gallery / workbench panels in #studio-stage & body.
    const splitObs = new MutationObserver((muts) => {
      for (const m of muts) {
        m.addedNodes.forEach((n) => {
          if (n instanceof Element) attachResizers(n);
        });
      }
    });
    const stage = $("studio-stage");
    if (stage) splitObs.observe(stage, { childList: true });
    splitObs.observe(document.body, { childList: true });

    const applyDrawerWidth = (width) => {
      if (width === null) root.style.removeProperty("--ps-drawer-w");
      else root.style.setProperty("--ps-drawer-w", clampDrawerWidth(width) + "px");
    };
    const clampDrawerWidth = (width) => {
      const min = Math.min(320, window.innerWidth);
      const max = Math.max(min, Math.min(640, Math.floor(window.innerWidth * 0.52)));
      return Math.round(Math.max(min, Math.min(max, width)));
    };
    const saved = parseInt(store.get(KEYS.drawerW) || "", 10);
    if (Number.isFinite(saved)) applyDrawerWidth(saved);
    new MutationObserver((changes) => {
      for (const change of changes) {
        for (const drawer of change.addedNodes) {
          if (!(drawer instanceof HTMLElement) || !drawer.matches(".app-drawer")) continue;
          const sash = document.createElement("div");
          sash.className = "app-drawer-resizer";
          sash.setAttribute("role", "separator");
          sash.setAttribute("aria-orientation", "vertical");
          sash.setAttribute("aria-label", "Resize drawer");
          sash.title = "Drag to resize panel · Double-click to reset";
          bindPanelResizer(sash, KEYS.drawerW, () => drawer.getBoundingClientRect().width,
            applyDrawerWidth, clampDrawerWidth, -1);
          drawer.append(sash);
        }
      }
    }).observe(document.body, {childList: true});

    window.addEventListener("resize", () => {
      const w2 = parseInt(store.get(KEYS.sideW2d) || "", 10);
      const w3 = parseInt(store.get(KEYS.sideW3d) || "", 10);
      const drawerW = parseInt(store.get(KEYS.drawerW) || "", 10);
      if (Number.isFinite(w2)) applySideW(false, w2);
      if (Number.isFinite(w3)) applySideW(true, w3);
      if (Number.isFinite(drawerW)) applyDrawerWidth(drawerW);
    });
  }

  function wire() {
    document.addEventListener("click", (e) => {
      const t = e.target instanceof Element ? e.target : null;
      if (!t) return;
      const bd = t.closest("button[data-backdrop]");
      if (bd) return setBackdrop(bd.dataset.backdrop);
      if (t.closest("#settings-backdrop-custom")) return setBackdrop($("settings-backdrop-color").value);
      if (t.closest("[data-open-guide]")) {
        const g = $("btn-open-guide");
        if (g) g.click();
      }
    });
    $("settings-backdrop-color").addEventListener("input", (e) => setBackdrop(e.target.value));
    const c = $("opt-celebrate");
    if (c) c.addEventListener("change", () => store.set(KEYS.celebrate, c.checked ? "1" : "0"));
    syncLookControls();
    initSidebarResizers();
    preloadTiles();
    watchToasts();
    refreshViewerLook();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wire);
  else wire();
})();
