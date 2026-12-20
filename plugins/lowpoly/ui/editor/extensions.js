/* Direct Shadow DOM extension host for the 3D workbench.
   Workbench extensions (3d.sidebar, 3d.panel, step.card, step.body, 3d.rail, rail.tool, tool.options)
   run directly inside the sandboxed 3D frame as ES modules mounted into open Shadow DOM —
   native DOM layout, native sidebar scrolling, zero floating iframes, and in-process ps.viewer. */

let editorExtensionsKey = "";
const extensionStepButtons = new Map(); // step -> {label, disabled}: the header button as the step's page set it
const extensionToolHints = new Map(); // toolId -> hint text
const directExtensions = new Map(); // ext.id -> { ext, host, shadow, mountRoot, button, toolId, cleanup, dispose, loadedRev, ... }
const directStepRunners = new Map(); // step -> { extId, plugin, args, job }
const directToolHandlers = new Map(); // toolId -> { extId, host, button, label, onSelect, onDeselect, onEscape }
let activeDirectTool = null;
let lastViewportPayload = "";

function getDirectStepRunner(step) {
  return directStepRunners.get(step) || null;
}

function activeExtensionToolLabel() {
  if (!activeDirectTool) return null;
  const h = directToolHandlers.get(activeDirectTool);
  if (h && h.label) return h.label;
  for (const entry of directExtensions.values()) {
    if (entry.toolId === activeDirectTool) return entry.ext.title || activeDirectTool;
  }
  return null;
}

function renderRailToolButton(btn, spec) {
  btn.textContent = "";
  const label = String(spec.label || spec.title || spec.id || "Tool");
  const key = spec.key ? String(spec.key).slice(0, 1).toUpperCase() : "";
  btn.title = key ? `${label} (${key})` : label;
  btn.setAttribute("aria-label", label);
  if (spec.icon && /^ps-icon-[a-z0-9-]{1,40}$/.test(spec.icon)) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "ps-ico");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", `#${spec.icon}`);
    svg.appendChild(use);
    btn.appendChild(svg);
  } else {
    const span = document.createElement("span");
    span.textContent = label.slice(0, 4);
    btn.appendChild(span);
  }
  if (key) {
    const kbd = document.createElement("kbd");
    kbd.textContent = key;
    btn.appendChild(kbd);
  }
}

function placeRailToolButton(btn, groupName) {
  const bar = $("touchup-bar");
  if (!bar) return;
  const groups = Array.from(bar.querySelectorAll("[data-tool-group]"));
  const group = groupName ? groups.find((node) => node.dataset.toolGroup === groupName) : null;
  const target = group || bar;
  if (btn.parentElement !== target) target.appendChild(btn);
}

// A rail tool named like a pipeline step follows that step's lock (the step's plugin decides it).
function railToolLock(toolId) {
  const step = (psPipe.model?.steps || []).find((s) => s.id === toolId);
  return step?.lock || "";
}

function syncDirectToolOptions() {
  const active = activeDirectTool;
  const editTool = uiState.editTool || "orbit";
  if (active && railToolLock(active)) {
    selectDirectTool(null).catch(() => {});
  }
  for (const entry of directExtensions.values()) {
    if (entry.ext.isRailTool && entry.toolId) {
      if (entry.button) {
        const lock = railToolLock(entry.toolId);
        entry.button.disabled = !!uiState.busy || !!lock;
        entry.button.dataset.baseTitle ||= entry.button.title;
        entry.button.title = lock ? `${entry.ext.title} ${lock}` : entry.button.dataset.baseTitle;
        entry.button.classList.toggle("active", active === entry.toolId);
      }
      entry.host.hidden = active !== entry.toolId;
    } else if (entry.ext.slot === "tool.options" && entry.ext.tool) {
      entry.host.hidden = editTool !== entry.ext.tool;
    }
  }
}

async function selectDirectTool(nextTool) {
  const wanted = nextTool ? String(nextTool) : null;
  if (wanted && railToolLock(wanted)) {
    return false;
  }
  if (wanted && !directToolHandlers.has(wanted) && ![...directExtensions.values()].some((e) => e.ext.isRailTool && e.toolId === wanted)) {
    return false;
  }
  const prev = activeDirectTool;
  if (prev === wanted) return true;
  if (prev) {
    const prevHandler = directToolHandlers.get(prev);
    activeDirectTool = null;
    if (prevHandler && typeof prevHandler.onDeselect === "function") {
      try {
        await prevHandler.onDeselect();
      } catch (err) {
        console.warn(`[ext] tool '${prev}' onDeselect failed:`, err);
      }
    }
  }
  if (wanted) {
    if (uiState.knifeOn && typeof setKnifeMode === "function") setKnifeMode(false);
    if (uiState.editTool && !["orbit", "stamp", "surface"].includes(uiState.editTool) && typeof setActiveEditTool === "function") {
      setActiveEditTool("orbit");
    }
    activeDirectTool = wanted;
    syncDirectToolOptions();
    ps.extensions.emitTools(activeDirectTool);
    const nextHandler = directToolHandlers.get(wanted);
    if (nextHandler && typeof nextHandler.onSelect === "function") {
      try {
        await nextHandler.onSelect();
      } catch (err) {
        console.warn(`[ext] tool '${wanted}' onSelect failed:`, err);
      }
    }
  } else {
    activeDirectTool = null;
    if (["stamp", "surface"].includes(uiState.editTool) && typeof setActiveEditTool === "function") {
      setActiveEditTool("orbit");
    }
    syncDirectToolOptions();
    ps.extensions.emitTools(null);
  }
  if (typeof syncEditButtonsState === "function") syncEditButtonsState();
  return true;
}

const directToolsApi = Object.freeze({
  active: () => activeDirectTool,
  select: (id) => selectDirectTool(id),
});

function psToolEscape() {
  if (!activeDirectTool) return false;
  const h = directToolHandlers.get(activeDirectTool);
  if (h && typeof h.onEscape === "function") {
    try {
      if (h.onEscape()) return true;
    } catch (err) {
      console.warn(`[ext] tool '${activeDirectTool}' onEscape failed:`, err);
    }
  }
  return false;
}

function psToolOff() {
  if (ps.tools.active()) ps.tools.select(null).catch((err) => toast(err.message, true));
}

function syncViewportRect(force = false) {
  const el = document.querySelector(".viewport-view");
  if (!el) return;
  const r = el.getBoundingClientRect();
  const rect = r.width && r.height
    ? { left: r.left, top: r.top, width: r.width, height: r.height }
    : null;
  const sig = JSON.stringify(rect);
  if (!force && sig === lastViewportPayload) return;
  lastViewportPayload = sig;
  ps.extensions.viewport(rect).catch(() => {});
}

function updateExtensionPositions(force = false) {
  syncDirectToolOptions();
  syncViewportRect(force === true);
}

function mountExtensionStepBodies() {
  for (const entry of directExtensions.values()) {
    const step = entry.ext.step;
    if (!step) continue;
    const card = $("card-step-" + step);
    if (!card) continue;
    let target = card.querySelector(".ps-step-body");
    if (!target) {
      target = document.createElement("div");
      target.className = "ps-step-body";
      card.appendChild(target);
    }
    if (entry.host.parentElement !== target) target.appendChild(entry.host);
  }
}

function unmountDirectExtension(id) {
  const entry = directExtensions.get(id);
  if (!entry) return;
  entry.disposed = true;
  if (entry.toolId && activeDirectTool === entry.toolId) {
    selectDirectTool(null).catch(() => {});
  }
  if (entry.toolId) {
    const h = directToolHandlers.get(entry.toolId);
    if (h && h.extId === id) directToolHandlers.delete(entry.toolId);
    extensionToolHints.delete(entry.toolId);
  }
  if (entry.stepRunnerStep) {
    const r = directStepRunners.get(entry.stepRunnerStep);
    if (r && r.extId === id) directStepRunners.delete(entry.stepRunnerStep);
    extensionStepButtons.delete(entry.stepRunnerStep);
  }
  try {
    entry.cleanup?.();
  } catch (err) {
    console.warn(`[ext] cleanup failed for '${id}':`, err);
  }
  try {
    entry.dispose?.();
  } catch (_) {}
  entry.button?.remove();
  entry.host?.remove();
  directExtensions.delete(id);
}

async function mountDirectExtension(ext) {
  const host = document.createElement("div");
  host.className = "ps-ext-host";
  host.dataset.extensionId = ext.id;
  host.dataset.plugin = ext.plugin;
  host.dataset.slot = ext.slot;
  host.dataset.region = ext.frameRegion || ext.region || "";

  const shadow = host.attachShadow({ mode: "open" });
  const icons = document.getElementById("ps-icons");
  if (icons) shadow.appendChild(icons.cloneNode(true));

  const kitLink = document.createElement("link");
  kitLink.rel = "stylesheet";
  kitLink.href = "./kit/css/frame.css";
  shadow.appendChild(kitLink);

  const revQ = `?v=${encodeURIComponent(ext.rev || "1")}`;
  for (const style of ext.styles || []) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = `${ext.baseUrl}${style}${revQ}`;
    shadow.appendChild(link);
  }

  const mountRoot = document.createElement("div");
  mountRoot.className = "ps-ext-root";
  shadow.appendChild(mountRoot);

  const entry = {
    ext,
    host,
    shadow,
    mountRoot,
    button: null,
    toolId: ext.isRailTool ? (ext.tool || ext.id) : null,
    stepRunnerStep: null,
    cleanup: null,
    dispose: null,
    disposed: false,
    loadedRev: ext.rev || "1",
  };

  if (ext.isRailTool && entry.toolId) {
    const spec = { ...(ext.toolSpec || {}), id: entry.toolId, title: ext.title };
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "hud-btn touchup-tool";
    btn.dataset.tool = `ps:${entry.toolId}`;
    btn.dataset.extensionId = ext.id;
    renderRailToolButton(btn, spec);
    btn.addEventListener("click", () => {
      selectDirectTool(activeDirectTool === entry.toolId ? null : entry.toolId).catch((err) => toast(err.message, true));
    });
    placeRailToolButton(btn, spec.group || "");
    entry.button = btn;
    host.hidden = activeDirectTool !== entry.toolId;
    $("touchup-opts-row")?.appendChild(host);
    directToolHandlers.set(entry.toolId, {
      extId: ext.id,
      host,
      button: btn,
      label: spec.label || ext.title || entry.toolId,
      onSelect: null,
      onDeselect: null,
      onEscape: null,
    });
  } else if (ext.slot === "tool.options") {
    host.hidden = (uiState.editTool || "orbit") !== ext.tool;
    $("touchup-opts-row")?.appendChild(host);
  } else if (ext.slot === "3d.panel") {
    $("view-panel")?.appendChild(host);
  } else if (!ext.step) {
    psSidebar3d()?.appendChild(host);
  }

  directExtensions.set(ext.id, entry);
  mountExtensionStepBodies();

  const extPs = ps.extensions.createPs(ext, {
    tools: directToolsApi,
    onDispose: (fn) => {
      entry.dispose = fn;
    },
    mount: (slot, el, opts = {}) => {
      if (entry.disposed) return { el, unmount: () => {} };
      if (el instanceof Node && el.parentNode !== mountRoot) {
        mountRoot.replaceChildren(el);
      }
      const stepId = opts.step || ext.step || null;
      const runsStep = !!stepId && (slot === "step.card" || slot === "3d.sidebar");
      if (runsStep && (typeof opts.args === "function" || opts.job)) {
        entry.stepRunnerStep = stepId;
        directStepRunners.set(stepId, {
          extId: ext.id,
          plugin: ext.plugin,
          args: typeof opts.args === "function" ? opts.args : null,
          job: !!opts.job,
        });
      }
      if (entry.toolId && (slot === "3d.rail" || slot === "rail.tool")) {
        const pres = opts.presentation || {};
        const spec = {
          ...(ext.toolSpec || {}),
          id: entry.toolId,
          title: ext.title,
          ...(pres.label ? { label: pres.label } : {}),
          ...(pres.icon ? { icon: pres.icon } : {}),
          ...(pres.key ? { key: pres.key } : {}),
          ...(pres.group ? { group: pres.group } : {}),
        };
        if (entry.button) {
          renderRailToolButton(entry.button, spec);
          if (spec.group) placeRailToolButton(entry.button, spec.group);
        }
        directToolHandlers.set(entry.toolId, {
          extId: ext.id,
          host,
          button: entry.button,
          label: spec.label || ext.title || entry.toolId,
          onSelect: typeof opts.onSelect === "function" ? opts.onSelect : null,
          onDeselect: typeof opts.onDeselect === "function" ? opts.onDeselect : null,
          onEscape: typeof opts.onEscape === "function" ? opts.onEscape : null,
        });
      }
      const handle = {
        el,
        unmount() {
          if (el instanceof Node && el.parentNode === mountRoot) el.remove();
        },
      };
      if (entry.toolId) {
        const setHint = (text) => {
          extensionToolHints.set(entry.toolId, String(text || "").slice(0, 120));
          if (typeof syncEditButtonsState === "function") syncEditButtonsState();
        };
        handle.hint = setHint;
        handle.setHint = setHint;
      }
      if (runsStep) {
        const setButton = (part) => extensionStepButtons.set(stepId, { ...extensionStepButtons.get(stepId), ...part });
        handle.mainLabel = (text) => {
          const label = String(text || "").slice(0, 24);
          setButton({ label });
          const main = $(`btn-step-${stepId}`);
          if (main && label) main.textContent = label;
        };
        handle.mainDisabled = (disabled) => {
          setButton({ disabled: !!disabled });
          syncPipelineState();
        };
      }
      return handle;
    },
  });
  entry.extPs = extPs;

  const scripts = Array.isArray(ext.scripts) ? ext.scripts : [];
  const entryScript = scripts[0];
  if (!entryScript) return;
  try {
    const modUrl = new URL(`${ext.baseUrl}${entryScript}${revQ}`, location.href).href;
    const mod = await import(modUrl);
    if (entry.disposed) return;
    if (typeof mod.mount === "function") {
      const res = await mod.mount(mountRoot, extPs);
      if (entry.disposed) {
        if (typeof res === "function") res();
        return;
      }
      if (typeof res === "function") entry.cleanup = res;
    } else {
      console.warn(`[ext] '${ext.id}' (${entryScript}) does not export mount(root, ps)`);
    }
  } catch (err) {
    console.warn(`[ext] failed to mount '${ext.id}':`, err);
  }
  syncDirectToolOptions();
}

function updateDirectExtensions(rows) {
  const list = Array.isArray(rows) ? rows : [];
  const key = list.map((row) => row.id).join("/");
  if (key !== editorExtensionsKey) psPipelineRefreshSoon(0); // a plugin came or went: its steps did too
  editorExtensionsKey = key;

  const wanted = new Map(list.map((row) => [row.id, row]));
  for (const [id, entry] of Array.from(directExtensions.entries())) {
    const next = wanted.get(id);
    if (!next || entry.loadedRev !== (next.rev || "1") || entry.ext.slot !== next.slot || entry.ext.step !== next.step) {
      unmountDirectExtension(id);
    }
  }
  for (const row of list) {
    if (!directExtensions.has(row.id)) {
      mountDirectExtension(row);
    }
  }
  mountExtensionStepBodies();
  syncDirectToolOptions();
}

function initEditorExtensions() {
  ps.extensions.setToolsProvider(directToolsApi);
  ps.on("extensions", (rows) => {
    updateDirectExtensions(rows);
    syncEditButtonsState();
  });
  ps.on("extensionEdit", (token) => LiteViewer.pushSettingEdit(token, false, true));

  const vp = document.querySelector(".viewport-view");
  if (vp) {
    new ResizeObserver(() => syncViewportRect(false)).observe(vp);
  }
  window.addEventListener("resize", () => syncViewportRect(true), { passive: true });
  syncViewportRect(true);
  ps.extensions.refresh().catch((err) => toast(err.message, true));
}

const editorCameraViews = { front: [0, 0], right: [0, 90], back: [0, 180], left: [0, 270], top: [90, 0], under: [-90, 180] };
const editorCameraAngles = (view) => (typeof view === "string" ? editorCameraViews[view] : [view?.elevation, view?.azimuth]);

function provideEditorViewer() {
  if (!ps.viewer) return;
  function stamp({ id, do: op, rows, on }) {
    switch (op) {
      case "set": return LiteViewer.setStamps(id, rows);
      case "get": return LiteViewer.getStamps(id);
      case "clear": return LiteViewer.editStamps(id, []);
      case "replace": return LiteViewer.editStamps(id, rows);
      case "show": return LiteViewer.showStampLayer(id, on);
      case "erase": return LiteViewer.setStampErase(id, on);
      case "activate":
        if (!LiteViewer.activateStampLayer(id)) return false;
        setActiveEditTool("stamp");
        return true;
      case "remove":
        if (LiteViewer.activeStampLayer() === id) setActiveEditTool("orbit");
        return LiteViewer.removeStampLayer(id);
    }
    return false;
  }
  function surface({ id, do: op, mode }) {
    switch (op) {
      case "mode": return mode === undefined ? LiteViewer.getSurfaceBrushInfo(id)?.mode : LiteViewer.setSurfaceBrushMode(id, mode);
      case "activate":
        if (!LiteViewer.activateSurfaceBrush(id)) return false;
        setActiveEditTool("surface");
        return true;
      case "active": return LiteViewer.activeSurfaceBrush() === id;
      case "remove":
        if (LiteViewer.activeSurfaceBrush() === id) setActiveEditTool("orbit");
        return LiteViewer.removeSurfaceBrush(id);
    }
    return false;
  }
  // A loaded model clears the view's overlays: tell the extensions that draw some.
  const prevModelLoaded = LiteViewer.onModelLoaded;
  LiteViewer.onModelLoaded = (info) => {
    if (typeof prevModelLoaded === "function") prevModelLoaded(info);
    ps.viewer.emit("modelLoaded", {});
  };
  ps.viewer.provide({
    state: () => ({ variant: uiState.activeOutfit, mesh: uiState.loadedMeshUrl, suspended: LiteViewer.isSuspended() }),
    camera: {
      get: () => LiteViewer.getCameraState(),
      fit(arg, optsArg) {
        const box = arg && arg.box ? arg.box : arg || {};
        const opts = arg && arg.box ? (arg.opts || {}) : (optsArg || {});
        const [elevation, azimuth] = opts.view ? editorCameraAngles(opts.view) : [null, null];
        return LiteViewer.fitCameraToBox(box.min, box.max, elevation, azimuth);
      },
      view(view) { return LiteViewer.setCameraView(...editorCameraAngles(view)); },
    },
    setTool(tool) {
      if (tool === "orbit" && ["surface", "stamp"].includes(uiState.editTool)) setActiveEditTool("orbit");
    },
    playClip: (clip) => LiteViewer.playClipData(clip),
    stopClip: () => LiteViewer.stopClipData(),
    importClip: () => $("file-anim").click(),
    refreshClips,
    reload: () => applySessionSnapshot(null, true),
    setOverlay({ key, rect, bitmap, dataUrl, src }) {
      return LiteViewer.setTextureOverlay(key, rect ? { rect, src: bitmap || dataUrl || src } : null);
    },
    "stamp.add"(spec) {
      LiteViewer.addStampLayer({ ...spec, onStroke: (before, after) => ps.viewer.emit("stamp.stroke", { id: spec.id, before, after }) });
      return { ok: true, id: spec.id };
    },
    stamp,
    "surface.add"(spec) {
      LiteViewer.addSurfaceBrush({
        ...spec,
        modeOf(event) {
          const mode = LiteViewer.getSurfaceBrushInfo(spec.id)?.mode;
          const mods = spec.modeKeys || {};
          if ((event.ctrlKey || event.metaKey) && mods.ctrl?.[mode]) return mods.ctrl[mode];
          if (event.shiftKey && mods.shift?.[mode]) return mods.shift[mode];
          if (event.altKey && mods.alt?.[mode]) return mods.alt[mode];
          return mode;
        },
        onDab: (dab) => ps.viewer.emit("surface.dab", { id: spec.id, ...dab }),
        onStroke: (stroke) => ps.viewer.emit("surface.stroke", { id: spec.id, ...stroke }),
      });
      return { ok: true, id: spec.id };
    },
    surface,
  });
}
