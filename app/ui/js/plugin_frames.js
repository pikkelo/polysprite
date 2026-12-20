/* ==== PLUGIN-FRAMES: Sandboxed Plugin Pages & Split-Region Peer Host ====
   Each page in the manifest (`manifest.pages`) runs in a sandboxed <iframe> served under the
   per-launch token prefix; its `window.ps` is frame/ps_frame.js.
   This host:
   - Mounts screens (`screen.workbench`, `screen.view`), split-region peer slots, and `app.drawer`
     pages as sandboxed iframes (never nested), with dynamic `page.kinds` visibility filtering.
   - Publishes workbench extensions (`step.card`, `step.body`, `rail.tool`, `tool.options`, `3d.*`)
     directly to their host workbench so they mount as ES modules in Shadow DOM.
   - Enforces ownership, slot capabilities, and plugin permissions (`library`, `llm`, `gpu`,
     `projects`, `exports`, `agent`), and bridges push events without polling. */

(function () {
  "use strict";
  const PREFIX = "/api/lite/ui/f/";
  const SMALL_SLOTS = new Set(["step.card", "step.body", "rail.tool", "tool.options"]);
  const BUILTIN_SLOTS = new Set([...SMALL_SLOTS, "screen.view", "screen.workbench", "app.drawer"]);
  const AUTO_REGIONS = new Set(["sidebar", "rail", "options", "rail-options", "panel"]);
  const MAX_OPEN = 256;
  const MAX_RATE = 2000;
  const MAX_ASSET = 256 * 1024 * 1024;
  const ASSET_BUDGET = 256 * 1024 * 1024;
  const MAX_FETCHES = 4;
  const MAX_WAITING = 64;
  const MAX_KEYS = 20;
  const MAX_REBUILDS = 3;
  const INSPECT_WIDE = 1100;
  const INSPECT_NARROW = 360;
  const INSPECT_HEIGHT = 700;
  const NO_ANSWER = "A plugin didn't answer. Your edits are still pending.";
  const ID = /^[A-Za-z0-9_.:-]{1,64}$/;
  const PROTO = new Set(["__proto__", "constructor", "prototype"]);
  const okName = (s) => ID.test(s) && !PROTO.has(s);

  const pfFrames = new Map(); // frame window -> rec
  const pfByPage = new Map(); // page id -> rec
  const pfParked = new Set(); // recs mounted off screen by plugin.inspect
  const pfRebuilds = new Map(); // page id -> timestamps
  const activatedScreens = new Set(); // split screens that have been visited at least once
  const directExtByScreen = new Map(); // screenId -> Map<pageId, extEntry>
  let pfManifest = null;

  const warn = (rec, what) => console.warn(`[plugin ${rec ? rec.plugin : "?"}] ${what}`);

  // ---------------------------------------------------------------- data checks

  const str = (v, max) => (typeof v === "string" ? v.slice(0, max) : "");
  const bool = (v) => v === true;
  const plain = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : null);
  function data(v) {
    if (v === undefined || v === null) return null;
    try {
      return JSON.parse(JSON.stringify(v));
    } catch (_) {
      return null;
    }
  }

  const MAX_BINARY = 64 * 1024 * 1024;
  function b64Of(u8) {
    if (typeof u8.toBase64 === "function") return u8.toBase64();
    let s = "";
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  }
  function bytesOfB64(s) {
    if (typeof Uint8Array.fromBase64 === "function") return Uint8Array.fromBase64(s).buffer;
    const bin = atob(s);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out.buffer;
  }
  function toWire(v) {
    let total = 0;
    const conv = (x, depth) => {
      if (depth > 64) throw fail("bad_request", "The arguments are nested too deep.");
      if (x === null || typeof x !== "object") return x;
      if (x instanceof ArrayBuffer || ArrayBuffer.isView(x)) {
        const u8 = x instanceof ArrayBuffer ? new Uint8Array(x) : new Uint8Array(x.buffer, x.byteOffset, x.byteLength);
        total += u8.byteLength;
        if (total > MAX_BINARY) throw fail("too_big", `At most ${MAX_BINARY / 1048576} MB of binary data go in one call.`);
        return { $b64: b64Of(u8) };
      }
      if (Array.isArray(x)) return x.map((i) => conv(i, depth + 1));
      return Object.fromEntries(Object.entries(x).map(([k, i]) => [k, conv(i, depth + 1)]));
    };
    return conv(v, 0);
  }
  function fromWire(v) {
    const transfer = [];
    const conv = (x) => {
      if (x === null || typeof x !== "object") return x;
      if (Array.isArray(x)) return x.map(conv);
      const keys = Object.keys(x);
      if (keys.length === 1 && keys[0] === "$b64" && typeof x.$b64 === "string") {
        const buf = bytesOfB64(x.$b64);
        transfer.push(buf);
        return buf;
      }
      return Object.fromEntries(keys.map((k) => [k, conv(x[k])]));
    };
    return { value: conv(v), transfer };
  }
  function fail(code, message, extra) {
    const err = new Error(message);
    err.code = code;
    Object.assign(err, extra || {});
    return err;
  }
  function errorData(err) {
    const e = err || {};
    return {
      message: String(e.message || e.detail || "That didn't work.").slice(0, 500),
      code: String(e.code || "internal"),
      fix: typeof e.fix === "string" ? e.fix : null,
      retryable: !!e.retryable,
      status: Number(e.status) || 0,
      state_changed: !!e.state_changed,
    };
  }
  const forbidden = (what) => fail("forbidden", what || "That isn't this plugin's to do.");
  const action = (id) => ((pfManifest && pfManifest.actions) || {})[id] || null;
  function requireWorkbenchOwner(rec) {
    const screen = (pfManifest?.screens || []).find(sc => sc.id === rec.screenId);
    if (rec.slot !== "screen.workbench" || rec.owner !== screen?.owner) throw forbidden("This page does not own the workbench.");
  }

  function resolveExt(rec, rawPlugin) {
    const plugin = str(rawPlugin, 64);
    if (!plugin || rec.slot !== "screen.workbench") return null;
    const map = directExtByScreen.get(rec.screenId);
    if (!map) return null;
    for (const ext of map.values()) {
      if (ext.plugin === plugin) return ext;
    }
    return null;
  }

  function ownAction(rec, id, extPlugin = null) {
    const a = action(id); // the manifest lists only actions that declare a route
    const ext = extPlugin ? resolveExt(rec, extPlugin) : null;
    const owner = ext ? ext.owner : rec.owner;
    if (!a || a.owner !== owner) {
      throw forbidden(`This page can't call '${String(id).slice(0, 80)}': a page reaches only its own plugin's actions that declare a route. Add \`http: "POST /name"\` to the action in plugin.js; for another plugin's action, declare one of your own that does ctx.call.`);
    }
    return a;
  }
  const ownerPermissions = (rec, extPlugin = null) => {
    const ext = extPlugin ? resolveExt(rec, extPlugin) : null;
    const map = (pfManifest && pfManifest.permissions) || {};
    if (ext) return map[ext.owner] || map[ext.plugin] || [];
    return map[rec.owner] || map[rec.plugin] || [];
  };
  const permitted = (rec, p, extPlugin = null) => ownerPermissions(rec, extPlugin).includes(p);

  function slotDeclarationFor(slotId) {
    return (pfManifest?.slots || []).find((slot) => {
      if (slot.id !== slotId) return false;
      const screen = (pfManifest.screens || []).find((row) => row.id === slot.screen);
      return screen?.owner === slot.owner && screen.slots?.includes(slotId);
    }) || null;
  }

  function pagePlacement(page) {
    const declaration = slotDeclarationFor(page.slot);
    const placement = inferScreenAndRegion(page, declaration);
    const slot = declaration?.screen === placement.screenId ? declaration : null;
    return { ...placement, slot, capabilities: slot?.capabilities || [] };
  }

  function pageContract(page, placement) {
    return JSON.stringify([page.owner, page.slot, placement, pfManifest.permissions?.[page.owner]]);
  }

  function hasViewerCap(rec) {
    return Array.isArray(rec.capabilities) && rec.capabilities.includes("viewer");
  }

  function requireViewerCap(rec) {
    if (!hasViewerCap(rec)) {
      throw forbidden("This slot does not declare the 'viewer' capability.");
    }
  }

  const pluginKindsByOwner = new Map();
  let pluginKindsPromise = null;

  function loadPluginKinds() {
    if (pluginKindsPromise) return pluginKindsPromise;
    pluginKindsPromise = fetch("/api/lite/plugins")
      .then((r) => (r.ok ? r.json() : null))
      .then((body) => {
        const list = body && Array.isArray(body.plugins) ? body.plugins : [];
        for (const p of list) {
          if (!p || !p.name) continue;
          const ks = Array.isArray(p.kinds) && p.kinds.length ? p.kinds.map((k) => str(String(k), 40)).filter(Boolean) : [];
          if (ks.length) pluginKindsByOwner.set(`plugin:${p.name}`, ks);
        }
        for (const rec of pfByPage.values()) {
          const pk = pluginKindsByOwner.get(rec.owner);
          if (pk && pk.length && (!rec.explicitKinds || !rec.explicitKinds.length)) {
            rec.kinds = pk.slice();
          }
        }
        syncKindVisibility();
      })
      .catch(() => {});
    return pluginKindsPromise;
  }

  function pageKindsOf(page, screenId) {
    const raw =
      (Array.isArray(page.kinds) && page.kinds.length && page.kinds) ||
      (page.tool && Array.isArray(page.tool.kinds) && page.tool.kinds.length && page.tool.kinds) ||
      (page.owner && pluginKindsByOwner.get(page.owner)) ||
      [];
    if (raw.length) return raw.map((k) => str(String(k), 40)).filter(Boolean);
    if (screenId && pfManifest && Array.isArray(pfManifest.screens)) {
      const sc = pfManifest.screens.find((s) => s && s.id === screenId);
      if (sc && Array.isArray(sc.kinds) && sc.kinds.length) {
        return sc.kinds.map((k) => str(String(k), 40)).filter(Boolean);
      }
    }
    return [];
  }

  function inferScreenAndRegion(page, slotDecl) {
    if (slotDecl && !BUILTIN_SLOTS.has(page.slot)) {
      if (page.screen && page.screen !== slotDecl.screen) {
        throw new Error(`This page cannot use the '${page.slot}' slot on '${page.screen}'.`);
      }
      const isRailTool = slotDecl.region === "rail" && page.tool && (typeof page.tool === "string" || typeof page.tool === "object");
      return {
        screenId: String(slotDecl.screen),
        region: String(slotDecl.region),
        frameRegion: isRailTool ? "rail-options" : String(slotDecl.region),
        isRailTool: !!isRailTool,
      };
    }
    if (page.slot === "step.card" || page.slot === "step.body") {
      return { screenId: String(page.screen || "3d"), region: "sidebar", frameRegion: "sidebar", isRailTool: false };
    }
    if (page.slot === "rail.tool") {
      return { screenId: String(page.screen || "3d"), region: "rail", frameRegion: "rail-options", isRailTool: true };
    }
    if (page.slot === "tool.options") {
      return { screenId: String(page.screen || "3d"), region: "options", frameRegion: "options", isRailTool: false };
    }
    if (page.slot === "app.drawer") return { screenId: "", region: "", frameRegion: "", isRailTool: false };
    if (page.slot === "screen.view" || page.slot === "screen.workbench") {
      const screen = pfManifest?.screens?.find((row) => row.id === page.screen);
      if (screen?.owner === page.owner) {
        return { screenId: page.screen, region: "", frameRegion: "", isRailTool: false };
      }
    }
    throw new Error(`This page cannot use the '${page.slot}' slot.`);
  }

  function isAutoSized(rec) {
    return SMALL_SLOTS.has(rec.slot) || AUTO_REGIONS.has(rec.frameRegion);
  }

  function isVerticalAutoSized(rec) {
    return rec.slot === "step.card" || rec.slot === "step.body" || ["sidebar", "rail", "panel"].includes(rec.frameRegion);
  }

  // ---------------------------------------------------------------- frames

  function pfCreate(page, placement, replacing = null, parked = false) {
    const plugin = page.owner.startsWith("plugin:") ? page.owner.slice(7) : page.plugin || page.owner;
    const { screenId, region, frameRegion, isRailTool, slot: slotDecl, capabilities } = placement;
    const kinds = pageKindsOf(page, screenId);
    const toolObj = page.tool && typeof page.tool === "object" ? page.tool : null;
    const toolId = typeof page.tool === "string" ? page.tool : (toolObj && toolObj.id) || "";

    const target = page.slot.startsWith("screen.")
      ? { screen: screenId || page.screen || "" }
      : page.step
        ? { step: page.step, ...(screenId ? { screen: screenId } : {}), ...(region ? { region } : {}) }
        : toolId
          ? { tool: toolId, ...(screenId ? { screen: screenId } : {}), ...(region ? { region } : {}) }
          : slotDecl
            ? { screen: slotDecl.screen, region: slotDecl.region }
            : {};

    const rec = {
      id: page.id,
      rev: page.rev,
      contract: pageContract(page, placement),
      page,
      owner: page.owner,
      plugin,
      slot: page.slot,
      slotDecl,
      screenId,
      viewerScreenId: screenId || "3d",
      region,
      frameRegion,
      isRailTool,
      toolId,
      kinds,
      capabilities,
      target,
      box: null,
      iframe: null,
      toolBtn: null,
      win: null,
      loads: 0,
      hello: false,
      ready: false,
      opening: false,
      opened: null,
      openWaiters: [],
      viewerReady: false,
      viewerProviderScreen: null,
      gone: false,
      sized: false,
      open: 0,
      rate: { at: 0, n: 0, logged: 0 },
      toasts: [],
      asks: new Map(),
      askSeq: 0,
      sent: {},
      pendingState: null,
      pendingPipeline: null,
      stamps: new Set(),   // local brush ids owned by this frame
      surfaces: new Set(), // local surface brush ids owned by this frame
      overlays: new Set(), // full overlay keys owned by this frame
      pendingKeys: new Set(),
      jobIds: new Map(),
      selection: false,
      hint: "",
      captureInput: false,
      wbEdits: 0,
      wbHasEdits: false,
      wbApi: null,
      wbOpts: null,
      unmounts: [],
      lastDraw: null,
      replacing,
      parked,
      keys: [],
      fetching: 0,
      fetchQueue: [],
      assetBytes: 0,
    };

    const box = document.createElement("div");
    box.className = "ps-mount ps-frame-box";
    box.dataset.slot = page.slot;
    box.dataset.owner = page.owner;
    if (frameRegion) box.dataset.region = frameRegion;
    if (kinds.length) box.dataset.kinds = kinds.join(",");

    const f = document.createElement("iframe");
    if (isAutoSized(rec)) {
      f.setAttribute("sandbox", "allow-scripts");
    } else {
      // Viewport / workbench frames get pointer lock + fullscreen/gamepad (NEVER allow-same-origin).
      f.setAttribute("sandbox", "allow-scripts allow-pointer-lock");
      f.setAttribute("allow", "fullscreen; gamepad");
    }
    f.className = "ps-frame";
    f.dataset.page = page.id;
    f.title = str(page.title, 80) || plugin;
    f.name = JSON.stringify({
      psBoot: 1,
      slot: page.slot,
      region: frameRegion || "",
      screen: screenId || "",
      capabilities,
      permissions: ownerPermissions(rec),
    });
    f.setAttribute("loading", "eager");
    f.setAttribute("referrerpolicy", "no-referrer");
    f.src = page.rev ? page.url + "#" + encodeURIComponent(page.rev) : page.url;
    f.addEventListener("load", () => {
      rec.loads += 1;
      if (rec.loads > 1) pfRestarted(rec);
    });
    box.appendChild(f);
    rec.box = box;
    rec.iframe = f;

    if (parked) {
      parkFrame(rec);
      return rec;
    }
    if (isAutoSized(rec)) {
      box.classList.add("is-sizing");
      const h = Number(sessionStorage.getItem(`ps.frameH:${page.id}`));
      if (isVerticalAutoSized(rec) && h > 0) f.style.height = `${Math.min(h, 2000)}px`;
    }
    pfByPage.set(page.id, rec);
    try {
      pfPlace(rec);
    } catch (err) {
      warn(rec, err.message);
      pfTeardown(rec);
      return rec;
    }
    applyKindVisibilityToRec(rec, typeof uiState !== "undefined" ? uiState.kind : "");
    if (rec.screenId && typeof window.shellSyncSplitRegions === "function") {
      window.shellSyncSplitRegions(rec.screenId);
    }
    if (isAutoSized(rec)) {
      rec.ro = new ResizeObserver(() => send(rec, "measure"));
      rec.ro.observe(box);
      if (box.parentElement) rec.ro.observe(box.parentElement);
    }
    return rec;
  }

  function normalizeToolDecl(rec) {
    const raw = rec.page.tool;
    const tool = raw && typeof raw === "object" ? raw : { id: typeof raw === "string" ? raw : "" };
    const id = String(tool.id || rec.id || "");
    const prefix = rec.plugin.replace(/-/g, "_");
    if (!ID.test(id) || !(id === prefix || id.startsWith(`${prefix}.`) || id === rec.plugin || id.startsWith(`${rec.plugin}.`))) {
      throw new Error(`tool id '${id}' isn't the plugin's`);
    }
    const icon = /^ps-icon-[a-z0-9-]{1,40}$/.test(tool.icon || "") ? tool.icon : null;
    return {
      id,
      label: str(tool.label || rec.page.title, 40) || id,
      icon,
      key: str(tool.key, 1),
      group: str(tool.group, 40),
      kinds: rec.kinds.length ? rec.kinds : undefined,
      screen: rec.screenId || "3d",
      slotId: rec.slotDecl ? rec.slotDecl.id : undefined,
      hint: () => rec.hint,
      onSelect: () => toolEvent(rec, true),
      onDeselect: () => toolEvent(rec, false),
      onEscape: () => pfEscape(rec),
    };
  }

  const DRAWER_KEY = "polysprite.drawer";
  let activeDrawer = null;
  let preferredDrawer = localStorage.getItem(DRAWER_KEY);

  // plugin.inspect mounts a page here, out of sight, in the same kind of frame as a visible one.
  function parkFrame(rec) {
    let park = document.getElementById("ps-inspect-park");
    if (!park) {
      park = document.createElement("div");
      park.id = "ps-inspect-park";
      park.setAttribute("inert", "");
      park.style.cssText = "position:fixed;left:-20000px;top:0;pointer-events:none";
      document.body.appendChild(park);
    }
    const width = isAutoSized(rec) ? INSPECT_NARROW : INSPECT_WIDE;
    rec.box.style.cssText = `position:relative;width:${width}px;height:${INSPECT_HEIGHT}px`;
    rec.iframe.style.cssText = `width:${width}px;height:${INSPECT_HEIGHT}px`;
    park.appendChild(rec.box);
    pfParked.add(rec);
  }

  function toggleDrawer(rec, open, remember = true) {
    if (open && activeDrawer && activeDrawer !== rec) toggleDrawer(activeDrawer, false, false);
    if (open) activeDrawer = rec;
    else if (activeDrawer === rec) activeDrawer = null;
    if (!open) rec.screenshot?.abort();
    rec.drawerEl.hidden = !open;
    rec.drawerButton.classList.toggle("active", open);
    rec.drawerButton.setAttribute("aria-expanded", String(open));
    document.body.classList.toggle("app-drawer-open", !!activeDrawer);
    if (remember) {
      preferredDrawer = open ? rec.drawerKey : null;
      if (preferredDrawer) localStorage.setItem(DRAWER_KEY, preferredDrawer);
      else localStorage.removeItem(DRAWER_KEY);
    }
    if (rec.ready) {
      if (open) flushDeferredSync(rec);
      send(rec, "drawer.visibility", { open });
    }
    if (remember) (open ? rec.iframe : rec.drawerButton).focus();
    window.dispatchEvent(new Event("resize"));
  }

  function placeDrawer(rec) {
    const drawer = rec.page.drawer;
    if (!drawer || !/^[a-z0-9_-]+$/.test(drawer.id)) throw new Error("No drawer declaration for this page.");
    rec.drawerKey = rec.plugin + "." + drawer.id;
    const button = document.createElement("button");
    button.type = "button";
    button.id = "btn-drawer-" + rec.plugin + "-" + drawer.id;
    button.className = "nav-pill";
    button.setAttribute("aria-expanded", "false");
    const label = document.createElement("span");
    label.className = "nav-pill-label";
    label.textContent = drawer.title;
    if (/^ps-icon-[a-z0-9-]+$/.test(drawer.icon)) {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("class", "ps-ico nav-pill-ico");
      svg.setAttribute("aria-hidden", "true");
      const use = document.createElementNS(svg.namespaceURI, "use");
      use.setAttribute("href", "#" + drawer.icon);
      svg.append(use);
      button.append(svg);
    }
    button.append(label);
    const aside = document.createElement("aside");
    aside.className = "app-drawer";
    aside.id = button.id + "-panel";
    aside.setAttribute("aria-label", drawer.title);
    aside.hidden = true;
    button.setAttribute("aria-controls", aside.id);
    aside.append(rec.box);
    document.body.append(aside);
    document.getElementById("app-drawer-buttons").append(button);
    rec.drawerButton = button;
    rec.drawerEl = aside;
    button.addEventListener("click", () => toggleDrawer(rec, activeDrawer !== rec));
    if (typeof window.shellSyncEmptyState === "function") window.shellSyncEmptyState();
    rec.unmounts.push(() => {
      if (activeDrawer === rec) toggleDrawer(rec, false, false);
      aside.remove();
      button.remove();
      if (typeof window.shellSyncEmptyState === "function") window.shellSyncEmptyState();
    });
    if (preferredDrawer === rec.drawerKey) toggleDrawer(rec, true, false);
  }

  window.psKeyDispatch.register("app-drawer-esc", (event) => {
    if (event.key !== "Escape" || !activeDrawer) return false;
    if (document.querySelector(".models-modal-overlay:not([hidden]), .cutout-modal-overlay:not([hidden]), #gpu-pop:not([hidden]), #activity-pop:not([hidden])")) return false;
    event.preventDefault();
    toggleDrawer(activeDrawer, false);
    return true;
  }, { phase: "capture", priority: 68 });

  function isDirectWorkbenchExtension(placement) {
    if (!placement || !placement.region) return false;
    const screen = (pfManifest?.screens || []).find((row) => row.id === placement.screenId);
    return !!(
      screen?.layout === "workbench" &&
      (pfManifest?.pages || []).some((page) => page.screen === screen.id && page.slot === "screen.workbench")
    );
  }

  function directExtensionsFor(screenId) {
    const map = directExtByScreen.get(screenId);
    return map ? [...map.values()] : [];
  }

  function editorWorkbench(screen) {
    return [...pfByPage.values()].find((page) => !page.gone && page.slot === "screen.workbench"
      && page.screenId === screen && page.wbHandlesApply && page.wbOpts.toolbar === false);
  }

  let extensionEditSeq = 0;
  function recordExtensionEdit(rec, key, before, after) {
    rec.extensionEdits ||= new Map();
    const token = `extension:${++extensionEditSeq}`;
    rec.extensionEdits.set(token, { key, before, after, base: window.psPendingBase(key),
      project: uiState.project?.path, variant: uiState.activeVariant });
    if (rec.extensionEdits.size > 128) rec.extensionEdits.delete(rec.extensionEdits.keys().next().value);
    send(rec, "wb.extensionEdit", { token });
  }

  function sendWorkbenchExtensions(rec, force = false) {
    if (rec.slot !== "screen.workbench" || !rec.hello) return;
    const drawerOpen = document.body.classList.contains("app-drawer-open");
    if (rec.sent.drawerOpen !== drawerOpen) send(rec, "layout", { drawerOpen: (rec.sent.drawerOpen = drawerOpen) });
    const kind = (typeof uiState !== "undefined" && uiState.kind) || "";
    const rows = activatedScreens.has(rec.screenId)
      ? directExtensionsFor(rec.screenId)
          .filter((ext) => !(ext.kinds.length && kind && !ext.kinds.includes(kind)))
          .map((ext) => ({
            id: ext.id,
            plugin: ext.plugin,
            owner: ext.owner,
            title: ext.title,
            slot: ext.slot,
            region: ext.region,
            frameRegion: ext.frameRegion,
            isRailTool: ext.isRailTool,
            step: ext.step,
            tool: ext.tool,
            toolSpec: ext.toolSpec,
            kinds: ext.kinds,
            scripts: ext.scripts,
            styles: ext.styles,
            rev: ext.rev,
            baseUrl: `./ext/${ext.plugin}/`,
          }))
      : [];
    const pending = window.psScreenPending(rec.screenId, undefined, false).length;
    const snapshot = JSON.stringify({ rows, pending });
    if (force || rec.sent.extensions !== snapshot) {
      rec.sent.extensions = snapshot;
      send(rec, "wb.extensions", { rows, pending });
    }
  }

  function applyWorkbenchViewport(rec, m) {
    requireWorkbenchOwner(rec);
    const viewport = plain(m.viewport);
    const { left, top, width, height } = viewport || {};
    const nextViewport = [left, top, width, height].every(Number.isFinite) ? viewport : null;
    const prev = rec.viewport;
    const vpChanged = !prev !== !nextViewport || (prev && nextViewport
      && (prev.left !== nextViewport.left || prev.top !== nextViewport.top
        || prev.width !== nextViewport.width || prev.height !== nextViewport.height));
    rec.viewport = nextViewport;
    if (vpChanged && uiState.activeMode === rec.screenId) window.positionTopOverlays?.();
  }

  function pfPlace(rec) {
    const H = window.psHost;
    const t = rec.target;

    if (rec.slot === "app.drawer") return placeDrawer(rec);

    // 1. Rail page declaring a tool: mount tool toggle button in rail, options iframe in options bar.
    if (rec.isRailTool) {
      const cfg = normalizeToolDecl(rec);
      rec.toolId = cfg.id;
      rec.target.tool = cfg.id;
      const handle = H.mountTool(null, cfg);
      rec.toolBtn = handle.btn || null;
      handle.el.appendChild(rec.box);
      rec.unmounts.push(() => H.unmountTool(cfg.id));
      return;
    }

    // 2. Screen-declared split-region slots (`rail | sidebar | viewport | options`).
    if (rec.slotDecl && !BUILTIN_SLOTS.has(rec.slot)) {
      if (typeof window.shellEnsureSlotRegion !== "function") {
        throw new Error(`slot host unavailable for '${rec.slot}'`);
      }
      const hostEl = window.shellEnsureSlotRegion(rec.slotDecl);
      if (!hostEl) throw new Error(`could not mount slot '${rec.slot}'`);
      hostEl.appendChild(rec.box);
      rec.unmounts.push(() => {
        rec.box.remove();
        window.shellSyncSplitRegions?.(rec.screenId);
      });
      return;
    }

    // 3. Built-in step, tool-options, gallery and workbench slots.
    if (rec.slot === "step.card" || rec.slot === "step.body") {
      H.placeInCard(rec.slot, t.step, rec.box, { screen: rec.screenId || "3d" });
      rec.unmounts.push(() => {
        rec.box.remove();
        window.shellSyncSplitRegions?.(rec.screenId || "3d");
      });
    } else if (rec.slot === "tool.options") {
      if (!ID.test(t.tool || "")) throw new Error("tool.options needs a tool");
      const handle = H.mountForTool(rec.box, { tool: t.tool, screen: rec.screenId || "3d" });
      rec.unmounts.push(() => handle.unmount());
    } else if (rec.slot === "screen.view") {
      rec.viewOpts = { screen: t.screen, toggles: [], draw: (el, item, view) => pfDraw(rec, el, item, view) };
      const handle = window.xsMountView(rec.viewOpts);
      rec.unmounts.push(() => handle.unmount());
    } else if (rec.slot === "screen.workbench") {
      rec.wbOpts = pfWorkbenchOpts(rec);
      const handle = window.xsMountWorkbench(rec.wbOpts);
      rec.unmounts.push(() => handle.unmount());
    } else {
      throw new Error(`no slot '${rec.slot}'`);
    }
  }

  function applyKindVisibilityToRec(rec, kind) {
    const hide = !!(rec.kinds.length && kind && !rec.kinds.includes(kind));
    if (rec.box) {
      if (hide) rec.box.dataset.kindHidden = "1";
      else delete rec.box.dataset.kindHidden;
    }
    if (rec.toolBtn) {
      if (hide) rec.toolBtn.dataset.kindHidden = "1";
      else delete rec.toolBtn.dataset.kindHidden;
    }
    if (!hide && isFrameVisible(rec)) flushDeferredSync(rec);
  }

  function syncKindVisibility(kind) {
    const k = typeof kind === "string" ? kind : (typeof uiState !== "undefined" ? uiState.kind : "") || "";
    for (const rec of pfByPage.values()) {
      if (!rec.gone) applyKindVisibilityToRec(rec, k);
    }
    window.shellSyncSplitRegions?.();
    everyFrame(sendWorkbenchExtensions);
  }

  function pfTeardown(rec) {
    if (rec.gone) return;
    rec.gone = true;
    settleOpening(rec);
    if (rec.captureInput) {
      rec.captureInput = false;
      window.psKeyDispatch?.setCapture(false, { owner: rec.id });
    }

    try {
      post(rec, { t: "ev", ev: "teardown" });
    } catch (_) {}
    pfFrames.delete(rec.win);
    pfParked.delete(rec);
    if (pfByPage.get(rec.id) === rec) pfByPage.delete(rec.id);
    if (rec.replacing) {
      pfTeardown(rec.replacing);
      rec.replacing = null;
    }
    for (const go of rec.fetchQueue.splice(0)) go();
    for (const a of rec.asks.values()) {
      clearTimeout(a.timer);
      a.reject(fail("unavailable", NO_ANSWER));
    }
    rec.asks.clear();
    const H = window.psHost;
    for (const hostId of rec.jobIds.values()) H.jobs.cancel(hostId);
    if (rec.target.step && window.psStepRunOpts?.(rec.target.step)?.frame === rec) H.setStepRun(rec.target.step, null);
    if (rec.slot === "screen.workbench") safely(rec, () => dropWorkbenchSteps(rec));
    H.pendingRemove(Array.from(rec.pendingKeys));
    rec.ro?.disconnect();
    for (const fn of rec.unmounts.reverse()) safely(rec, fn);
    rec.box.remove();
    if (rec.screenId && !rec.parked) window.shellSyncSplitRegions?.(rec.screenId);
  }

  function dropWorkbenchSteps(rec) {
    const s = typeof xsStates !== "undefined" ? xsStates.get(rec.target.screen) : null;
    if (!s) return;
    const mine = (st) => st && st.frame === rec;
    if (!s.undo.some(mine) && !s.redo.some(mine)) return;
    s.undo = s.undo.filter((st) => !mine(st));
    s.redo = s.redo.filter((st) => !mine(st));
    xsRender(rec.target.screen);
  }

  function pfRestarted(rec) {
    if (rec.gone) return;
    const now = performance.now();
    const times = (pfRebuilds.get(rec.id) || []).filter((t) => now - t < 60000);
    if (pfByPage.get(rec.id) !== rec || times.length >= MAX_REBUILDS) {
      warn(rec, "a page frame left its page; it is closed");
      return pfTeardown(rec);
    }
    times.push(now);
    pfRebuilds.set(rec.id, times);
    warn(rec, "a page frame started again; it is rebuilt");
    pfRebuild(rec);
  }

  function pfRebuild(rec) {
    pfTeardown(rec);
    const page = ((pfManifest && pfManifest.pages) || []).find((p) => p && p.id === rec.id && p.rev === rec.rev);
    if (page && !pfByPage.has(page.id)) pfCreate(page, pagePlacement(page));
  }

  function safely(rec, fn) {
    try {
      return fn();
    } catch (err) {
      warn(rec, err.message);
      return undefined;
    }
  }

  function pfMountEligiblePages() {
    const m = pfManifest;
    const pages = (m && Array.isArray(m.pages) ? m.pages : []).filter(
      (p) => p && typeof p.id === "string" && String(p.owner || "").startsWith("plugin:") && String(p.url || "").startsWith(PREFIX)
    );
    const wantFrames = new Set();
    const nextDirect = new Map(); // screenId -> Map<pageId, extEntry>
    const prevDirectPlugins = new Set();
    for (const map of directExtByScreen.values()) {
      for (const ext of map.values()) prevDirectPlugins.add(ext.plugin);
    }

    for (const p of pages) {
      const cur = pfByPage.get(p.id);
      const placement = safely(cur || { plugin: p.owner }, () => pagePlacement(p));
      if (!placement) {
        if (cur) pfTeardown(cur);
        continue;
      }
      if (isDirectWorkbenchExtension(placement)) {
        if (cur) pfTeardown(cur);
        const plugin = p.owner.startsWith("plugin:") ? p.owner.slice(7) : p.plugin || p.owner;
        const toolObj = p.tool && typeof p.tool === "object" ? p.tool : null;
        const toolId = typeof p.tool === "string" ? p.tool : (toolObj && toolObj.id) || "";
        const ext = {
          id: p.id,
          plugin,
          owner: p.owner,
          title: p.title || p.id,
          slot: p.slot,
          screenId: placement.screenId,
          region: placement.region,
          frameRegion: placement.frameRegion,
          isRailTool: placement.isRailTool,
          step: p.step || null,
          tool: toolId || null,
          toolSpec: toolObj || (toolId ? { id: toolId } : null),
          kinds: pageKindsOf(p, placement.screenId),
          scripts: Array.isArray(p.scripts) ? p.scripts.slice() : [],
          styles: Array.isArray(p.styles) ? p.styles.slice() : [],
          rev: p.rev || "1",
          capabilities: placement.capabilities.slice(),
        };
        if (!nextDirect.has(placement.screenId)) nextDirect.set(placement.screenId, new Map());
        nextDirect.get(placement.screenId).set(p.id, ext);
        continue;
      }
      wantFrames.add(p.id);
      if (placement.region && !activatedScreens.has(placement.screenId)) {
        if (cur) pfTeardown(cur);
        continue;
      }
      const sameContract = cur?.contract === pageContract(p, placement);
      if (sameContract && cur.rev === p.rev && cur.page.url === p.url) continue;
      if (!cur) {
        pfCreate(p, placement);
      } else if (sameContract && isAutoSized(cur) && !cur.isRailTool) {
        pfByPage.delete(p.id);
        pfCreate(p, placement, cur);
      } else {
        pfTeardown(cur);
        pfCreate(p, placement);
      }
    }
    for (const rec of Array.from(pfByPage.values())) {
      if (!wantFrames.has(rec.id)) pfTeardown(rec);
    }

    const nextDirectPlugins = new Set();
    for (const map of nextDirect.values()) {
      for (const ext of map.values()) nextDirectPlugins.add(ext.plugin);
    }
    directExtByScreen.clear();
    for (const [sid, map] of nextDirect) directExtByScreen.set(sid, map);

    // Drop pending edits & running jobs of any direct extension plugin that was disabled.
    for (const plugin of prevDirectPlugins) {
      if (nextDirectPlugins.has(plugin)) continue;
      const prefix = `${plugin}/`;
      const keys = window.psPendingAllKeys().filter((k) => k.startsWith(prefix));
      if (keys.length) {
        window.psHost.pendingRemove(keys);
        for (const rec of pfByPage.values()) {
          for (const k of keys) rec.pendingKeys.delete(k);
        }
      }
      for (const j of window.psHost.jobs.list(`plugin:${plugin}`)) {
        window.psHost.jobs.cancel(j.id);
      }
    }

    syncKindVisibility();
  }

  function pfSync(m) {
    pfManifest = m;
    if (typeof uiState !== "undefined" && uiState.activeMode) {
      activatedScreens.add(uiState.activeMode);
    }
    loadPluginKinds();
    pfMountEligiblePages();
  }

  document.addEventListener("pointerover", (event) => {
    for (const rec of pfByPage.values()) {
      if (rec.slot !== "screen.workbench" || rec.screenId !== uiState.activeMode || !rec.hello || rec.gone) continue;
      if (event.target !== rec.iframe) send(rec, "wb.pointerOutside");
    }
  }, true);

  function onScreenChanged(prevMode, nextMode) {
    if (nextMode) {
      activatedScreens.add(nextMode);
      pfMountEligiblePages();
    }
    for (const rec of pfByPage.values()) {
      if (rec.gone || !rec.hello) continue;
      if (!rec.region) continue;
      if (prevMode && rec.screenId === prevMode && prevMode !== nextMode) {
        send(rec, "screen.hide", { screen: prevMode });
      }
      if (nextMode && rec.screenId === nextMode) {
        flushDeferredSync(rec);
        send(rec, "screen.show", { screen: nextMode });
        if (isAutoSized(rec)) send(rec, "measure");
      }
    }
    if (nextMode) window.shellSyncSplitRegions?.(nextMode);
    for (const rec of pfByPage.values()) {
      if (rec.screenId === nextMode) {
        flushDeferredSync(rec);
        sendWorkbenchExtensions(rec);
      }
    }
  }

  // ---------------------------------------------------------------- transport

  function post(rec, msg, transfer) {
    if (!rec.win) return;
    rec.win.postMessage({ v: 2, ...msg }, "*", transfer || []);
  }
  function send(rec, ev, payload, transfer) {
    if (rec.gone || !rec.hello) return;
    post(rec, { ...(payload || {}), t: "ev", ev }, transfer);
  }
  function ask(rec, op, payload, ms, transfer) {
    if (rec.gone || (!rec.ready && !(op === "viewer.invoke" && rec.viewerReady))) {
      return Promise.reject(fail("unavailable", NO_ANSWER));
    }
    return new Promise((resolve, reject) => {
      const id = ++rec.askSeq;
      const timer = setTimeout(() => {
        rec.asks.delete(id);
        reject(fail("timeout", NO_ANSWER));
      }, ms);
      rec.asks.set(id, { resolve, reject, timer });
      post(rec, { ...(payload || {}), t: "req", id, op }, transfer);
    });
  }

  function recOf(e) {
    let rec = pfFrames.get(e.source);
    if (rec) return rec;
    for (const top of [...pfByPage.values(), ...pfParked]) {
      for (let r = top; r; r = r.replacing) {
        if (!r.gone && r.iframe.contentWindow && r.iframe.contentWindow === e.source) {
          if (r.win && r.win !== e.source) pfFrames.delete(r.win);
          r.win = e.source;
          pfFrames.set(r.win, r);
          return r;
        }
      }
    }
    return null;
  }

  window.addEventListener("message", (e) => {
    if (e.origin !== "null" || !e.source) return;
    const rec = recOf(e);
    if (!rec || rec.gone) return;
    const m = e.data;
    if (!m || typeof m !== "object" || m.v !== 2 || typeof m.t !== "string") return;
    const now = performance.now();
    if (now - rec.rate.at > 1000) rec.rate = { at: now, n: 0, logged: rec.rate.logged };
    if (++rec.rate.n > MAX_RATE) {
      if (now - rec.rate.logged > 1000) {
        rec.rate.logged = now;
        warn(rec, "too many messages");
      }
      if (m.t === "req" && Number.isInteger(m.id)) {
        post(rec, { t: "res", id: m.id, ok: false, error: errorData(fail("too_many", "Too many messages.")) });
      }
      return;
    }
    if (m.t === "ev") return onEvent(rec, m);
    if (m.t === "req") return onRequest(rec, m);
    if (m.t === "res") {
      const a = rec.asks.get(m.id);
      if (!a) return;
      rec.asks.delete(m.id);
      clearTimeout(a.timer);
      if (m.ok) a.resolve(m.value);
      else a.reject(fail("plugin", str(m.error && m.error.message, 300) || NO_ANSWER));
    }
  });

  // ---------------------------------------------------------------- frame -> studio events

  function onEvent(rec, m) {
    const ev = String(m.ev || "");
    if (ev === "hello") return onHello(rec, m);
    if (!rec.hello) return;
    const table = rec.parked ? PARKED_EVENTS : EVENTS;
    const fn = Object.hasOwn(table, ev) ? table[ev] : null;
    if (rec.parked && !fn) return;
    if (!fn || (fn.slots && !fn.slots.includes(rec.slot))) return warn(rec, `no event '${ev.slice(0, 40)}' for a ${rec.slot} page`);
    safely(rec, () => fn(rec, m));
  }

  function onHello(rec, m) {
    if (m.page && m.page !== rec.id) {
      warn(rec, "a page frame went to another page; it is closed");
      return pfTeardown(rec);
    }
    if (rec.hello) return pfRestarted(rec);
    rec.hello = true;
    send(rec, "init", {
      page: rec.id,
      slot: rec.slot,
      region: rec.frameRegion || "",
      screen: rec.screenId || "",
      target: rec.target,
      plugin: rec.plugin,
      capabilities: rec.capabilities,
      permissions: ownerPermissions(rec),
      state: data(uiState.lastSnapshot),
      version: typeof liveSync !== "undefined" ? liveSync.version : 0,
      steps: data(typeof psPipe !== "undefined" ? psPipe.steps : null),
      pendingCount: pendingCount(rec),
      tool: uiState.psTool || null,
      busy: !!uiState.busy,
      jobs: jobList(rec),
      viewer: null,
      theme: { backdrop: document.documentElement.dataset.backdrop || "" },
    });
    Object.assign(rec.sent, {
      busy: !!uiState.busy,
      tool: uiState.psTool || null,
      pending: framePendingKeys(rec, null).join("/"),
      viewer: "",
    });
  }

  function takeOver(rec) {
    if (rec.replacing) {
      pfTeardown(rec.replacing);
      rec.replacing = null;
    }
  }

  // A workbench that reports it is opening (its mount() returned a promise) keeps the launch screen up.
  function settleOpening(rec) {
    if (!rec.openWaiters.length) return;
    let outcome = null;
    if (rec.gone) outcome = { ok: false, message: NO_ANSWER };
    else if (rec.opened) outcome = rec.opened;
    else if (rec.ready && !rec.opening) outcome = { ok: true };
    if (!outcome) return;
    for (const waiter of rec.openWaiters.splice(0)) {
      if (outcome.ok) waiter.resolve();
      else waiter.reject(new Error(outcome.message || "The workbench did not open."));
    }
  }

  function workbenchOpened(screen) {
    const recs = [...pfByPage.values()].filter(rec => rec.slot === "screen.workbench" && rec.screenId === screen);
    return Promise.all(recs.map(rec => new Promise((resolve, reject) => {
      rec.openWaiters.push({ resolve, reject });
      settleOpening(rec);
    })));
  }

  const EVENTS = {
    openSteamKeyboard(rec) {
      if (document.activeElement === rec.iframe && navigator.userActivation.isActive) window.psHost.openSteamKeyboard();
    },
    log(rec, m) {
      fetch("/api/lite/plugins/log", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: rec.plugin, page: rec.id, level: str(m.level, 10), message: str(m.message, 2000) }),
      }).catch(() => {});
    },
    "wb.opening": Object.assign(rec => { rec.opening = true; }, { slots: ["screen.workbench"] }),
    "wb.opened": Object.assign((rec, m) => {
      rec.opened = bool(m.ok) ? { ok: true } : { ok: false, message: str(m.message, 2000) };
      settleOpening(rec);
    }, { slots: ["screen.workbench"] }),
    ready(rec) {
      rec.ready = true;
      settleOpening(rec);
      if (rec.drawerEl) send(rec, "drawer.visibility", { open: activeDrawer === rec });
      if (!isAutoSized(rec)) {
        rec.sized = true;
        takeOver(rec);
      }
      if (rec.isRailTool && uiState.psTool === rec.toolId) toolEvent(rec, true);
      if (rec.lastDraw) send(rec, "view.draw", rec.lastDraw);
      if (rec.slot === "screen.workbench" && uiState.activeMode === rec.target.screen) showWorkbench(rec);
      if (rec.region && rec.screenId && uiState.activeMode === rec.screenId) {
        send(rec, "screen.show", { screen: rec.screenId });
      }
      if (isFrameVisible(rec)) flushDeferredSync(rec);
    },
    size(rec, m) {
      if (!isAutoSized(rec)) return;
      const w = Math.max(0, Math.min(4000, Number(m.width) || 0));
      const h = Math.max(0, Math.min(2000, Number(m.height) || 0));
      if (isVerticalAutoSized(rec)) {
        rec.iframe.style.height = `${Math.ceil(h)}px`;
        try {
          sessionStorage.setItem(`ps.frameH:${rec.id}`, String(Math.ceil(h)));
        } catch (_) {}
      } else {
        const row = rec.box.closest(".options-row, .ps-region-options") || rec.box.parentElement;
        const free = rec.extension ? w : row ? Math.max(120, row.clientWidth - 16) : 800;
        rec.iframe.style.width = `${Math.ceil(Math.min(w, free))}px`;
        if (rec.extension && rec.isRailTool) rec.iframe.style.height = "28px";
        else if (h > 0) rec.iframe.style.height = `${Math.max(28, Math.min(Math.ceil(h), 120))}px`;
      }
      rec.sized = true;
      rec.box.classList.remove("is-sizing");
      takeOver(rec);
      if (rec.extension) everyFrame(sendWorkbenchExtensions);
      if (rec.screenId) window.shellSyncSplitRegions?.(rec.screenId);
    },
    key(rec, m) {
      if (rec.captureInput || window.psKeyDispatch?.isCaptured()) return;
      if (document.activeElement !== rec.iframe || bool(m.repeat)) return;
      const key = str(m.key, 32);
      if (!forwardable(key, bool(m.ctrl) || bool(m.meta), bool(m.shift), bool(m.alt))) return;
      const now = performance.now();
      rec.keys = rec.keys.filter((t) => now - t < 1000);
      if (rec.keys.length >= MAX_KEYS) return;
      rec.keys.push(now);
      document.dispatchEvent(
        new KeyboardEvent("keydown", {
          key,
          code: str(m.code, 32),
          ctrlKey: bool(m.ctrl),
          shiftKey: bool(m.shift),
          altKey: bool(m.alt),
          metaKey: bool(m.meta),
          bubbles: true,
          cancelable: true,
        })
      );
      if (key === "Escape" && !rec.selection) rec.iframe.blur();
    },
    toast(rec, m) {
      const now = Date.now();
      rec.toasts = rec.toasts.filter((t) => now - t < 10000);
      if (rec.toasts.length >= 5) return;
      rec.toasts.push(now);
      const text = str(m.text, 200);
      const id = m.action?.id;
      const label = str(m.action?.label, 80);
      const action = Number.isSafeInteger(id) && id > 0 && label ? {
        label,
        onClick() {
          if (!rec.gone) send(rec, "toast.action", { id });
        },
      } : null;
      if (text && typeof toast === "function") toast(text, bool(m.error), { action });
    },
    mount(rec, m) {
      if (rec.mounted) return;
      rec.mounted = true;
      if (rec.isRailTool && rec.toolBtn) {
        const { group, icon } = plain(m.presentation) || {};
        if (typeof group === "string" && /^[a-z][a-z0-9-]{0,23}$/.test(group)) rec.toolGroup = group;
        if (typeof icon === "string" && /^ps-icon-[a-z0-9-]{1,31}$/.test(icon)
            && document.getElementById(icon)?.localName === "symbol") {
          rec.toolBtn.querySelector(".ps-tool-letter, .ps-ico")?.replaceWith(window.ps.ui.icon(icon));
        }
        everyFrame(sendWorkbenchExtensions);
      }
      if (rec.target.step) {
        if (bool(m.hasArgs) || bool(m.job)) {
          const run = {
            args: bool(m.hasArgs) ? () => ask(rec, "card.args", {}, 30000).then((v) => (v && "args" in v ? v.args : {})) : null,
            job: bool(m.job),
            owner: rec.owner,
            frame: rec,
          };
          window.psHost.setStepRun(rec.target.step, run);
        }
      } else if (rec.slot === "screen.view" || rec.slot === "screen.workbench") {
        const toggles = toggleList(m.toggles);
        if (rec.slot === "screen.view") {
          rec.viewOpts.toggles = toggles;
          window.xsMountView(rec.viewOpts);
        } else {
          rec.wbOpts.toggles = toggles;
          rec.wbOpts.toolbar = m.toolbar !== false;
          rec.wbHasEdits = bool(m.edits);
          rec.wbHandlesApply = bool(m.handlesApply);
          redefineScreen(rec);
        }
      }
    },
    "step.label"(rec, m) {
      if (!rec.target.step || window.psStepRunOpts?.(rec.target.step)?.frame !== rec) return;
      window.psHost.setStepLabel(rec.target.step, str(m.text, 24));
      everyFrame(sendWorkbenchExtensions);
    },
    "tool.hint"(rec, m) {
      if (!rec.isRailTool && rec.slot !== "rail.tool") return;
      rec.hint = str(m.text, 120);
      if (uiState.psTool === rec.toolId) {
        window.psSyncTools?.();
        for (const host of pfByPage.values()) {
          if (host.slot === "screen.workbench" && host.screenId === rec.screenId) send(host, "tool.hint", { text: rec.hint });
        }
      }
    },
    "screen.suggest"(rec, m) {
      const mode = str(m.mode, 64);
      const screen = pfManifest?.screens?.find(item => item.id === mode && item.owner === rec.owner);
      if (screen) document.getElementById(`mode-tab-${mode}`)?.classList.toggle("primary", bool(m.on));
    },
    "tool.selection"(rec, m) {
      if (!rec.isRailTool && rec.slot !== "rail.tool") return;
      rec.selection = bool(m.on);
    },
    "wb.edits": Object.assign(
      (rec, m) => {
        rec.wbEdits = Math.max(0, Math.min(100000, Number(m.count) | 0));
        xsRender(rec.target.screen);
      },
      { slots: ["screen.workbench"] }
    ),
    "wb.pushUndo": Object.assign(
      (rec, m) => {
        const token = str(m.token, 40);
        if (!token || !rec.wbApi) return;
        rec.wbApi.pushUndo({
          frame: rec,
          what: str(m.what, 80) || "Change",
          undo: () => ask(rec, "wb.undo", { token }, 600000),
          redo: () => ask(rec, "wb.redo", { token }, 600000),
        });
      },
      { slots: ["screen.workbench"] }
    ),
    "wb.selection": Object.assign((rec, m) => (rec.selection = bool(m.on)), { slots: ["screen.workbench"] }),
    "wb.refresh": Object.assign((rec) => rec.wbApi?.refresh(), { slots: ["screen.workbench"] }),
    "wb.captureInput": Object.assign(
      (rec, m) => {
        const on = bool(m.on);
        rec.captureInput = on;
        if (on) {
          window.psKeyDispatch?.setCapture(true, {
            owner: rec.id,
            label: str(m.label, 48) || "Play mode",
            onEscape: (reason) => {
              rec.captureInput = false;
              send(rec, "wb.captureStopped", { reason: reason || "escape" });
            },
          });
        } else {
          window.psKeyDispatch?.setCapture(false, { owner: rec.id });
        }
      },
      { slots: ["screen.workbench"] }
    ),
    "wb.escapeCapture": Object.assign(
      () => {
        window.psKeyDispatch?.exitCapture("hotkey");
      },
      { slots: ["screen.workbench"] }
    ),
    "wb.viewport": Object.assign(
      (rec, m) => applyWorkbenchViewport(rec, m),
      { slots: ["screen.workbench"] }
    ),
    peer(rec, m) {
      const recScreen = rec.target && rec.target.screen ? String(rec.target.screen) : "";
      for (const other of pfByPage.values()) {
        if (other === rec || !other.ready) continue;
        const otherScreen = other.target && other.target.screen ? String(other.target.screen) : "";
        const sameOwner = other.owner === rec.owner;
        const sameScreen = recScreen && otherScreen && recScreen === otherScreen;
        if (sameOwner || sameScreen) {
          send(other, "peer", { data: m.data ?? null, from: rec.id, owner: rec.owner });
        }
      }
    },
  };

  function toggleList(list) {
    return (Array.isArray(list) ? list : [])
      .slice(0, 8)
      .map((t) => {
        const out = { id: str(t && t.id, 40), label: str(t && t.label, 40) };
        if (Array.isArray(t.choices)) out.choices = t.choices.slice(0, 8).map((c) => [Array.isArray(c) ? c[0] : c, str(Array.isArray(c) ? String(c[1]) : String(c), 40)]);
        else out.value = bool(t.value);
        if (Array.isArray(t.choices)) out.value = t.value;
        return out;
      })
      .filter((t) => okName(t.id));
  }

  function forwardable(key, mod, shift, alt) {
    if (key === "Escape") return true;
    if (alt) return false;
    if (mod) return /^[szy]$/i.test(key);
    return !shift && /^[a-z]$/.test(key) && window.psHost.railKeys().has(key);
  }

  // ---------------------------------------------------------------- frame -> studio requests

  async function onRequest(rec, m) {
    const id = m.id;
    if (!Number.isInteger(id)) return;
    const answer = (ok, value, transfer) => {
      if (rec.gone) {
        for (const t of transfer || []) if (t instanceof ImageBitmap) t.close();
        return;
      }
      post(rec, ok ? { t: "res", id, ok: true, value: value === undefined ? null : value } : { t: "res", id, ok: false, error: errorData(value) }, transfer);
    };
    if (!rec.hello) return answer(false, fail("bad_request", "The page hasn't started."));
    if (rec.open >= MAX_OPEN) return answer(false, fail("too_many", "Too many requests at once."));
    const op = String(m.op || "");
    // A parked page reaches its own plugin and nothing of the visible screen: the rest answers empty.
    if (rec.parked && Object.hasOwn(OPS, op) && !PARKED_OPS.includes(op)) return answer(true, null);
    const fn = Object.hasOwn(OPS, op) ? OPS[op] : null;
    if (!fn || (fn.slots && !fn.slots.includes(rec.slot))) return answer(false, fail("bad_request", `No '${op.slice(0, 40)}' for a ${rec.slot} page.`));
    rec.open += 1;
    try {
      const out = await fn(rec, m);
      if (out && out.transfer) answer(true, out.value, out.transfer);
      else answer(true, out);
    } catch (err) {
      answer(false, err);
    } finally {
      rec.open -= 1;
    }
  }

  const actor = (rec, ext = null) => `plugin:${ext ? ext.plugin : rec.plugin}`;
  const actionActor = (rec) => (rec.slot === "app.drawer" ? actor(rec) : "ui");

  function asJob(rec, a, actionId, args, owner = rec.owner) {
    if (rec.jobIds.size >= 64) throw fail("too_many", "Too many background jobs.");
    return new Promise((resolve, reject) => {
      let local = "";
      const done = (fn) => (v) => {
        rec.jobIds.delete(local);
        fn(v);
      };
      const h = window.psHost.jobs.enqueue(actionId, args, {
        label: a.title || actionId,
        owner,
        actor: actionActor(rec),
        onDone: done(resolve),
        onError: done(reject),
        onCancel: done(() => reject(fail("cancelled", "Stopped."))),
      });
      local = `call:${h.id}`;
      rec.jobIds.set(local, h.id);
    });
  }
  const slots = (fn, list) => Object.assign(fn, { slots: list });

  async function drawerJob(rec, m) {
    let path = "/api/lite/jobs";
    const opts = { headers: { "X-Polysprite-Actor": actor(rec), "Content-Type": "application/json" } };
    if (m.verb === "submit" || m.verb === "active") {
      if (typeof m.action !== "string" || !/^[a-z0-9_.-]{1,160}$/.test(m.action)) {
        throw fail("bad_request", "Invalid action ID.");
      }
      if (m.verb === "submit") {
        opts.method = "POST";
        opts.body = JSON.stringify({ action: m.action, args: toWire(plain(m.args) || {}) });
      } else {
        path += "?action=" + encodeURIComponent(m.action) + "&status=active&limit=1";
      }
    } else if (m.verb === "get" || m.verb === "cancel") {
      if (!/^job-[a-z0-9-]+$/.test(m.jobId || "")) throw fail("bad_request", "Invalid job ID.");
      path += "/" + m.jobId;
      if (m.verb === "cancel") {
        path += "/cancel";
        opts.method = "POST";
      }
    } else {
      throw fail("bad_request", "Unknown job operation.");
    }
    const res = await fetch(path, opts);
    const answer = await res.json();
    if (!res.ok) throw fail(answer.code, answer.detail, { status: res.status });
    return m.verb === "active" ? answer.jobs[0] || null : answer;
  }

  async function markDrawerScreenshot(rec, {draftId}) {
    // A full-window capture includes other frames. Require a focused user gesture.
    // Only Attach hands the capture to the requesting drawer's own actions.
    if (!permitted(rec, "agent") || !permitted(rec, "llm") ||
        activeDrawer !== rec || document.activeElement !== rec.iframe ||
        !navigator.userActivation.isActive || window.psKeyDispatch.isCaptured()) {
      throw forbidden("Open the screenshot editor from an active agent drawer.");
    }
    if (rec.screenshot) throw fail("busy", "A screenshot is already open.");
    const readAction = rec.plugin + ".screenshot_read";
    const saveAction = rec.plugin + ".screenshot_save";
    ownAction(rec, readAction);
    ownAction(rec, saveAction);
    const operation = new AbortController();
    rec.screenshot = operation;
    try {
      const opts = {actor: actor(rec)};
      const saved = draftId ? await window.psHost.call(readAction, {id: draftId, edit: true}, opts) : null;
      if (saved) saved.original = bytesOfB64(saved.original.$b64);
      if (operation.signal.aborted) return null;
      return await window.psEditScreenshot(saved, (result) => window.psHost.call(saveAction,
        toWire({...result, id: draftId, revision: saved?.revision}), opts), operation.signal);
    } finally {
      rec.screenshot = null;
    }
  }

  function framePreview(rec, target) {
    return (dataUrl, step, pv) => {
      const p = pv.progress;
      send(rec, "job.preview", {
        ...target, dataUrl, step,
        total: Number(p?.total) || 0,
        fraction: p?.fraction,
        running: p?.running,
        detail: str(p?.detail, 80),
        stage: str(pv.stage, 80),
        previewMeta: plain(pv.meta) || null,
      });
    };
  }

  // Keep replacement requests inside one progress strip and one completion notification.
  async function runFrameAction(rec, action, req) {
    const job = rec.runningAction = { action };
    try {
      for (;;) {
        let result;
        try {
          result = await window.psHost.call(action, req, { actor: actionActor(rec) });
        } catch (err) {
          if (err.code !== "cancelled" || !job.next) throw err;
          result = { interrupted: true };
        }
        if (!job.next || !result?.interrupted) return result;
        await job.next.stop;
        if (uiState.interruptedRequested || rec.gone) return result;
        req = job.next.req;
        job.next = null;
      }
    } finally {
      rec.runningAction = null;
    }
  }

  const OPS = {
    "drawer.close": slots((rec) => toggleDrawer(rec, false), ["app.drawer"]),
    "drawer.job": slots(drawerJob, ["app.drawer"]),
    "drawer.screens": slots(() => (pfManifest?.screens || []).map(({id, label, owner}) => ({id, label, owner})), ["app.drawer"]),
    "drawer.markScreenshot": slots(markDrawerScreenshot, ["app.drawer"]),
    "drawer.llm": slots(async (rec, m) => {
      if (!permitted(rec, "llm")) throw forbidden("This drawer needs the language model permission.");
      if (!/^[a-z][a-z0-9_-]{0,63}$/.test(m.task || "")) throw fail("bad_request", "Invalid model task.");
      const task = rec.plugin + "." + m.task;
      if (m.verb === "warm") return api("/llm/warm", {method: "POST", body: JSON.stringify({task})});
      if (m.verb === "progress") return api("/progress");
      if (m.verb === "configure") {
        llmOpenSettings(m.endpoint === true);
        return null;
      }
      if (m.verb === "save") await llmSave({tasks: {[task]: str(m.key, 300)}});
      else if (!["load", "current"].includes(m.verb)) throw fail("bad_request", "Unknown model operation.");
      const cfg = m.verb === "current" && llmUi.cfg ? llmUi.cfg : await llmLoad();
      const ep = cfg.endpoint || {};
      return {
        options: llmOptions(task).filter(option => option.key !== "off"),
        choice: llmTaskKey(task), resolved: llmResolved(task), default: cfg.default, state: llmTaskState(task),
        // An endpoint sees images unless its server has said it can't (the kernel asks it and learns from a refusal).
        vision: llmResolved(task).startsWith("e:") ? ep.vision?.[llmResolved(task).slice(2)] !== false : llmBuiltin(llmResolved(task))?.vision === true,
        evict: ep.local_llm_evict,
      };
    }, ["app.drawer"]),
    "drawer.revert": slots(async (rec, m) => {
      if (!permitted(rec, "agent")) throw forbidden("Reverting an agent change needs the agent permission.");
      const name = str(m.name, 64);
      const snapshot = str(m.snapshot, 128);
      if (!name || !snapshot) throw fail("bad_request", "The edit has no saved snapshot.");
      const res = await fetch("/api/lite/plugins/dev/revert", {
        method: "POST", headers: {"X-Polysprite-Actor": "agent", "Content-Type": "application/json"},
        body: JSON.stringify({name, snapshot_id: snapshot}),
      });
      const result = await res.json();
      if (!res.ok) throw fail(result.code, result.detail, {status: res.status});
      await window.psRefreshManifest();
      return result;
    }, ["app.drawer"]),
    async call(rec, m) {
      const ext = resolveExt(rec, m.extPlugin);
      const a = ownAction(rec, m.action, ext ? ext.plugin : null);
      const req = m.req === null || m.req === undefined ? null : toWire(plain(m.req) || {});
      if (a.long) return fromWire(data(await asJob(rec, a, m.action, req || {}, ext ? ext.owner : rec.owner)));
      const out = await window.psHost.call(m.action, req, { actor: actionActor(rec) });
      if (a.effect !== "read" && out && out.project && typeof uiState !== "undefined") {
        const p = out.project;
        const name = p.name || p.title || (p.path ? String(p.path).split("/").pop() : "");
        uiState.project = { ...(uiState.project || {}), ...p, ...(name ? { name } : {}) };
        if (typeof renderProjectStatus === "function") renderProjectStatus();
      }
      // The result goes to the page alone; its Undo and Saved come from the window's state.
      if (a.effect === "project") liveSyncChanged();
      return fromWire(data(out));
    },
    async runJob(rec, m) {
      const ext = resolveExt(rec, m.extPlugin);
      const a = ownAction(rec, m.action, ext ? ext.plugin : null);
      const run = str(m.run, 20);
      const req = plain(m.req) ? toWire(m.req) : null;
      if (m.replace) {
        requireWorkbenchOwner(rec);
        if (!navigator.userActivation.isActive) throw forbidden("Click to replace the running job.");
        const job = rec.runningAction;
        if (!job || job.action !== m.action || job.next || uiState.interruptedRequested) return false;
        const stop = api("/jobs/stop", { method: "POST", body: "{}" });
        job.next = { req, stop };
        try {
          await stop;
          return true;
        } catch (err) {
          job.next = null;
          throw err;
        }
      }
      const out = await window.psHost.runJob(str(m.label, 80), () => runFrameAction(rec, m.action, req), null, {
        syncState: m.syncState !== false,
        rethrow: true,
        toast: m.toast !== false,
        toastDone: str(m.toastDone, 200) || undefined,
        onPreview: bool(m.preview) ? framePreview(rec, { run }) : undefined,
      });
      if (a.effect === "project" && (m.syncState === false || !out?.project)) liveSyncChanged();
      return fromWire(data(out));
    },
    "jobs.enqueue"(rec, m) {
      const ext = resolveExt(rec, m.extPlugin);
      const pluginName = ext ? ext.plugin : rec.plugin;
      const owner = ext ? ext.owner : rec.owner;
      ownAction(rec, m.action, ext ? ext.plugin : null);
      const local = str(m.job, 20);
      if (!local || rec.jobIds.size >= 64) throw fail("too_many", "Too many background jobs.");
      if (rec.jobIds.has(local)) throw fail("bad_request", `A job '${local}' is already running.`);
      const key = `${pluginName}/${str(m.key, 80) || local}`;
      const ev = (status, extra) => send(rec, "job", { id: local, status, ...(extra || {}) });
      const args = toWire(plain(m.args) || {});
      const h = window.psHost.jobs.enqueue(m.action, args, {
        key,
        label: str(m.label, 80) || m.action,
        owner,
        actor: actionActor(rec),
        onProgress: (fraction, stage) => ev("running", { fraction: Number(fraction) || 0, stage: str(stage, 80) }),
        onDone: (result) => {
          rec.jobIds.delete(local);
          const got = fromWire(data(result));
          send(rec, "job", { id: local, status: "done", result: got.value }, got.transfer);
        },
        onError: (err) => {
          rec.jobIds.delete(local);
          ev("failed", { error: errorData(err) });
        },
        onCancel: () => {
          rec.jobIds.delete(local);
          ev("cancelled");
        },
        onPreview: bool(m.preview) ? framePreview(rec, { id: local }) : undefined,
      });
      rec.jobIds.set(local, h.id);
      return { id: local, key: key.slice(pluginName.length + 1) };
    },
    "jobs.cancel"(rec, m) {
      const ext = resolveExt(rec, m.extPlugin);
      const pluginName = ext ? ext.plugin : rec.plugin;
      const owner = ext ? ext.owner : rec.owner;
      const own = window.psHost.jobs.list(owner);
      if (bool(m.all)) {
        own.forEach((j) => window.psHost.jobs.cancel(j.id));
        return own.length;
      }
      const k = str(m.idOrKey, 100);
      const hostId = rec.jobIds.get(k) || (own.find((j) => j.id === k || j.key === `${pluginName}/${k}`) || {}).id;
      return hostId ? window.psHost.jobs.cancel(hostId) : false;
    },
    async navigate(rec, m) {
      const mode = str(m.mode, 64);
      const variant = str(m.outfit || m.variant, 64) || undefined;
      if (mode === "guide") {
        if (typeof openGuide === "function") openGuide();
        return true;
      }
      if (mode === "models") {
        if (!permitted(rec, "llm") && !permitted(rec, "gpu")) throw forbidden("Only a plugin that uses models opens the Models window.");
        if (m.group === "llm") {
          const cfg = llmUi.cfg || await llmLoad();
          if (!cfg.has_builtin) {
            llmOpenSettings(!cfg.endpoint.endpoint);
            return true;
          }
        }
        if (typeof openModelsModal === "function") openModelsModal(true, str(m.group, 64) || null);
        return true;
      }
      const screens = (pfManifest && pfManifest.screens) || [];
      if (!screens.some((s) => s && s.id === mode)) throw fail("not_found", `No screen '${mode}'.`);
      return !!(await window.psHost.navigate(mode, { variant }));
    },
    async confirm(_rec, m) {
      return await window.psHost.confirm(plain(m.opts) || {});
    },
    async "wb.pending.apply"(rec, m) {
      requireWorkbenchOwner(rec);
      if (!navigator.userActivation.isActive) throw forbidden("Click Apply to change the project.");
      const actionOrder = Array.isArray(m.actionOrder) ? m.actionOrder.slice(0, 16).map(id => str(id, 80)) : [];
      actionOrder.forEach(id => ownAction(rec, id));
      const result = await window.psPendingApplyKeys(window.psScreenPending(rec.screenId, undefined, false),
        { returnResults: true, actionOrder });
      if (result.interrupted) return { interrupted: true };
      const partial = (result.applied || []).find(row => row.result?.partial && action(row.action)?.owner === rec.owner)?.result;
      return partial ? { partial: true, failed_step: str(partial.failed_step, 80),
        error: { detail: str(partial.error?.detail, 500) } } : null;
    },
    "wb.pending.discard"(rec) {
      requireWorkbenchOwner(rec);
      if (!navigator.userActivation.isActive) throw forbidden("Click Discard to change pending edits.");
      for (const key of window.psScreenPending(rec.screenId, undefined, false)) {
        window.psPendingRestore(key, window.psPendingBase(key));
      }
      return true;
    },
    "preferences"(rec, m) {
      const ext = resolveExt(rec, m.extPlugin);
      const pluginName = ext ? ext.plugin : rec.plugin;
      const key = str(m.key, 80);
      if (!/^[a-zA-Z0-9_.-]{1,80}$/.test(key)) throw fail("bad_request", "Invalid preference name.");
      const name = "ps.preference." + pluginName + "." + key;
      if (typeof m.value !== "string") return localStorage.getItem(name);
      localStorage.setItem(name, m.value.slice(0, 1000));
      return true;
    },
    "job.stop"(rec) {
      requireWorkbenchOwner(rec);
      if (!navigator.userActivation.isActive) throw forbidden("Click Stop to cancel the running job.");
      return sendInterrupt();
    },
    "theme.backdrop"(rec, m) {
      requireWorkbenchOwner(rec);
      // Picking a color takes longer than a click stays active.
      if (!navigator.userActivation.hasBeenActive || !window.psBackdrop.valid(m.name)) {
        throw forbidden("Choose a backdrop in the workspace.");
      }
      return window.PolyspriteTheme.setBackdrop(m.name);
    },
    "wb.extensions.get"(rec) {
      requireWorkbenchOwner(rec);
      sendWorkbenchExtensions(rec, true);
      return true;
    },
    "wb.extensionEdit.restore"(rec, m) {
      requireWorkbenchOwner(rec);
      const edit = rec.extensionEdits?.get(str(m.token, 50));
      if (!edit || edit.base !== window.psPendingBase(edit.key)
          || edit.project !== uiState.project?.path || edit.variant !== uiState.activeVariant) return false;
      window.psPendingRestore(edit.key, m.after === true ? edit.after : edit.before);
      return true;
    },
    "steps.methods"(rec) {
      requireWorkbenchOwner(rec);
      return window.psHost.call("/steps/methods");
    },
    "steps.choose"(rec, m) {
      requireWorkbenchOwner(rec);
      if (!navigator.userActivation.isActive) throw forbidden("Choose a method in the workspace.");
      return window.psHost.call("/steps/methods", { step: m.step, method: m.method });
    },
    // A step whose page mounted with { args, job } (ps.mount): the workbench asks it for the run's arguments
    // (null: the page says not now), then runs the step as a job the header shows and Stops.
    async "steps.pageArgs"(rec, m) {
      requireWorkbenchOwner(rec);
      const run = window.psStepRunOpts?.(str(m.step, 64));
      if (!run) return { page: false };
      const args = run.args ? await run.args() : {};
      return { page: true, job: !!run.job, args: args === false ? null : plain(args) };
    },
    async "steps.pageJob"(rec, m) {
      requireWorkbenchOwner(rec);
      const step = str(m.step, 64);
      const ext = resolveExt(rec, m.extPlugin);
      const run = window.psStepRunOpts?.(step);
      const jobOwner = ext ? ext.owner : (run && run.job ? run.owner : null);
      if (!jobOwner) throw fail("bad_request", "This step's page does not run it as a job.");
      // the header shows it (label, progress, Stop) like any other run
      setBusy(true, str(m.label, 80) || "Running step…", "plugin");
      try {
        return await new Promise((resolve, reject) => {
          window.psHost.jobs.enqueue("pipeline.step.run", { step, args: toWire(plain(m.args) || {}) }, {
            label: str(m.label, 80), owner: jobOwner,
            onDone: () => resolve(true),
            onError: (err) => reject(fail("failed", (err && err.message) || "The step failed.")),
            onCancel: () => resolve(false),
          });
        });
      } finally {
        setBusy(false);
      }
    },
    "steps.run"(rec, m) {
      requireWorkbenchOwner(rec);
      if (!navigator.userActivation.isActive) throw forbidden("Click the step to run it.");
      const step = str(m.step, 80);
      const label = str(m.label, 80) || `${step || "Running step"}…`;
      return window.psHost.runJob(label, "/steps/run", { step, args: plain(m.args) || {} }, {
        syncState: false,
        rethrow: true,
        toast: false,
      });
    },
    "pending.add"(rec, m) {
      const ext = resolveExt(rec, m.extPlugin);
      const pluginName = ext ? ext.plugin : rec.plugin;
      ownAction(rec, m.action, ext ? ext.plugin : null);
      const key = str(m.key, 80);
      if (!/^[A-Za-z0-9_.:-]{1,80}$/.test(key)) throw fail("bad_request", "ps.pending.add: key is letters, digits, - _ . :");
      const tool = m.tool === null || m.tool === undefined ? null : str(m.tool, 64);
      if (tool && !ownTool(rec, tool, ext ? ext.plugin : null)) throw forbidden(`'${tool}' isn't one of this plugin's tools.`);
      const screen = m.screen === null || m.screen === undefined ? (rec.screenId || null) : str(m.screen, 64);
      if (screen && !ID.test(screen)) throw fail("bad_request", "ps.pending.add: invalid screen id.");
      const item = m.item === null || m.item === undefined ? null : str(m.item, 80);
      const hostKey = `${pluginName}/${key}`;
      const editor = ext && editorWorkbench(screen);
      const ok = window.psHost.pendingAdd({
        key: hostKey,
        label: str(m.label, 80) || key,
        value: m.value ?? null,
        previous: m.previous ?? null,
        action: m.action,
        plugin: pluginName,
        tool,
        step: str(m.step, 64) || null,
        screen,
        item,
        recordHistory: editor ? (before, after) => recordExtensionEdit(editor, hostKey, before, after) : null,
        args: (value) =>
          ask(rec, "pending.args", { key, extPlugin: ext ? ext.plugin : null, value }, 10000).then(
            (v) => toWire(plain(v && v.args) || {}),
            () => {
              throw fail("unavailable", NO_ANSWER);
            }
          ),
        show: (value) => send(rec, "pending.show", { key, extPlugin: ext ? ext.plugin : null, value }),
      });
      if (ok) rec.pendingKeys.add(hostKey);
      pushPending(rec);
      return !!ok;
    },
    "pending.restore"(rec, m) {
      const ext = resolveExt(rec, m.extPlugin);
      const pluginName = ext ? ext.plugin : rec.plugin;
      const key = `${pluginName}/${str(m.key, 80)}`;
      if (!rec.pendingKeys.has(key)) return false;
      window.psPendingRestore(key, m.base ? window.psPendingBase(key) : m.value ?? null);
      return true;
    },
    "pending.drop"(rec, m) {
      const ext = resolveExt(rec, m.extPlugin);
      const keys = framePendingKeys(rec, m.keys, ext ? ext.plugin : null);
      window.psPendingDrop(keys);
      for (const key of keys) rec.pendingKeys.delete(key);
      return true;
    },
    async "pending.apply"(rec, m) {
      const ext = resolveExt(rec, m.extPlugin);
      const keys = framePendingKeys(rec, m.keys, ext ? ext.plugin : null);
      return window.psPendingApplyKeys(keys);
    },
    async "history.step"(_rec, m) {
      if (!navigator.userActivation.isActive) throw forbidden("Click Undo or Redo to change the project.");
      const path = m.direction === "undo" ? "/undo" : m.direction === "redo" ? "/redo" : null;
      if (!path) throw fail("bad_request", "Choose Undo or Redo.");
      const out = await window.psHost.call(path, {});
      if (typeof applySessionSnapshot === "function") {
        const st = await api("/state").catch(() => null);
        if (st) await applySessionSnapshot(st);
      }
      return out;
    },
    "tool.select"(rec, m) {
      const id = m.tool === null || m.tool === undefined ? null : str(m.tool, 64);
      if (id && !ownTool(rec, id)) throw forbidden(`'${id}' isn't one of this plugin's tools.`);
      if (!id && !ownTool(rec, uiState.psTool || "")) {
        requireWorkbenchOwner(rec);
        return false;
      }
      window.psHost.selectTool(id);
      return true;
    },
    "export.reveal"(_rec, m) {
      const file = str(m.file, 160);
      if (!navigator.userActivation.isActive || !file || /[/\\]/.test(file)) throw forbidden("Click Show in Folder beside the export.");
      return window.openAppFolder("exports", file);
    },
    async "asset.get"(rec, m) {
      const ext = resolveExt(rec, m.extPlugin);
      const url = assetUrl(rec, m.url, ext ? ext.plugin : null);
      const download = m.as === "download";
      if (download && !navigator.userActivation.isActive) {
        throw forbidden("Click Download to save a file.");
      }
      await assetTurn(rec);
      const loadingModel = m.as === "bytes" && hasViewerCap(rec) && url.split("?")[0].endsWith(".glb");
      if (loadingModel) setBusy(true, "Loading the model…", "viewer_load");
      let held = 0;
      const hold = (n) => {
        if (n > MAX_ASSET) throw fail("too_many", "That file is too big.");
        if (n <= held) return;
        if (rec.assetBytes - held + n > ASSET_BUDGET) throw fail("too_many", "Too many files on their way at once.", { retryable: true });
        rec.assetBytes += n - held;
        held = n;
      };
      try {
        if (rec.gone) throw fail("unavailable", NO_ANSWER);
        let res;
        try {
          res = await fetch(url, { headers: { "X-Polysprite-Actor": actor(rec, ext) } });
        } catch (_) {
          throw fail("offline", "Can't reach the app. It may be restarting.", { status: 0, retryable: true });
        }
        if (!res.ok) {
          let body = null;
          try {
            body = await res.json();
          } catch (_) {}
          throw fail((body && body.code) || (res.status === 404 ? "not_found" : "bad_request"), (body && body.detail) || `HTTP ${res.status}`, { status: res.status });
        }
        hold(Number(res.headers.get("content-length")) || 0);
        const blob = await res.blob();
        hold(blob.size);
        if (rec.gone) throw fail("unavailable", NO_ANSWER);
        if (download) {
          const file = /filename="([^"]+)"/i.exec(res.headers.get("content-disposition") || "")?.[1];
          const filename = (file || str(m.filename, 120) || url.split("?")[0].split("/").pop())
            .replace(/[\\/:*?"<>|\x00-\x1f]/g, "_");
          const href = URL.createObjectURL(blob);
          const link = document.createElement("a");
          link.href = href;
          link.download = filename;
          document.body.append(link);
          link.click();
          link.remove();
          window.PolyspriteTheme.showBoxed({ name: filename });
          setTimeout(() => URL.revokeObjectURL(href), 60_000);
          return true;
        }
        if (m.as === "bitmap") {
          const bitmap = await createImageBitmap(blob);
          if (rec.gone) {
            bitmap.close();
            throw fail("unavailable", NO_ANSWER);
          }
          return { value: { bitmap }, transfer: [bitmap] };
        }
        const bytes = await blob.arrayBuffer();
        return { value: { bytes, type: blob.type || "" }, transfer: [bytes] };
      } finally {
        rec.assetBytes -= held;
        assetDone(rec);
        if (loadingModel) setBusy(false);
      }
    },

    "wb.toolbar": slots((rec, m) => {
      if (!rec.wbApi) throw fail("unavailable", "The workbench isn't up.");
      if (Array.isArray(m.items)) toolbarSet(rec, m.items);
      else toolbarUpdate(rec, str(m.item, 40), plain(m.patch) || {});
      return true;
    }, ["screen.workbench"]),
    "wb.view": slots((rec, m) => {
      if (!rec.wbApi) throw fail("unavailable", "The workbench isn't up.");
      const key = str(m.key, 40);
      if (!okName(key)) throw fail("bad_request", "A view key is letters, digits, - _ . :");
      rec.wbApi.setView(key, data(m.value));
      return true;
    }, ["screen.workbench"]),
    "wb.select": slots((rec, m) => {
      if (!rec.wbApi) throw fail("unavailable", "The workbench isn't up.");
      if (bool(m.newest)) rec.wbApi.selectNewest();
      else rec.wbApi.selectResult(m.item === null || m.item === undefined ? null : str(m.item, 80));
      return true;
    }, ["screen.workbench"]),
  };

  function ownTool(rec, id, extPlugin = null) {
    const pluginName = extPlugin || rec.plugin;
    const prefix = pluginName.replace(/-/g, "_");
    return !!id && (id === prefix || id.startsWith(`${prefix}.`) || id === pluginName || id.startsWith(`${pluginName}.`));
  }
  function brushId(rec, id) {
    if (!ID.test(typeof id === "string" ? id : "")) throw fail("bad_request", "A brush id is letters, digits, - _ . :");
    return `${rec.plugin}.${id}`;
  }
  const colorOf = (c) => (typeof c === "number" && Number.isFinite(c) ? c : /^#[0-9a-f]{3,8}$/i.test(str(c, 9)) ? c : undefined);
  const kindsOf = (k) => (Array.isArray(k) ? k.map((x) => str(x, 40)).filter(Boolean) : null);

  function rows(list) {
    const bad = () => fail("bad_request", "Stamp rows are [[x, y, z, r], ...].");
    if (!Array.isArray(list) || list.length > 100000) throw bad();
    const out = new Array(list.length);
    for (let i = 0; i < list.length; i++) {
      const r = list[i];
      if (!Array.isArray(r) || r.length < 4 || r.length > 8) throw bad();
      const v = Array.from(r);
      if (!v.every((x) => typeof x === "number" && Number.isFinite(x))) throw bad();
      out[i] = v;
    }
    return out;
  }

  function assetTurn(rec) {
    if (rec.fetching < MAX_FETCHES) {
      rec.fetching += 1;
      return Promise.resolve();
    }
    if (rec.fetchQueue.length >= MAX_WAITING) return Promise.reject(fail("too_many", "Too many files asked for at once.", { retryable: true }));
    return new Promise((resolve) => rec.fetchQueue.push(resolve));
  }
  function assetDone(rec) {
    const next = rec.fetchQueue.shift();
    if (next) next();
    else rec.fetching -= 1;
  }

  function modeKeysOf(keys, modes) {
    const k = plain(keys);
    if (!k) return null;
    const ids = new Set(modes.map((x) => x.id));
    const out = {};
    for (const mod of ["ctrl", "shift", "alt"]) {
      const map = plain(k[mod]);
      if (!map) continue;
      out[mod] = {};
      for (const [from, to] of Object.entries(map)) if (ids.has(from) && ids.has(to)) out[mod][from] = to;
    }
    return out;
  }

  const OWN_FILE = /^ui(\/[A-Za-z0-9_][A-Za-z0-9_.-]*){1,16}$/;
  function ownFilesBase(rec) {
    const u = String(rec.page.url || "");
    if (u.includes("/page/")) return `${u.split("/page/", 1)[0]}/p/${rec.plugin}/`;
    const slash = u.lastIndexOf("/");
    return slash >= 0 ? u.slice(0, slash + 1) : PREFIX;
  }
  function assetUrl(rec, raw, extPlugin = null) {
    const url = str(raw, 1000);
    const pluginName = extPlugin || rec.plugin;
    if (OWN_FILE.test(url)) {
      const base = ownFilesBase(rec);
      if (extPlugin) return `${base}ext/${extPlugin}/${url.replace(/^ui\//, "")}`;
      return base.includes(`/p/${rec.plugin}/`) ? base + url : base + url.replace(/^ui\//, "");
    }
    if (!url.startsWith("/api/") || /[\\#]/.test(url)) throw forbidden("Not an address a plugin can read.");
    const path = url.split("?", 1)[0];
    if (/\/\.\.?(\/|$)|%2f|%5c|%2e/i.test(path)) throw forbidden("Not an address a plugin can read.");
    if (path.startsWith(`/api/plugins/${pluginName}/`)) return url;
    const resultOwner = /^\/api\/lite\/results\/([^/]+)\/[^/]+\/[^/]+\/image$/.exec(path)?.[1];
    if (resultOwner === pluginName) return url;
    if (/^\/api\/lite\/jobs\/job-[a-z0-9-]+\/files\/[^/]+$/.test(path) && !url.includes("?")) return url;
    if (path.startsWith(ownFilesBase(rec)) && !url.includes("?")) return url;
    if (path === "/api/lite/library/asset") {
      if (!permitted(rec, "library", extPlugin)) throw forbidden("Other projects need the library permission.");
      return url;
    }
    for (const r of (pfManifest && pfManifest.asset_routes) || []) {
      const re = new RegExp(`^${r.pattern.split("/").map((s) => (s.startsWith("{*") ? ".+" : s.startsWith("{") ? "[^/]+" : s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))).join("/")}$`);
      if (!re.test(path)) continue;
      if ((r.scope === "library" || r.needs === "library") && !permitted(rec, "library", extPlugin)) {
        throw forbidden("Other projects need the library permission.");
      }
      return url;
    }
    throw forbidden("Not an address a plugin can read.");
  }

  // ---------------------------------------------------------------- screens (workbench & gallery)

  function itemData(it) {
    return it ? { id: str(String(it.id), 80), label: str(String(it.label || ""), 120), full: str(it.full, 400), rec: data(it.rec) } : null;
  }

  function attach(rec, el) {
    if (!el || rec.box.parentElement === el) return;
    if (rec.box.parentElement) return warn(rec, "a frame isn't moved once placed");
    el.appendChild(rec.box);
  }

  function pfDraw(rec, el, item, view) {
    attach(rec, el);
    rec.lastDraw = { item: itemData(item), view: data(view) || {} };
    if (rec.ready) send(rec, "view.draw", rec.lastDraw);
  }

  function redefineScreen(rec) {
    const sc = (typeof xsManifestScreens !== "undefined" ? xsManifestScreens : []).find((s) => s.id === rec.target.screen);
    if (sc) xsDefinePluginScreen(sc, false);
    xsRefresh(rec.target.screen);
  }

  function showWorkbench(rec) {
    flushDeferredSync(rec);
    send(rec, "wb.show");
    if (rec.ready) rec.iframe.focus();
  }

  function pfWorkbenchOpts(rec) {
    let discardSeq = 0;
    return {
      screen: rec.target.screen,
      toggles: [],
      mount(wb) {
        rec.wbApi = wb;
        attach(rec, wb.root);
      },
      edits: {
        count: () => rec.wbEdits,
        shown: () => rec.wbHasEdits,
        discard: () => {
          const token = `d${++discardSeq}`;
          ask(rec, "wb.discard", { token }, 30000).catch((err) => warn(rec, err.message));
          return () => ask(rec, "wb.restore", { token }, 30000);
        },
        apply: () => ask(rec, "wb.apply", {}, 600000),
      },
      onEscape: () => pfEscape(rec),
      onShow: () => showWorkbench(rec),
      onHide: () => {
        if (rec.captureInput) {
          rec.captureInput = false;
          window.psKeyDispatch?.setCapture(false, { owner: rec.id });
        }
        send(rec, "wb.hide");
      },
      onToggle: (key, value, view) => send(rec, "wb.toggle", { key: str(key, 40), value: data(value), view: data(view) }),
      onSelectResult: (it, view) => send(rec, "wb.selectResult", { item: itemData(it), view: data(view) }),
      onReuseResult: (it) => send(rec, "wb.reuse", { item: itemData(it) }),
    };
  }

  function pfEscape(rec) {
    if (!rec.selection || !rec.ready) return false;
    ask(rec, "escape", {}, 300).catch(() => {});
    return true;
  }

  function toolbarSet(rec, items) {
    const bar = rec.wbApi.toolbar;
    bar.replaceChildren();
    rec.tb = new Map();
    for (const it of items.slice(0, 24)) {
      const el = toolbarItem(rec, plain(it) || {});
      if (!el) continue;
      bar.appendChild(el);
      if (it.id) rec.tb.set(String(it.id), { el, kind: it.kind || "button" });
    }
  }

  function toolbarItem(rec, it) {
    const id = str(it.id, 40);
    const kind = it.kind || "button";
    const tell = (payload) => send(rec, "toolbar", { id, ...payload });
    let el;
    if (kind === "sep") {
      el = document.createElement("span");
      el.className = "edit-bar-sep";
      return el;
    }
    if (kind === "label") {
      el = document.createElement("span");
      el.className = "wb-label";
      el.textContent = str(it.text, 40);
      return el;
    }
    if (!ID.test(id)) return null;
    if (kind === "button" || kind === "toggle") {
      el = PsUi.hudButton(str(it.label, 40), { title: str(it.title, 120) || undefined });
      if (bool(it.primary)) el.classList.add("primary");
      el.classList.toggle("active", kind === "toggle" ? bool(it.value) : bool(it.active));
      el.disabled = bool(it.disabled);
      el.addEventListener("click", () => {
        if (kind === "toggle") {
          const on = !el.classList.contains("active");
          el.classList.toggle("active", on);
          tell({ value: on });
        } else tell({});
      });
    } else if (kind === "segmented") {
      el = PsUi.segmented((Array.isArray(it.choices) ? it.choices : []).slice(0, 8).map((c) => ({ id: c[0], label: str(String(c[1]), 40) })), {
        value: it.value,
        label: str(it.label, 40),
        onChange: (v) => tell({ value: v }),
      });
    } else if (kind === "select") {
      el = PsUi.select((Array.isArray(it.choices) ? it.choices : []).slice(0, 64).map((c) => ({ id: c[0], label: str(String(c[1]), 60) })), {
        value: it.value,
        onChange: (v) => tell({ value: v }),
      });
      if (it.label) el.setAttribute("aria-label", str(it.label, 40));
    } else if (kind === "text") {
      el = document.createElement("input");
      el.type = "text";
      el.className = "wb-text";
      el.value = str(it.value, 200);
      el.placeholder = str(it.placeholder, 60);
      if (Number(it.width) > 0) el.style.width = `${Math.min(400, Number(it.width))}px`;
      if (it.label) el.setAttribute("aria-label", str(it.label, 40));
      if (it.title) el.title = str(it.title, 120);
      el.addEventListener("change", () => tell({ value: el.value }));
      el.addEventListener("keydown", (e) => e.key === "Enter" && tell({ value: el.value, enter: true }));
    } else if (kind === "status") {
      el = document.createElement(bool(it.clickable) ? "button" : "span");
      el.className = bool(it.clickable) ? "hud-btn wb-status" : "wb-status";
      if (bool(it.clickable)) {
        el.type = "button";
        el.addEventListener("click", () => tell({}));
      }
      el.append(document.createElement("i"), document.createElement("span"));
      statusPaint(el, it);
    } else return null;
    el.dataset.wbItem = id;
    return el;
  }

  function toolbarUpdate(rec, id, patch) {
    const t = rec.tb && rec.tb.get(id);
    if (!t) throw fail("not_found", `No toolbar item '${id}'.`);
    const el = t.el;
    if (t.kind === "status") return statusPaint(el, patch);
    if ("label" in patch && el.tagName === "BUTTON") el.textContent = str(patch.label, 40);
    if ("choices" in patch && t.kind === "segmented" && Array.isArray(patch.choices)) {
      for (const c of patch.choices.slice(0, 8)) {
        const b = Array.isArray(c) ? Array.from(el.querySelectorAll("button")).find((x) => x.dataset.id === String(c[0])) : null;
        if (b) b.textContent = str(String(c[1]), 40);
      }
    }
    if ("disabled" in patch && "disabled" in el) el.disabled = bool(patch.disabled);
    if ("active" in patch) el.classList.toggle("active", bool(patch.active));
    if ("value" in patch) {
      if (t.kind === "toggle") el.classList.toggle("active", bool(patch.value));
      else if (typeof el.setValue === "function") el.setValue(patch.value);
      else if ("value" in el) el.value = String(patch.value ?? "");
    }
  }

  const TONES = ["busy", "ok", "warn", "error"];
  function statusPaint(el, it) {
    if ("text" in it) el.lastChild.textContent = str(it.text, 120);
    if ("tone" in it) el.dataset.tone = TONES.includes(it.tone) ? it.tone : "";
    if ("title" in it) el.title = str(it.title, 120);
  }

  // ---------------------------------------------------------------- push updates (zero polling!)

  function pendingCount(rec) {
    return window.psHost.pendingCount(`${rec.plugin}/`);
  }
  function jobList(rec) {
    const owners = new Set([rec.owner]);
    if (rec.slot === "screen.workbench") {
      for (const ext of directExtensionsFor(rec.screenId)) owners.add(ext.owner);
    }
    const out = [];
    for (const owner of owners) {
      const pluginName = owner.startsWith("plugin:") ? owner.slice(7) : owner;
      for (const j of window.psHost.jobs.list(owner)) {
        out.push({
          id: j.id,
          owner,
          plugin: pluginName,
          key: String(j.key || "").startsWith(`${pluginName}/`) ? j.key.slice(pluginName.length + 1) : j.key,
          label: j.label,
          status: j.status,
          fraction: j.fraction,
          position: j.position,
        });
      }
    }
    return out;
  }
  function everyFrame(fn) {
    for (const rec of pfParked) if (rec.hello && !rec.gone) safely(rec, () => fn(rec));
    for (const top of pfByPage.values()) {
      for (let rec = top; rec; rec = rec.replacing) if (rec.hello && !rec.gone) safely(rec, () => fn(rec));
    }
  }

  function toolEvent(rec, on) {
    const tool = uiState.psTool || null;
    if (rec.sent.tool !== tool) send(rec, "tools", { active: (rec.sent.tool = tool) });
    send(rec, "tool", { active: on });
    if (on && isAutoSized(rec)) send(rec, "measure");
  }

  function pushPending(rec) {
    const allKeys = framePendingKeys(rec, null);
    const keys = allKeys.filter((k) => k.startsWith(`${rec.plugin}/`)).map((key) => key.slice(rec.plugin.length + 1));
    const sig = allKeys.join("/");
    if (rec.sent.pending !== sig) {
      rec.sent.pending = sig;
      send(rec, "pending", { count: keys.length, keys, allKeys });
    }
  }

  function framePendingKeys(rec, wanted, extPlugin = null) {
    const prefix = `${extPlugin || rec.plugin}/`;
    const select = Array.isArray(wanted) ? new Set(wanted.map((key) => `${prefix}${str(key, 80)}`)) : null;
    return window.psPendingAllKeys().filter((key) => rec.pendingKeys.has(key) && (!extPlugin || key.startsWith(prefix)) && (!select || select.has(key)));
  }

  function pushAllPending() {
    everyFrame(pushPending);
    everyFrame(sendWorkbenchExtensions);
  }

  function pushAllBusy() {
    const busy = !!uiState.busy;
    everyFrame((rec) => {
      if (rec.sent.busy !== busy) send(rec, "busy", { on: (rec.sent.busy = busy) });
    });
  }

  function pushAllTools() {
    const tool = uiState.psTool || null;
    everyFrame((rec) => {
      if (rec.sent.tool !== tool) send(rec, "tools", { active: (rec.sent.tool = tool) });
    });
  }

  function isFrameVisible(rec) {
    if (!rec || rec.gone) return false;
    if (rec.parked) return true;
    if (rec.box && rec.box.dataset.kindHidden === "1") return false;
    if (rec.drawerEl) return activeDrawer === rec;
    if (rec.screenId) {
      const active = typeof uiState !== "undefined" ? uiState.activeMode : null;
      return !active || rec.screenId === active;
    }
    return true;
  }

  function flushDeferredSync(rec) {
    if (!rec || rec.gone || !rec.hello) return;
    if (rec.pendingState) {
      const payload = rec.pendingState;
      rec.pendingState = null;
      send(rec, "state", payload);
    }
    if (rec.pendingPipeline) {
      const payload = rec.pendingPipeline;
      rec.pendingPipeline = null;
      send(rec, "pipeline", payload);
    }
  }

  const PARKED_EVENTS = {
    log: EVENTS.log,
    "wb.opening": EVENTS["wb.opening"],
    "wb.opened": EVENTS["wb.opened"],
    ready(rec) {
      rec.ready = true;
      settleOpening(rec);
    },
  };
  const PARKED_OPS = ["call", "runJob", "jobs.enqueue", "jobs.cancel", "asset.get", "preferences"];

  const until = async (done, ms) => {
    for (const end = performance.now() + ms; !done() && performance.now() < end;) await new Promise((r) => setTimeout(r, 50));
    return done();
  };

  // What `plugin.inspect` asks for: the page mounted off screen, described by the page itself.
  async function inspectPage({ name, page: pageId, click, wait_ms }) {
    const own = (pfManifest?.pages || []).filter((p) => p && p.owner === `plugin:${name}`);
    const page = own.find((p) => p.id === pageId);
    if (!page) {
      throw new Error(`'${name}' has no page '${pageId}'. Its pages: ${own.map((p) => p.id).join(", ") || "none"}.`);
    }
    const rec = pfCreate(page, pagePlacement(page), null, true);
    try {
      const ready = await until(() => rec.ready || rec.gone, 10000);
      const failed = rec.opened && !rec.opened.ok;
      if (!rec.hello) throw new Error("The page didn't start in 10 s. If Polysprite is minimized or hidden, ask the user to bring it to the front.");
      if (!ready || rec.gone) return { page: page.id, mounted: false, outline: [], screenshot: null };
      const clicks = (click || []).map((label) => str(label, 200));
      const seen = await ask(rec, "inspect", { click: clicks, wait_ms }, wait_ms * Math.max(1, clicks.length) + 25000);
      return { page: page.id, ...seen, mounted: seen.mounted && !failed };
    } finally {
      pfTeardown(rec);
    }
  }

  async function answerInspect(request) {
    const reply = { id: request.id };
    try {
      reply.result = await inspectPage(request);
    } catch (err) {
      reply.error = String(err?.message || err).slice(0, 500);
    }
    fetch("/api/lite/agent/inspect/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reply),
    }).catch(() => {});
  }

  function start() {
    if (typeof liveSyncOn === "function") {
      liveSyncOn("inspect-request", (ev) => ev?.data?.id && answerInspect(ev.data));
      liveSyncOn("state", (snap) => {
        const snapshot = data(snap);
        const version = liveSync.version;
        everyFrame((rec) => {
          const payload = { snapshot, version };
          if (isFrameVisible(rec)) {
            rec.pendingState = null;
            send(rec, "state", payload);
          } else {
            rec.pendingState = payload;
          }
        });
      });
      liveSyncOn("pipeline", () => {
        const steps = data(typeof psPipe !== "undefined" ? psPipe.steps : null);
        everyFrame((rec) => {
          const payload = { steps };
          if (isFrameVisible(rec)) {
            rec.pendingPipeline = null;
            send(rec, "pipeline", payload);
          } else {
            rec.pendingPipeline = payload;
          }
        });
      });
      liveSyncOn("connection", (e) => everyFrame((rec) => send(rec, "connection", { online: !!(e && e.online) })));
    }
    window.psHost.jobs.onChange(() => everyFrame((rec) => send(rec, "jobs", { list: jobList(rec) })));
    document.addEventListener("ps:busy", pushAllBusy);
    document.addEventListener("ps:tool", pushAllTools);
    document.addEventListener("ps:pending", pushAllPending);

    new MutationObserver(() => everyFrame((rec) => send(rec, "theme", { backdrop: document.documentElement.dataset.backdrop || "" }))).observe(
      document.documentElement,
      { attributes: true, attributeFilter: ["data-backdrop"] }
    );
    if (typeof psPipe !== "undefined" && psPipe.manifest) pfSync(psPipe.manifest);
  }

  llmOnChange(() => everyFrame(rec => {
    if (rec.drawerEl && permitted(rec, "llm")) send(rec, "drawer.models");
  }));
  document.addEventListener("ps:manifest", (e) => pfSync(e.detail));
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();

  window.psFrames = Object.freeze({
    viewportRect(screen) {
      const rec = editorWorkbench(screen);
      if (!rec?.viewport) return null;
      const frame = rec.iframe.getBoundingClientRect();
      if (!frame.width || !frame.height) return null;
      const { left, top, width, height } = rec.viewport;
      return { left: frame.left + left, bottom: frame.top + top + height, width, height };
    },
    hasWorkbenchEdits: screen => [...pfByPage.values()].some(rec =>
      rec.screenId === screen && rec.wbHandlesApply && framePendingKeys(rec, null).length),
    applyWorkbenchEdits(screen) {
      const rec = editorWorkbench(screen);
      return rec?.wbOpts.edits.apply();
    },
    list: () => Array.from(pfByPage.values()).map((r) => ({
      id: r.id,
      owner: r.owner,
      slot: r.slot,
      screen: r.screenId,
      region: r.frameRegion || r.region,
      capabilities: r.capabilities.slice(),
      rev: r.rev,
      ready: r.ready,
      sized: r.sized,
    })),
    directExtensions: (screenId) => (screenId ? directExtensionsFor(screenId) : [...directExtByScreen.values()].flatMap((m) => [...m.values()])),
    frame: (id) => pfByPage.get(id)?.iframe || null,
    syncKindVisibility,
    onScreenChanged,
    focusScreenInput(screen, id) {
      if (uiState.activeMode !== screen) return;
      everyFrame(rec => {
        if (rec.slot === "screen.workbench" && rec.screenId === screen) send(rec, "screen.focus", { id });
      });
    },
    workbenchOpened,
  });
})();
/* ==== /PLUGIN-FRAMES ==== */
