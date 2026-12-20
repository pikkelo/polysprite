/* ==== PS-FRAME: window.ps in a plugin frame, page API 1.0 ====
   A JavaScript plugin's page runs in a sandboxed iframe (docs/KERNEL_CONTRACTS.md Section 4.2).
   This shim is the frame's `window.ps`: everything a page draws stays inside its frame (`ps.ui`,
   Three.js, Stage3D); studio interactions travel over postMessage to `plugin_frames.js`, which
   enforces ownership, slot capabilities, and permissions on every call.

     Every member, its signature and options: `plugin.docs api:ps` (generated from this file and ps_ui.js into
     plugins/studio/docs/api.json by scripts/gen_plugin_reference.mjs). `ps.viewer` is absent when the slot lacks
     the "viewer" capability.
*/

(function () {
  "use strict";
  const VERSION = "1.0";
  const meta = (n) => (document.querySelector(`meta[name="${n}"]`) || {}).content || "";
  const PAGE = meta("ps-page");
  let bootCapsKnown = false;
  let bootViewerCap = false;
  let bootSlot = "";
  let bootRegion = "";
  try {
    if (typeof window.name === "string" && window.name.startsWith("{")) {
      const b = JSON.parse(window.name);
      if (b && b.psBoot === 1) {
        bootCapsKnown = true;
        bootViewerCap = Array.isArray(b.capabilities) && b.capabilities.includes("viewer");
        bootSlot = typeof b.slot === "string" ? b.slot : "";
        bootRegion = typeof b.region === "string" ? b.region : "";
        window.name = "";
      }
    }
  } catch (_) {}
  let SLOT = document.documentElement.dataset.slot || bootSlot || "";
  let REGION = document.documentElement.dataset.region || bootRegion || "";
  const isSmallSlot = (s) => s === "step.card" || s === "step.body" || s === "rail.tool" || s === "tool.options";
  const isAutoRegion = (r) => r === "sidebar" || r === "rail" || r === "options" || r === "rail-options" || r === "panel";
  let SMALL = isSmallSlot(SLOT) || isAutoRegion(REGION);
  const root = document.getElementById("app");

  // Ensure every plugin iframe disables browser native autocomplete popups on form fields.
  (function initFrameNoAutocomplete() {
    const scrub = (node) => {
      if (!node || node.nodeType !== 1) return;
      const applyOne = (el) => {
        const tag = String(el.tagName || "").toUpperCase();
        if (tag === "FORM" || tag === "TEXTAREA") {
          if (!el.getAttribute("autocomplete")) el.setAttribute("autocomplete", "off");
        } else if (tag === "INPUT") {
          const t = String(el.getAttribute("type") || el.type || "text").toLowerCase();
          if (t === "text" || t === "search" || t === "number" || t === "url" || t === "email" || t === "tel" || !t) {
            if (!el.getAttribute("autocomplete")) el.setAttribute("autocomplete", "off");
          }
        }
      };
      applyOne(node);
      if (typeof node.querySelectorAll === "function") {
        node.querySelectorAll("form, input, textarea").forEach(applyOne);
      }
    };
    const start = () => {
      if (document.documentElement) scrub(document.documentElement);
      if (typeof MutationObserver === "function" && document.documentElement) {
        new MutationObserver((list) => {
          for (const m of list) {
            for (const n of m.addedNodes) scrub(n);
          }
        }).observe(document.documentElement, { childList: true, subtree: true });
      }
    };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, { once: true });
    else start();
  })();

  function applySlotClasses(slot, region) {
    if (slot) {
      SLOT = slot;
      document.documentElement.dataset.slot = slot;
    }
    if (region) {
      REGION = region;
      document.documentElement.dataset.region = region;
    }
    SMALL = isSmallSlot(SLOT) || isAutoRegion(REGION);
    if (SLOT === "screen.workbench") root.classList.add("ps-wb-root");
    if (SLOT === "rail.tool" || SLOT === "tool.options" || REGION === "options" || REGION === "rail-options") {
      root.classList.add("options-row");
    }
  }
  if (SLOT || REGION) applySlotClasses(SLOT, REGION);

  // ---------------------------------------------------------------- transport

  let studio = "*"; // studio origin from `init`
  let initialized = false;
  const preInitQueue = [];
  let seq = 0;
  const open = new Map(); // request id -> { resolve, reject }
  const served = {}; // host -> frame requests: op -> async fn(msg)
  const events = {}; // host -> frame events: ev -> fn(msg)

  function rawPost(msg, transfer) {
    parent.postMessage({ v: 2, ...msg }, studio, transfer || []);
  }
  function post(msg, transfer) {
    if (!initialized && !(msg.t === "ev" && msg.ev === "hello")) {
      preInitQueue.push({ msg, transfer: transfer || [] });
      return;
    }
    rawPost(msg, transfer);
  }
  function flushPreInit() {
    while (preInitQueue.length) {
      const item = preInitQueue.shift();
      rawPost(item.msg, item.transfer);
    }
  }
  function send(ev, data, transfer) {
    post({ ...(data || {}), t: "ev", ev }, transfer);
  }
  window.psOnTextClick(() => send("openSteamKeyboard"));
  const toastActions = new Map();
  let toastActionSeq = 0;
  function toastMessage(text, isError, { action } = {}) {
    const message = { text: String(text || "").slice(0, 200), error: !!isError };
    if (action?.label && typeof action.onClick === "function") {
      const id = ++toastActionSeq;
      toastActions.set(id, action.onClick);
      if (toastActions.size > 8) toastActions.delete(toastActions.keys().next().value);
      message.action = { id, label: String(action.label).slice(0, 80) };
    }
    send("toast", message);
  }
  events["toast.action"] = ({ id }) => {
    const invoke = toastActions.get(id);
    toastActions.delete(id);
    if (invoke) Promise.resolve().then(invoke).catch(warn);
  };

  function request(op, data, transfer) {
    return new Promise((resolve, reject) => {
      const id = ++seq;
      open.set(id, { resolve, reject });
      post({ ...(data || {}), t: "req", id, op }, transfer);
    });
  }
  function errorOf(e) {
    const err = new Error((e && e.message) || "The studio refused that.");
    Object.assign(err, { code: "internal", fix: null, retryable: false, status: 0, state_changed: false }, e || {});
    err.detail = err.message;
    return err;
  }
  const warn = (err) => console.warn("[ps]", err);

  // What the page prints or throws also goes to the plugin's log (`plugin.logs`), with this page's id.
  // File names are shown relative to the page's own folder: the frame's address holds its session token.
  const pageBase = location.href.slice(0, location.href.lastIndexOf("/") + 1);
  function show(v) {
    if (typeof v === "string") return v;
    if (v instanceof Error) {
      const head = `${v.name}: ${v.message}`;
      return !v.stack ? head : v.stack.includes(head) ? v.stack : `${head}\n${v.stack}`;
    }
    try {
      const json = JSON.stringify(v);
      return json === undefined ? String(v) : json;
    } catch (_) {
      return String(v);
    }
  }
  function logLine(level, message) {
    send("log", { level, message: String(message).split(pageBase).join("").slice(0, 2000) });
  }
  for (const level of ["log", "info", "warn", "error", "debug"]) {
    const print = console[level].bind(console);
    console[level] = (...args) => {
      print(...args);
      logLine(level, args.map(show).join(" "));
    };
  }
  window.addEventListener("error", (e) => {
    logLine("error", `${e.message} (${e.filename}:${e.lineno}:${e.colno})${e.error && e.error.stack ? "\n" + e.error.stack : ""}`);
  });
  window.addEventListener("unhandledrejection", (e) => logLine("error", `Unhandled rejection: ${show(e.reason)}`));
  function safe(fn, ...args) {
    try {
      return fn(...args);
    } catch (err) {
      warn(err);
      return undefined;
    }
  }

  window.addEventListener("message", async (e) => {
    if (e.source !== parent) return;
    const m = e.data;
    if (!m || m.v !== 2 || typeof m.t !== "string") return;
    if (m.t === "res") {
      const p = open.get(m.id);
      if (!p) return;
      open.delete(m.id);
      if (m.ok) p.resolve(m.value);
      else p.reject(errorOf(m.error));
    } else if (m.t === "ev") {
      if (m.ev === "init") studio = e.origin;
      const fn = events[m.ev];
      if (fn) safe(fn, m);
    } else if (m.t === "req") {
      const fn = served[m.op];
      try {
        if (!fn) throw new Error(`no ${m.op} here`);
        const value = await fn(m);
        const transfer = value && value.bitmap instanceof ImageBitmap ? [value.bitmap] : [];
        rawPost({ t: "res", id: m.id, ok: true, value: value === undefined ? null : value }, transfer);
      } catch (err) {
        rawPost({ t: "res", id: m.id, ok: false, error: { message: String((err && err.message) || err).slice(0, 300) } });
      }
    }
  });

  // ---------------------------------------------------------------- mirrors of studio state

  const mirror = {
    info: null,
    state: null,
    version: 0,
    steps: null,
    pendingCount: 0,
    tool: null,
    busy: false,
    jobs: [],
    viewer: null,
    online: true,
    toolOn: false,
    shown: false,
    view: {},
    item: null,
  };
  let hasViewerCap = bootViewerCap;
  let inputCaptured = false;

  const listeners = new Map(); // kind -> Set<fn>
  function emit(kind, data) {
    for (const k of [kind, "*"]) {
      const set = listeners.get(k);
      if (set) for (const fn of Array.from(set)) safe(fn, data, kind);
    }
  }
  function on(kind, fn) {
    if (typeof fn !== "function") return () => {};
    if (!listeners.has(kind)) listeners.set(kind, new Set());
    listeners.get(kind).add(fn);
    return () => listeners.get(kind)?.delete(fn);
  }

  events.state = (m) => {
    mirror.state = m.snapshot;
    mirror.version = m.version || 0;
    emit("state", m.snapshot);
    if (slotOpts && typeof slotOpts.onState === "function") safe(slotOpts.onState, m.snapshot, wb);
  };
  events.pipeline = (m) => {
    mirror.steps = m.steps;
    emit("pipeline", m.steps);
  };
  events.connection = (m) => {
    mirror.online = !!m.online;
    emit("connection", { online: mirror.online });
  };
  events.busy = (m) => {
    mirror.busy = !!m.on;
    document.querySelectorAll("[data-lock-busy]").forEach((b) => (b.disabled = mirror.busy));
    emit("busy", { on: mirror.busy });
  };
  events.pending = (m) => {
    pendingKeys = Array.isArray(m.keys) ? m.keys : [];
    allPendingKeys = Array.isArray(m.allKeys) ? m.allKeys : [];
    pendingChanged();
  };
  events.viewer = (m) => {
    mirror.viewer = { outfit: m.outfit, variant: m.variant || m.outfit, clip: m.clip, time: m.time, paused: m.paused };
    emit("viewer", mirror.viewer);
  };
  events.theme = (m) => {
    if (!m.backdrop) return;
    document.documentElement.dataset.backdrop = m.backdrop;
    document.documentElement.style.setProperty("--ps-backdrop-color", m.backdrop);
  };
  events.peer = (m) => emit("peer", m.data);
  events["screen.focus"] = (m) => document.getElementById(m.id)?.focus();
  events["screen.show"] = () => {
    mirror.shown = true;
    suspendStages(false);
    safe(() => slotOpts?.onShow?.());
    if (SMALL) remeasure();
  };
  events["screen.hide"] = () => {
    mirror.shown = false;
    suspendStages(true);
    safe(() => slotOpts?.onHide?.());
  };
  events.teardown = () => {
    viewerProviderHandlers = null;
    for (const st of stages) safe(() => st.dispose());
    stages.clear();
  };

  // ---------------------------------------------------------------- ps.ui (in the frame)

  const stages = new Set();
  const ui = Object.freeze({
    ...(window.PsUi || {}),
    stage3d(el, opts = {}) {
      const st = window.PsUi.stage3d(el, opts);
      stages.add(st);
      const dispose = st.dispose.bind(st);
      st.dispose = () => {
        stages.delete(st);
        return dispose();
      };
      return st;
    },
  });
  if (window.Stage3D) window.Stage3D.fetchBytes = (url) => assets.bytes(url);

  function suspendStages(on) {
    for (const st of stages) safe(() => (on ? st.suspend() : st.resume()));
  }

  // ---------------------------------------------------------------- calls, jobs

  const call = (actionId, req) => request("call", { action: String(actionId || ""), req: req === undefined ? null : req });

  const previews = new Map();
  let runSeq = 0;

  const navigate = (mode, opts = {}) =>
    request("navigate", {
      mode: String(mode || ""),
      outfit: opts.outfit ? String(opts.outfit) : opts.variant ? String(opts.variant) : null,
      group: opts.group ? String(opts.group) : null,
    });

  async function runJob(label, actionId, req, opts = {}) {
    const run = `r${++runSeq}`;
    if (typeof opts.onPreview === "function") previews.set(run, opts.onPreview);
    try {
      return await request("runJob", {
        run,
        label: String(label || "").slice(0, 80),
        action: String(actionId || ""),
        req: req === undefined ? null : req,
        replace: opts.replace === true,
        preview: previews.has(run),
        syncState: opts.syncState !== false,
        toastDone: opts.toastDone ? String(opts.toastDone).slice(0, 200) : "",
        toast: opts.toast !== false,
      });
    } catch (err) {
      if (opts.rethrow) throw err;
      return null;
    } finally {
      previews.delete(run);
    }
  }

  const jobRecs = new Map();
  const jobListeners = new Set();
  let jobSeq = 0;
  events["job.preview"] = (m) => {
    const fn = m.run ? previews.get(m.run) : jobRecs.get(m.id)?.opts.onPreview;
    if (typeof fn === "function") safe(fn, m.dataUrl, m.step, m);
  };
  events.job = (m) => {
    const rec = jobRecs.get(m.id);
    if (!rec) return;
    rec.status = m.status;
    const o = rec.opts;
    if (m.status === "running" || m.status === "queued") safe(() => o.onProgress?.(m.fraction || 0, m.stage || ""));
    else {
      jobRecs.delete(m.id);
      if (m.status === "done") safe(() => o.onDone?.(m.result ?? null));
      else if (m.status === "cancelled") safe(() => o.onCancel?.());
      else safe(() => o.onError?.(errorOf(m.error)));
    }
  };
  events.jobs = (m) => {
    mirror.jobs = Array.isArray(m.list) ? m.list : [];
    for (const fn of Array.from(jobListeners)) safe(fn);
  };
  const summary = (j) => ({ ...j, cancel: () => jobs.cancel(j.id) });
  const jobs = Object.freeze({
    enqueue(actionId, args = {}, opts = {}) {
      const id = `j${++jobSeq}`;
      const key = opts.key !== undefined && opts.key !== null ? String(opts.key).slice(0, 80) : id;
      const rec = { opts: opts || {}, status: "queued" };
      jobRecs.set(id, rec);
      request("jobs.enqueue", {
        job: id,
        action: String(actionId || ""),
        args: args || {},
        key,
        label: String(opts.label || actionId || "Job").slice(0, 80),
        preview: typeof opts.onPreview === "function",
      }).catch((err) => {
        jobRecs.delete(id);
        safe(() => rec.opts.onError?.(err));
      });
      return { id, key, get status() { return rec.status; }, cancel: () => jobs.cancel(id) };
    },
    cancel: (idOrKey) => request("jobs.cancel", { idOrKey: String(idOrKey || "") }).catch(() => false),
    cancelAll: () => request("jobs.cancel", { all: true }).catch(() => 0),
    stop: () => request("job.stop", {}),
    list: () => mirror.jobs.map(summary),
    byKey: (key) => {
      const j = mirror.jobs.find((x) => x.key === String(key));
      return j ? summary(j) : null;
    },
    onChange(fn) {
      if (typeof fn !== "function") return () => {};
      jobListeners.add(fn);
      return () => jobListeners.delete(fn);
    },
  });

  // ---------------------------------------------------------------- pending edits

  const edits = new Map();
  const extEdits = new Map(); // `${extPlugin}/${key}` -> edit
  const extRegisteringEdits = new Map(); // `${extPlugin}/${key}` -> draft
  // Let a frame read its own edits while the host registers them for Apply.
  const registeringEdits = new Map();
  let pendingKeys = [];
  let allPendingKeys = [];

  function pendingSame(a, b) {
    if (Object.is(a, b)) return true;
    if (a == null || b == null || typeof a !== "object" || typeof b !== "object") return false;
    if (Array.isArray(a) || Array.isArray(b)) {
      if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
      for (let i = 0; i < a.length; i++) if (!pendingSame(a[i], b[i])) return false;
      return true;
    }
    if (ArrayBuffer.isView(a) || ArrayBuffer.isView(b)) {
      if (!ArrayBuffer.isView(a) || !ArrayBuffer.isView(b) || a.byteLength !== b.byteLength) return false;
      const ua = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
      const ub = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
      for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) return false;
      return true;
    }
    const ka = Object.keys(a);
    const kb = Object.keys(b);
    if (ka.length !== kb.length) return false;
    for (const k of ka) {
      if (!Object.prototype.hasOwnProperty.call(b, k) || !pendingSame(a[k], b[k])) return false;
    }
    return true;
  }

  function isPending(key) {
    const edit = registeringEdits.get(key);
    return edit ? !pendingSame(edit.value, edit.base) : pendingKeys.includes(key);
  }

  function isExtPending(plugin, key) {
    const full = `${plugin}/${key}`;
    const edit = extRegisteringEdits.get(full);
    return edit ? !pendingSame(edit.value, edit.base) : allPendingKeys.includes(full);
  }

  function extVisiblePendingKeys(plugin) {
    const prefix = `${plugin}/`;
    const keys = new Set(allPendingKeys.filter((k) => k.startsWith(prefix)).map((k) => k.slice(prefix.length)));
    for (const [full, edit] of extRegisteringEdits) {
      if (!full.startsWith(prefix)) continue;
      const k = full.slice(prefix.length);
      if (pendingSame(edit.value, edit.base)) keys.delete(k);
      else keys.add(k);
    }
    return [...keys];
  }

  function visiblePendingKeys() {
    const keys = new Set(pendingKeys);
    for (const [key, edit] of registeringEdits) {
      if (pendingSame(edit.value, edit.base)) keys.delete(key);
      else keys.add(key);
    }
    return [...keys];
  }

  function pendingChanged() {
    mirror.pendingCount = visiblePendingKeys().length;
    emit("pending", { count: mirror.pendingCount });
  }

  function pendingAdd(edit, extPlugin = null) {
    const key = String((edit && edit.key) || "");
    if (!key || typeof edit.action !== "string" || typeof edit.args !== "function") {
      throw new Error("ps.pending.add: { key, action, args(value) } are required");
    }
    const full = extPlugin ? `${extPlugin}/${key}` : key;
    const regMap = extPlugin ? extRegisteringEdits : registeringEdits;
    const editMap = extPlugin ? extEdits : edits;
    const current = (extPlugin ? isExtPending(extPlugin, key) : isPending(key)) ? (regMap.get(full) || editMap.get(full)) : null;
    const base = current ? current.base : edit.previous ?? null;
    const before = current ? current.value : base;
    const draft = { ...edit, value: edit.value ?? null, base };
    regMap.set(full, draft);
    const saved = request("pending.add", {
      key,
      ...(extPlugin ? { extPlugin } : {}),
      label: String(edit.label || key).slice(0, 80),
      value: edit.value ?? null,
      previous: edit.previous ?? null,
      action: edit.action,
      tool: edit.tool ? String(edit.tool) : null,
      step: edit.step ? String(edit.step) : null,
      screen: edit.screen ? String(edit.screen) : null,
      item: edit.item ? String(edit.item) : null,
    });
    pendingChanged();
    // With the edit on screen, not when the host answers: Ctrl+Z may come before that, and it takes back this edit.
    emit("pending.edit", { key, extPlugin, before, value: draft.value, label: draft.label, screen: draft.screen });
    const finish = () => {
      if (regMap.get(full) !== draft) return false;
      regMap.delete(full);
      pendingChanged();
      return true;
    };
    return saved.then((ok) => {
      if (ok) editMap.set(full, draft);
      const latest = finish();
      if (ok && latest) safe(() => draft.show?.(draft.value));
      return !!ok;
    }, (err) => {
      finish();
      throw err;
    });
  }
  served["pending.args"] = async (m) => {
    const edit = m.extPlugin ? extEdits.get(`${m.extPlugin}/${m.key}`) : edits.get(m.key);
    if (!edit) throw new Error("no such edit");
    return { args: (await edit.args(m.value)) || {} };
  };
  events["pending.show"] = (m) => {
    const full = m.extPlugin ? `${m.extPlugin}/${m.key}` : m.key;
    const editMap = m.extPlugin ? extEdits : edits;
    const regMap = m.extPlugin ? extRegisteringEdits : registeringEdits;
    const edit = editMap.get(full);
    if (edit) {
      edit.value = m.value;
      if (!regMap.has(full)) edit.show?.(m.value);
    }
  };

  // ---------------------------------------------------------------- slots & workbench handle

  let slotOpts = null;
  let mounted = false;
  let pendingWbMount = false;
  let mountFailed = false; // the page's mount() threw or its promise rejected
  let toolSel = false;
  let wb = null;
  let wbRestoreCb = null;
  let wbReuseCb = null;
  const MAIN = ".stage-action, .stage-head, [data-main-action]";

  function mountError(what, err) {
    mountFailed = true;
    logLine("error", `${what} failed: ${show(err)}`);
  }

  // A workbench whose mount() returns a promise is "opening" until it settles: the launch screen waits
  // for it, and a rejection shows the launch failure instead of an empty workspace.
  function mountWorkbench() {
    wb = makeWorkbench();
    let opening;
    try {
      opening = slotOpts.mount(wb);
    } catch (err) {
      mountError('ps.mount("screen.workbench")', err);
      warn(err);
      return;
    }
    if (!opening || typeof opening.then !== "function") return;
    send("wb.opening");
    opening.then(
      () => send("wb.opened", { ok: true }),
      (err) => {
        mountError('ps.mount("screen.workbench")', err);
        send("wb.opened", { ok: false, message: String(err?.message || err).slice(0, 2000) });
      }
    );
  }

  // An extension page in a frame of its own (plugin.inspect): the frame mounts it the way a workbench does.
  // It has no 3D view here, so viewer calls answer empty. The script tag loads the module too, because only
  // its error event names the file and line of a syntax error.
  async function mountExtension(src) {
    const what = "mount(root, ps)";
    viewerProvide({ call: () => null });
    try {
      const page = await import(src);
      if (typeof page.mount !== "function") throw new Error("The page's first script doesn't export it.");
      const opening = page.mount(root, createExtensionPs({ ...frame, id: frame.page }, { mount }));
      Promise.resolve(opening).then(() => { mounted = true; }, (err) => mountError(what, err));
    } catch (err) {
      mountError(what, err);
    }
  }

  function mount(slot, el, opts = {}) {
    if (!SLOT || slot !== SLOT) throw new Error(`This page cannot use the '${slot}' slot.`);
    if (el !== null && el !== undefined && !(el instanceof Node)) throw new Error("ps.mount: el must be a DOM element (or null)");
    if (slot === "step.card" && el instanceof Element && (el.matches(MAIN) || el.querySelector(MAIN))) {
      throw new Error("ps.mount: a step card's main action belongs to its step; put your button in the card's body.");
    }
    if (mounted) throw new Error("ps.mount: this page has mounted its slot already");
    mounted = true;
    slotOpts = opts || {};
    if (el) root.appendChild(el);
    const data = {};
    if ((REGION === "rail" || REGION === "rail-options" || slot === "rail.tool") && slotOpts.presentation) {
      const { group, icon } = slotOpts.presentation;
      data.presentation = { group: String(group || "").slice(0, 40), icon: String(icon || "").slice(0, 40) };
    }
    // a page of a step (step.card, or a plugin slot with `step` in its page) can run the step's main action
    const runsStep = slot === "step.card" || slotOpts.args !== undefined || !!slotOpts.job;
    if (runsStep) {
      if (slotOpts.args !== undefined && typeof slotOpts.args !== "function") throw new Error(`ps.mount("${slot}"): opts.args must be a function`);
      data.hasArgs = typeof slotOpts.args === "function";
      data.job = !!slotOpts.job;
    } else if (slot === "screen.view" || slot === "screen.workbench") {
      data.toggles = Array.isArray(slotOpts.toggles) ? slotOpts.toggles.map((t) => ({ ...t })) : [];
      if (slot === "screen.view" && typeof slotOpts.draw !== "function") throw new Error('ps.mount("screen.view"): opts.draw is required');
      if (slot === "screen.workbench" && typeof slotOpts.mount !== "function") throw new Error('ps.mount("screen.workbench"): opts.mount(wb) is required');
      if (slot === "screen.workbench") {
        data.edits = !!slotOpts.edits;
        data.toolbar = slotOpts.toolbar !== false;
        data.handlesApply = typeof slotOpts.edits?.apply === "function";
      }
    }
    send("mount", data);
    const handle = { el: root, unmount: () => root.replaceChildren() };
    if (slot === "rail.tool" || REGION === "rail-options") {
      handle.hint = (text) => send("tool.hint", { text: String(text || "").slice(0, 120) });
      handle.selection = (on) => send("tool.selection", { on: !!on });
    }
    if (runsStep) {
      handle.mainLabel = (text) => send("step.label", { text: String(text || "").slice(0, 24) });
      handle.mainDisabled = () => {}; // a page in a frame of its own has no card header
    }
    if (slot === "screen.workbench") {
      if (initialized) {
        mountWorkbench();
      } else {
        pendingWbMount = true;
      }
    }
    if (SMALL) remeasure();
    return handle;
  }

  // ---------------------------------------------------------------- plugin.inspect

  const INSPECT_ROWS = 300;
  const clipText = (t, n = 120) => String(t || "").replace(/\s+/g, " ").trim().slice(0, n);
  const shown = (el) => {
    const css = getComputedStyle(el);
    return css.display !== "none" && css.visibility !== "hidden" && !el.hidden;
  };
  const inputKind = (el) => (el.tagName === "INPUT" ? String(el.type || "text").toLowerCase() : "");
  const BUTTONLIKE = new Set(["button", "submit", "reset", "image"]);

  function controlLabel(el) {
    const aria = el.getAttribute("aria-label");
    if (aria) return clipText(aria);
    const by = el.getAttribute("aria-labelledby");
    const named = by && by.split(/\s+/).map((id) => el.getRootNode().getElementById?.(id)?.textContent || "").join(" ");
    if (named && named.trim()) return clipText(named);
    const field = el.labels && el.labels[0];
    if (field) return clipText(field.textContent);
    const own = el.tagName === "INPUT" && BUTTONLIKE.has(inputKind(el)) ? el.value : el.textContent;
    return clipText(own || el.title || el.placeholder || el.name);
  }

  function describe(el) {
    const tag = el.tagName;
    const role = el.getAttribute("role");
    const kind = inputKind(el);
    const entry = { label: controlLabel(el) };
    if (tag === "CANVAS") return { role: "canvas", ...(entry.label ? entry : {}), width: el.width, height: el.height };
    if (tag === "UL" || tag === "OL" || role === "list") {
      return { role: "list", items: Array.from(el.querySelectorAll(':scope > li, :scope > [role="listitem"]')).slice(0, 30).map((li) => clipText(li.textContent)) };
    }
    if (/^H[1-6]$/.test(tag)) return { role: "heading", label: entry.label };
    let found = null;
    if (tag === "BUTTON" || role === "button" || BUTTONLIKE.has(kind)) found = { role: "button" };
    else if (tag === "A" && el.hasAttribute("href")) found = { role: "link" };
    else if (kind === "checkbox" || kind === "radio") found = { role: kind, checked: el.checked };
    else if (kind === "range") found = { role: "slider", value: el.value };
    else if (tag === "SELECT") found = { role: "select", value: clipText(el.selectedOptions[0]?.textContent), options: Array.from(el.options).slice(0, 20).map((o) => clipText(o.textContent, 60)) };
    else if (tag === "TEXTAREA" || (tag === "INPUT" && kind !== "hidden" && kind !== "file")) found = { role: "textbox", value: clipText(el.value, 200) };
    if (!found) return null;
    const out = { role: found.role, label: entry.label, ...found };
    if (el.disabled || el.getAttribute("aria-disabled") === "true") out.disabled = true;
    else out.disabled = false;
    return out;
  }

  // The visible controls, lists, canvases and text of the page, in reading order, each with its element.
  function outlineOf(top) {
    const rows = [];
    const visit = (el) => {
      if (rows.length >= INSPECT_ROWS || el.nodeType !== 1 || /^(SCRIPT|STYLE|TEMPLATE|NOSCRIPT|OPTION)$/.test(el.tagName) || !shown(el)) return;
      const entry = describe(el);
      if (entry) return void rows.push({ el, entry });
      const inner = el.shadowRoot ? [...el.shadowRoot.children, ...el.children] : el.children;
      if (!inner.length) {
        const text = clipText(el.textContent);
        if (text) rows.push({ el, entry: { role: "text", label: text } });
        return;
      }
      for (const child of Array.from(inner)) visit(child);
      const own = Array.from(el.childNodes).filter((n) => n.nodeType === 3).map((n) => n.textContent).join(" ");
      if (clipText(own)) rows.push({ el, entry: { role: "text", label: clipText(own) } });
    };
    visit(top);
    return rows;
  }

  async function quiet(idle, cap) {
    let last = performance.now();
    const seen = new MutationObserver(() => { last = performance.now(); });
    seen.observe(document, { childList: true, subtree: true, attributes: true, characterData: true });
    for (const end = last + cap; performance.now() - last < idle && performance.now() < end;) await new Promise((r) => setTimeout(r, 40));
    seen.disconnect();
  }

  // A picture of the page drawn from its own DOM (the frame can't ask the browser for one): computed
  // styles are copied onto a clone, shown through an SVG image. Canvases are copied as they are.
  async function pagePicture() {
    const width = innerWidth;
    const height = innerHeight;
    const live = [document.body, ...document.body.querySelectorAll("*")];
    if (live.length > 4000) return { error: "The page has too many elements to draw." };
    const copy = document.body.cloneNode(true);
    const twins = [copy, ...copy.querySelectorAll("*")];
    live.forEach((el, i) => {
      const twin = twins[i];
      const css = getComputedStyle(el);
      let text = "";
      for (const name of css) text += `${name}:${css.getPropertyValue(name)};`;
      twin.setAttribute("style", text);
      if (el.tagName === "CANVAS") {
        const img = document.createElement("img");
        try { img.src = el.toDataURL(); } catch (_) {}
        img.setAttribute("style", text);
        twin.replaceWith(img);
      } else if (el.tagName === "INPUT" || el.tagName === "TEXTAREA") {
        twin.setAttribute("value", el.value);
        if (el.checked) twin.setAttribute("checked", "");
        if (el.tagName === "TEXTAREA") twin.textContent = el.value;
      } else if (el.tagName === "SELECT") {
        twin.querySelectorAll("option").forEach((o, k) => (el.options[k].selected ? o.setAttribute("selected", "") : o.removeAttribute("selected")));
      } else if (el.tagName === "SCRIPT") twin.remove();
    });
    const page = getComputedStyle(document.documentElement).backgroundColor;
    const body = getComputedStyle(document.body).backgroundColor;
    const fill = body !== "rgba(0, 0, 0, 0)" ? body : page !== "rgba(0, 0, 0, 0)" ? page : "#202124";
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><foreignObject width="100%" height="100%">${new XMLSerializer().serializeToString(copy)}</foreignObject></svg>`;
    const image = new Image();
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = () => reject(new Error("The browser couldn't draw the page."));
      image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    });
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const g = canvas.getContext("2d");
    g.fillStyle = fill;
    g.fillRect(0, 0, width, height);
    g.drawImage(image, 0, 0);
    return { png: canvas.toDataURL("image/png").split(",")[1] };
  }

  served["inspect"] = async (m) => {
    await quiet(250, 3000);
    const result = {};
    if (m.click.length) result.clicked = [];
    for (const label of m.click) {
      const want = clipText(label).toLowerCase();
      const rows = outlineOf(document.body);
      const hit = rows.find(({ entry }) => entry.role !== "text" && entry.label.toLowerCase() === want);
      if (!hit) {
        const labels = rows.filter(({ entry }) => entry.role !== "text" && entry.label).map(({ entry }) => entry.label);
        throw new Error(`No control labelled '${label}'. Controls here: ${labels.join(", ") || "none"}.`);
      }
      const disabled = hit.entry.disabled === true;
      result.clicked.push({ label: hit.entry.label, role: hit.entry.role, disabled });
      if (!disabled) hit.el.click();
      await new Promise((r) => setTimeout(r, Math.max(0, Math.min(10000, Number(m.wait_ms) || 0))));
      await quiet(250, 1500);
    }
    result.mounted = mounted && !mountFailed;
    result.outline = outlineOf(document.body).map(({ entry }) => entry);
    result.outline_truncated = result.outline.length >= INSPECT_ROWS;
    try {
      const picture = await pagePicture();
      result.screenshot = picture.png || null;
      if (picture.error) result.screenshot_error = picture.error;
    } catch (err) {
      result.screenshot = null;
      result.screenshot_error = String(err?.message || err).slice(0, 200);
    }
    return result;
  };

  served["card.args"] = async () => {
    if (!slotOpts || typeof slotOpts.args !== "function") return { args: {} };
    const a = await slotOpts.args();
    return { args: a === null || a === false ? null : a && typeof a === "object" && !Array.isArray(a) ? a : {} };
  };
  events.tool = (m) => {
    const was = toolSel;
    toolSel = !!m.active;
    mirror.toolOn = toolSel;
    if (toolSel && !was) safe(() => slotOpts?.onSelect?.());
    if (!toolSel && was) safe(() => slotOpts?.onDeselect?.());
    if (toolSel && SMALL) remeasure();
  };
  events.tools = (m) => { mirror.tool = m.active || null; emit("tools", mirror.tool); };
  served.escape = async () => ({ handled: !!(slotOpts && typeof slotOpts.onEscape === "function" && (await slotOpts.onEscape(wb))) });
  events["view.draw"] = (m) => {
    mirror.item = m.item || null;
    mirror.view = m.view || {};
    if (slotOpts && typeof slotOpts.draw === "function") slotOpts.draw(root, mirror.item, { ...mirror.view });
  };

  const undoSteps = new Map();
  const discards = new Map();
  const tbHandlers = new Map();
  let undoSeq = 0;

  function toolbarData(item) {
    const out = {};
    for (const k of ["id", "kind", "label", "title", "primary", "active", "disabled", "value", "placeholder", "width", "text", "tone"]) {
      if (item[k] !== undefined) out[k] = item[k];
    }
    if (Array.isArray(item.choices)) out.choices = item.choices.map((c) => (Array.isArray(c) ? [c[0], String(c[1])] : [c, String(c)]));
    out.clickable = typeof item.onClick === "function";
    return out;
  }

  function makeWorkbench() {
    return Object.freeze({
      id: frame.screen,
      root,
      toolbar: Object.freeze({
        set(items) {
          tbHandlers.clear();
          const list = (items || []).filter(Boolean);
          list.forEach((it) => it.id && tbHandlers.set(String(it.id), it));
          return request("wb.toolbar", { items: list.map(toolbarData) });
        },
        update(id, patch) {
          const it = tbHandlers.get(String(id));
          if (it) Object.assign(it, patch || {});
          return request("wb.toolbar", { item: String(id), patch: toolbarData({ ...(patch || {}), id: String(id) }) });
        },
      }),
      edits: ({ count } = {}) => send("wb.edits", { count: Math.max(0, count | 0) }),
      restore(fn) {
        wbRestoreCb = typeof fn === "function" ? fn : null;
      },
      onReuseResult(fn) {
        wbReuseCb = typeof fn === "function" ? fn : null;
      },
      captureInput(on, opts = {}) {
        const next = !!on;
        inputCaptured = next;
        send("wb.captureInput", {
          on: next,
          label: opts && typeof opts.label === "string" ? opts.label.slice(0, 48) : "",
        });
      },
      pushUndo(step) {
        if (!step || typeof step.undo !== "function" || typeof step.redo !== "function") throw new Error("wb.pushUndo: { what, undo(), redo() }");
        const token = `u${++undoSeq}`;
        undoSteps.set(token, step);
        send("wb.pushUndo", { token, what: String(step.what || "Change").slice(0, 80) });
        return token;
      },
      selection: (on) => send("wb.selection", { on: !!on }),
      getView: () => ({ ...mirror.view }),
      setView: (key, value) => request("wb.view", { key: String(key), value }),
      getSelectedResult: () => mirror.item,
      selectResult: (id) => request("wb.select", { item: id === null || id === undefined ? null : String(id) }),
      selectNewest: () => request("wb.select", { newest: true }),
      refresh: () => send("wb.refresh"),
      shown: () => mirror.shown,
    });
  }

  events["tool.hint"] = (m) => emit("tool.hint", m.text);
  events.layout = (m) => document.body.classList.toggle("app-drawer-open", !!m.drawerOpen);
  events["wb.extensions"] = (m) => {
    mirror.screenPending = m.pending || 0;
    emit("extensions", m.rows || []);
  };

  events.toolbar = (m) => {
    const it = tbHandlers.get(m.id);
    if (!it) return;
    if (m.enter) it.onEnter?.(m.value);
    else if (m.value !== undefined) {
      it.value = m.value;
      it.onChange?.(m.value);
    } else it.onClick?.();
  };
  events["wb.pointerOutside"] = () => emit("pointerOutside");
  events["wb.extensionEdit"] = (m) => emit("extensionEdit", m.token);
  events["wb.show"] = () => {
    mirror.shown = true;
    suspendStages(false);
    safe(() => slotOpts?.onShow?.(wb));
  };
  events["wb.hide"] = () => {
    mirror.shown = false;
    inputCaptured = false;
    suspendStages(true);
    safe(() => slotOpts?.onHide?.(wb));
  };
  events["wb.toggle"] = (m) => {
    mirror.view = m.view || mirror.view;
    safe(() => slotOpts?.onToggle?.(m.key, m.value, { ...mirror.view }, wb));
  };
  events["wb.selectResult"] = (m) => {
    mirror.item = m.item || null;
    mirror.view = m.view || mirror.view;
    safe(() => slotOpts?.onSelectResult?.(mirror.item, { ...mirror.view }, wb));
  };
  events["wb.reuse"] = (m) => {
    if (typeof wbReuseCb === "function") safe(wbReuseCb, m.item, wb);
    else safe(() => slotOpts?.onReuseResult?.(m.item, wb));
  };
  events["wb.captureStopped"] = (m) => {
    inputCaptured = false;
    emit("captureStopped", { reason: m.reason || "escape" });
    safe(() => slotOpts?.onCaptureStop?.(wb, m.reason || "escape"));
  };
  served["wb.undo"] = async (m) => {
    await undoSteps.get(m.token)?.undo();
    return true;
  };
  served["wb.redo"] = async (m) => {
    await undoSteps.get(m.token)?.redo();
    return true;
  };
  served["wb.discard"] = async (m) => {
    const back = await slotOpts?.edits?.discard?.();
    if (typeof back === "function") {
      discards.set(m.token, back);
      return true;
    }
    if (typeof wbRestoreCb === "function") {
      discards.set(m.token, wbRestoreCb);
      return true;
    }
    return false;
  };
  served["wb.restore"] = async (m) => {
    const back = discards.get(m.token) || wbRestoreCb;
    discards.delete(m.token);
    if (typeof back === "function") {
      await back();
      return true;
    }
    return false;
  };
  served["wb.apply"] = async () => (await slotOpts?.edits?.apply?.()) !== false;

  // ---------------------------------------------------------------- local in-process ps.viewer hub

  let viewerProviderHandlers = null;
  const viewerEventListeners = new Map(); // eventName -> Set<fn>
  const localStamps = new Map(); // fullId -> { opts, rows }
  const localSurfaces = new Map(); // fullId -> { opts, mode, active }

  function viewerOn(eventName, fn) {
    if (typeof fn !== "function") return () => {};
    const key = String(eventName || "*");
    if (!viewerEventListeners.has(key)) viewerEventListeners.set(key, new Set());
    viewerEventListeners.get(key).add(fn);
    return () => viewerEventListeners.get(key)?.delete(fn);
  }

  function viewerEmit(eventName, payload) {
    const ev = String(eventName || "");
    if (ev === "stamp.stroke" && payload && typeof payload.id === "string") {
      const entry = localStamps.get(payload.id);
      if (entry) {
        entry.rows = (payload.after || []).map((r) => Array.from(r));
        safe(() => entry.opts.onStroke(payload.before || [], payload.after || []));
      }
      return;
    }
    if ((ev === "surface.dab" || ev === "surface.stroke" || ev === "surface.state") && payload && typeof payload.id === "string") {
      const entry = localSurfaces.get(payload.id);
      if (!entry) return;
      if (ev === "surface.state") {
        if (payload.mode) entry.mode = payload.mode;
        entry.active = !!payload.active;
      } else if (ev === "surface.dab") {
        safe(() => entry.opts.onDab?.(payload));
      } else {
        safe(() => entry.opts.onStroke(payload));
      }
      return;
    }
    if (payload && typeof payload === "object" && (ev === "clipState" || ev === "modelLoaded" || ev === "viewChanged" || ev === "state")) {
      const activeVar = mirror.state?.project?.active_variant || "default";
      mirror.viewer = {
        ...(mirror.viewer || {}),
        outfit: payload.outfit || payload.variant || activeVar,
        variant: payload.variant || payload.outfit || activeVar,
        ...(payload.clip !== undefined ? { clip: payload.clip } : {}),
        ...(payload.time !== undefined ? { time: payload.time } : {}),
        ...(payload.paused !== undefined ? { paused: !!payload.paused } : {}),
      };
      emit("viewer", mirror.viewer);
    }
    for (const k of [ev, "*"]) {
      const set = viewerEventListeners.get(k);
      if (set) for (const fn of Array.from(set)) safe(fn, payload, ev);
    }
  }

  function viewerProvide(handlers) {
    if (!handlers || typeof handlers !== "object") {
      throw new Error("ps.viewer.provide: handlers object is required");
    }
    viewerProviderHandlers = handlers;
    return Object.freeze({
      unregister() {
        if (viewerProviderHandlers === handlers) viewerProviderHandlers = null;
        return Promise.resolve(true);
      },
    });
  }

  async function invokeLocalViewer(method, payload) {
    const h = viewerProviderHandlers;
    if (!h) throw errorOf({ code: "unavailable", message: "Viewer isn't ready." });
    if (typeof h[method] === "function") return await h[method](payload);
    if (method.includes(".")) {
      const [ns, fn] = method.split(".", 2);
      if (h[ns] && typeof h[ns][fn] === "function") return await h[ns][fn](payload);
    }
    if (typeof h.call === "function") return await h.call(method, payload);
    throw errorOf({ code: "bad_request", message: `Viewer provider does not implement '${method}'.` });
  }

  const VIEWS = Object.freeze(["front", "right", "back", "left", "top", "under"]);

  function makeViewerApi(namespacePlugin) {
    const ns = () => namespacePlugin || frame.plugin || "plugin";
    const stampBrush = (opts = {}) => {
      const id = String(opts.id || "");
      if (!/^[a-z0-9_.:-]{1,64}$/i.test(id)) throw new Error("ps.viewer.stampBrush: opts.id is required (letters, digits, - _ . :)");
      if (typeof opts.onStroke !== "function") throw new Error("ps.viewer.stampBrush: opts.onStroke(before, after) is required");
      const fullId = `${ns()}.${id}`;
      if (localStamps.has(fullId)) throw new Error(`ps.viewer.stampBrush: a brush '${id}' exists; remove() it first`);
      const entry = { opts, rows: [] };
      localStamps.set(fullId, entry);
      const ready = invokeLocalViewer("stamp.add", {
        id: fullId, label: String(opts.label || ""), color: opts.color ?? null, kinds: opts.kinds || null, vertices: !!opts.vertices,
      });
      const op = (o, extra) => ready.then(() => invokeLocalViewer("stamp", { id: fullId, do: o, ...(extra || {}) }));
      return Object.freeze({
        id,
        set: (rows) => {
          entry.rows = (rows || []).map((r) => Array.from(r));
          return op("set", { rows: entry.rows });
        },
        get: () => entry.rows.map((r) => r.slice()),
        clear: () => op("clear"),
        replace: (rows) => op("replace", { rows: (rows || []).map((r) => Array.from(r)) }),
        show: (on = true) => op("show", { on: !!on }),
        erase: (on = true) => op("erase", { on: !!on }),
        activate: () => op("activate"),
        remove: () => {
          localStamps.delete(fullId);
          return op("remove").catch(() => false);
        },
      });
    };

    const surfaceBrush = (opts = {}) => {
      const id = String(opts.id || "");
      if (!/^[a-z0-9_.:-]{1,64}$/i.test(id)) throw new Error("ps.viewer.surfaceBrush: opts.id is required (letters, digits, - _ . :)");
      if (typeof opts.onStroke !== "function") throw new Error("ps.viewer.surfaceBrush: opts.onStroke(stroke) is required");
      if (typeof opts.modeOf === "function") throw new Error("ps.viewer.surfaceBrush: use modeKeys instead of modeOf");
      const fullId = `${ns()}.${id}`;
      if (localSurfaces.has(fullId)) throw new Error(`ps.viewer.surfaceBrush: a brush '${id}' exists; remove() it first`);
      const modes = (opts.modes || []).map((m) => ({ id: String(m.id), color: m.color }));
      const entry = { opts, mode: modes[0] ? modes[0].id : null, active: false };
      localSurfaces.set(fullId, entry);
      const ready = invokeLocalViewer("surface.add", {
        id: fullId, label: String(opts.label || ""), kinds: opts.kinds || null, modes, modeKeys: opts.modeKeys || null, tint: opts.tint !== false,
      });
      const op = (o, extra) => ready.then(() => invokeLocalViewer("surface", { id: fullId, do: o, ...(extra || {}) }));
      return Object.freeze({
        id,
        mode: (m) => {
          if (m === undefined) return entry.mode;
          const next = String(m);
          return op("mode", { mode: next }).then((ok) => {
            if (ok) entry.mode = next;
            return ok;
          });
        },
        activate: () => op("activate"),
        active: () => entry.active,
        remove: () => {
          localSurfaces.delete(fullId);
          return op("remove").catch(() => false);
        },
      });
    };

    const overlay = (key, spec) => {
      const k = String(key || "");
      if (!k) return Promise.reject(new Error("ps.viewer.overlay: a key is required"));
      const fullKey = `${ns()}.${k}`;
      if (!spec) return invokeLocalViewer("setOverlay", { key: fullKey, name: k, rect: null, src: null });
      const rect = Array.isArray(spec.rect) && spec.rect.length === 4 && spec.rect.every((n) => Number.isFinite(n)) ? spec.rect.map(Number) : null;
      if (!rect) return Promise.reject(errorOf({ code: "bad_request", message: "ps.viewer.overlay: rect is [u0, v0, u1, v1]" }));
      return invokeLocalViewer("setOverlay", { key: fullKey, name: k, rect, src: spec.src });
    };

    const setOverlay = (specOrName, maybeSpec) => {
      if (typeof specOrName === "string") return overlay(specOrName, maybeSpec === undefined ? null : maybeSpec);
      if (specOrName && typeof specOrName === "object") {
        const name = String(specOrName.name || specOrName.key || "default");
        return overlay(name, specOrName.src === null || specOrName.src === undefined ? null : specOrName);
      }
      return overlay("default", null);
    };

    const camera = Object.freeze({
      view: (v) => {
        if (typeof v === "string" && !VIEWS.includes(v)) {
          return Promise.reject(errorOf({ code: "bad_request", message: `Unknown camera view '${v}'.` }));
        }
        return invokeLocalViewer("camera.view", v);
      },
      fit: (box, opts = {}) => invokeLocalViewer("camera.fit", { box: box || {}, opts: opts || {} }),
      get: () => invokeLocalViewer("camera.get", {}),
      views: VIEWS,
    });

    return Object.freeze({
      provide: viewerProvide,
      emit: viewerEmit,
      call: (method, payload) => invokeLocalViewer(String(method || ""), payload),
      setOverlay,
      on: viewerOn,
      stampBrush,
      surfaceBrush,
      overlay,
      camera,
      reload: (meshUrl) => {
        if (meshUrl && !String(meshUrl).startsWith("/api/")) {
          return Promise.reject(errorOf({ code: "forbidden", message: "A model is reloaded from an app API address." }));
        }
        return invokeLocalViewer("reload", meshUrl || null);
      },
      state: () => {
        const activeVar = mirror.state?.project?.active_variant || "default";
        return mirror.viewer ? { ...mirror.viewer } : { outfit: activeVar, variant: activeVar, clip: null, time: 0, paused: true };
      },
      playClip: (clip) => {
        if (!clip || typeof clip !== "object") {
          return Promise.reject(errorOf({ code: "bad_request", message: "clip must be an object." }));
        }
        return invokeLocalViewer("playClip", clip);
      },
      stopClip: () => invokeLocalViewer("stopClip", {}),
    });
  }

  const viewer = makeViewerApi(null);

  // ---------------------------------------------------------------- assets (in-flight deduplicated)

  const URL_CACHE = 64;
  const urlCache = new Map();
  const inflightBytes = new Map();
  const inflightUrls = new Map();
  const inflightBitmaps = new Map();

  function makeAssetsApi(extPlugin = null) {
    const keyFor = (k) => (extPlugin ? `${extPlugin}\0${k}` : k);
    function fetchShared(k) {
      const ck = keyFor(k);
      if (!inflightBytes.has(ck)) {
        const p = request("asset.get", { url: k, as: "bytes", ...(extPlugin ? { extPlugin } : {}) }).finally(() => inflightBytes.delete(ck));
        inflightBytes.set(ck, p);
      }
      return inflightBytes.get(ck);
    }
    return Object.freeze({
      revealExport: (file) => request("export.reveal", { file }),
      download(url, filename = "") {
        return request("asset.get", { url, as: "download", filename, ...(extPlugin ? { extPlugin } : {}) });
      },
      async bytes(url) {
        const k = String(url || "");
        const got = await fetchShared(k);
        return got.bytes.slice(0);
      },
      async bitmap(url) {
        const k = String(url || "");
        const ck = keyFor(k);
        let entry = inflightBitmaps.get(ck);
        if (!entry) {
          entry = {
            waiters: 0,
            promise: request("asset.get", { url: k, as: "bitmap", ...(extPlugin ? { extPlugin } : {}) })
              .then((r) => r.bitmap)
              .finally(() => inflightBitmaps.delete(ck)),
          };
          inflightBitmaps.set(ck, entry);
        }
        entry.waiters += 1;
        const myIdx = entry.waiters;
        const bmp = await entry.promise;
        if (myIdx === 1) return bmp;
        return await createImageBitmap(bmp);
      },
      async json(url) {
        const k = String(url || "");
        const got = await fetchShared(k);
        return JSON.parse(new TextDecoder().decode(got.bytes));
      },
      // Blob URLs are cached by URL for the page's life: a file that changes needs a revision in its URL.
      async url(url) {
        const k = String(url || "");
        const ck = keyFor(k);
        if (urlCache.has(ck)) {
          const v = urlCache.get(ck);
          urlCache.delete(ck);
          urlCache.set(ck, v);
          return v;
        }
        if (!inflightUrls.has(ck)) {
          const p = fetchShared(k)
            .then((got) => {
              const blobUrl = URL.createObjectURL(new Blob([got.bytes], { type: got.type || "application/octet-stream" }));
              urlCache.set(ck, blobUrl);
              while (urlCache.size > URL_CACHE) {
                const [oldest, old] = urlCache.entries().next().value;
                urlCache.delete(oldest);
                URL.revokeObjectURL(old);
              }
              return blobUrl;
            })
            .finally(() => inflightUrls.delete(ck));
          inflightUrls.set(ck, p);
        }
        return inflightUrls.get(ck);
      },
    });
  }

  const assets = makeAssetsApi(null);

  // ---------------------------------------------------------------- key forwarding

  let keyForwarderInstalled = false;
  function installKeyForwarder() {
    if (keyForwarderInstalled) return;
    keyForwarderInstalled = true;
    window.addEventListener("keydown", (e) => {
      if (e.isComposing) return;
      if (inputCaptured && e.key === "Escape" && e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        send("wb.escapeCapture", {});
        return;
      }
      if (inputCaptured) return;
      if (e.defaultPrevented) return;
      const t = (typeof e.composedPath === "function" && e.composedPath()[0]) || e.target;
      const typing = !!(t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)));
      const mod = e.ctrlKey || e.metaKey;
      const key = String(e.key || "");
      if (typing && !(key === "Escape" || (mod && key.toLowerCase() === "s"))) return;
      if (mod && /^[szy]$/i.test(key)) e.preventDefault();
      send("key", {
        key: key.slice(0, 32),
        code: String(e.code || "").slice(0, 32),
        ctrl: e.ctrlKey,
        shift: e.shiftKey,
        alt: e.altKey,
        meta: e.metaKey,
        repeat: e.repeat,
      });
    });
  }

  // ---------------------------------------------------------------- auto-sizing (sidebar / rail / options)

  let lastSize = "";
  let sizeObserversInstalled = false;
  function measure() {
    const r = root.getBoundingClientRect();
    const height = Math.ceil(Math.max(document.documentElement.getBoundingClientRect().height, r.bottom));
    const width = Math.ceil(r.width);
    const k = `${width}x${height}`;
    if (k === lastSize) return;
    lastSize = k;
    send("size", { width, height });
  }
  let measureSoon = 0;
  const remeasure = () => {
    if (!SMALL) return;
    if (!measureSoon) measureSoon = setTimeout(() => ((measureSoon = 0), measure()), 0);
  };
  events.measure = () => SMALL && mirror.info && measure();
  function ensureSizeObservers() {
    if (!SMALL || sizeObserversInstalled) return;
    sizeObserversInstalled = true;
    const ro = new ResizeObserver(measure);
    ro.observe(document.documentElement);
    ro.observe(root);
    new MutationObserver(remeasure).observe(root, { childList: true, subtree: true, attributes: true, characterData: true });
    document.fonts?.ready.then(remeasure);
    window.addEventListener("load", remeasure, true);
  }
  if (SMALL) ensureSizeObservers();

  // ---------------------------------------------------------------- start: hello -> init -> page scripts -> ready

  const frame = { plugin: "", page: PAGE, slot: SLOT, screen: "", region: "" };

  events.init = async (m) => {
    if (mirror.info) return;
    mirror.info = m;
    initialized = true;
    applySlotClasses(m.slot || SLOT, m.region || REGION);
    ensureSizeObservers();
    const caps = Array.isArray(m.capabilities) ? m.capabilities : [];
    hasViewerCap = caps.includes("viewer");

    mirror.state = m.state || null;
    mirror.version = m.version || 0;
    mirror.steps = m.steps || null;
    mirror.pendingCount = m.pendingCount | 0;
    mirror.tool = m.tool || null;
    mirror.busy = !!m.busy;
    mirror.jobs = m.jobs || [];
    mirror.viewer = hasViewerCap ? m.viewer || null : null;
    events.theme(m.theme || {});
    Object.assign(frame, {
      plugin: m.plugin,
      page: m.page,
      slot: m.slot,
      screen: m.screen || (m.target && m.target.screen) || "",
      region: m.region || (m.target && m.target.region) || "",
      ...(m.target || {}),
    });
    Object.freeze(frame);

    flushPreInit();

    if (document.readyState === "loading") {
      await new Promise((resolve) => document.addEventListener("DOMContentLoaded", resolve, { once: true }));
    }
    const extension = document.querySelector('script[type="module"]');
    if (extension) await mountExtension(extension.src);

    if (pendingWbMount && slotOpts && typeof slotOpts.mount === "function") {
      pendingWbMount = false;
      mountWorkbench();
    }

    if (mirror.state) {
      emit("state", mirror.state);
      if (slotOpts && typeof slotOpts.onState === "function") safe(slotOpts.onState, mirror.state, wb);
    }

    installKeyForwarder();
    send("ready");
    if (SMALL) measure();
  };

  events["drawer.visibility"] = (m) => emit("drawer.visibility", !!m.open);
  events["drawer.models"] = () => emit("drawer.models");

  // In-process peer channels for direct Shadow DOM extensions mounted inside a workbench frame.
  let localToolsProvider = null;
  const extPeerListeners = new Map(); // plugin -> Set<{ id, fn }>
  function makeExtPeers(plugin, pageId, track) {
    return Object.freeze({
      post(data) {
        const set = extPeerListeners.get(plugin);
        if (!set) return;
        for (const sub of Array.from(set)) {
          if (sub.id !== pageId) safe(sub.fn, data);
        }
      },
      on(fn) {
        if (typeof fn !== "function") return () => {};
        if (!extPeerListeners.has(plugin)) extPeerListeners.set(plugin, new Set());
        const sub = { id: pageId, fn };
        extPeerListeners.get(plugin).add(sub);
        const off = () => extPeerListeners.get(plugin)?.delete(sub);
        track(off);
        return off;
      },
    });
  }

  function createExtensionPs(ext, host = {}) {
    const extPlugin = String(ext.plugin || "");
    const extOwner = ext.owner || `plugin:${extPlugin}`;
    const disposers = [];
    const track = (off) => {
      if (typeof off === "function") disposers.push(off);
      return off;
    };
    const rawViewer = makeViewerApi(extPlugin);
    const extViewer = Object.freeze({
      ...rawViewer,
      on: (ev, fn) => track(rawViewer.on(ev, fn)),
    });
    const extAssets = makeAssetsApi(extPlugin);
    const extPeers = makeExtPeers(extPlugin, ext.id, track);
    const extOn = (ev, fn) => track(on(ev, fn));
    const extCall = (actionId, req) =>
      request("call", { action: String(actionId || ""), req: req === undefined ? null : req, extPlugin });
    const extRunJob = async (label, actionId, req, opts = {}) => {
      const run = `r${++runSeq}`;
      if (typeof opts.onPreview === "function") previews.set(run, opts.onPreview);
      try {
        return await request("runJob", {
          run,
          extPlugin,
          label: String(label || "").slice(0, 80),
          action: String(actionId || ""),
          req: req === undefined ? null : req,
          preview: previews.has(run),
          syncState: opts.syncState !== false,
          toastDone: opts.toastDone ? String(opts.toastDone).slice(0, 200) : "",
          toast: opts.toast !== false,
        });
      } catch (err) {
        if (opts.rethrow) throw err;
        return null;
      } finally {
        previews.delete(run);
      }
    };
    const extJobs = Object.freeze({
      enqueue(actionId, args = {}, opts = {}) {
        const id = `j${++jobSeq}`;
        const key = opts.key !== undefined && opts.key !== null ? String(opts.key).slice(0, 80) : id;
        const rec = { opts: opts || {}, status: "queued" };
        jobRecs.set(id, rec);
        request("jobs.enqueue", {
          job: id,
          extPlugin,
          action: String(actionId || ""),
          args: args || {},
          key,
          label: String(opts.label || actionId || "Job").slice(0, 80),
          preview: typeof opts.onPreview === "function",
        }).catch((err) => {
          jobRecs.delete(id);
          safe(() => rec.opts.onError?.(err));
        });
        return { id, key, get status() { return rec.status; }, cancel: () => extJobs.cancel(id) };
      },
      cancel: (idOrKey) => request("jobs.cancel", { idOrKey: String(idOrKey || ""), extPlugin }).catch(() => false),
      cancelAll: () => request("jobs.cancel", { all: true, extPlugin }).catch(() => 0),
      stop: () => request("job.stop", {}),
      list: () => mirror.jobs.filter((j) => j.owner === extOwner || j.plugin === extPlugin).map(summary),
      byKey: (key) => {
        const j = mirror.jobs.find((x) => (x.owner === extOwner || x.plugin === extPlugin) && x.key === String(key));
        return j ? summary(j) : null;
      },
      onChange: (fn) => track(jobs.onChange(fn)),
    });
    const extPending = Object.freeze({
      add: (edit) => pendingAdd(edit, extPlugin),
      count: () => extVisiblePendingKeys(extPlugin).length,
      keys: (screen, item) => extVisiblePendingKeys(extPlugin).filter((key) => {
        const full = `${extPlugin}/${key}`;
        const edit = extRegisteringEdits.get(full) || extEdits.get(full);
        return (!screen || edit?.screen === screen) && (item === undefined || edit?.item === item);
      }),
      value: (key) => isExtPending(extPlugin, key) ? (extRegisteringEdits.get(`${extPlugin}/${key}`) || extEdits.get(`${extPlugin}/${key}`))?.value ?? null : null,
      restore: (key, value) => request("pending.restore", { key, value, extPlugin }),
      reset: (key) => request("pending.restore", { key, base: true, extPlugin }),
      drop: (keys) => request("pending.drop", { keys, extPlugin }),
      apply: (keys) => request("pending.apply", { keys, extPlugin }),
    });
    if (typeof host.onDispose === "function") {
      host.onDispose(() => {
        for (const off of disposers.splice(0)) safe(off);
      });
    }
    return Object.freeze({
      version: VERSION,
      frame: Object.freeze({
        id: ext.id,
        page: ext.id,
        plugin: extPlugin,
        owner: extOwner,
        slot: ext.slot,
        screen: frame.screen || "",
        region: ext.region || "",
        step: ext.step || null,
        tool: ext.tool || null,
      }),
      mount: (slot, el, opts = {}) => (typeof host.mount === "function" ? host.mount(slot, el, opts) : { el, unmount: () => el?.remove?.() }),
      ui,
      on: extOn,
      state: Object.freeze({
        get: () => mirror.state,
        on: extOn,
        get version() { return mirror.version; },
      }),
      call: extCall,
      runJob: extRunJob,
      jobs: extJobs,
      preferences: Object.freeze({
        get: (key) => request("preferences", { key, extPlugin }),
        set: (key, value) => request("preferences", { key, value: String(value), extPlugin }),
      }),
      pending: extPending,
      tools: host.tools || Object.freeze({ active: () => null, select: () => Promise.resolve(false) }),
      viewer: extViewer,
      assets: extAssets,
      peers: extPeers,
      navigate,
      toast: toastMessage,
      confirm: (opts) => request("confirm", { opts: opts && typeof opts === "object" ? opts : { message: String(opts || "") } }),
      busy: () => mirror.busy,
    });
  }

  const ps = {
    version: VERSION,
    // { plugin, page, slot, screen, region, step | tool }: where this page is mounted.
    frame,
    // Mounts this page's own slot once, with `el` appended (or null with opts.mount(wb) for "screen.workbench"). Returns { el, unmount }. "screen.workbench" opts: { screen, mount(wb), toolbar = true, toggles }, wb.root is the element to fill. Throws when slot is not the page's declared slot.
    mount,
    // Studio components, see ps.ui.*.
    ui,
    // Subscribes to "state", "pipeline", "connection", "viewer", "busy" or "peer" (or "*"); returns an unsubscribe function.
    on,
    state: Object.freeze({
      // The studio snapshot: project.data (the project's data, e.g. project.data.variants is the outfits keyed by id, each { id, name, ... }), project.active_variant, and more.
      get: () => mirror.state,
      on,
      get version() {
        return mirror.version;
      },
    }),
    // Calls one of this plugin's own actions that declares an `http` route; resolves to its result, rejects with the action's error.
    call,
    // Runs a plugin action as a visible job; opts { onPreview(dataUrl, step), syncState = true, toast = true, toastDone, rethrow }. Resolves to the action's result, or null when it failed (a toast shows why) unless opts.rethrow.
    runJob,
    jobs,
    suggestScreen: (mode, on) => send("screen.suggest", { mode, on }),
    ...(SLOT === "app.drawer" ? { drawer: Object.freeze({
      close: () => request("drawer.close", {}),
      onVisibility: (fn) => on("drawer.visibility", fn),
      onModelsChanged: (fn) => on("drawer.models", fn),
      jobs: (op, args) => request("drawer.job", {verb: op, action: args?.action, args: args?.args, jobId: args?.id}),
      llm: (op, task, args) => request("drawer.llm", {verb: op, task, ...args}),
      screens: () => request("drawer.screens", {}),
      markScreenshot: (draftId) => request("drawer.markScreenshot", {draftId}),
      revert: (name, snapshot) => request("drawer.revert", {name, snapshot}),
    }) } : {}),
    preferences: Object.freeze({
      get: key => request("preferences", { key }),
      set: (key, value) => request("preferences", { key, value: String(value) }),
    }),
    theme: Object.freeze({ setBackdrop: name => request("theme.backdrop", { name }) }),
    // Switches screen: mode is one of this plugin's screen ids, "guide" or "models"; opts { outfit, group }.
    navigate,
    pending: Object.freeze({
      // Queues an undoable edit: edit { key (letters, digits, - _ . : ; at most 80), label, action, args(value) => action args, value, previous, screen?, item?, show?(value) }. `action` is one of this plugin's own actions with effect "project"; Apply runs it with args(value) and gives one Undo step. Adding the same key again replaces the value. Resolves true once queued.
      add: (edit) => pendingAdd(edit),
      count: () => mirror.pendingCount,
      keys: (screen, item) => visiblePendingKeys().filter(key => {
        const edit = registeringEdits.get(key) || edits.get(key);
        return edit?.screen === screen && (item === undefined || edit.item === item);
      }),
      value: (key) => isPending(key) ? (registeringEdits.get(key) || edits.get(key))?.value ?? null : null,
      restore: (key, value) => request("pending.restore", { key, value }),
      reset: (key) => request("pending.restore", { key, base: true }),
      drop: (keys) => request("pending.drop", { keys }),
      // Runs the queued edits named by keys now (one Undo step); resolves with the shell's apply result.
      apply: (keys) => request("pending.apply", { keys }),
    }),
    history: Object.freeze({
      undo: () => request("history.step", { direction: "undo" }),
      redo: () => request("history.step", { direction: "redo" }),
    }),
    extensions: Object.freeze({
      refresh: () => request("wb.extensions.get", {}),
      pending: () => mirror.screenPending || 0,
      apply: (actionOrder = []) => request("wb.pending.apply", { actionOrder }),
      discard: () => request("wb.pending.discard", {}),
      viewport: (rect) => {
        send("wb.viewport", { viewport: rect || null });
        return Promise.resolve(true);
      },
      createPs: createExtensionPs,
      setToolsProvider: (provider) => {
        localToolsProvider = provider || null;
      },
      emitTools: (tool) => {
        mirror.tool = tool || null;
        emit("tools", mirror.tool);
      },
      restoreEdit: (token, after) => request("wb.extensionEdit.restore", { token, after }),
    }),
    steps: Object.freeze({
      get: () => mirror.steps,
      methods: () => request("steps.methods", {}),
      choose: (step, method) => request("steps.choose", { step, method }),
      run: (step, args, label) => request("steps.run", { step, args, label }),
      pageArgs: (step) => request("steps.pageArgs", { step }),
      pageJob: (step, args, label, extPlugin) => request("steps.pageJob", { step, args, label, ...(extPlugin ? { extPlugin } : {}) }),
    }),
    tools: Object.freeze({
      active: () => (localToolsProvider ? localToolsProvider.active() : mirror.tool),
      select: (id) => (localToolsProvider ? localToolsProvider.select(id ? String(id) : null) : request("tool.select", { tool: id ? String(id) : null })),
    }),
    viewer,
    assets,
    peers: Object.freeze({ post: (data) => send("peer", { data }), on: (fn) => on("peer", fn) }),
    // A short message; isError makes it red; opts { action: { label, onClick } } adds a button.
    toast: toastMessage,
    // The studio's confirm modal: opts a message string or { message, ... }; resolves true or false (or the chosen choice id).
    confirm: (opts) => request("confirm", { opts: opts && typeof opts === "object" ? opts : { message: String(opts || "") } }),
    // True while a studio job runs.
    busy: () => mirror.busy,
  };
  Object.defineProperty(ps, "viewer", {
    enumerable: true,
    configurable: false,
    get() {
      return (!mirror.info && !bootCapsKnown) || hasViewerCap ? viewer : undefined;
    },
  });
  window.ps = Object.freeze(ps);

  rawPost({ t: "ev", ev: "hello", page: PAGE });
})();
/* ==== /PS-FRAME ==== */
