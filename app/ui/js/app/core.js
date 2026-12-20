/* Universal Studio Shell core helpers & state (domain-agnostic). */

const $ = (id) => document.getElementById(id);

const psPipe = {
  manifest: null,
  steps: null,
};

const uiState = {
  kind: "",
  busy: false,
  busyDepth: 0,
  busyKind: "generic",
  activeMode: "",
  activeVariant: "default",
  variants: [],
  psTool: null,
  lastSnapshot: null,
  project: { name: "", path: "", folder: "", exists: false },
  undo: { can_undo: false, can_redo: false, undo: [], redo: [] },
  gpu: { state: "connecting", usedMb: 0, totalMb: 0, note: "" },
  setupStatus: null,
  setupAutoOpened: false,
  setupPollTimer: null,
  setupPollInFlight: false,
  pollTimer: null,
  pollInFlight: false,
  interruptedRequested: false,
};

function getStopButtons() {
  return [$("btn-stop")].filter(Boolean);
}

// Toasts float over the workspace. Info toasts fade after 3 s and replace each other;
// error toasts stay until dismissed and are recorded in the Activity log.
function toast(msg, isError = false, opts = {}) {
  const stack = ensureToastStack();
  let text = String(msg ?? "");
  const group = isError && missingModelGroup(text);
  if (group) {
    text = modelErrorText(text, group);
    opts = { ...opts, action: { label: "Open Models", onClick: () => openModelsModal(true, group.id) } };
  }
  if (!isError) stack.querySelectorAll(".toast:not(.error):not(.sticky)").forEach((t) => t.remove());
  const el = document.createElement("div");
  el.className = "toast" + (isError ? " error" : "") + (opts.sticky && !isError ? " sticky" : "");
  el.setAttribute("role", isError ? "alert" : "status");
  const span = document.createElement("span");
  span.className = "toast-msg";
  span.textContent = text;
  el.appendChild(span);
  const close = () => el.remove();
  if (isError && !opts.action && /out of video memory|virtual memory|out of memory/i.test(text) && $("btn-unload")) {
    opts = { ...opts, action: { label: "Free GPU Memory", onClick: () => $("btn-unload").click() } };
  }
  if (opts.action && opts.action.label) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "tiny toast-action";
    b.textContent = opts.action.label;
    b.onclick = () => {
      close();
      opts.action.onClick?.();
    };
    el.appendChild(b);
  }
  if (isError || opts.sticky) {
    const x = document.createElement("button");
    x.type = "button";
    x.className = "tiny toast-close";
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("viewBox", "0 0 16 16");
    icon.setAttribute("aria-hidden", "true");
    icon.setAttribute("shape-rendering", "crispEdges");
    const path = document.createElementNS(icon.namespaceURI, "path");
    path.setAttribute("d", "M3 3h2v2h2v2h2V5h2V3h2v2h-2v2H9v2h2v2h2v2h-2v-2H9V9H7v2H5v2H3v-2h2V9h2V7H5V5H3z");
    icon.appendChild(path);
    x.appendChild(icon);
    x.setAttribute("aria-label", "Dismiss");
    x.title = "Dismiss";
    x.onclick = close;
    el.appendChild(x);
    if (isError) {
      if (typeof noteActivityError === "function") noteActivityError(text);
      const errs = stack.querySelectorAll(".toast.error");
      for (let i = 0; i < errs.length - 3; i++) errs[i].remove();
    } else {
      stack.querySelectorAll(".toast.sticky").forEach((t) => t !== el && t.remove());
    }
  } else {
    setTimeout(close, opts.duration || 3000);
  }
  stack.appendChild(el);
  positionTopOverlays();
}

function ensureToastStack() {
  let stack = $("toast-stack");
  if (!stack) {
    stack = document.createElement("div");
    stack.id = "toast-stack";
    stack.className = "toast-stack";
    document.body.appendChild(stack);
  }
  return stack;
}

// Keep header overlays and toasts aligned cleanly below the top bar.
function positionTopOverlays() {
  const css = document.documentElement.style;
  const header = document.querySelector("header");
  const top = header ? Math.round(header.getBoundingClientRect().bottom) : 0;
  css.setProperty("--ux-overlay-top", `${top}px`);
  css.setProperty("--ux-toast-top", `${top + 8}px`);
  const stage = $("studio-stage");
  const panel = stage?.querySelector('#panel-3d:not([hidden])');
  const view = panel?.querySelector(".viewport-view, .ps-region-viewport:not(.is-empty)");
  const vr = window.psFrames?.viewportRect(uiState.activeMode) || view?.getBoundingClientRect();
  const overViewport = !!(vr && vr.width > 0 && vr.height > 0);
  const stack = $("toast-stack");
  if (stack) stack.classList.toggle("over-viewport", overViewport);
  if (overViewport) {
    css.setProperty("--ux-toast-bottom", `${Math.round(window.innerHeight - vr.bottom + 10)}px`);
    css.setProperty("--ux-toast-cx", `${Math.round(vr.left + vr.width / 2)}px`);
    css.setProperty("--ux-toast-maxw", `${Math.round(Math.max(240, vr.width - 32))}px`);
  }
  if (!positionTopOverlays.ro && typeof ResizeObserver === "function") {
    positionTopOverlays.ro = new ResizeObserver(() => positionTopOverlays());
    ["header", "#studio-stage"].forEach((sel) => {
      const el = document.querySelector(sel);
      if (el) positionTopOverlays.ro.observe(el);
    });
  }
}
window.addEventListener("resize", () => positionTopOverlays());

function errorDetailText(data, fallback) {
  const d = data && (data.detail ?? data.message ?? data.error);
  if (Array.isArray(d)) {
    return d.map((e) => `${(e.loc || []).slice(1).join(".") || "request"}: ${e.msg || e}`).join("; ");
  }
  if (typeof d === "string" && d.trim()) return d;
  return data ? JSON.stringify(data) : fallback;
}

const PS_CLIENT_ID = `w${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;

async function api(path, opts = {}) {
  let res;
  try {
    const headers = opts.body instanceof FormData ? {} : { "Content-Type": "application/json" };
    res = await fetch(`/api/lite${path}`, {
      ...opts,
      headers: { ...headers, ...(opts.headers || {}), "X-Polysprite-Client": PS_CLIENT_ID },
    });
  } catch (_) {
    const err = new Error("Can't reach the Polysprite engine — it may have stopped or crashed.");
    err.status = 0;
    err.kind = "offline";
    throw err;
  }
  if (!res.ok) {
    let detail = null;
    let kind = null;
    let body = null;
    try {
      const data = await res.json();
      body = data;
      detail = errorDetailText(data, null);
      kind = data && data.kind;
    } catch (_) {}
    if (!detail) {
      detail =
        res.status >= 500
          ? `The engine failed with an unexpected error (HTTP ${res.status}).`
          : `Request failed (HTTP ${res.status} ${res.statusText || ""}).`.replace(" )", ")");
    }
    if (res.status >= 500 && typeof noteProjectStatus === "function") noteProjectStatus(path, opts.method, null);
    const err = new Error(detail);
    err.status = res.status;
    err.kind = kind || (res.status === 507 ? "oom" : null);
    if (body && typeof body === "object") {
      for (const k of ["code", "fix", "retryable", "state_changed", "locked", "field"]) {
        if (k in body) err[k] = body[k];
      }
    }
    throw err;
  }
  const data = await res.json();
  if (typeof noteProjectStatus === "function") noteProjectStatus(path, opts.method, data);
  if (data && typeof data.job_id === "string" && String(opts.method || "GET").toUpperCase() === "POST" && typeof uiJobIds !== "undefined") {
    uiJobIds.add(data.job_id);
  }
  return data;
}

async function openAppFolder(which, file = null, path = null) {
  try {
    const res = await fetch("/api/open-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ which, file, path }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    return data;
  } catch (err) {
    toast(`Could not open the folder: ${err.message}`, true);
    return null;
  }
}
window.openAppFolder = openAppFolder;

const TEXTAREA_AUTO_MAX_PX = 240;

function autoGrowTextarea(ta) {
  if (!ta || ta.tagName !== "TEXTAREA") return;
  if (ta.offsetParent === null) return;
  ta.style.height = "auto";
  const sh = ta.scrollHeight || 0;
  if (sh <= 0) {
    ta.style.height = "";
    return;
  }
  const cs = typeof getComputedStyle === "function" ? getComputedStyle(ta) : null;
  const borderExtra =
    cs && cs.boxSizing === "border-box"
      ? (parseFloat(cs.borderTopWidth) || 0) + (parseFloat(cs.borderBottomWidth) || 0)
      : 0;
  const full = sh + borderExtra;
  const next = Math.min(full, TEXTAREA_AUTO_MAX_PX);
  ta.style.height = `${next}px`;
  ta.style.overflowY = full > TEXTAREA_AUTO_MAX_PX ? "auto" : "hidden";
}

function autoGrowAllTextareas(root = document) {
  if (!root || typeof root.querySelectorAll !== "function") return;
  root.querySelectorAll("textarea").forEach(autoGrowTextarea);
}
