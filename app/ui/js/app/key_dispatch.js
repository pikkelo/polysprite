/* ==== KEY-DISPATCH: single top-level keydown dispatcher & Play-mode input capture ====
   Centralizes shell-level keyboard routing (capture phase for modals/popovers/Escape hierarchy,
   bubble phase for workspace shortcuts & active screen handlers) and manages wb.captureInput(bool)
   so Play mode suspends studio shortcuts while keeping a visible Stop button + Shift+Esc escape hatch. */
(function () {
  "use strict";

  const captureHandlers = []; // [{ id, priority, fn }]
  const bubbleHandlers = [];  // [{ id, priority, fn }]
  const state = {
    captured: false,
    owner: null,
    label: "Play mode",
    onEscape: null,
    barEl: null,
    labelEl: null,
  };

  function insertSorted(list, entry) {
    const idx = list.findIndex((x) => x.id === entry.id);
    if (idx >= 0) list.splice(idx, 1);
    list.push(entry);
    list.sort((a, b) => b.priority - a.priority);
  }

  function register(id, fn, { phase = "bubble", priority = 0 } = {}) {
    if (!id || typeof fn !== "function") return () => {};
    const list = phase === "capture" ? captureHandlers : bubbleHandlers;
    insertSorted(list, { id: String(id), priority: Number(priority) || 0, fn });
    return () => {
      const i = list.findIndex((x) => x.id === String(id));
      if (i >= 0) list.splice(i, 1);
    };
  }

  function ensureCaptureBar() {
    if (state.barEl && state.barEl.isConnected) return state.barEl;
    const bar = document.createElement("div");
    bar.id = "ps-play-capture-bar";
    bar.className = "ps-play-capture-bar";
    bar.setAttribute("role", "status");
    bar.setAttribute("aria-live", "polite");
    bar.hidden = true;

    const dot = document.createElement("i");
    dot.className = "ps-play-capture-dot";
    const lbl = document.createElement("span");
    lbl.className = "ps-play-capture-label";
    lbl.textContent = "Play mode";

    const stopBtn = document.createElement("button");
    stopBtn.type = "button";
    stopBtn.id = "btn-ps-capture-stop";
    stopBtn.className = "small danger ps-play-capture-stop";
    stopBtn.textContent = "Stop";
    stopBtn.addEventListener("click", () => exitCapture("button"));

    const hint = document.createElement("span");
    hint.className = "ps-play-capture-hint";
    const k1 = document.createElement("kbd");
    k1.textContent = "Shift+Esc";
    hint.append(k1, document.createTextNode(" to exit"));

    bar.append(dot, lbl, stopBtn, hint);
    document.body.appendChild(bar);
    state.barEl = bar;
    state.labelEl = lbl;
    return bar;
  }

  function syncCaptureBar() {
    if (!document.body) return;
    document.body.classList.toggle("ps-input-captured", state.captured);
    if (!state.captured && !state.barEl) return;
    const bar = ensureCaptureBar();
    bar.hidden = !state.captured;
    if (state.labelEl) state.labelEl.textContent = state.label || "Play mode";
  }

  function setCapture(on, opts = {}) {
    const next = !!on;
    if (next) {
      state.captured = true;
      state.owner = opts.owner || null;
      state.label = typeof opts.label === "string" && opts.label.trim() ? opts.label.trim().slice(0, 48) : "Play mode";
      state.onEscape = typeof opts.onEscape === "function" ? opts.onEscape : null;
    } else {
      if (opts.owner && state.owner && opts.owner !== state.owner) return false;
      state.captured = false;
      state.owner = null;
      state.onEscape = null;
    }
    syncCaptureBar();
    document.dispatchEvent(new CustomEvent("ps:captureInput", { detail: { captured: state.captured, owner: state.owner } }));
    return true;
  }

  function exitCapture(reason = "escape") {
    if (!state.captured) return false;
    const cb = state.onEscape;
    state.captured = false;
    state.owner = null;
    state.onEscape = null;
    syncCaptureBar();
    document.dispatchEvent(new CustomEvent("ps:captureInput", { detail: { captured: false, reason } }));
    if (typeof cb === "function") {
      try {
        cb(reason);
      } catch (err) {
        console.warn("[keys]", err);
      }
    }
    return true;
  }

  function isEscapeHatch(e) {
    return !!(e && e.key === "Escape" && e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey);
  }

  function runList(list, e) {
    for (const item of list.slice()) {
      if (e.defaultPrevented || e._psHandled) break;
      try {
        if (item.fn(e) === true) {
          e._psHandled = true;
          break;
        }
      } catch (err) {
        console.warn(`[keys:${item.id}]`, err);
      }
    }
  }

  // Single top-level capture listener
  document.addEventListener(
    "keydown",
    (e) => {
      if (state.captured) {
        if (isEscapeHatch(e)) {
          e.preventDefault();
          e.stopPropagation();
          exitCapture("hotkey");
        }
        return;
      }
      runList(captureHandlers, e);
    },
    true
  );

  // Single top-level bubble listener
  document.addEventListener("keydown", (e) => {
    if (state.captured) return;
    if (e.defaultPrevented || e._psHandled) return;
    runList(bubbleHandlers, e);
  });

  window.psKeyDispatch = Object.freeze({
    register,
    setCapture,
    exitCapture,
    isCaptured: () => state.captured,
    captureOwner: () => state.owner,
    isEscapeHatch,
  });
})();
/* ==== /KEY-DISPATCH ==== */
