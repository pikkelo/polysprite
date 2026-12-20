/* Shared native launch and workspace restoration presentation. */
(function () {
  "use strict";
  const root = document.getElementById("boot-screen") || document.getElementById("startup-restore");
  if (!root) return;
  const nativeBoot = root.id === "boot-screen";
  const assets = new URL("../", document.currentScript.src);
  const url = new URL(window.location.href);
  const now = Date.now();
  const seed = Number(url.searchParams.get("boot_started"));
  const startedAt = Number.isFinite(seed) && seed > 0 ? Math.min(seed, now) : now;
  if (!nativeBoot && url.searchParams.has("boot_started")) {
    url.searchParams.delete("boot_started");
    history.replaceState(history.state, "", url.pathname + url.search + url.hash);
  }
  root.classList.add("ps-startup");
  root.innerHTML = `<div class="boot-wrap"><div class="ps1-card">
    <div class="header-row"><img class="emblem-pip" alt="" width="96" height="96">
      <div class="brand-col"><img class="brand-wordmark" alt="Polysprite" width="177" height="33">
        <div class="brand-sub">Low-Poly &amp; Pixel Character Studio</div></div></div>
    <div class="divider"></div><div class="bar-shell"><div id="bar-segments" class="bar-segments"></div></div>
    <div class="status-row"><div id="status-msg" class="status-msg" role="status" aria-live="polite"></div>
      <div id="status-meta" class="status-meta" aria-label="Elapsed startup time"></div></div>
    <div id="diag-panel" class="diag-panel" hidden><pre id="diag-console" class="diag-console"></pre>
      <div class="action-row"><button type="button" id="btn-copy" class="ps1-btn secondary">Copy Log</button>
        <button type="button" id="btn-retry" class="ps1-btn">Retry Launch</button></div></div>
    </div></div>`;
  root.querySelector(".emblem-pip").src = new URL("vendor/brand/symbol.svg", assets);
  root.querySelector(".brand-wordmark").src = new URL("vendor/brand/wordmark.svg", assets);
  const status = root.querySelector("#status-msg");
  const elapsed = root.querySelector("#status-meta");
  const panel = root.querySelector("#diag-panel");
  const diagnostics = root.querySelector("#diag-console");
  const copy = root.querySelector("#btn-copy");
  const retry = root.querySelector("#btn-retry");
  const segments = Array.from({length:20}, () => {
    const segment = document.createElement("div");
    root.querySelector("#bar-segments").appendChild(segment);
    return segment;
  });
  const previousInert = new Map();
  function isolateBody() {
    for (const element of document.body.children) {
      if (!(element instanceof HTMLElement) || element === root || element.tagName === "SCRIPT") continue;
      if (!previousInert.has(element)) previousInert.set(element, element.inert);
      element.inert = true;
    }
  }
  const bodyObserver = new MutationObserver(isolateBody);
  function blockWorkspace() {
    isolateBody();
    bodyObserver.observe(document.body, {childList:true});
  }
  function releaseWorkspace() {
    bodyObserver.disconnect();
    for (const [element, inert] of previousInert) element.inert = inert;
    previousInert.clear();
  }
  function guardKeys(event) {
    if (root.hidden || !root.isConnected) return;
    event.stopImmediatePropagation();
    const key = event.key.toLowerCase();
    const command = event.ctrlKey || event.metaKey;
    const modifier = ["shift", "control", "alt", "meta"].includes(key);
    // Keep browser focus traversal, button activation and copying selected diagnostics native.
    if (command && key === "s") event.preventDefault();
    else if (!root.contains(event.target) && key !== "tab" && !modifier && !(command && key === "c")) {
      event.preventDefault();
    }
  }
  window.addEventListener("keydown", guardKeys, true);
  window.addEventListener("keyup", guardKeys, true);
  blockWorkspace();
  let failed = false;
  let tick = 0;
  let retrying = false;
  let timer = null;
  function draw() {
    if (failed || root.hidden) return;
    const seconds = Math.max(0, (Date.now() - screen.startedAt) / 1000);
    elapsed.textContent = seconds.toFixed(1).padStart(4,"0") + "s";
    const fill = Math.min(17, 2 + Math.floor(seconds * 2.2));
    const scan = fill + tick++ % (20-fill);
    segments.forEach((segment,index) => {
      segment.className = "seg" + (index === scan ? " scan" : index < fill ? " lit" : "");
    });
  }
  const screen = window.psStartup = {
    element:root, startedAt, onRetry:null,
    setStatus(text) { status.textContent = text; },
    complete() { root.hidden = true; clearInterval(timer); timer = null; releaseWorkspace(); },
    fail(headline, details) {
      draw();
      failed = true;
      const full = String(headline || "Studio could not start.").trim();
      const first = full.split(/\r?\n/).find(line => line.trim()) || "Studio could not start.";
      status.textContent = first.length > 140 ? first.slice(0,137) + "…" : first;
      status.classList.add("err");
      status.title = full;
      let text = String(details || "").trim();
      if (!text.startsWith(full)) text = full + (text ? "\n\n" + text : "");
      diagnostics.textContent = text;
      panel.hidden = false;
      diagnostics.scrollTop = diagnostics.scrollHeight;
      segments.forEach(segment => { segment.className = "seg fault"; });
    },
    reset() {
      screen.startedAt = Date.now(); failed = false; root.hidden = false; blockWorkspace();
      panel.hidden = true; status.classList.remove("err"); status.removeAttribute("title");
      diagnostics.textContent = ""; copy.textContent = "Copy Log";
      screen.setStatus(nativeBoot ? "Starting…" : "Opening workspace…");
      draw();
      if (timer === null) timer = setInterval(draw,95);
    }
  };
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(diagnostics.textContent);
      copy.textContent = "Copied";
      setTimeout(() => { copy.textContent = "Copy Log"; },1200);
    } catch (_) { /* The selectable diagnostics remain available when clipboard access is denied. */ }
  });
  retry.addEventListener("click", async () => {
    if (retrying) return;
    retrying = true; retry.disabled = true;
    screen.reset();
    try { if (screen.onRetry) await screen.onRetry(); }
    catch (error) { screen.fail("Retry failed: " + String(error), String(error)); }
    finally { retrying = false; retry.disabled = false; }
  });
  screen.setStatus(nativeBoot ? "Starting…" : "Opening workspace…");
  draw();
  timer = setInterval(draw,95);
})();
