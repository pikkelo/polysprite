/* ==== PAGE-API: window.ps & window.psHost, version 1.0 ====
   Host-side runtime for the pure Studio Shell:
   - Manifest loading & live refresh (`psStart`, `psRefreshManifest`)
   - Action calls (`call`, `runJob`), non-blocking background job queue (`jobs`)
   - Navigation (`navigate`), studio confirmation modal (`confirm`)
   - Split-region tool rail & options hosting (`mountTool`, `selectTool`, `mountForTool`)
   - Universal host pending-edit store (`pendingAdd`, `psPendingApplyAll`, `psPendingDiscardAll`)
   Plugin pages run exclusively in sandboxed frames (`plugin_frames.js` + `frame/ps_frame.js`),
   and peer viewer capabilities route through the per-screen capability bridge in `plugin_frames.js`. */

(function () {
  "use strict";
  const PS_VERSION = "1.0";
  const RESERVED_KEYS = new Set("z y s".split(" "));
  const tools = new Map(); // id -> { opts, btn, optsBox, key, screenId }
  const forTool = []; // { tool, box, screenId }
  const stepRunOpts = new Map(); // step -> { args, job, owner, frame }
  const stepLabels = new Map(); // step -> the main button's text a page of the step asked for
  const pendingEdits = new Map(); // key -> { edit, value, base }
  function h(tag, cls, text) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  const ui = window.PsUi;

  function openSteamKeyboard() {
    if ($("settings-steam-keyboard").checked) {
      fetch("/api/open-steam-keyboard", { method: "POST" }).catch(() => {});
    }
  }
  window.psOnTextClick(openSteamKeyboard);

  // ---------------------------------------------------------------- calls and state

  function actionRoute(id) {
    const m = typeof psPipe !== "undefined" && psPipe.manifest ? psPipe.manifest.actions || {} : {};
    return m[id] || null;
  }

  async function ensureManifest() {
    if (typeof psPipe === "undefined") return;
    if (!psPipe.manifest) psPipe.manifest = await api("/ui/manifest").catch(() => false);
  }

  function psError(status, body, fallback) {
    const b = body && typeof body === "object" ? body : {};
    const detail = typeof b.detail === "string" && b.detail ? b.detail : fallback;
    const err = new Error(detail);
    Object.assign(err, {
      status,
      detail,
      code: b.code || (status === 0 ? "offline" : status >= 500 ? "internal" : "bad_request"),
      fix: b.fix || null,
      retryable: !!b.retryable || status === 0,
      state_changed: !!b.state_changed,
    });
    for (const [k, v] of Object.entries(b)) if (!(k in err)) err[k] = v;
    return err;
  }

  async function call(target, req, opts = {}) {
    let method = opts.method;
    let path = String(target || "");
    if (!path.startsWith("/")) {
      await ensureManifest();
      const r = actionRoute(path);
      if (!r || !r.path) throw psError(404, { code: "not_found" }, `No action '${target}' the page can call.`);
      path = r.path;
      method = method || r.method;
      if (path.includes("{")) {
        req = { ...req };
        path = path.replace(/\{([\w-]+)\}/g, (_match, key) => {
          const value = req[key];
          if (typeof value !== "string" || !value) throw psError(400, { code: "bad_request" }, `Missing '${key}'.`);
          delete req[key];
          return encodeURIComponent(value);
        });
      }
    } else if (!path.startsWith("/api/")) {
      path = `/api/lite${path}`;
    }
    method = (method || (req === undefined || req === null ? "GET" : "POST")).toUpperCase();
    const headers = { "X-Polysprite-Actor": opts.actor || "ui" };
    if (typeof PS_CLIENT_ID !== "undefined") headers["X-Polysprite-Client"] = PS_CLIENT_ID;
    let url = path;
    let body;
    if (req !== undefined && req !== null) {
      if (method === "GET") {
        const q = new URLSearchParams(Object.entries(req).filter(([, v]) => v !== undefined && v !== null)).toString();
        if (q) url += (url.includes("?") ? "&" : "?") + q;
      } else {
        headers["Content-Type"] = "application/json";
        body = JSON.stringify(req);
      }
    }
    let res;
    try {
      res = await fetch(url, { method, headers, body });
    } catch (_) {
      throw psError(0, null, "Can't reach the Polysprite engine. It may be restarting.");
    }
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch (_) {
      data = text;
    }
    if (!res.ok) throw psError(res.status, data, `The request failed (HTTP ${res.status}).`);
    if (data?.exported === true) window.PolyspriteTheme.showBoxed({ file: data.file, path: data.path });
    return data;
  }

  async function runJob(label, actionIdOrPath, req, opts = {}) {
    if (typeof uiState !== "undefined" && uiState.busy && !opts.allowNested) {
      // A refusal fails like any other job error, so it can't pass for a cancel.
      const err = psError(409, { code: "busy" }, "Another job is running. Try again when it finishes.");
      if (opts.toast !== false && typeof toast === "function") toast(err.message, true);
      if (opts.rethrow) throw err;
      return null;
    }
    if (typeof setBusy === "function") {
      setBusy(true, label || "Working…", opts.kind || "plugin");
    }
    const job = typeof uiState !== "undefined" && uiState.job;
    if (job) job.onPreview = opts.onPreview;
    try {
      const data =
        typeof actionIdOrPath === "function"
          ? await actionIdOrPath()
          : await call(actionIdOrPath, req, opts);
      if (data && typeof data === "object" && data.interrupted) {
        if (typeof notifyStopped === "function") notifyStopped();
        return data;
      }
      if (
        data &&
        typeof data === "object" &&
        data.project &&
        opts.syncState !== false &&
        typeof applySessionSnapshot === "function"
      ) {
        await applySessionSnapshot(data);
      }
      if (opts.toastDone && typeof toast === "function") toast(opts.toastDone);
      return data;
    } catch (err) {
      if (typeof isAbortError === "function" && isAbortError(err)) {
        if (typeof notifyStopped === "function") notifyStopped();
      } else if (opts.toast !== false && typeof toast === "function") {
        toast((err && err.message) || "The action failed.", true);
      }
      if (opts.rethrow) throw err;
      return null;
    } finally {
      if (job) delete job.onPreview;
      if (typeof setBusy === "function") setBusy(false);
    }
  }

  async function navigate(mode, opts = {}) {
    const target = String(mode || "").trim();
    if (!target) return false;
    const variant = opts.variant || opts.outfit;
    if (variant && typeof uiState !== "undefined" && variant !== uiState.activeVariant) {
      await call("/variants/select", { id: String(variant) }).catch(() => null);
      const st = await call("/state").catch(() => null);
      if (st && typeof applySessionSnapshot === "function") await applySessionSnapshot(st);
    }
    if (typeof requestStudioMode === "function") {
      return await requestStudioMode(target);
    }
    if (typeof setStudioMode === "function") {
      setStudioMode(target);
      return true;
    }
    return false;
  }

  async function confirmDialog(opts = {}) {
    if (typeof askChoice !== "function") return false;
    const o = opts && typeof opts === "object" ? opts : { message: String(opts || "") };
    const title = String(o.title || "Confirm").slice(0, 120);
    const rawMsg = o.message ?? o.text ?? "";
    const message = Array.isArray(rawMsg)
      ? rawMsg.slice(0, 6).map((l) => String(l || "").slice(0, 300))
      : String(rawMsg || "").slice(0, 500);
    if (Array.isArray(o.choices) && o.choices.length) {
      const choices = o.choices.slice(0, 5).map((c) => ({
        id: c && c.id !== undefined ? c.id : null,
        label: String((c && c.label) || "OK").slice(0, 48),
        primary: !!(c && c.primary),
        danger: !!(c && c.danger),
      }));
      return await askChoice({ title, message, choices });
    }
    const cancelLabel = String(o.cancelLabel || "Cancel").slice(0, 48);
    const okLabel = String(o.okLabel || o.confirmLabel || "OK").slice(0, 48);
    const pick = await askChoice({
      title,
      message,
      choices: [
        { id: null, label: cancelLabel },
        { id: "ok", label: okLabel, primary: !o.danger, danger: !!o.danger },
      ],
    });
    return pick === "ok";
  }

  function onEvent(kind, fn) {
    if (typeof fn !== "function") return () => {};
    const off = typeof liveSyncOn === "function" ? liveSyncOn(kind, fn) : () => {};
    return off;
  }

  const state = {
    get: () => (typeof uiState !== "undefined" ? uiState.lastSnapshot || null : null),
    on: onEvent,
    get version() {
      return typeof liveSync !== "undefined" ? liveSync.version : 0;
    },
  };

  // ---------------------------------------------------------------- non-blocking background job queue (ps.jobs)

  const JOB_MAX_CONCURRENT = 2;
  const JOB_POLL_MS = 180;
  const JOB_FLOOD_LIMIT = 64;
  const JOB_FLOOD_WINDOW_MS = 1000;
  const JOB_TERMINAL = new Set(["succeeded", "failed", "cancelled", "interrupted"]);

  let jobSeq = 0;
  const enqueueTimes = [];
  const activeJobs = new Map();
  const pendingJobIds = [];
  let runningJobCount = 0;
  const jobListeners = new Set();

  function inferJobOwner(actionId) {
    const aid = String(actionId || "");
    const dot = aid.indexOf(".");
    const prefix = dot > 0 ? aid.slice(0, dot) : "";
    const mf = typeof psPipe !== "undefined" ? psPipe.manifest : null;
    if (prefix && mf && Array.isArray(mf.screens)) {
      const sc = mf.screens.find((s) => s && (s.id === prefix || s.owner === `plugin:${prefix}`));
      if (sc && sc.owner) return sc.owner;
    }
    return prefix ? `plugin:${prefix}` : "core";
  }

  function jobMatchesOwner(rec, ownerPrefix) {
    const p = String(ownerPrefix || "");
    if (!p) return true;
    if (p.startsWith("plugin:")) return rec.owner === p;
    const area = p.endsWith(".") ? p.slice(0, -1) : p;
    if (!area) return false;
    return rec.owner === area || rec.owner === `plugin:${area}` || rec.actionId === area || rec.actionId.startsWith(`${area}.`);
  }

  function computeJobPosition(rec) {
    if (rec.status === "running") return 0;
    if (typeof rec.serverQueuePos === "number" && rec.serverQueuePos > 0) return rec.serverQueuePos;
    let pos = 0;
    for (const j of activeJobs.values()) {
      if (j.status === "queued") {
        pos += 1;
        if (j.id === rec.id) return pos;
      }
    }
    return 1;
  }

  function jobSummary(rec) {
    return {
      id: rec.id,
      key: rec.key,
      label: rec.label,
      actionId: rec.actionId,
      owner: rec.owner,
      status: rec.status,
      fraction: rec.fraction,
      position: computeJobPosition(rec),
      cancel: () => cancelJob(rec.id),
    };
  }

  function emitJobsChanged() {
    if (typeof xsSyncQueuePills === "function") xsSyncQueuePills();
    for (const fn of Array.from(jobListeners)) {
      try {
        fn();
      } catch (err) {
        console.warn("[ps.jobs]", err);
      }
    }
  }

  function sleepMs(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function serverCancelJob(serverJobId) {
    if (!serverJobId) return;
    const headers = { "X-Polysprite-Actor": "ui" };
    if (typeof PS_CLIENT_ID !== "undefined") headers["X-Polysprite-Client"] = PS_CLIENT_ID;
    fetch(`/api/lite/jobs/${encodeURIComponent(serverJobId)}/cancel`, { method: "POST", headers }).catch(() => {});
  }

  function finishJob(rec, finalStatus) {
    rec.status = finalStatus;
    activeJobs.delete(rec.id);
    const qIdx = pendingJobIds.indexOf(rec.id);
    if (qIdx >= 0) pendingJobIds.splice(qIdx, 1);
    emitJobsChanged();
    if (finalStatus === "cancelled") {
      try {
        rec.opts.onCancel?.();
      } catch (cbErr) {
        console.warn("[ps.jobs]", cbErr);
      }
    }
  }

  async function runQueuedJob(rec) {
    if (rec.cancelled) {
      finishJob(rec, "cancelled");
      return;
    }
    rec.status = "running";
    emitJobsChanged();

    const headers = { "Content-Type": "application/json", "X-Polysprite-Actor": rec.opts.actor || "ui" };
    if (typeof PS_CLIENT_ID !== "undefined") headers["X-Polysprite-Client"] = PS_CLIENT_ID;

    let submitted = null;
    let useDirectCall = false;
    try {
      const res = await fetch("/api/lite/jobs?wait=0", {
        method: "POST",
        headers,
        body: JSON.stringify({ tool: "call_action", args: { name: rec.actionId, args: rec.args || {} } }),
      });
      const text = await res.text();
      let data = null;
      try {
        data = text ? JSON.parse(text) : null;
      } catch (_) {
        data = text;
      }
      if (!res.ok) {
        const code = data && typeof data === "object" ? data.code : "";
        await ensureManifest();
        if (!rec.opts.actor && (res.status === 404 || res.status === 403 || code === "not_found" || code === "forbidden") && actionRoute(rec.actionId)) {
          useDirectCall = true;
        } else {
          throw psError(res.status, data, `Could not start background job (${res.status}).`);
        }
      } else {
        submitted = data;
      }
    } catch (err) {
      if (rec.cancelled) {
        finishJob(rec, "cancelled");
        return;
      }
      finishJob(rec, "error");
      try {
        rec.opts.onError?.(err);
      } catch (cbErr) {
        console.warn("[ps.jobs]", cbErr);
      }
      return;
    }

    if (useDirectCall) {
      try {
        const res = await call(rec.actionId, rec.args || {});
        if (rec.cancelled) {
          finishJob(rec, "cancelled");
          return;
        }
        rec.fraction = 1;
        finishJob(rec, "done");
        try {
          rec.opts.onDone?.(res, null);
        } catch (cbErr) {
          console.warn("[ps.jobs]", cbErr);
        }
      } catch (err) {
        if (rec.cancelled) {
          finishJob(rec, "cancelled");
          return;
        }
        finishJob(rec, "error");
        try {
          rec.opts.onError?.(err);
        } catch (cbErr) {
          console.warn("[ps.jobs]", cbErr);
        }
      }
      return;
    }

    const serverJobId = submitted && submitted.job_id;
    rec.serverJobId = serverJobId || null;
    if (serverJobId && typeof uiJobIds !== "undefined") uiJobIds.add(serverJobId);
    if (submitted && submitted.status === "queued") {
      rec.status = "queued";
      rec.serverQueuePos = typeof submitted.queue_position === "number" ? submitted.queue_position : null;
      emitJobsChanged();
    }
    if (rec.cancelled && serverJobId) serverCancelJob(serverJobId);

    let lastJob = submitted;
    let pollCount = 0;
    let lastPreviewStep = -1;

    while (lastJob && !JOB_TERMINAL.has(lastJob.status)) {
      if (rec.cancelled && serverJobId && !rec.cancelSent) {
        rec.cancelSent = true;
        serverCancelJob(serverJobId);
      }
      await sleepMs(JOB_POLL_MS);
      pollCount += 1;
      try {
        const r = await fetch(`/api/lite/jobs/${encodeURIComponent(serverJobId)}`, {
          method: "GET",
          headers: { "X-Polysprite-Actor": "ui" },
        });
        if (!r.ok) break;
        lastJob = await r.json();
      } catch (_) {
        break;
      }

      if (lastJob) {
        const nextPos = typeof lastJob.queue_position === "number" ? lastJob.queue_position : null;
        const prog = lastJob.progress && typeof lastJob.progress === "object" ? lastJob.progress : null;
        const nextFrac = prog && typeof prog.fraction === "number" ? Math.max(0, Math.min(1, prog.fraction)) : rec.fraction;
        const nextStatus = lastJob.status === "queued" ? "queued" : "running";
        const changed = nextFrac !== rec.fraction || nextStatus !== rec.status || nextPos !== rec.serverQueuePos;
        rec.fraction = nextFrac;
        rec.serverQueuePos = nextPos;
        if (!JOB_TERMINAL.has(lastJob.status)) rec.status = nextStatus;
        if (changed) {
          emitJobsChanged();
          if (typeof rec.opts.onProgress === "function") {
            try {
              rec.opts.onProgress(rec.fraction, (prog && prog.stage) || "", lastJob);
            } catch (cbErr) {
              console.warn("[ps.jobs]", cbErr);
            }
          }
        }
        if (lastJob.status === "running" && typeof rec.opts.onPreview === "function" && pollCount % 2 === 0) {
          try {
            const pv = await call("/progress/preview").catch(() => null);
            if (pv?.job_id === serverJobId && pv.image_b64 && pv.step !== lastPreviewStep) {
              lastPreviewStep = pv.step;
              rec.opts.onPreview(`data:image/png;base64,${pv.image_b64}`, pv.progress?.step || 0, pv);
            }
          } catch (_) {}
        }
      }
    }

    if (rec.cancelled || (lastJob && (lastJob.status === "cancelled" || lastJob.status === "interrupted"))) {
      finishJob(rec, "cancelled");
      return;
    }

    if (lastJob && lastJob.status === "succeeded") {
      rec.fraction = 1;
      finishJob(rec, "done");
      try {
        rec.opts.onDone?.(lastJob.result, lastJob);
      } catch (cbErr) {
        console.warn("[ps.jobs]", cbErr);
      }
      return;
    }

    const errObj = lastJob && lastJob.error ? lastJob.error : null;
    const err = psError((errObj && errObj.status_code) || 500, errObj, (errObj && (errObj.message || errObj.detail)) || "Background job failed.");
    finishJob(rec, "error");
    try {
      rec.opts.onError?.(err, lastJob);
    } catch (cbErr) {
      console.warn("[ps.jobs]", cbErr);
    }
  }

  function pumpJobQueue() {
    while (runningJobCount < JOB_MAX_CONCURRENT && pendingJobIds.length > 0) {
      const nextId = pendingJobIds.shift();
      const rec = activeJobs.get(nextId);
      if (!rec || rec.cancelled) continue;
      runningJobCount += 1;
      runQueuedJob(rec).finally(() => {
        runningJobCount = Math.max(0, runningJobCount - 1);
        pumpJobQueue();
      });
    }
  }

  function cancelJob(idOrKey) {
    const target = String(idOrKey || "");
    if (!target) return false;
    let rec = activeJobs.get(target) || null;
    if (!rec) {
      for (const j of activeJobs.values()) {
        if (j.key === target || j.serverJobId === target) {
          rec = j;
          break;
        }
      }
    }
    if (!rec) return false;
    rec.cancelled = true;
    const qIdx = pendingJobIds.indexOf(rec.id);
    if (qIdx >= 0) {
      pendingJobIds.splice(qIdx, 1);
      finishJob(rec, "cancelled");
      return true;
    }
    if (rec.serverJobId) {
      rec.cancelSent = true;
      serverCancelJob(rec.serverJobId);
    }
    emitJobsChanged();
    return true;
  }

  const jobs = Object.freeze({
    enqueue(actionId, args = {}, opts = {}) {
      const now = Date.now();
      while (enqueueTimes.length > 0 && now - enqueueTimes[0] >= JOB_FLOOD_WINDOW_MS) {
        enqueueTimes.shift();
      }
      if (enqueueTimes.length >= JOB_FLOOD_LIMIT) {
        throw new Error("Too many background jobs queued at once.");
      }
      enqueueTimes.push(now);

      const id = `q_${++jobSeq}`;
      const key = opts && opts.key !== undefined && opts.key !== null ? String(opts.key) : id;
      const label = opts && opts.label ? String(opts.label) : String(actionId || "Job");
      const owner = (opts && opts.owner) || inferJobOwner(actionId);
      const rec = {
        id,
        key,
        label,
        actionId: String(actionId || ""),
        args: args && typeof args === "object" ? { ...args } : {},
        owner,
        opts: opts || {},
        status: "queued",
        fraction: 0,
        serverJobId: null,
        serverQueuePos: null,
        cancelled: false,
        cancelSent: false,
      };
      activeJobs.set(id, rec);
      pendingJobIds.push(id);
      emitJobsChanged();
      pumpJobQueue();
      return {
        id: rec.id,
        key: rec.key,
        get status() {
          return rec.status;
        },
        cancel: () => cancelJob(rec.id),
      };
    },
    byKey(key) {
      const k = String(key || "");
      if (!k) return null;
      for (const rec of activeJobs.values()) {
        if (rec.key === k && (rec.status === "queued" || rec.status === "running")) {
          return jobSummary(rec);
        }
      }
      return null;
    },
    list(ownerPrefix) {
      const out = [];
      for (const rec of activeJobs.values()) {
        if ((rec.status === "queued" || rec.status === "running") && jobMatchesOwner(rec, ownerPrefix)) {
          out.push(jobSummary(rec));
        }
      }
      out.sort((a, b) => (a.status === "running" ? 0 : 1) - (b.status === "running" ? 0 : 1) || a.position - b.position);
      return out;
    },
    onChange(fn) {
      if (typeof fn !== "function") return () => {};
      jobListeners.add(fn);
      const off = () => jobListeners.delete(fn);
        return off;
    },
    cancel(idOrKey) {
      return cancelJob(idOrKey);
    },
    cancelAll(ownerPrefix) {
      let count = 0;
      for (const rec of Array.from(activeJobs.values())) {
        if (jobMatchesOwner(rec, ownerPrefix)) {
          if (cancelJob(rec.id)) count += 1;
        }
      }
      return count;
    },
  });

  // ---------------------------------------------------------------- split-region tools & mounts

  function defaultSplitScreenId() {
    if (typeof shellScreens === "function") {
      const sc = shellScreens().find((s) => s && (s.id === "3d" || s.layout === "split"));
      if (sc) return sc.id;
    }
    return "3d";
  }

  function wrap(el, slot, opts) {
    const box = h("div", "ps-mount");
    box.dataset.slot = slot;
    if (opts.owner) box.dataset.owner = opts.owner;
    if (el) box.appendChild(el);
    return box;
  }

  function placeInCard(slot, step, el, opts = {}) {
    const screenId = String(opts.screen || defaultSplitScreenId());
    const slotId = String(opts.slotId || `${screenId}.sidebar`);
    const box = el && el.classList && el.classList.contains("ps-frame-box") ? el : wrap(el, slot, opts);
    if (step) box.dataset.step = String(step);
    const host = typeof shellEnsureSlotRegion === "function"
      ? shellEnsureSlotRegion({ id: slotId, screen: screenId, region: "sidebar" })
      : null;
    if (host) {
      host.appendChild(box);
      if (typeof shellSyncSplitRegions === "function") shellSyncSplitRegions(screenId);
    }
    return box;
  }

  function mountTool(el, opts = {}) {
    const id = String(opts.id || "");
    if (!/^[a-z0-9_.-]+$/i.test(id)) throw new Error('ps.mount("rail.tool"): opts.id is required (letters, digits, - _ .)');
    if (tools.has(id)) throw new Error(`ps.mount("rail.tool"): a tool '${id}' is already on the rail`);
    const screenId = String(opts.screen || defaultSplitScreenId());
    let key = opts.key ? String(opts.key).toLowerCase() : "";
    const taken = new Set([...tools.values()].filter((t) => t.screenId === screenId).map((t) => t.key));
    if (key && (RESERVED_KEYS.has(key) || taken.has(key) || key.length !== 1)) {
      console.warn(`[ps] tool '${id}': key '${key}' is taken; no shortcut`);
      key = "";
    }
    const label = opts.label || id;
    const btn = h("button", "hud-btn ps-rail-btn ps-tool");
    btn.type = "button";
    btn.dataset.tool = `ps:${id}`;
    btn.dataset.screen = screenId;
    btn.title = key ? `${label} (${key.toUpperCase()})` : label;
    btn.setAttribute("aria-label", label);
    if (opts.icon instanceof Node) btn.appendChild(opts.icon);
    else if (opts.icon && ui.icon) btn.appendChild(ui.icon(opts.icon));
    else btn.appendChild(h("span", "ps-tool-letter", label.charAt(0).toUpperCase()));
    if (key) btn.appendChild(h("kbd", "", key.toUpperCase()));
    btn.onclick = () => selectTool(uiState.psTool === id ? null : id);

    const kinds = Array.isArray(opts.kinds) && opts.kinds.length ? opts.kinds.map(String) : [];
    if (kinds.length) btn.dataset.kinds = kinds.join(",");

    const railHost = opts.detached ? null : opts.slotId && typeof shellEnsureSlotRegion === "function"
      ? shellEnsureSlotRegion({ id: opts.slotId, screen: screenId, region: "rail" })
      : typeof shellGetSplitRegion === "function"
        ? shellGetSplitRegion(screenId, "rail")
        : null;
    if (railHost) railHost.appendChild(btn);

    const optsBox = h("div", "ps-tool-opts");
    optsBox.dataset.psTool = id;
    optsBox.dataset.screen = screenId;
    optsBox.hidden = true;
    if (kinds.length) optsBox.dataset.kinds = kinds.join(",");
    if (el) optsBox.appendChild(el);

    const optsHost = !opts.detached && typeof shellGetSplitRegion === "function" ? shellGetSplitRegion(screenId, "options") : null;
    if (optsHost) optsHost.appendChild(optsBox);

    tools.set(id, { opts: { ...opts, label }, btn, optsBox, key, screenId });
    if (typeof shellSyncKindVisibility === "function") shellSyncKindVisibility();
    syncTools();
    if (typeof shellSyncSplitRegions === "function") shellSyncSplitRegions(screenId);
    return { el: optsBox, btn, unmount: () => unmountTool(id) };
  }

  function unmountTool(id) {
    const t = tools.get(id);
    if (!t) return;
    const screenId = t.screenId;
    if (uiState.psTool === id) selectTool(null);
    t.btn.remove();
    t.optsBox.remove();
    tools.delete(id);
    if (typeof shellSyncSplitRegions === "function") shellSyncSplitRegions(screenId);
  }

  function selectTool(id) {
    const prev = uiState.psTool || null;
    if (id && !tools.has(id)) return;
    if (prev === id) return;
    const affectedScreens = new Set();
    if (prev) {
      const prevRec = tools.get(prev);
      if (prevRec) affectedScreens.add(prevRec.screenId);
      uiState.psTool = null;
      try {
        prevRec?.opts.onDeselect?.();
      } catch (err) {
        console.warn("[ps]", err);
      }
    }
    if (id) {
      const nextRec = tools.get(id);
      if (nextRec) affectedScreens.add(nextRec.screenId);
      uiState.psTool = id;
      try {
        nextRec?.opts.onSelect?.();
      } catch (err) {
        console.warn("[ps]", err);
      }
    }
    syncTools();
    for (const sid of affectedScreens) {
      if (typeof shellSyncSplitRegions === "function") shellSyncSplitRegions(sid);
    }
    document.dispatchEvent(new CustomEvent("ps:tool", { detail: { active: uiState.psTool || null } }));
  }

  function syncTools() {
    const active = uiState.psTool || null;
    const screens = new Set();
    tools.forEach((t, id) => {
      screens.add(t.screenId);
      t.btn.classList.toggle("active", id === active);
      t.btn.disabled = !!uiState.busy && !!t.opts.lockBusy;
      t.optsBox.hidden = id !== active;
    });
    forTool.forEach((entry) => {
      screens.add(entry.screenId);
      entry.box.hidden = entry.tool !== active;
    });
    if (typeof shellSyncSplitRegions === "function") {
      screens.forEach((sid) => shellSyncSplitRegions(sid));
    }
  }

  function onKey(e) {
    if (e.ctrlKey || e.metaKey || e.altKey || !tools.size) return false;
    if (typeof uiState === "undefined" || !uiState.activeMode) return false;
    if (document.querySelector(".models-modal-overlay:not([hidden])")) return false;
    const t = e.target;
    if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return false;
    const key = (e.key || "").toLowerCase();
    for (const [id, tool] of tools) {
      if (
        tool.screenId === uiState.activeMode &&
        tool.key &&
        tool.key === key &&
        !tool.btn.hidden &&
        tool.btn.dataset.kindHidden !== "1" &&
        tool.btn.offsetParent !== null &&
        !tool.btn.disabled
      ) {
        e.preventDefault();
        selectTool(uiState.psTool === id ? null : id);
        return true;
      }
    }
    return false;
  }
  if (window.psKeyDispatch) window.psKeyDispatch.register("ps-rail-tools", onKey, { phase: "bubble", priority: 10 });
  else window.addEventListener("keydown", onKey);

  function mountForTool(el, opts = {}) {
    const tool = String(opts.tool || "");
    if (!tool) throw new Error('ps.mount("tool.options"): opts.tool is required');
    const t = tools.get(tool);
    const screenId = String(opts.screen || (t && t.screenId) || defaultSplitScreenId());
    const box = h("div", "ps-tool-opts");
    box.hidden = true;
    if (el) box.appendChild(el);
    const host = t ? t.optsBox : typeof shellGetSplitRegion === "function" ? shellGetSplitRegion(screenId, "options") : null;
    if (host) host.appendChild(box);
    const entry = { tool, box, screenId };
    if (t) box.hidden = false;
    else forTool.push(entry);
    syncTools();
    return {
      el: box,
      unmount: () => {
        box.remove();
        const i = forTool.indexOf(entry);
        if (i >= 0) forTool.splice(i, 1);
        if (typeof shellSyncSplitRegions === "function") shellSyncSplitRegions(screenId);
      },
    };
  }

  // ---------------------------------------------------------------- universal pending-edit store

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

  function emitPendingChanged() {
    document.dispatchEvent(new CustomEvent("ps:pending", { detail: {} }));
    if (typeof shellSyncEditBar === "function") shellSyncEditBar();
  }

  function pendingAdd(edit) {
    const key = String((edit && edit.key) || "");
    if (!key || typeof edit.action !== "string" || typeof edit.args !== "function") {
      throw new Error("ps.pending.add: { key, action, args(value) } are required");
    }
    let cur = pendingEdits.get(key);
    if (cur && pendingSame(cur.value, cur.base)) cur = null;
    const before = cur ? cur.value : edit.previous ?? null;
    const entry = cur || { base: edit.previous ?? null };
    entry.edit = edit;
    entry.value = edit.value;
    pendingEdits.set(key, entry);
    if (edit.recordHistory) {
      edit.recordHistory(before, edit.value);
    } else if (edit.screen && typeof xsPushPending === "function" && typeof xsStates !== "undefined" && xsStates.has(edit.screen)) {
      xsPushPending(edit.screen, key, before, edit.value, edit.label);
    }
    try {
      edit.show?.(edit.value);
    } catch (err) {
      console.warn("[ps]", err);
    }
    if (edit.screen && typeof xsRender === "function" && typeof xsDefs !== "undefined" && xsDefs.has(edit.screen)) {
      xsRender(edit.screen);
    }
    emitPendingChanged();
    return true;
  }

  function pendingRestore(key, value) {
    const entry = pendingEdits.get(key);
    if (!entry) return;
    entry.value = value;
    try {
      entry.edit.show?.(value);
    } catch (err) {
      console.warn("[ps]", err);
    }
    emitPendingChanged();
  }

  function pendingAllKeys() {
    return [...pendingEdits].filter(([, e]) => !pendingSame(e.value, e.base)).map(([k]) => k);
  }

  async function pendingPayload(entries) {
    const out = [];
    for (const entry of entries) {
      const one = { action: entry.edit.action, args: await entry.edit.args(entry.value) };
      const owner = entry.edit.plugin ? `plugin:${entry.edit.plugin}` : (actionRoute(entry.edit.action) || {}).owner || "";
      if (owner.startsWith("plugin:")) one.plugin = owner.slice(7);
      out.push(one);
    }
    return out;
  }

  async function pendingApplyKeys(keys, { returnResults = false, actionOrder = [] } = {}) {
    const list = (keys || []).filter((k) => pendingEdits.has(k));
    const ranks = new Map(actionOrder.map((id, index) => [id, index]));
    const rank = (key) => ranks.get(pendingEdits.get(key)?.edit.action) ?? ranks.size;
    list.sort((a, b) => rank(a) - rank(b));
    if (!list.length) return true;
    const entries = list.map(key => ({ key, ...pendingEdits.get(key) }));
    const edits = await pendingPayload(entries);
    const label = entries.length === 1 ? (entries[0].edit.label || "Apply edit") : "Apply edits";
    const result = await runJob(label, "/edits/apply", { edits, label }, { allowNested: true, syncState: false, rethrow: true, toast: false });
    if (result.interrupted) return returnResults ? result : false;
    for (const { key, value } of entries.slice(0, result.applied.length)) {
      const entry = pendingEdits.get(key);
      if (entry) entry.base = value;
    }
    emitPendingChanged();
    const st = await call("/state").catch(() => null);
    if (st && typeof applySessionSnapshot === "function") await applySessionSnapshot(st);
    return returnResults ? result : true;
  }

  async function pendingApplyAll() {
    const keys = pendingAllKeys();
    if (!keys.length) return true;
    try {
      return await pendingApplyKeys(keys);
    } catch (err) {
      if (typeof toast === "function") toast(err.message, true);
      return false;
    }
  }

  function pendingDiscardAll() {
    const keys = pendingAllKeys();
    if (!keys.length) return;
    for (const key of keys) {
      const entry = pendingEdits.get(key);
      if (!entry) continue;
      pendingRestore(key, entry.base);
      pendingEdits.delete(key);
    }
    call("/edits/discard", {}).catch(() => {});
    emitPendingChanged();
  }

  function pendingRemove(keys) {
    const gone = (keys || []).filter((k) => pendingEdits.has(k));
    for (const key of gone) {
      pendingRestore(key, null);
      pendingEdits.delete(key);
    }
    if (gone.length) emitPendingChanged();
  }

  // ---------------------------------------------------------------- start & manifest lifecycle

  function emitReady() {
    document.dispatchEvent(new CustomEvent("ps:ready", { detail: { version: PS_VERSION } }));
  }

  function announceManifest() {
    const m = typeof psPipe !== "undefined" ? psPipe.manifest : null;
    if (m) document.dispatchEvent(new CustomEvent("ps:manifest", { detail: m }));
  }

  let refreshing = null;
  async function refreshManifest() {
    if (typeof psPipe === "undefined") return;
    if (refreshing) return refreshing;
    refreshing = (async () => {
      const m = await api("/ui/manifest").catch(() => null);
      if (m) {
        psPipe.manifest = m;
        announceManifest();
      }
    })().finally(() => (refreshing = null));
    return refreshing;
  }

  let started = false;
  async function start() {
    if (started) return;
    started = true;
    if (typeof liveSyncOn === "function") {
      liveSyncOn("plugins-changed", refreshManifest);
      liveSyncOn("registry-reloaded", refreshManifest);
    }
    await ensureManifest();
    announceManifest();
    emitReady();
  }

  window.ps = Object.freeze({
    version: PS_VERSION,
    on: onEvent,
    jobs,
    ui,
    state: Object.freeze(state),
    call,
    runJob,
    navigate,
    confirm: confirmDialog,
    pending: Object.freeze({
      add: pendingAdd,
      count: () => pendingAllKeys().length,
    }),
    tools: Object.freeze({ active: () => uiState.psTool || null, select: selectTool }),
    steps: Object.freeze({
      get: () => (typeof psPipe !== "undefined" ? psPipe.steps || null : null),
      run: () => Promise.resolve(),
    }),
  });

  window.psHost = Object.freeze({
    openSteamKeyboard,
    mountTool,
    unmountTool,
    selectTool,
    mountForTool,
    placeInCard,
    railKeys: () => new Set([...RESERVED_KEYS, ...[...tools.values()].map((t) => t.key)].filter((k) => /^[a-z]$/.test(k))),
    setStepRun: (step, run) => {
      if (run) stepRunOpts.set(String(step), run);
      else {
        stepRunOpts.delete(String(step));
        stepLabels.delete(String(step));
      }
    },
    // the step's main button reads `text` (a page of the step says what it does now)
    setStepLabel: (step, text) => stepLabels.set(String(step), text),
    pendingAdd,
    pendingRemove,
    pendingCount: (prefix) => [...pendingEdits].filter(([k, e]) => k.startsWith(prefix) && !pendingSame(e.value, e.base)).length,
    jobs,
    call,
    runJob,
    navigate,
    confirm: confirmDialog,
  });

  window.psStart = start;
  window.psRefreshManifest = refreshManifest;
  window.psStepRunOpts = (step) => stepRunOpts.get(String(step)) || null;
  window.psStepLabel = (step) => stepLabels.get(String(step)) || "";
  window.psSyncTools = syncTools;
  window.psToolOff = () => uiState.psTool && selectTool(null);
  window.psToolEscape = () => {
    const t = uiState.psTool && tools.get(uiState.psTool);
    return !!(t && t.opts.onEscape && t.opts.onEscape());
  };
  window.psPendingAllKeys = pendingAllKeys;
  window.psPendingPayload = pendingPayload;
  window.psPendingApplyKeys = pendingApplyKeys;
  window.psPendingApplyAll = pendingApplyAll;
  window.psPendingDiscardAll = pendingDiscardAll;
  window.psScreenPending = (screen, item, includeUnscoped = false) =>
    [...pendingEdits]
      .filter(([, e]) => (e.edit.screen === screen || (includeUnscoped && !e.edit.screen))
        && !pendingSame(e.value, e.base) && (item === undefined || e.edit.item === item))
      .map(([k]) => k);
  window.psPendingValue = (key) => pendingEdits.get(key)?.value ?? null;
  window.psPendingBase = (key) => pendingEdits.get(key)?.base ?? null;
  window.psPendingRestore = pendingRestore;
  window.psPendingDrop = (keys) => {
    for (const key of keys) {
      if (!pendingEdits.has(key)) continue;
      pendingRestore(key, null);
      pendingEdits.delete(key);
    }
    emitPendingChanged();
  };
  window.psPendingForget = (keys) => {
    keys.forEach((key) => pendingEdits.delete(key));
    emitPendingChanged();
  };
  window.psPendingCommitted = (keys) => {
    for (const key of keys) {
      const entry = pendingEdits.get(key);
      if (entry) entry.base = entry.value;
    }
    emitPendingChanged();
  };
})();
/* ==== /PAGE-API ==== */
