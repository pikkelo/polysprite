/* ==== LIVE-SYNC: the app's event stream (GET /api/lite/events) ====
   The studio sends `state-changed` after every change, whoever made it (this window, an agent, a plugin),
   naming the window that made it (its client id, core.js PS_CLIENT_ID). Changes this window made itself
   are already on screen; anything else is read again from /state the way the app does after its own
   actions, keeping the camera, the open tool, the selection and any touch-ups not applied yet. `job`
   events (queued, running, progress, the end) keep the activity list current. When the stream drops
   or goes quiet (the studio restarts, or says `bye` on exit) the job slot says it's reconnecting; the
   stream comes back with growing waits and the state is read again. When someone else opens, starts,
   renames or restores the project, the window shows it the way its own Open does and says who did it. */

const liveSync = {
  started: false,
  es: null,
  online: null, // null: never connected yet; true / false
  version: 0,
  wanted: false, // an outside change waits to be shown
  timer: null,
  inflight: false,
  retry: 0,
  retryTimer: null,
  showTimer: null,
  quietTimer: null,
  jobStatus: new Map(), // job_id -> last status seen on the stream
  projectEvents: [], // outside project changes not shown yet: {path, actor}
  jobsTimer: null,
  listeners: new Map(), // kind -> Set(fn); "*" gets every event
};

// Paths whose changes need the 3D view reloaded (the files behind /mesh/<stage> changed).
// Paths that open another project, or rename or restore the open one.
const LIVE_PROJECT_PATH = /\/projects?\/(create|open|new|delete|duplicate|rename|move)|\/folders\/|\/versions\/restore/;
// The studio pings a quiet stream every 5 s: this long without a word, it has gone.
const LIVE_QUIET_MS = 12000;

// Was this change made by this window?
function liveSyncIsOwn(ev) {
  const client = ev && ev.data && ev.data.client;
  return !!client && typeof PS_CLIENT_ID !== "undefined" && client === PS_CLIENT_ID;
}

function liveSyncOn(kind, fn) {
  if (!liveSync.listeners.has(kind)) liveSync.listeners.set(kind, new Set());
  liveSync.listeners.get(kind).add(fn);
  return () => liveSync.listeners.get(kind)?.delete(fn);
}

function liveSyncEmit(kind, data) {
  for (const k of [kind, "*"]) {
    for (const fn of liveSync.listeners.get(k) || []) {
      try {
        fn(data, kind);
      } catch (err) {
        console.warn(`[ps] a ${kind} listener failed:`, err);
      }
    }
  }
}

// Called once start-up has shown the restored workspace (startup.js).
function liveSyncStart() {
  if (liveSync.started) return;
  liveSync.started = true;
  liveSyncConnect();
  document.addEventListener("ps:busy", (e) => {
    if (e.detail && !e.detail.on && liveSync.wanted) liveSyncSchedule(150); // shown once this window's job ends
  });
}

function liveSyncConnect() {
  clearTimeout(liveSync.retryTimer);
  if (liveSync.es) liveSync.es.close();
  const es = new EventSource("/api/lite/events");
  liveSync.es = es;
  const lost = () => {
    if (liveSync.es !== es) return;
    clearTimeout(liveSync.quietTimer);
    es.close();
    liveSync.es = null;
    liveSyncDropped();
  };
  const heard = () => {
    clearTimeout(liveSync.quietTimer);
    liveSync.quietTimer = setTimeout(lost, LIVE_QUIET_MS); // a socket left open by a stopped studio says nothing
  };
  const handlePayload = (rawData, fallbackKind = null) => {
    let ev = null;
    try {
      ev = JSON.parse(rawData);
    } catch (_) {
      return;
    }
    if (!ev || typeof ev !== "object") return;
    if (typeof ev.kind !== "string") {
      if (!fallbackKind) return;
      ev = { kind: fallbackKind, version: ev.version, data: ev };
    }
    heard();
    if (ev.kind === "bye") return lost(); // the studio is stopping
    liveSyncOnEvent(ev);
  };
  es.onmessage = (m) => handlePayload(m.data);
  // Named SSE events emitted by studio-kernel (`event: hello | state | job | plugins | settings | lagged | bye`)
  for (const name of ["hello", "state", "state-changed", "job", "plugins", "plugins-changed", "registry-reloaded", "settings", "lagged", "bye", "llm", "ping", "agent-ask", "agent-ask-done", "agent-notice", "inspect-request"]) {
    es.addEventListener(name, (m) => handlePayload(m.data, name));
  }
  es.onerror = lost;
}

function liveSyncOnEvent(ev) {
  if (ev.kind === "ping") return;
  if (ev.kind === "hello") {
    const wasDown = liveSync.online === false;
    liveSync.retry = 0;
    liveSync.version = ev.version || 0;
    liveSyncSetOnline(true);
    if (wasDown) liveSyncBack();
  } else if (ev.kind === "state-changed" || ev.kind === "state") {
    liveSync.version = ev.version || liveSync.version;
    const own = liveSyncIsOwn(ev);
    if (!own) {
      const path = (ev.data && ev.data.path) || "";
      if (LIVE_PROJECT_PATH.test(path) && liveSync.projectEvents.length < 20) {
        liveSync.projectEvents.push({ path, actor: (ev.data && ev.data.actor) || "" });
      }
    }
    // A frame shares this window's client id, while its action result goes back to the frame.
    if (!own || ev.data?.actor?.startsWith("plugin:")) {
      liveSyncChanged();
    }
  } else if (ev.kind === "plugins") {
    liveSyncEmit("plugins-changed", ev);
  } else if (ev.kind === "lagged") {
    liveSync.version = ev.version || liveSync.version;
    liveSyncChanged(); // events were missed: read everything again
    liveSyncJobsChanged();
  } else if (ev.kind === "job") {
    liveSyncJobEvent(ev.data || {});
  }
  // Raw SSE `event: state` is a change notification, not a full snapshot (`applySessionSnapshot` emits "state").
  liveSyncEmit(ev.kind === "state" ? "state-changed" : ev.kind, ev);
}

function liveSyncChanged() {
  liveSync.wanted = true;
  liveSyncSchedule(200);
}

// A job was queued, started or ended (progress alone doesn't change the activity list).
function liveSyncJobEvent(d) {
  if (!d.job_id) return;
  const job = uiState.job && d.actor === "ui" ? uiState.job : uiState.activity.find(j => j.agentJobId === d.job_id);
  if (job && (d.status === "running" || job.serverId === d.job_id)) updateJobProgress(job, d);
  if (liveSync.jobStatus.get(d.job_id) === d.status) return;
  liveSync.jobStatus.set(d.job_id, d.status);
  if (liveSync.jobStatus.size > 400) liveSync.jobStatus.delete(liveSync.jobStatus.keys().next().value);
  liveSyncJobsChanged();
}

function liveSyncJobsChanged() {
  clearTimeout(liveSync.jobsTimer);
  liveSync.jobsTimer = setTimeout(() => {
    if (typeof pollAgentJobs === "function") pollAgentJobs();
  }, 150);
}

function liveSyncSchedule(ms) {
  clearTimeout(liveSync.timer);
  liveSync.timer = setTimeout(liveSyncRefresh, ms);
}

// Who made an outside change, as the user would say it.
function liveSyncWho(actor) {
  if (actor === "agent") return "The agent";
  if (actor.startsWith("plugin:")) {
    const id = actor.slice(7);
    const p = typeof pluginsDlgState !== "undefined" && pluginsDlgState.plugins.find((x) => x.name === id);
    return (p && p.title) || "A plugin";
  }
  return "Another window";
}

// What the outside project events since the last refresh did: {opened, note} (note "" when nothing to say).
function liveSyncProjectNote(events, before, st) {
  const project = (st && st.project) || {};
  const name = project.name || project.title || "";
  const was = (before && before.project && before.project.path) || "";
  const kind = (st && st.kind) || project.kind || "";
  let opened = false;
  let note = "";
  for (const { path, actor, quiet } of events) {
    const who = liveSyncWho(actor);
    if (quiet) {
      // an agent's own notice already said what it did (agent_ask.js): show the change, say nothing more
      opened ||= /\/projects?\/(create|new|open|delete|folder)\b|\/folders\/|\/versions?\/restore/.test(path);
      continue;
    }
    if (/\/projects?\/(create|new)\b/.test(path)) {
      opened = true;
      const kindLabel = typeof shellKindLabel === "function" && kind ? shellKindLabel(kind).toLowerCase() : (kind === "prop" ? "prop" : kind || "project");
      note = `${who} started a new ${kindLabel}`;
    } else if (/\/projects?\/(open|delete|folder)\b|\/folders\//.test(path)) {
      opened = true;
      note = `${who} opened ${name}`;
    } else if (/\/versions?\/restore/.test(path)) {
      opened = true;
      note = `${who} put back an earlier version`;
    } else if (/\/projects?\/rename\b/.test(path) && project.path !== was && !note) {
      note = `${who} renamed the project to ${name}`;
    }
  }
  // the same project read again (an agent reopened it) needs no word
  if (opened && /opened/.test(note) && project.path === was) note = "";
  return { opened, note };
}

async function liveSyncRefresh() {
  if (!liveSync.wanted) return;
  // This window's own job gets the state it expects; show the outside change once it's done (ps:busy),
  // and never while the studio is away.
  if (uiState.busy || liveSync.online === false || document.body.classList.contains("session-loading")) {
    if (!uiState.busy) liveSyncSchedule(400);
    return;
  }
  if (liveSync.inflight) {
    liveSyncSchedule(200);
    return;
  }
  liveSync.inflight = true;
  liveSync.wanted = false;
  const events = liveSync.projectEvents.splice(0);
  try {
    const st = await api("/state");
    // A local edit may have begun while the state request was in flight.
    if (uiState.busy) {
      liveSync.wanted = true;
      liveSync.projectEvents.unshift(...events);
      return;
    }
    const project = liveSyncProjectNote(events, uiState.lastSnapshot, st);
    if (project.opened) {
      // another project (or an earlier version): shown like this window's own Open, camera and all
      await showOpenedProject(st);
      if (project.note) toast(project.note);
      return;
    }
    if (project.note) toast(project.note);
    const keep = liveSyncKeepTyping();
    const applying = applySessionSnapshot(st);
    keep();
    await applying;
  } catch (_) {
    liveSync.wanted = true; // offline: read again once the stream is back
    liveSync.projectEvents.unshift(...events);
  } finally {
    liveSync.inflight = false;
  }
}

// What the person is typing isn't replaced by a refresh they didn't ask for.
function liveSyncKeepTyping() {
  const el = document.activeElement;
  const typing = el && (el.tagName === "TEXTAREA" || (el.tagName === "INPUT" && /^(text|search|number|)$/.test(el.type || "")));
  if (!typing) return () => {};
  const value = el.value;
  let s = null;
  let e = null;
  try {
    s = el.selectionStart;
    e = el.selectionEnd;
  } catch (_) {}
  return () => {
    if (!el.isConnected || el.value === value) return;
    el.value = value;
    try {
      if (s !== null) el.setSelectionRange(s, e);
    } catch (_) {}
  };
}

// ---- the stream drops and comes back

async function liveSyncDropped() {
  liveSyncSetOnline(false);
  const wait = Math.min(8000, 500 * 2 ** liveSync.retry);
  liveSync.retry = Math.min(liveSync.retry + 1, 6);
  clearTimeout(liveSync.retryTimer);
  liveSync.retryTimer = setTimeout(liveSyncConnect, wait);
}

function liveSyncSetOnline(on) {
  const was = liveSync.online;
  liveSync.online = on;
  if (on) {
    clearTimeout(liveSync.showTimer);
    liveSyncShowReconnecting(false);
  } else if (was !== false) {
    // a short blip (a reload of the app layer) shows nothing; only a real restart does
    liveSync.showTimer = setTimeout(() => {
      if (liveSync.online === false) liveSyncShowReconnecting(true);
    }, 1200);
  }
  if (was !== on) liveSyncEmit("connection", { kind: "connection", online: on });
}

function liveSyncShowReconnecting(on) {
  const slot = $("job-slot");
  const el = $("job-reconnect");
  if (!slot || !el) return;
  slot.classList.toggle("is-reconnecting", on);
  el.hidden = !on;
  if (on) {
    uiState.gpu = { ...(uiState.gpu || {}), state: "offline" };
    if (typeof renderGpuMeter === "function") renderGpuMeter();
  }
}

// Back after a drop: the studio may have restarted, so everything is read again.
function liveSyncBack() {
  liveSync.wanted = true;
  liveSyncSchedule(50);
  if (typeof refreshStatus === "function") refreshStatus();
  if (typeof psPipe !== "undefined") Object.assign(psPipe, { manifest: null });
  if (typeof window.psRefreshManifest === "function") window.psRefreshManifest();
  if (typeof pollAgentJobs === "function") pollAgentJobs();
}
/* ==== /LIVE-SYNC ==== */
