const uiJobIds = new Set(); // POLISH-B (B15)

/* ==== UX-B: job activity log (last 20 jobs + errors) and finish notices ==== */
const ACTIVITY_MAX = 20;
uiState.activity = []; // newest first: { title, status: running|ok|error|stopped, t0, t1, error }
uiState.job = null; // the running job (also drives the progress strip, see renderJobProgress)
uiState.activityUnseen = 0;

function renderAgentJobStrip() {
  const strip = $("agent-job-strip");
  if (!strip) return;

  const job = uiState.busy
    ? null
    : uiState.activity
        .filter((item) => item.agent && (item.agentStatus === "running" || item.agentStatus === "queued"))
        .sort((a, b) => {
          const rank = (status) => (status === "running" ? 0 : 1);
          const byStatus = rank(a.agentStatus) - rank(b.agentStatus);
          if (byStatus) return byStatus;
          if (a.agentStatus === "queued" && a.queuePosition !== b.queuePosition) {
            return (a.queuePosition ?? Infinity) - (b.queuePosition ?? Infinity);
          }
          return a.t0 - b.t0;
        })[0];

  strip.hidden = !job;
  if (job) $("agent-job-label").textContent = job.title || "Agent job";
  watchJobProgress(uiState.job || job);
}

let watchedJob, progressTimer;

function watchJobProgress(job) {
  if (watchedJob === job) {
    if (job) renderJobProgress(job);
    return;
  }
  clearInterval(progressTimer);
  watchedJob = job;
  if (!job) return;
  renderJobProgress(job);
  let pending = false;
  let frame;
  progressTimer = setInterval(async () => {
    const id = job.serverId;
    if (pending || !id || job.agentStatus === "queued") return;
    pending = true;
    const pv = await psHost.call("/progress/preview").catch(() => null);
    pending = false;
    if (job !== watchedJob || !pv || id !== job.serverId) return;
    const wasRunning = !!job.worker;
    const own = pv.job_id === id;
    job.worker = own && pv.progress?.running ? pv.progress : null;
    renderJobProgress(job);
    const key = own && pv.image_b64 && [id, pv.stage, pv.meta?.view, pv.step].join("/");
    const image = key && key !== frame;
    frame = key;
    if (typeof job.onPreview === "function" && (image || job.worker || wasRunning)) {
      job.onPreview(image ? "data:image/png;base64," + pv.image_b64 : null, job.worker?.step || 0, own ? pv : {});
    }
  }, 350);
}

function updateJobProgress(job, snapshot) {
  if (job === uiState.job) uiJobIds.add(snapshot.job_id);
  const stage = job.progress?.stage;
  if (stage && stage !== snapshot.progress?.stage) {
    job.multi = true;
    if (job.worker) job.onPreview?.(null, 0, {});
    job.worker = null;
  }
  job.serverId = snapshot.status === "running" ? snapshot.job_id : null;
  job.progress = snapshot.progress;
  renderJobProgress(job);
}

function renderJobProgress(job) {
  if (job !== watchedJob || (!job.agent && uiState.interruptedRequested)) return;
  const strip = $(job.agent ? "agent-job-strip" : "progress-strip");
  const [whole, phase] = strip.querySelectorAll("progress");
  const { step, total, fraction } = job.worker || {};
  const numbered = total > 0 && step > 0 && step <= total;
  const milestone = job.progress?.fraction || 0;
  // A worker can report a weighted fraction for the whole operation alongside a numbered pass.
  const current = numbered ? step / total : fraction;
  job.multi ||= (milestone > 0 && !!job.worker) || (numbered && fraction != null && fraction !== current);
  job.overall = Math.max(job.overall || 0, milestone || fraction || current || 0);
  if (job.overall) whole.value = job.overall;
  else whole.removeAttribute("value");
  phase.hidden = !job.multi;
  if (current) phase.value = current;
  else phase.removeAttribute("value");
  const stepText = numbered ? `Step ${step}/${total}` : "";
  if (job.agent) {
    $("agent-job-status").textContent = stepText || (job.agentStatus === "queued" ? "Queued" : "Running");
  } else {
    $("progress-label").textContent = stepText ? `${job.title} · ${stepText}` : job.title;
  }
}

const MS_PER_SECOND = 1000;
let elapsedTimer;

function fmtDuration(ms) {
  const s = Math.max(0, Math.round(ms / MS_PER_SECOND));
  if (s < 60) return `${s}s`;
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function startJobRecord(title, kind) {
  const job = {
    title,
    kind,
    status: "running",
    t0: Date.now(),
    t1: null,
    error: null,
    stopped: false,
    overall: 0,
  };
  uiState.job = job;
  elapsedTimer = setInterval(() => {
    $("progress-elapsed").textContent = fmtDuration(Date.now() - job.t0);
  }, MS_PER_SECOND);
  uiState.activity.unshift(job);
  uiState.activity.length = Math.min(uiState.activity.length, ACTIVITY_MAX);
  renderActivity();
}

function finishJobRecord() {
  const job = uiState.job;
  if (!job) return;
  clearInterval(elapsedTimer);
  job.t1 = Date.now();
  job.status = job.stopped ? "stopped" : job.error ? "error" : "ok"; // BUGBASH-F13: a stop outranks the error it causes
  uiState.job = null;
  renderActivity();
  notifyJobFinished(job);
}

function noteActivityError(msg) {
  const job = uiState.job;
  if (job && job.status === "running") {
    job.error = msg;
  } else {
    const now = Date.now();
    uiState.activity.unshift({ title: "Error", status: "error", t0: now, t1: now, error: msg });
    uiState.activity.length = Math.min(uiState.activity.length, ACTIVITY_MAX);
  }
  if ($("activity-pop")?.hidden !== false) uiState.activityUnseen += 1;
  renderActivity();
}

// When the window is in the background, a long job's end shows in the tab / taskbar title
// (and as a desktop notification where the host allows it).
let _titleBeforeNotice = null;
function notifyJobFinished(job) {
  if (!job || document.hasFocus() || job.t1 - job.t0 < 8000) return;
  const ok = job.status === "ok";
  const head = ok ? "✓ Done" : job.status === "stopped" ? "■ Stopped" : "✕ Failed";
  if (_titleBeforeNotice === null) _titleBeforeNotice = document.title;
  document.title = `${head} — ${_titleBeforeNotice}`;
  const body = `${job.title}${job.error ? ` — ${job.error}` : ""}`.slice(0, 220);
  try {
    const tn = window.__TAURI__ && window.__TAURI__.notification;
    if (tn && typeof tn.sendNotification === "function") tn.sendNotification({ title: `Polysprite: ${head}`, body });
    else if (window.Notification && Notification.permission === "granted") new Notification(`Polysprite: ${head}`, { body });
  } catch (_) {}
}
window.addEventListener("focus", () => {
  if (_titleBeforeNotice !== null) {
    document.title = _titleBeforeNotice;
    _titleBeforeNotice = null;
  }
});

// HEADER: the bell (#btn-activity, in index.html) shows the count of errors you haven't seen and
// opens the log under it.
function ensureActivityUi() {
  const btn = $("btn-activity");
  if (!btn || $("activity-pop")) return;

  const pop = document.createElement("div");
  pop.id = "activity-pop";
  pop.className = "activity-pop hud-popover header-pop";
  pop.setAttribute("role", "dialog");
  pop.setAttribute("aria-label", "Activity");
  pop.hidden = true;
  pop.innerHTML =
    '<div class="activity-head"><span class="pane-label">Activity</span>' +
    '<button type="button" id="btn-activity-clear" class="tiny">Clear</button>' +
    '<button type="button" id="btn-activity-close" class="tiny">×</button></div>' +
    '<ol id="activity-list" class="activity-list"></ol>';
  document.body.appendChild(pop);

  const close = () => {
    pop.hidden = true;
    btn.setAttribute("aria-expanded", "false");
  };
  btn.setAttribute("aria-expanded", "false");
  btn.onclick = (e) => {
    e.stopPropagation();
    pop.hidden = !pop.hidden;
    btn.setAttribute("aria-expanded", pop.hidden ? "false" : "true");
    if (!pop.hidden) {
      uiState.activityUnseen = 0;
      placeHeaderPopover(pop, btn);
    }
    renderActivity();
  };
  $("btn-activity-close").onclick = close;
  $("btn-activity-clear").onclick = () => {
    uiState.activity = uiState.activity.filter((j) => j.status === "running");
    renderActivity();
  };
  document.addEventListener("mousedown", (e) => {
    if (!pop.hidden && !pop.contains(e.target) && e.target !== btn && !btn.contains(e.target)) close();
  });
  const onActEsc = (e) => {
    if (e.key === "Escape" && !pop.hidden) {
      e.stopPropagation(); // ONE-EDIT-MODEL: Esc closes the popover and does nothing else
      close();
      return true;
    }
    return false;
  };
  if (window.psKeyDispatch) window.psKeyDispatch.register("activity-pop-esc", onActEsc, { phase: "capture", priority: 66 });
  else document.addEventListener("keydown", onActEsc, true);
}

function renderActivity() {
  ensureActivityUi();
  const badge = $("activity-badge");
  if (badge) {
    badge.hidden = !uiState.activityUnseen;
    badge.textContent = uiState.activityUnseen > 9 ? "9+" : String(uiState.activityUnseen || "");
  }
  const btn = $("btn-activity");
  if (btn) btn.classList.toggle("has-errors", uiState.activityUnseen > 0);
  const list = $("activity-list");
  if (!list || $("activity-pop").hidden) return;
  list.innerHTML = "";
  if (!uiState.activity.length) {
    const li = document.createElement("li");
    li.className = "activity-empty";
    li.textContent = "No jobs yet in this session.";
    list.appendChild(li);
    return;
  }
  const icons = { running: "…", ok: "✓", error: "✕", stopped: "■", note: "i" };
  uiState.activity.forEach((j) => {
    const li = document.createElement("li");
    li.className = `activity-item ${j.status}${j.level ? ` ${j.level}` : ""}`;
    const when = new Date(j.t0).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const dur = j.t1 ? fmtDuration(j.t1 - j.t0) : `${fmtDuration(Date.now() - j.t0)}…`;
    const head = document.createElement("div");
    head.className = "activity-row";
    head.innerHTML = `<span class="activity-icon"></span><span class="activity-title"></span><span class="activity-meta"></span>`;
    head.children[0].textContent = icons[j.status] || "•";
    head.children[1].textContent = j.title;
    head.children[2].textContent = j.status === "note" ? when : `${when} · ${dur}`; // notes: memory events (VRAM-TIERS)
    li.appendChild(head);
    if (j.error) {
      const er = document.createElement("div");
      er.className = "activity-error";
      er.textContent = modelErrorText(String(j.error));
      li.appendChild(er);
    }
    if (j.agent) {
      const tag = document.createElement("span");
      tag.className = "activity-agent-tag";
      tag.textContent = "agent";
      tag.title = "Started by an agent (MCP / HTTP tool), not from this window";
      head.children[1].prepend(tag);
    }
    list.appendChild(li);
  });
}

// ==== POLISH-B (B15): agent jobs (MCP / HTTP tools, /api/lite/jobs) in the Activity list, tagged
// "agent". Jobs this window started (Apply to All, a plugin's Generate) are already listed as UI jobs.
const agentJobs = { tools: null, inflight: false, known: new Set() }; // known: listed once (Clear / trimming stays final)
const AGENT_JOBS_SINCE = new Date().setMilliseconds(0); // jobs that ended before this window opened (or reloaded) are not news, and may be its own
const AGENT_JOB_STATUS = { queued: "running", running: "running", succeeded: "ok", failed: "error", cancelled: "stopped", interrupted: "stopped" };

async function pollAgentJobs() {
  if (agentJobs.inflight) {
    agentJobs.again = true; // a job changed while the list was being read: read it once more
    return;
  }
  if (typeof liveSync !== "undefined" && liveSync.online === false) return; // LIVE-SYNC: the studio is away
  agentJobs.inflight = true;
  try {
    if (!agentJobs.tools) {
      const t = await api("/tools").catch(() => null);
      agentJobs.tools = {};
      ((t && t.tools) || []).forEach((x) => (agentJobs.tools[x.name] = x));
    }
    const out = await api("/jobs?limit=20");
    let changed = false;
    for (const j of (out && out.jobs) || []) {
      if (uiJobIds.has(j.job_id)) continue;
      if (j.actor === "ui" && uiState.job && j.status === "running") {
        updateJobProgress(uiState.job, j);
        continue;
      }
      const spec = agentJobs.tools[j.tool] || {};
      // get_state, render_preview, … are not jobs worth listing. Jobs started through an action
      // (call_action) carry their own kind and title; their tool isn't in /tools.
      if ((j.kind || spec.kind) === "read") continue;
      const status = AGENT_JOB_STATUS[j.status] || "running";
      const t0 = Date.parse(j.started_at || j.created_at);
      const t1 = j.finished_at ? Date.parse(j.finished_at) : null;
      if (t1 && t1 < AGENT_JOBS_SINCE && !uiState.activity.some((a) => a.agentJobId === j.job_id)) continue;
      const err = j.error ? j.error.detail || j.error.message || String(j.error.kind || "failed") : null;
      let rec = uiState.activity.find((a) => a.agentJobId === j.job_id);
      if (!rec) {
        if (agentJobs.known.has(j.job_id)) continue;
        agentJobs.known.add(j.job_id);
        rec = { agentJobId: j.job_id, agent: true, title: j.title || spec.title || j.tool, kind: "agent", actor: j.actor || null };
        uiState.activity.push(rec);
        changed = true;
        if (status === "error" && $("activity-pop")?.hidden !== false) uiState.activityUnseen += 1;
      } else if (rec.status !== status && status === "error" && $("activity-pop")?.hidden !== false) {
        uiState.activityUnseen += 1;
      }
      if (rec.status !== status || rec.t1 !== t1 || rec.error !== err) changed = true;
      Object.assign(rec, { status, t0, t1, error: err });
      rec.agentStatus = j.status;
      updateJobProgress(rec, j);
      rec.queuePosition = j.queue_position;
    }
    renderAgentJobStrip();
    if (changed) {
      uiState.activity.sort((a, b) => (b.status === "running") - (a.status === "running") || b.t0 - a.t0);
      uiState.activity.length = Math.min(uiState.activity.length, ACTIVITY_MAX);
      renderActivity();
    }
  } catch (_) {
  } finally {
    agentJobs.inflight = false;
    if (agentJobs.again) {
      agentJobs.again = false;
      setTimeout(pollAgentJobs, 50);
    }
  }
}

// LIVE-SYNC: `job` events on the event stream (queued, started, ended) list an agent's job at once
// (live_sync.js); the list is read once at start-up and again after a reconnect.
window.addEventListener("DOMContentLoaded", () => {
  setTimeout(pollAgentJobs, 1500);
});
// ==== /POLISH-B ====

// ==== SAFE-OPS-UI2 (H8): UI New / Load / Save / Delete Outfit don't run while an agent job runs ====
async function runningAgentJob() {
  try {
    // BUGBASH-F3: ask only for running / queued jobs (any count; B35). Status is filtered here as well.
    const out = await api("/jobs?active=1&limit=200");
    return (
      ((out && out.jobs) || []).find(
        (j) => (j.status === "running" || j.status === "queued") && !uiJobIds.has(j.job_id) && ((agentJobs.tools || {})[j.tool] || {}).kind !== "read",
      ) || null
    );
  } catch (_) {
    return null; // engine unreachable: the action itself reports that
  }
}

// True when an agent job blocks the action (the user was told and may have asked to stop it).
async function agentJobBlocks() {
  const j = await runningAgentJob();
  if (!j) return false;
  const tool = j.tool || "a tool";
  const pick = await askChoice({
    title: "Agent job running",
    message: [`An agent job is running (${tool}): wait or stop it.`, "Try again once it has finished or stopped."],
    choices: [{ id: null, label: "Wait" }, { id: "stop", label: "Stop Job", danger: true }],
  });
  if (pick === "stop") {
    try {
      await api(`/jobs/${encodeURIComponent(j.job_id)}/cancel`, { method: "POST" });
      uiJobIds.delete(j.job_id); // still listed as an agent job in Activity
      toast(`Stop requested for ${tool}.`);
    } catch (err) {
      toast(err.message, true);
    }
  }
  return true;
}

// H7: closing the window or reloading with edits waiting for Apply asks first (the project itself is
// already saved).
function safeOpsHasUnsaved() {
  return uiPendingEditCount() > 0;
}
let safeOpsClosing = false;
window.addEventListener("beforeunload", (e) => {
  if (safeOpsClosing || !safeOpsHasUnsaved()) return;
  e.preventDefault();
  e.returnValue = "";
});
window.addEventListener("DOMContentLoaded", () => {
  const tw = window.__TAURI__ && window.__TAURI__.window;
  const win = tw && typeof tw.getCurrentWindow === "function" ? tw.getCurrentWindow() : null;
  if (!win || typeof win.onCloseRequested !== "function") return;
  win
    .onCloseRequested(async (event) => {
      if (!safeOpsHasUnsaved()) {
        safeOpsClosing = true;
        return;
      }
      event.preventDefault();
      const n = uiPendingEditCount();
      const pick = await askChoice({
        title: "Close Polysprite?",
        message: [`${n} edit${n === 1 ? " is" : "s are"} waiting for Apply. Closing now loses ${n === 1 ? "it" : "them"}.`],
        choices: [CHOICE_CANCEL, { id: "close", label: "Close Without Applying", danger: true }, { id: "apply", label: "Apply & Close", primary: true }],
      });
      if (!pick) return;
      if (pick === "apply" && !(await applyAllPendingEdits())) return;
      safeOpsClosing = true;
      win.destroy().catch((err) => {
        safeOpsClosing = false;
        toast(`Couldn't close the window: ${err && err.message ? err.message : err}`, true);
      });
    })
    .catch(() => {});
});
// ==== /SAFE-OPS-UI2 ====

window.addEventListener("DOMContentLoaded", () => {
  ensureActivityUi();
  positionTopOverlays();
});

// --- Project status (which saved project the workspace is, and whether it changed since) ---

// HEADER: a popover under its header button, left-aligned with it, kept inside the window.
function placeHeaderPopover(pop, btn) {
  const r = btn.getBoundingClientRect();
  pop.style.top = `${Math.round(r.bottom + 6)}px`;
  pop.style.right = "auto";
  const w = pop.offsetWidth || 280;
  pop.style.left = `${Math.max(8, Math.min(Math.round(r.left), window.innerWidth - w - 8))}px`;
}
