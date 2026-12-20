/* ==== AGENT-ASK: an agent asks before it deletes or replaces work (GET /api/lite/agent/asks) ====
   One prompt at a time over the studio: what the agent wants, Don't ask again, Don't Allow and Allow. The
   studio sends `agent-ask` and `agent-ask-done` on the event stream (live_sync.js); on connecting, and every
   20 s after (which also tells the studio a window is open to ask in), the window reads what still waits. A
   prompt goes when it's answered (here or in another window), when the agent stops waiting, or when its time
   is up. Don't ask again with Allow turns on the setting Let agents
   delete and replace work without asking. Agents' changes to projects (`agent-notice`) show as a toast. */

const agentAsk = { queue: [], shown: null, timer: null, answering: false };

function agentAskAdd(a) {
  if (!a || !a.id || agentAsk.queue.some((x) => x.id === a.id)) return;
  agentAsk.queue.push({ id: a.id, text: String(a.text || ""), until: Date.now() + Math.max(1, Number(a.timeout_s) || 120) * 1000 });
  agentAskShow();
}

function agentAskDrop(id) {
  agentAsk.queue = agentAsk.queue.filter((x) => x.id !== id);
  if (agentAsk.shown === id) agentAsk.shown = null;
  agentAskShow();
}

function agentAskShow() {
  const overlay = $("agent-ask-overlay");
  if (!overlay) return;
  const now = Date.now();
  agentAsk.queue = agentAsk.queue.filter((x) => x.until > now);
  const next = agentAsk.queue[0];
  clearTimeout(agentAsk.timer);
  if (!next) {
    agentAsk.shown = null;
    overlay.hidden = true;
    return;
  }
  if (agentAsk.shown !== next.id) {
    agentAsk.shown = next.id;
    $("agent-ask-text").textContent = next.text;
    $("chk-agent-ask-again").checked = false;
    const more = agentAsk.queue.length - 1;
    const count = $("agent-ask-count");
    count.textContent = more > 0 ? `+${more}` : "";
    count.hidden = more <= 0;
    overlay.hidden = false;
    $("btn-agent-ask-deny").focus(); // a prompt that opens under the user's typing never allows by accident
  } else {
    const more = agentAsk.queue.length - 1;
    $("agent-ask-count").textContent = more > 0 ? `+${more}` : "";
    $("agent-ask-count").hidden = more <= 0;
  }
  agentAsk.timer = setTimeout(agentAskShow, Math.max(0, next.until - now) + 50);
}

// Esc says Don't Allow, before any dialog or drawer under the prompt sees it (key_dispatch.js; true = handled).
function agentAskKey(e) {
  if (e.key !== "Escape" || $("agent-ask-overlay").hidden) return false;
  e.preventDefault();
  e.stopPropagation();
  agentAskAnswer(false);
  return true;
}

async function agentAskAnswer(allow) {
  const id = agentAsk.shown;
  if (!id) return;
  const again = !!allow && $("chk-agent-ask-again").checked;
  agentAskDrop(id);
  try {
    const out = await api("/agent/asks/answer", { method: "POST", body: JSON.stringify({ id, allow: !!allow, dont_ask_again: again }) });
    if (out && out.without_asking) agentAskSettingShow(true);
  } catch (err) {
    if (err.status !== 404) toast(err.message, true); // 404: the agent stopped waiting meanwhile
  }
}

async function agentAskLoad() {
  try {
    const out = await api("/agent/asks");
    const ids = new Set((out.asks || []).map((a) => a.id));
    agentAsk.queue = agentAsk.queue.filter((x) => ids.has(x.id)); // answered or given up while away
    if (agentAsk.shown && !ids.has(agentAsk.shown)) agentAsk.shown = null;
    (out.asks || []).forEach(agentAskAdd);
    agentAskShow();
  } catch (_) {}
}

// ---- the setting (Settings › Agents: Let agents delete and replace work without asking)

function agentAskSettingInputs() {
  return [$("chk-settings-agents-without-asking")].filter(Boolean);
}

function agentAskSettingShow(on) {
  agentAskSettingInputs().forEach((chk) => {
    chk.checked = !!on;
  });
}

async function agentAskSettingLoad() {
  try {
    const res = await fetch("/api/lite/settings/agents", { headers: { "X-Polysprite-Client": PS_CLIENT_ID } });
    if (res.ok) agentAskSettingShow((await res.json()).without_asking);
  } catch (_) {}
}

async function agentAskSettingSave(on) {
  const inputs = agentAskSettingInputs();
  inputs.forEach((chk) => { chk.disabled = true; });
  try {
    const res = await fetch("/api/lite/settings/agents", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Polysprite-Client": PS_CLIENT_ID },
      body: JSON.stringify({ without_asking: !!on }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(errorDetailText(data, `HTTP ${res.status}`));
    agentAskSettingShow(data.without_asking);
  } catch (err) {
    toast(err.message, true);
    agentAskSettingLoad();
  } finally {
    inputs.forEach((chk) => { chk.disabled = false; });
  }
}

function initAgentAsk() {
  $("btn-agent-ask-allow")?.addEventListener("click", () => agentAskAnswer(true));
  $("btn-agent-ask-deny")?.addEventListener("click", () => agentAskAnswer(false));
  agentAskSettingInputs().forEach((chk) => {
    chk.addEventListener("change", (e) => agentAskSettingSave(e.target.checked));
  });
  window.psKeyDispatch.register("agent-ask-esc", agentAskKey, { phase: "capture", priority: 90 });
  setInterval(agentAskLoad, 20000);
  liveSyncOn("hello", agentAskLoad);
  liveSyncOn("agent-ask", (ev) => agentAskAdd(ev.data));
  liveSyncOn("agent-ask-done", (ev) => ev.data && agentAskDrop(ev.data.id));
  liveSyncOn("agent-notice", (ev) => {
    const d = ev.data || {};
    if (!d.text) return;
    liveSync.projectEvents.forEach((e) => {
      if (e.actor === (d.actor || "agent")) e.quiet = true; // its project switch shows without a second toast
    });
    toast(`${liveSyncWho(d.actor || "agent")} ${d.text}`);
    if (typeof projectsModalOpen === "function" && projectsModalOpen()) refreshProjectsDialog();
  });
}

document.addEventListener("DOMContentLoaded", initAgentAsk);
/* ==== /AGENT-ASK ==== */
