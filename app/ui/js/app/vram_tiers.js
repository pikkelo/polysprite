/* ==== VRAM-TIERS: GPU memory tier setting, background model preparation, memory events ==== */
// The worker applies the tiers, prefetches models and recovers from out-of-memory. See docs/SETUP.md for the memory settings.
const vramUi = { lastEventId: null, toastShown: false, fastPoll: null };
const VRAM_RESIDENCY_WORDS = { vram: "on the GPU", ram: "in RAM", disk: "on disk" };
const VRAM_PREFETCH_LIVE = ["reading", "waiting", "building"];
const VRAM_TIER_NOTES = {
  24: "Every model stays on the GPU between steps. Fastest; nothing is swapped.",
  16: "The image and paint models stay on the GPU; the shape model swaps in from RAM when needed.",
  12: "Only the model in use is on the GPU; the others wait in RAM and swap in when needed.",
  8: "Only the model in use is on the GPU, the text encoder runs on the CPU and images are decoded in tiles. Pictures can differ very slightly from the larger modes.",
};

function vramStartFastPoll() {
  if (vramUi.fastPoll) return;
  vramUi.fastPoll = setInterval(refreshStatus, 1000);
}

function vramStopFastPoll() {
  if (!vramUi.fastPoll) return;
  clearInterval(vramUi.fastPoll);
  vramUi.fastPoll = null;
}

function vramGb(mb) {
  return (Number(mb || 0) / 1024).toFixed(1);
}

function vramTierText(t) {
  if (!t) return "";
  const how = t.stepped_down ? "8 GB settings after running out of memory" : t.auto ? "auto" : "chosen in Settings";
  const cap = t.cap_gb ? `, the app stays under ${Number(t.cap_gb).toFixed(1)} GB` : "";
  return `GPU memory mode: ${t.label} (${how}${cap})`;
}

// Called by refreshStatus() with the /status or /vram payload.
function vramTiersOnStatus(s) {
  const pill = $("core-status");
  if (!pill || !s) return;
  const t = s.tier && typeof s.tier === "object" ? s.tier : null;
  const v = s.vram || {};
  const pf = s.prefetch || null;
  const live = !!(pf && VRAM_PREFETCH_LIVE.includes(pf.state));
  // HEADER: shown after "idle" in the memory meter's popover (busy_nav.js renderGpuMeter)
  if (uiState.gpu) {
    uiState.gpu.note = live
      ? `preparing ${pf.label} ${Math.round((pf.fraction || 0) * 100)} %`
      : t && (t.tier !== "24" || t.stepped_down)
        ? `${t.stepped_down ? "8 GB" : t.label} mode`
        : "";
  }
  const lines = [pill.title.replace(/\nFree GPU Memory unloads them\.$/, "")];
  if (v.session_peak_mb) lines.push(`Peak this session: ${vramGb(v.session_peak_mb)} GB`);
  if (t) lines.push(vramTierText(t));
  const res = s.residency || null;
  if (res && typeof GPU_MODEL_LABELS !== "undefined") {
    Object.keys(GPU_MODEL_LABELS).forEach((k) => {
      const r = String(res[k] || "disk");
      const where = r.startsWith("loading:")
        ? `preparing in RAM ${Math.round(Number(r.split(":")[1]) * 100)} %`
        : VRAM_RESIDENCY_WORDS[r] || r;
      lines.push(`${GPU_MODEL_LABELS[k]}: ${where}`);
    });
  }
  if (live && pf.paused) lines.push(`Preparing the ${pf.label} waits while a job runs.`);
  lines.push("Free GPU Memory unloads them.");
  pill.title = lines.join("\n");
  if (live) vramStartFastPoll();
  else vramStopFastPoll();
  vramLogEvents(s.memory_events || []);
  if ($("models-modal-overlay") && !$("models-modal-overlay").hidden) vramRenderPeak(v);
}

// New memory events (fallbacks, background preparation, tier changes) -> Activity log notes.
function vramLogEvents(events) {
  if (!events.length) return;
  const firstLoad = vramUi.lastEventId === null;
  const fresh = events.filter((e) => firstLoad || e.id > vramUi.lastEventId);
  vramUi.lastEventId = Math.max(vramUi.lastEventId || 0, ...events.map((e) => e.id));
  if (!fresh.length) return;
  fresh.forEach((e) => {
    const t = (e.t || Date.now() / 1000) * 1000;
    uiState.activity.unshift({ title: e.text, status: "note", level: e.level === "warn" ? "warn" : "", t0: t, t1: t });
  });
  uiState.activity.length = Math.min(uiState.activity.length, ACTIVITY_MAX);
  renderActivity();
  // Out-of-memory fallbacks also show once per session as an info toast (not an error).
  const notice = !firstLoad && fresh.find((e) => e.toast);
  if (notice && !vramUi.toastShown) {
    vramUi.toastShown = true;
    toast(notice.text, false, { duration: 7000 });
  }
}

function vramRenderPeak(v) {
  const el = $("gpu-tier-peak");
  if (!el || !v) return;
  const bits = [];
  if (vramUi.detectedGb && vramUi.auto) bits.push(`Found ${vramUi.detectedGb} GB`);
  if (v.session_peak_mb) bits.push(`most used ${vramGb(v.session_peak_mb)} GB`);
  el.textContent = vramUi.steppedDown ? "8 GB settings after running out of memory" : bits.join(" · ");
  el.title = vramUi.note || "";
}

// The GPU memory mode: Auto (read from the card) or a size. Picked in the Models & Storage footer.
function vramRenderTierInfo(info) {
  const seg = $("gpu-tier-seg");
  if (!seg || !info) return;
  const setting = String(info.setting || "auto");
  seg.querySelectorAll("button[data-tier]").forEach((b) => {
    b.classList.toggle("active", b.dataset.tier === setting);
    b.disabled = !!info.env_override;
  });
  vramUi.detectedGb = info.detected_gb || 0;
  vramUi.auto = setting === "auto";
  vramUi.steppedDown = !!info.stepped_down;
  const tier = info.stepped_down ? 8 : Number(info.tier);
  const parts = [VRAM_TIER_NOTES[tier] || ""];
  if (info.cap_gb) parts.push(`Capped at ${Number(info.cap_gb).toFixed(1)} GB.`);
  if (info.env_override) parts.push(`Set by POLYSPRITE_GPU_MEMORY_TIER=${info.env_override} for this engine.`);
  vramUi.note = parts.filter(Boolean).join(" ");
  const noteEl = $("gpu-tier-note");
  if (noteEl) noteEl.textContent = vramUi.note;
  vramRenderPeak(info.vram || {});
}

async function vramLoadTierInfo() {
  try {
    const { tier, vram } = await api("/vram");
    vramRenderTierInfo({ ...tier, vram });
  } catch (_) {}
}

async function vramSetTier(value) {
  if (uiState.busy) {
    toast("Wait for the running job to finish, then change the GPU memory mode.", true);
    vramLoadTierInfo();
    return;
  }
  try {
    await api("/settings", { method: "POST", body: JSON.stringify({ gpu_memory_tier: value }) });
    await vramLoadTierInfo();
    refreshStatus();
  } catch (err) {
    toast(err.message, true);
    vramLoadTierInfo();
  }
}

function initVramTiers() {
  const seg = $("gpu-tier-seg");
  if (!seg || seg.dataset.vramReady) return;
  seg.dataset.vramReady = "1";
  seg.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-tier]");
    if (b && !b.classList.contains("active")) vramSetTier(b.dataset.tier);
  });
  if ($("models-modal-overlay") && !$("models-modal-overlay").hidden) vramLoadTierInfo();
}
/* ==== /VRAM-TIERS ==== */

