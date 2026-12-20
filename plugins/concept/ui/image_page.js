/* Binds main’s image controls to a sandboxed workbench. */

const $ = id => document.getElementById(id);
const CHOICE_CANCEL = { id: null, label: "Cancel" };
const uiState = {
  kind: "character", activeMode: document.querySelector("[data-mode-panel]").dataset.modePanel,
  busy: false, busyKind: "generic",
  character: { character_name: "", gender_tag: "1other", appearance_tags: "", notes: "" },
  project: { name: null, path: null, folder: "", exists: false },
};

let TPOSE_ASPECTS = [];
let DEFAULT_TPOSE_ASPECT = "1:1";

function tposeAspectById(id) {
  return TPOSE_ASPECTS.find(a => a.id === id) || TPOSE_ASPECTS.find(a => a.id === DEFAULT_TPOSE_ASPECT);
}

function tposeAspectIdForSize(w, h) {
  const nw = Number(w), nh = Number(h);
  if (!Number.isFinite(nw) || !Number.isFinite(nh) || nw <= 0 || nh <= 0) return DEFAULT_TPOSE_ASPECT;
  const exact = TPOSE_ASPECTS.find(a => a.width === nw && a.height === nh);
  if (exact) return exact.id;
  const ratio = nw / nh;
  let best = tposeAspectById(DEFAULT_TPOSE_ASPECT), bestDiff = Infinity;
  for (const a of TPOSE_ASPECTS) {
    const d = Math.abs(ratio - a.width / a.height);
    if (d < bestDiff) { bestDiff = d; best = a; }
  }
  return best?.id ?? DEFAULT_TPOSE_ASPECT;
}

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

// Collapsible step cards: click a card's header (or press Enter / Space on it) to fold or unfold its body.
function initCollapsibleStageCards() {
  document.querySelectorAll(".stage-card > .stage-head").forEach(bindCollapsibleStageCard);
}

// One card's header; also used for the cards made from the step model (pipeline_steps.js).
function bindCollapsibleStageCard(head) {
  const card = head && head.parentElement;
  if (!card || head.dataset.collapseBound) return;
  head.dataset.collapseBound = "1";
  head.tabIndex = 0;
  head.setAttribute("role", "button");
  head.setAttribute("aria-expanded", String(!card.classList.contains("is-collapsed")));
  const toggle = () => {
    const collapsed = card.classList.toggle("is-collapsed");
    head.setAttribute("aria-expanded", String(!collapsed));
    if (!collapsed && typeof autoGrowAllTextareas === "function") {
      requestAnimationFrame(() => autoGrowAllTextareas(card));
    }
  };
  head.addEventListener("click", (e) => {
    if (e.target.closest("button, a, input, select, summary, label")) return;
    toggle();
  });
  head.addEventListener("keydown", (e) => {
    if (e.target !== head) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggle();
    }
  });
}

function fileBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

function toast(message, isError) {
  ps.toast(message, isError);
}

function isAbortError(err) {
  return err?.code === "cancelled" || /interrupt/i.test(err?.message || "");
}

function notifyStopped() {
  const s = uiState.lastProgressStep;
  toast(s ? `Stopped at step ${s}` : "Generation stopped.");
}

// The saved second style stays the select's value even when its file is gone, shown as a
// "(missing)" entry. Filling the options and restoring a concept both end here, in either order.
function showSavedStyleLora(file) {
  const select = $("anima-lora");
  select.dataset.saved = file || "";
  select.querySelectorAll("option[data-missing]").forEach((opt) => opt.remove());
  if (file && ![...select.options].some((opt) => opt.value === file)) {
    const opt = document.createElement("option");
    opt.value = file;
    opt.dataset.missing = "1";
    opt.textContent = `${formatStyleLoraLabel(file, select)} (missing)`;
    select.appendChild(opt);
  }
  select.value = file || "";
}

async function loadImageOptions() {
  const info = await ps.call("character.image_options");
  TPOSE_ASPECTS = info.tpose_aspects;
  DEFAULT_TPOSE_ASPECT = info.default_tpose_aspect;
  uiState.availableDefaultLora = info.default_lora;
  uiState.defaultLora = info.default_lora || DEFAULT_PIXEL_STYLE_LORA;
  uiState.default3dLora = info.default_3d_lora || DEFAULT_3D_STYLE_LORA;
  const extraStyleLoras = orderStyleLoras(
    (info.loras || []).filter(x => !isBuiltinTposeOrPixelLora(x)),
    [DEFAULT_GAMECG_STYLE_LORA],
  );
  populateSelect($("anima-lora"), extraStyleLoras.filter(x => !/pixel/i.test(x)), "", "None", formatStyleLoraLabel);
  const savedStyle = $("anima-lora").dataset.saved;
  if (savedStyle !== undefined) showSavedStyleLora(savedStyle);
  uiState.expressionPresets = info.expression_presets;
  uiState.sceneAspects = info.scene_aspects;
  syncStyleStrengthUi();
  uiState.promptDefaults = info.defaults || {};
  schedulePromptPreview();
}

function initImagePage() {
  const app = $("app");
  app.style.height = "100%";
  app.style.display = "flex";
  app.style.flexDirection = "column";
  initHorizontalWheelScroll();
}
