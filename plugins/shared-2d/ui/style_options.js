// ==== CONCEPT-UX: friendly Style labels + untunable Strength on Pixel Art (Default) / None ====
const DEFAULT_PIXEL_STYLE_LORA = "loras/pixel_art.safetensors";
const DEFAULT_GAMECG_STYLE_LORA = "loras/gamecg.safetensors";
const DEFAULT_3D_STYLE_LORA = "adapters/front_tpose.safetensors";
// Each page declares its own STYLE_STRENGTH_CONTROLS and PIXEL_TOGGLE_CONTROLS: the ids of its controls.

// Pixel Art (Default) is tuned for strength 1.0 only; None has nothing to scale.
// 3D T-Pose (Default) is an image-to-image transform over the concept and exposes Style Strength.
// The rule of isInternalPixelLora in shared-2d/prompts.js, which runs in the engine, not in pages.
function isInternalPixelLoraFile(val) {
  return String(val || "").trim().replace(/\\/g, "/").replace(/^(\.\/)+/, "").toLowerCase() === DEFAULT_PIXEL_STYLE_LORA;
}

function isLockedStyleLora(val) {
  const v = String(val || "").trim().replace(/\\/g, "/");
  if (!v) return true;
  const defLora = String(uiState.defaultLora || DEFAULT_PIXEL_STYLE_LORA).replace(/\\/g, "/");
  if (v === defLora) return true;
  return isInternalPixelLoraFile(v);
}

function effectiveStyleLoraStrength(selectId, inputId) {
  const sel = $(selectId);
  if (!sel || isLockedStyleLora(sel.value)) return 1.0;
  const v = parseFloat($(inputId)?.value ?? "1.0");
  return Number.isFinite(v) ? v : 1.0;
}

function syncStyleStrengthUi() {
  STYLE_STRENGTH_CONTROLS.forEach(({ selectId, wrapId, inputId, valId, isNumber }) => {
    const sel = $(selectId);
    const wrap = $(wrapId);
    const inp = $(inputId);
    if (!sel || !inp) return;
    if (sel.strengthFile === undefined) {
      sel.strengths = new Map();
      sel.addEventListener("change", () => {
        if (!isLockedStyleLora(sel.strengthFile)) sel.strengths.set(sel.strengthFile, Number(inp.value));
        inp.value = sel.strengths.get(sel.value) ?? inp.defaultValue;
      }, { capture: true });
    }
    sel.strengthFile = sel.value;
    const locked = isLockedStyleLora(sel.value);
    if (wrap) wrap.hidden = locked;
    if (locked) {
      inp.value = isNumber ? "1.0" : "1";
      if (valId && $(valId)) $(valId).textContent = "1.00";
    } else if (valId && $(valId)) {
      const num = parseFloat(inp.value);
      $(valId).textContent = (Number.isFinite(num) ? num : 1.0).toFixed(2);
    }
  });
  const tposeOn = $("ref-use-tpose-lora") ? $("ref-use-tpose-lora").checked : true;
  [
    ["swap-lora-strength-wrap", "swap-lora-strength", "swap-lora-val"],
  ].forEach(([wrapId, inputId, valId]) => {
    if ($(wrapId)) $(wrapId).hidden = !tposeOn;
    const inp = $(inputId);
    const val = $(valId);
    if (inp && val) {
      const num = parseFloat(inp.value);
      val.textContent = (Number.isFinite(num) ? num : 1.0).toFixed(2);
    }
  });
  PIXEL_TOGGLE_CONTROLS.forEach(({ checkId, wrapId }) => {
    if ($(wrapId) && $(checkId)) $(wrapId).hidden = !$(checkId).checked;
  });
}

function pixelLoraLabel(norm) {
  if (isInternalPixelLoraFile(norm)) return "Pixel Art";
  return null;
}

function formatSelectOptionLabel(el, item) {
  const norm = String(item || "").replace(/\\/g, "/");
  const elId = (el && el.id) || "";
  const def3d = String(uiState.default3dLora || DEFAULT_3D_STYLE_LORA).replace(/\\/g, "/");
  const pixLabel = pixelLoraLabel(norm);
  const base = norm.split("/").pop().toLowerCase();
  if (elId === "ref-lora") {
    if (norm === def3d || norm === DEFAULT_3D_STYLE_LORA) return "Front T-Pose";
    if (pixLabel) return pixLabel;
  } else if (pixLabel) {
    return pixLabel;
  } else if (norm === def3d || norm === DEFAULT_3D_STYLE_LORA) {
    return "Front T-Pose"; // UX-SWEEP-B (#7)
  }
  if (base === "gamecg.safetensors") return "Game CG";
  // UX-SWEEP-B (#7): file names without folder or .safetensors
  return String(item || "")
    .replace(/^(?:loras|adapters)\//, "")
    .replace(/\.safetensors$/i, "");
}
// ==== /CONCEPT-UX ====

function populateSelect(el, items, defaultVal = null, includeNoneLabel = null, formatLabel = null) {
  if (!el) return;
  const prev = el.value;
  // "None" picked on purpose (an option was selected), not an empty select on first fill
  const prevNone = prev === "" && el.options.length > 0 && el.selectedIndex >= 0;
  el.innerHTML = "";
  if (includeNoneLabel !== null) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = includeNoneLabel;
    el.appendChild(opt);
  }
  (items || []).forEach((item) => {
    const opt = document.createElement("option");
    opt.value = item;
    opt.textContent =
      typeof formatLabel === "function" ? formatLabel(item, el) : formatSelectOptionLabel(el, item);
    el.appendChild(opt);
  });
  if (prev && (items || []).includes(prev)) {
    el.value = prev;
  } else if (prevNone && includeNoneLabel !== null) {
    el.value = "";
  } else if (defaultVal && (items || []).includes(defaultVal)) {
    el.value = defaultVal;
  }
}

const STYLE_LORA_NOISE = new Set(["anima", "lora", "rgb", "rgba", "sdxl", "qwen"]);
const STYLE_LORA_WORDS = {
  pixel: "Pixel Art",
  pixelart: "Pixel Art",
  gamecg: "Game CG",
  tpose: "T-Pose",
  apose: "A-Pose",
  "2d": "2D",
  "3d": "3D",
  psx: "PSX",
  ps1: "PS1",
  cg: "CG",
  hd: "HD",
  rpg: "RPG",
};

function formatStyleLoraLabel(item, el) {
  const norm = String(item || "").replace(/\\/g, "/");
  const def3d = String(uiState.default3dLora || DEFAULT_3D_STYLE_LORA).replace(/\\/g, "/");
  const pixLabel = pixelLoraLabel(norm);
  if (pixLabel) {
    return pixLabel;
  }
  if (norm === def3d || norm === DEFAULT_3D_STYLE_LORA) {
    return "Front T-Pose";
  }
  const stem = norm
    .split("/")
    .pop()
    .replace(/\.(safetensors|gguf|ckpt|pt|pth|bin)$/i, "");
  const rawTokens = stem.split(/[_-]+/).filter(Boolean);
  const filtered = rawTokens.filter((tok) => {
    const low = tok.toLowerCase();
    if (STYLE_LORA_NOISE.has(low)) return false;
    if (/^r\d+$/i.test(low)) return false;
    if (/^v\d+[a-z]?$/i.test(low)) return false;
    if (/^(fp16|fp8|bf16|q4|q8)$/i.test(low)) return false;
    return true;
  });
  const tokens = filtered.length ? filtered : rawTokens;
  const words = tokens.map((tok) => {
    const low = tok.toLowerCase();
    if (STYLE_LORA_WORDS[low]) return STYLE_LORA_WORDS[low];
    if (/^\d+px$/i.test(low)) return low;
    return tok.charAt(0).toUpperCase() + tok.slice(1).toLowerCase();
  });
  return words.join(" ") || formatSelectOptionLabel(el, item);
}

function orderStyleLoras(loras, preferredDefault) {
  const prefs = (Array.isArray(preferredDefault) ? preferredDefault : [preferredDefault])
    .map((p) => String(p || "").trim().replace(/\\/g, "/"))
    .filter(Boolean);
  const sorted = (loras || []).slice().sort((a, b) => {
    const ka = String(a).replace(/\\/g, "/").toLowerCase();
    const kb = String(b).replace(/\\/g, "/").toLowerCase();
    if (ka !== kb) return ka < kb ? -1 : 1;
    const sa = String(a).replace(/\\/g, "/");
    const sb = String(b).replace(/\\/g, "/");
    return sa < sb ? -1 : sa > sb ? 1 : 0;
  });
  if (!prefs.length) return sorted;
  const head = [];
  const used = new Set();
  prefs.forEach((pref) => {
    sorted.forEach((item) => {
      const norm = String(item).replace(/\\/g, "/");
      if (norm === pref && !used.has(norm)) {
        used.add(norm);
        head.push(item);
      }
    });
  });
  const rest = sorted.filter((item) => !used.has(String(item).replace(/\\/g, "/")));
  return head.concat(rest);
}

function isBuiltinTposeOrPixelLora(item) {
  const norm = String(item || "").trim().replace(/\\/g, "/");
  if (!norm) return false;
  const defPixel = String(uiState.defaultLora || DEFAULT_PIXEL_STYLE_LORA).replace(/\\/g, "/");
  const def3d = String(uiState.default3dLora || DEFAULT_3D_STYLE_LORA).replace(/\\/g, "/");
  if (norm === defPixel || norm === DEFAULT_PIXEL_STYLE_LORA
      || norm === def3d || norm === DEFAULT_3D_STYLE_LORA) {
    return true;
  }
  return isInternalPixelLoraFile(norm);
}

// A card's segmented row (`.tex-seg`): its buttons for `choices`, the current one on.
function pxFillSeg(box, choices, cur, onPick) {
  const sig = JSON.stringify(choices);
  if (box.dataset.sig !== sig) {
    box.dataset.sig = sig;
    box.dataset.n = String(choices.length);
    box.replaceChildren(...choices.map(([v, l]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "small";
      b.dataset.v = v;
      b.textContent = l;
      b.onclick = () => box._pick && box._pick(v);
      return b;
    }));
  }
  box._pick = onPick;
  box.querySelectorAll("button").forEach((b) => {
    const on = b.dataset.v === String(cur);
    b.classList.toggle("active", on);
    b.setAttribute("aria-pressed", String(on));
  });
}
