let paintSourceChoice;
let workspaceSaveTimer = null;
// The inputs hold a change until its save is done: a state from before it must not put the previous value back.
let workspaceUnsaved = false;
function persistWorkspaceSettings() {
  if (workspaceSaveTimer) clearTimeout(workspaceSaveTimer);
  workspaceUnsaved = true;
  const timer = workspaceSaveTimer = setTimeout(async () => {
    try {
      await ps.call("lowpoly.pixel_config", {
          refine_cfg: readRefineCfg(),
          mesh_source: $("mesh-source").value || null,
          max_faces: parseInt($("faces-slider").value || "0", 10) || null,
          bake_cfg: readBakeCfg(),
        });
    } catch (_) {}
    if (workspaceSaveTimer === timer) workspaceUnsaved = false;
  }, 200);
}

function bindWorkspaceSettingsPersistence() {
  [
    "refine-prompt",
    "refine-lora",
    "refine-lora-strength",
    "refine-denoise",
    "refine-use-depth",
    "refine-cnet-strength",
    "refine-scope",
    "refine-edge-hold",
    "mesh-source",
    "paint-source",
    "paint-resolution",
    "paint-backend",
    "faces-slider",
    "tex-paint-lowpoly",
    "tex-paint-pixel-lora",
    "tex-strict-palette",
    "tex-paint-lora",
    "tex-paint-lora-strength",
  ].forEach((id) => $(id)?.addEventListener("change", persistWorkspaceSettings));
  // Typing in the refine prompt makes it the person's own; until then it follows the active outfit.
  $("refine-prompt")?.addEventListener("input", () => delete $("refine-prompt").dataset.auto);
}

/** Fills the refine prompt with the active outfit's default unless the person has written their own. */
function syncAutoRefinePrompt(defaultPrompt) {
  const el = $("refine-prompt");
  if (!el) return;
  if (el.value.trim() && el.dataset.auto !== "1") return;
  el.value = defaultPrompt || "";
  if (el.value) el.dataset.auto = "1";
  else delete el.dataset.auto;
  if (typeof autoGrowTextarea === "function") autoGrowTextarea(el);
}

// The bake and paint settings the server keeps (session bake_cfg).
function readBakeCfg() {
  return {
    paint_quality: document.querySelector("[data-paint-quality].active").dataset.paintQuality,
    paint_resolution: parseInt($("paint-resolution").value, 10),
    paint_backend: $("paint-backend").value,
    paint_lowpoly: $("tex-paint-lowpoly") ? !$("tex-paint-lowpoly").checked : true,
    paint_pixel_lora: !!$("tex-paint-pixel-lora")?.checked,
    strict_palette: $("tex-strict-palette") ? $("tex-strict-palette").checked : false,
    paint_lora_file: $("tex-paint-lora") ? $("tex-paint-lora").value || "" : "",
    paint_lora_strength: effectiveStyleLoraStrength("tex-paint-lora", "tex-paint-lora-strength"),
    paint_source: paintSourceChoice,
  };
}

function readRefineCfg() {
  return {
    enabled: false,
    prompt: $("refine-prompt").dataset.auto === "1" ? "" : $("refine-prompt").value.trim(),
    negative: "",
    lora_file: $("refine-lora").value || null,
    lora_strength: effectiveStyleLoraStrength("refine-lora", "refine-lora-strength"),
    denoise: parseFloat($("refine-denoise").value || "0.22"),
    control_strength: parseFloat($("refine-cnet-strength").value || "0.22"),
    cn_type: "depth",
    use_depth: $("refine-use-depth") ? $("refine-use-depth").checked : true,
    cfg: 1.0,
    seed: parseInt($("refine-seed").value || "-1", 10),
    scope: $("refine-scope") ? $("refine-scope").value : "front",
    front_only: ($("refine-scope") ? $("refine-scope").value : "front") === "front",
    edge_hold: $("refine-edge-hold") ? $("refine-edge-hold").checked : true,
    use_palette: $("refine-use-palette") ? $("refine-use-palette").checked : true,
  };
}

/** Keeps each slider's reset button always rendered, disabled while at the default value or when the slider is disabled. */
function syncSliderResets() {
  document.querySelectorAll("[data-slider-reset]").forEach((btn) => {
    const slider = $(btn.dataset.sliderReset);
    if (!slider) return;
    btn.disabled = !!slider.disabled || Math.abs(Number(slider.value) - Number(slider.defaultValue)) < 1e-6;
  });
}

function syncRefineDepthUi() {
  const chk = $("refine-use-depth");
  const slider = $("refine-cnet-strength");
  if (slider && chk) slider.disabled = !chk.checked;
  syncSliderResets();
}

function applyRefineCfgToInputs(cfg) {
  if (!cfg) return;
  if (cfg.prompt) {
    $("refine-prompt").value = cfg.prompt;
    delete $("refine-prompt").dataset.auto;
  }
  if (cfg.lora_file !== undefined) {
    const val = cfg.lora_file || "";
    if ($("refine-lora").querySelector(`option[value="${val}"]`)) $("refine-lora").value = val;
  }
  if (cfg.lora_strength !== undefined) {
    $("refine-lora-strength").value = cfg.lora_strength;
    if ($("refine-lora-val")) $("refine-lora-val").textContent = Number(cfg.lora_strength).toFixed(2);
  }
  if (typeof syncStyleStrengthUi === "function") syncStyleStrengthUi(); // ==== CONCEPT-UX ====
  if (cfg.denoise !== undefined) {
    $("refine-denoise").value = cfg.denoise;
    $("refine-denoise-val").textContent = Number(cfg.denoise).toFixed(2);
  }
  if (cfg.control_strength !== undefined) {
    $("refine-cnet-strength").value = cfg.control_strength;
    $("refine-cnet-val").textContent = Number(cfg.control_strength).toFixed(2);
  }
  if ($("refine-use-depth") && cfg.use_depth !== undefined) {
    $("refine-use-depth").checked = cfg.use_depth !== false;
  }
  syncRefineDepthUi();
  if (cfg.seed !== undefined) {
    if (typeof xsSetSeed === "function") xsSetSeed("refine", cfg.seed >= 0 ? cfg.seed : -1);
    else $("refine-seed").value = cfg.seed >= 0 ? String(cfg.seed) : "";
  }
  if ($("refine-scope")) {
    const defaultScope = uiState.kind === "prop" ? "all" : "front";
    const scope =
      cfg.scope === "front" || cfg.scope === "all"
        ? cfg.scope
        : cfg.front_only
          ? "front"
          : defaultScope;
    $("refine-scope").value = scope;
    if (typeof xsSyncSegs === "function") xsSyncSegs();
  }
  if ($("refine-edge-hold")) $("refine-edge-hold").checked = cfg.edge_hold !== false;
  if ($("refine-use-palette")) $("refine-use-palette").checked = cfg.use_palette !== false;
  if (typeof autoGrowTextarea === "function") autoGrowTextarea($("refine-prompt"));
  updateRefineButtonState();
}

function updateRefineButtonState() {
  const btn = $("btn-refine-texture");
  if (btn) {
    const hasTex = !!(uiState.painted && uiState.painted.length);
    btn.textContent = "Refine";
    btn.disabled = uiState.busy || !hasTex;
  }
  const clr = $("btn-clear-refine");
  if (clr) {
    const hasRefined = Boolean(uiState.hasRefined || (Array.isArray(uiState.refined) && uiState.refined.some(Boolean)));
    $("refine-clear-row").hidden = !hasRefined;
    clr.disabled = uiState.busy || !hasRefined;
  }
  if (typeof xsSyncSeed === "function") xsSyncSeed("paint");
}

function applyPaintSettings(cfg) {
  syncPaintQualityUi(cfg.paint_quality);
  const painter = uiState.paintBackends.find(b => b.id === cfg.paint_backend);
  if (painter && painter.resolutions.includes(cfg.paint_resolution)) {
    painter.current_res = cfg.paint_resolution;
    $("paint-backend").value = painter.id;
    updatePaintBackendUi();
  }
}

// The saved bake and paint settings onto the inputs. The texture shows crisp pixels.
function applyBakeCfgToInputs(cfg) {
  if (!cfg) return;
  $("tex-nearest").checked = true;
  if (typeof LiteViewer !== "undefined" && LiteViewer.setOption) LiteViewer.setOption("nearestFilter", true);
  if ($("tex-paint-lowpoly")) $("tex-paint-lowpoly").checked = cfg.paint_lowpoly === false;
  if ($("tex-paint-pixel-lora")) $("tex-paint-pixel-lora").checked = cfg.paint_pixel_lora === true;
  if ($("tex-strict-palette")) $("tex-strict-palette").checked = cfg.strict_palette === true;
  if ($("tex-paint-lora") && cfg.paint_lora_file !== undefined) {
    const val = cfg.paint_lora_file || "";
    if ($("tex-paint-lora").querySelector(`option[value="${val}"]`)) $("tex-paint-lora").value = val;
  }
  if ($("tex-paint-lora-strength") && cfg.paint_lora_strength !== undefined) {
    $("tex-paint-lora-strength").value = cfg.paint_lora_strength;
    if ($("paint-lora-val")) $("paint-lora-val").textContent = Number(cfg.paint_lora_strength).toFixed(2);
  }
  if (typeof syncStyleStrengthUi === "function") syncStyleStrengthUi();
  paintSourceChoice = ["tpose", "concept"].includes(cfg.paint_source) ? cfg.paint_source : undefined;
  syncVisibility();
}

function applyRefMetaToInputs(rm) {
  restoreTposeBuild(rm ?? {});
  // An outfit that saved no choice shows the default, not the previous outfit's.
  if ($("ref-lock-seed")) $("ref-lock-seed").checked = rm?.lock_base_seed !== false;
  const shape = $("ref-aspect");
  const fallback = uiState.kind === "prop" ? "1:1" : DEFAULT_TPOSE_ASPECT;
  for (const option of shape.options) option.defaultSelected = option.value === fallback;
  const sized = rm?.width && rm?.height;
  shape.value = sized ? tposeAspectIdForSize(rm.width, rm.height) : fallback;
  const mp = sized ? rm.megapixels ?? rm.width * rm.height / 1000000 : TPOSE_RESOLUTION.default_megapixels;
  $("tpose-megapixels").value = Number(Number(mp).toFixed(2));
  syncTposeSize();
  xsSyncSegs();
  if (!rm) return;
  if (rm.ref_source) $("ref-source").value = rm.ref_source;
  if (rm.prompt !== undefined) $("ref-prompt").value = rm.prompt;
  if (rm.negative !== undefined) $("ref-negative").value = rm.negative;
  // T-Pose is on unless the stored settings say it was turned off; Pixel Art the other way round.
  const selectHasValue = (sel, val) => !!sel && Array.from(sel.options).some((o) => o.value === val);
  if ($("ref-use-tpose-lora")) $("ref-use-tpose-lora").checked = rm.use_tpose_lora !== false;
  if ($("ref-use-pixel-lora")) $("ref-use-pixel-lora").checked = !!rm.use_pixel_lora;
  const ex = rm.extra_lora_file || "";
  if ($("ref-lora")) $("ref-lora").value = selectHasValue($("ref-lora"), ex) ? ex : "";
  if ($("ref-extra-lora-strength")) {
    $("ref-extra-lora-strength").value = rm.extra_lora_strength ?? $("ref-extra-lora-strength").defaultValue;
    if ($("ref-extra-lora-val")) $("ref-extra-lora-val").textContent = Number($("ref-extra-lora-strength").value).toFixed(2);
  }
  if ($("ref-style-x")) {
    const sx = clampPixelStyle(rm.style_x);
    $("ref-style-x").value = String(sx);
  }
  if ($("ref-style-y")) {
    const sy = clampPixelStyle(rm.style_y);
    $("ref-style-y").value = String(sy);
  }
  if (typeof syncStyleStrengthUi === "function") syncStyleStrengthUi(); // UX-SWEEP-B (#5)
  if (rm.ref_strength !== undefined) restoreStrength(rm);
  $("ref-megapixels").value = rm.ref_megapixels ?? $("ref-megapixels").defaultValue;
  if (typeof autoGrowAllTextareas === "function") autoGrowAllTextareas();
}
