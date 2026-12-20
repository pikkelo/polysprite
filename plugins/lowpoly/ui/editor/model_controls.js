function syncShapeBackendControls(info) {
  const backends = Array.isArray(info && info.shape_backends) ? info.shape_backends : [];
  const active = (info && info.shape_model) || (backends[0] && backends[0].id) || "hy3d";
  uiState.shapeBackends = backends;

  const wrap = $("mesh-shape-model-wrap");
  const sel = $("mesh-shape-model");
  if (wrap) {
    wrap.hidden = backends.length <= 1;
  }
  if (sel && backends.length) {
    sel.innerHTML = "";
    backends.forEach((b) => {
      const opt = document.createElement("option");
      opt.value = b.id;
      const unavailable = !b.installed;
      const tag = !b.installed ? " (Not installed)" : "";
      opt.textContent = `${b.label}${tag}`;
      opt.disabled = unavailable && b.id !== active;
      sel.appendChild(opt);
    });
    if (sel.querySelector(`option[value="${active}"]`)) {
      sel.value = active;
    }
  }
}

function syncPaintBackendControls(info) {
  const backends = Array.isArray(info && info.paint_backends) ? info.paint_backends : [];
  const active = (info && info.paint_backend) || "anima_mvpaint";
  uiState.paintBackends = backends;

  const sel = $("paint-backend");
  // The painter is a choice only once Hunyuan3D-2 Paint is downloaded (Models & Storage › Texture › Optional).
  const wrap = $("paint-backend-wrap");
  if (wrap) wrap.hidden = !backends.some((b) => b.id !== "anima_mvpaint" && (b.installed || b.id === active));
  if (sel && backends.length) {
    sel.innerHTML = "";
    backends.forEach((b) => {
      const opt = document.createElement("option");
      opt.value = b.id;
      const unavailable = !b.installed || b.vram_ok === false;
      const minVram = Number(b.min_vram_gb) || 8;
      const tag = !b.installed ? " (Not installed)" : b.vram_ok === false ? ` (Needs ${minVram}+ GB VRAM)` : "";
      opt.textContent = `${b.label}${tag}`;
      opt.disabled = unavailable && b.id !== active;
      sel.appendChild(opt);
    });
    if (sel.querySelector(`option[value="${active}"]`)) {
      sel.value = active;
    }
  }

  updatePaintBackendUi(false);
  if (typeof tshRenderPaletteButtons === "function") tshRenderPaletteButtons();
  if (typeof syncEditButtonsState === "function" && uiState.outfits?.length) syncEditButtonsState();
}

// The size menu lists what the chosen painter offers.
function fillPaintResOptions(resSel, sizes, backendId) {
  const label = (r) => `${r} px`;
  const same = sizes.length === resSel.options.length && sizes.every((r, i) => {
    const option = resSel.options[i];
    return option.value === String(r) && option.textContent === label(r);
  });
  if (same) return;
  resSel.innerHTML = "";
  sizes.forEach((r) => {
    const opt = document.createElement("option");
    opt.value = String(r);
    opt.textContent = label(r);
    resSel.appendChild(opt);
  });
}

// keepRes: the person just picked a resolution, so save it instead of resetting to the backend's default.
function updatePaintBackendUi(persist = false, { keepRes = false } = {}) {
  const sel = $("paint-backend");
  const resWrap = $("paint-resolution-wrap");
  const resSel = $("paint-resolution");
  const bid = (sel && sel.value) || "anima_mvpaint";
  const meta = (uiState.paintBackends || []).find((b) => b.id === bid);
  const supportsRes =
    meta && Array.isArray(meta.resolutions)
      ? meta.resolutions.length > 1
      : bid === "anima_mvpaint" || bid === "hunyuan";

  if (resWrap) resWrap.hidden = !supportsRes;
  const isMvPaint = bid === "anima_mvpaint";
  const qualWrap = $("paint-quality-wrap");
  if (qualWrap) qualWrap.hidden = !isMvPaint;
  if ($("paint-pixel-lora-wrap")) $("paint-pixel-lora-wrap").hidden = !isMvPaint;
  if ($("paint-lora-wrap")) $("paint-lora-wrap").hidden = !isMvPaint;
  if (!isMvPaint && $("paint-lora-strength-wrap")) $("paint-lora-strength-wrap").hidden = true;
  else if (isMvPaint) syncStyleStrengthUi();
  if (supportsRes && resSel && meta && Array.isArray(meta.resolutions)) {
    fillPaintResOptions(resSel, meta.resolutions, bid);
    if (keepRes) {
      meta.current_res = parseInt(resSel.value, 10); // each painter keeps its own size
    } else {
      const r = String(meta.current_res || meta.default_res || meta.resolutions[0]);
      if (resSel.querySelector(`option[value="${r}"]`)) resSel.value = r;
    }
  }
  if (persist) {
    const payload = { paint_backend: bid };
    if (supportsRes && resSel) {
      payload.paint_resolution = parseInt(resSel.value || String((meta && meta.default_res) || 512), 10);
    }
    ps.call("texture.select_painter", payload).catch((err) => toast(err.message, true));
  }
}

// ---------------------------------------------------------------------------------------------
// Models & Storage: the groups (setup status `groups`) on the left; the picked group's state,
// files and choices on the right. The top Download takes everything the app needs; each group
// has its own; optional files (Hunyuan3D-2 Paint) download only from their own row.

function syncPaintQualityUi(q, { updateRes = false } = {}) {
  const mode = q === "fast" ? "fast" : "standard";
  document.querySelectorAll("#paint-quality-seg button[data-paint-quality]").forEach((b) => {
    b.classList.toggle("active", b.dataset.paintQuality === mode);
  });
  if (updateRes) {
    const resSel = $("paint-resolution");
    const painter = (uiState.paintBackends || []).find((b) => b.id === $("paint-backend").value);
    const target = mode === "fast" ? "512" : String(painter?.default_res);
    if (resSel && resSel.querySelector(`option[value="${target}"]`)) {
      resSel.value = target;
      updatePaintBackendUi(false, { keepRes: true });
    }
  }
}


async function loadEditorOptions() {
  const info = await ps.call("lowpoly.image_options");
  TPOSE_ASPECTS = info.tpose_aspects;
  TPOSE_RESOLUTION = info.tpose_resolution;
  DEFAULT_TPOSE_ASPECT = info.default_tpose_aspect;
  populateSelect($("ref-aspect"), TPOSE_ASPECTS.map(a => a.id), DEFAULT_TPOSE_ASPECT);
  const tposeMp = $("tpose-megapixels");
  if (tposeMp) {
    tposeMp.defaultValue = String(TPOSE_RESOLUTION.default_megapixels);
    if (!tposeMp.value) tposeMp.value = String(TPOSE_RESOLUTION.default_megapixels);
  }
  syncTposeSize();
  const styleLoras = info.loras || [];
  // ==== CONCEPT-UX ====
  uiState.defaultLora = info.default_lora || DEFAULT_PIXEL_STYLE_LORA;
  uiState.default3dLora = info.default_3d_lora || DEFAULT_3D_STYLE_LORA;
  const styleLoras2d = orderStyleLoras(styleLoras, [uiState.defaultLora, DEFAULT_GAMECG_STYLE_LORA]);
  const extraStyleLoras = orderStyleLoras(
    styleLoras.filter((x) => !isBuiltinTposeOrPixelLora(x)),
    [DEFAULT_GAMECG_STYLE_LORA],
  );
  // ==== /CONCEPT-UX ====
  populateSelect($("ref-lora"), extraStyleLoras, "", "None", formatStyleLoraLabel);
  if ($("ref-extra-lora-wrap")) $("ref-extra-lora-wrap").hidden = extraStyleLoras.length === 0;
  const defaultRefineLora = info.default_lora || "";
  populateSelect($("refine-lora"), styleLoras2d, defaultRefineLora, "None", formatStyleLoraLabel);
  populateSelect($("tex-paint-lora"), extraStyleLoras, "", "None", formatStyleLoraLabel);
  if ($("refine-cnet-wrap")) $("refine-cnet-wrap").hidden = !info.has_depth_guide;
  syncStyleStrengthUi(); // ==== CONCEPT-UX ====
  if (typeof schedulePromptPreview === "function") schedulePromptPreview();

  uiState.promptDefaults = info.defaults || {}; // PROP-SUBJECT: tells an untouched Style Tags box apart

  const painters = await ps.call("texture.painters");
  uiState.defaultPaintQuality = painters.paint_quality;
  syncShapeBackendControls(painters);
  syncPaintBackendControls(painters);
  syncPaintQualityUi(painters.paint_quality);
  return info;
}
