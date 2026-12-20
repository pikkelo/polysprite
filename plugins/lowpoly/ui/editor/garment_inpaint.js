/* ======================================================================== */
/* 3D Garment Inpaint Studio (reuses ps.ui.pixelBrush,                      */
/* inpaintPanel, and inpaintBar for zero UI duplication with Concept/Sprite)*/
/* ======================================================================== */

function garmentDefaultBasePrompt() {
  const snap = uiState.lastSnapshot || {};
  const metaPrompt = (snap.ref_meta?.prompt || $("ref-prompt").value).trim();
  const ch = snap.character || uiState.character || {};
  const useIdentity = snap.ref_meta?.use_identity !== false;
  if (!useIdentity || uiState.kind === "prop") return metaPrompt;
  const parts = [];
  if (ch.gender_tag?.trim()) parts.push(ch.gender_tag.trim());
  if (ch.appearance_tags?.trim()) parts.push(ch.appearance_tags.trim());
  if (!parts.length) return metaPrompt;
  const low = metaPrompt.toLowerCase();
  const extra = parts.filter((p) => !low.includes(p.toLowerCase()));
  return extra.length ? `${extra.join(", ")}, ${metaPrompt}` : metaPrompt;
}

const garmentStudio = {
  open: false,
  busy: false,
  variantId: null,
  pendingNewName: null,
  baseUrl: "",
  imgW: 0,
  imgH: 0,
  brush: null,
  undoStack: [],
  redoStack: [],
  hasMask: false,
  showMask: true,
  showBase: true,
  checker: true,
  compareOn: false,
  compareSplit: 0.5,
  zoomMode: "fit", // "fit" | "1x" | "2x" | "custom"
  zoom: 1,
  panX: 0,
  panY: 0,
  panning: false,
  panStart: null,
  spaceDown: false,
  brushMode: "paint",
  brushSize: 16,
  prompt: "",
  negative: "",
  basePrompt: "",
  denoise: 0.78,
  passes: [],
  draft: null, // { tries: [{ previewUrl, strippedB64, compositedB64, rawB64, seed, prompt }], idx: 0 }
  panel: null,
  bar: null,
  resizeObs: null,
};

function garmentActiveEntry() {
  if (garmentStudio.draft?.tries?.length) {
    const i = Math.max(0, Math.min(garmentStudio.draft.tries.length - 1, garmentStudio.draft.idx | 0));
    return garmentStudio.draft.tries[i] || null;
  }
  return garmentStudio.passes.length ? garmentStudio.passes[garmentStudio.passes.length - 1] : null;
}

function garmentPassBase() {
  return garmentStudio.passes.length ? garmentStudio.passes[garmentStudio.passes.length - 1] : null;
}

function garmentSyncCardSummary() {
  const box = $("garment-inpaint-box");
  if (!box) return;
  const active = typeof isActiveGarment === "function" && isActiveGarment();
  box.hidden = !active;
  if (!active) return;
  const baseObj = typeof getBaseOutfitObj === "function" ? getBaseOutfitObj() : null;
  const baseUrl = baseObj && baseObj.has_tpose && baseObj.tpose_url ? baseObj.tpose_url : "";
  const activeObj = typeof getActiveOutfitObj === "function" ? getActiveOutfitObj() : null;
  const empty = $("garment-base-empty");
  const openBtn = $("btn-open-garment-inpaint");
  if (empty) empty.hidden = Boolean(baseUrl);
  if (openBtn) {
    openBtn.disabled = !!uiState.busy || !baseUrl;
    openBtn.textContent = activeObj?.has_tpose ? "Edit Garment Mask…" : "Paint Garment Mask…";
  }
}

function garmentMaskHasPixels(mask) {
  if (!mask) return false;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i]) return true;
  }
  return false;
}

function garmentFitScale() {
  const stage = $("garment-studio-stage");
  if (!stage || !garmentStudio.imgW || !garmentStudio.imgH) return 1;
  const pad = 28;
  const availW = Math.max(64, stage.clientWidth - pad * 2);
  const availH = Math.max(64, stage.clientHeight - pad * 2);
  return Math.min(availW / garmentStudio.imgW, availH / garmentStudio.imgH);
}

function garmentLayoutCanvas() {
  const wrap = $("garment-studio-canvas-wrap");
  if (!wrap || !garmentStudio.imgW || !garmentStudio.imgH) return;
  const scale = garmentStudio.zoomMode === "fit"
    ? garmentFitScale()
    : garmentStudio.zoomMode === "1x"
      ? 1
      : garmentStudio.zoomMode === "2x"
        ? 2
        : garmentStudio.zoom;
  garmentStudio.zoom = Math.max(0.2, Math.min(12, scale));
  const dw = Math.max(1, garmentStudio.imgW * garmentStudio.zoom);
  const dh = Math.max(1, garmentStudio.imgH * garmentStudio.zoom);
  wrap.style.width = `${dw.toFixed(2)}px`;
  wrap.style.height = `${dh.toFixed(2)}px`;
  wrap.style.transform = `translate(${(garmentStudio.panX - dw / 2).toFixed(2)}px, ${(garmentStudio.panY - dh / 2).toFixed(2)}px)`;
  garmentSyncCompareClip();
}

function garmentSyncCompareClip() {
  const prevImg = $("garment-studio-prev-img");
  const line = $("garment-studio-cmp-line");
  const hasPrev = Boolean(garmentActiveEntry());
  const on = garmentStudio.compareOn && hasPrev;
  if (prevImg) {
    prevImg.style.clipPath = on ? `inset(0 0 0 ${Math.round(garmentStudio.compareSplit * 1000) / 10}%)` : "";
  }
  if (line) {
    line.hidden = !on;
    if (on) line.style.left = `${garmentStudio.compareSplit * 100}%`;
  }
}

function garmentMountBrush(w, h) {
  const host = $("garment-studio-brush-wrap");
  if (!host || !window.ps?.ui?.pixelBrush) return;
  if (garmentStudio.brush && garmentStudio.brush.width === w && garmentStudio.brush.height === h) {
    garmentStudio.brush.setDisabled(garmentStudio.busy || garmentStudio.spaceDown);
    return;
  }
  if (garmentStudio.brush) {
    garmentStudio.brush.destroy();
    garmentStudio.brush = null;
  }
  // Keep brush grid crisp & responsive (up to 256px max side, matching aspect ratio cleanly)
  const scale = Math.max(1, Math.max(w, h) / 256);
  const bw = Math.max(16, Math.round(w / scale));
  const bh = Math.max(16, Math.round(h / scale));
  const brush = ps.ui.pixelBrush({
    width: bw,
    height: bh,
    size: garmentStudio.brushSize,
    mode: garmentStudio.brushMode,
    color: "rgba(255, 96, 80, 0.55)",
    onChange(mask) {
      garmentStudio.hasMask = garmentMaskHasPixels(mask);
      garmentSyncUi();
    },
    onStroke({ before, after }) {
      garmentPushUndo({ kind: "mask", before: before.slice(), after: after.slice() });
      garmentStudio.hasMask = garmentMaskHasPixels(after);
      garmentSyncUi();
    },
  });
  brush.el.style.width = "100%";
  brush.el.style.height = "100%";
  brush.el.style.opacity = garmentStudio.showMask ? "1" : "0";
  brush.setDisabled(garmentStudio.busy);
  host.replaceChildren(brush.el);
  garmentStudio.brush = brush;
}

function garmentEnsureWidgets() {
  const panelHost = $("garment-studio-panel-host");
  if (panelHost && !garmentStudio.panel && window.ps?.ui?.inpaintPanel) {
    garmentStudio.panel = ps.ui.inpaintPanel({
      showHeader: false,
      className: "garment-inpaint-panel",
      promptLabel: "Garment clothes",
      promptPlaceholder: "Describe the garment to paint inside the mask (e.g. cropped denim jacket, cape, pauldrons)…",
      negLabel: "Remove / avoid",
      negPlaceholder: "Optional old clothes to remove or avoid (e.g. jacket, hat, shorts)…",
      baseLabel: "Base T-Pose prompt",
      baseResetTitle: "Restore default T-Pose base prompt",
      showBasePrompt: true,
      denoiseMin: 0.20,
      denoiseMax: 1.00,
      denoiseStep: 0.02,
      denoise: garmentStudio.denoise,
      onPrompt(v) {
        garmentStudio.prompt = v;
        if ($("swap-outfit-prompt") && $("swap-outfit-prompt").value !== v) {
          $("swap-outfit-prompt").value = v;
        }
        garmentSyncUi();
      },
      onNegative(v) {
        garmentStudio.negative = v;
        if ($("swap-outfit-negative") && $("swap-outfit-negative").value !== v) {
          $("swap-outfit-negative").value = v;
        }
        garmentSyncUi();
      },
      onBasePrompt(v) {
        garmentStudio.basePrompt = v;
        garmentSyncUi();
      },
      onResetBase() {
        garmentStudio.basePrompt = garmentDefaultBasePrompt();
        garmentSyncUi();
      },
      onDenoise(v) {
        garmentStudio.denoise = v;
      },
      onSubmit() { runGarmentStudioPreview(); },
      onKeepNext() { keepGarmentStudioPassAndNext(); },
    });
    panelHost.replaceChildren(garmentStudio.panel.el);
  }

  const barHost = $("garment-studio-bar-host");
  if (barHost && !garmentStudio.bar && window.ps?.ui?.inpaintBar) {
    garmentStudio.bar = ps.ui.inpaintBar({
      mode: garmentStudio.brushMode,
      size: garmentStudio.brushSize,
      sizeMin: 2,
      sizeMax: 48,
      sizeStep: 1,
      showMask: garmentStudio.showMask,
      onMode(m) {
        garmentStudio.brushMode = m;
        garmentStudio.brush?.setMode(m);
        garmentSyncUi();
      },
      onSize(s) {
        garmentStudio.brushSize = s;
        garmentStudio.brush?.setSize(s);
      },
      onToggleMask() {
        garmentStudio.showMask = !garmentStudio.showMask;
        if (garmentStudio.brush) {
          garmentStudio.brush.el.style.opacity = garmentStudio.showMask ? "1" : "0";
        }
        garmentSyncUi();
      },
      onClear() {
        if (!garmentStudio.brush || !garmentStudio.hasMask) return;
        const before = garmentStudio.brush.getMask().slice();
        garmentStudio.brush.clear();
        const after = garmentStudio.brush.getMask().slice();
        garmentPushUndo({ kind: "mask", before, after });
        garmentStudio.hasMask = false;
        garmentSyncUi();
      },
      onSwitchTry(delta) { switchGarmentStudioTry(delta); },
    });
    barHost.replaceChildren(garmentStudio.bar.el);
  }
}

function garmentCloneDraft(draft) {
  return draft ? { tries: draft.tries.slice(), idx: draft.idx | 0 } : null;
}

function garmentPushUndo(action) {
  garmentStudio.undoStack.push(action);
  if (garmentStudio.undoStack.length > 50) garmentStudio.undoStack.shift();
  garmentStudio.redoStack = [];
}

function undoGarmentStudio() {
  if (garmentStudio.busy || !garmentStudio.undoStack.length) return false;
  const act = garmentStudio.undoStack.pop();
  garmentStudio.redoStack.push(act);
  if (act.kind === "mask") {
    if (garmentStudio.brush && act.before) {
      garmentStudio.brush.setMask(act.before);
      garmentStudio.hasMask = garmentMaskHasPixels(act.before);
    }
  } else if (act.kind === "try") {
    if (garmentStudio.draft?.tries?.length) {
      const idx = garmentStudio.draft.tries.lastIndexOf(act.entry);
      if (idx >= 0) garmentStudio.draft.tries.splice(idx, 1);
      else garmentStudio.draft.tries.pop();
      if (!garmentStudio.draft.tries.length) {
        garmentStudio.draft = null;
        garmentStudio.showMask = true;
      } else {
        garmentStudio.draft.idx = Math.max(0, Math.min(garmentStudio.draft.tries.length - 1, act.prevDraftIdx));
        garmentStudio.showMask = act.prevShowMask;
      }
    }
    if (!garmentActiveEntry()) garmentStudio.compareOn = false;
  } else if (act.kind === "keep_pass") {
    garmentStudio.passes = act.prevPasses.slice();
    garmentStudio.draft = garmentCloneDraft(act.prevDraft);
    if (garmentStudio.brush && act.prevMask) {
      garmentStudio.brush.setMask(act.prevMask);
      garmentStudio.hasMask = garmentMaskHasPixels(act.prevMask);
    }
    garmentStudio.showMask = act.prevShowMask;
    if (!garmentActiveEntry()) garmentStudio.compareOn = false;
  } else if (act.kind === "discard") {
    garmentStudio.passes = act.prevPasses.slice();
    garmentStudio.draft = garmentCloneDraft(act.prevDraft);
    garmentStudio.showMask = act.prevShowMask;
  }
  garmentSyncUi();
  return true;
}

function redoGarmentStudio() {
  if (garmentStudio.busy || !garmentStudio.redoStack.length) return false;
  const act = garmentStudio.redoStack.pop();
  garmentStudio.undoStack.push(act);
  if (act.kind === "mask") {
    if (garmentStudio.brush && act.after) {
      garmentStudio.brush.setMask(act.after);
      garmentStudio.hasMask = garmentMaskHasPixels(act.after);
    }
  } else if (act.kind === "try") {
    if (!garmentStudio.draft) {
      garmentStudio.draft = { tries: [act.entry], idx: 0 };
    } else {
      garmentStudio.draft.tries.push(act.entry);
      garmentStudio.draft.idx = garmentStudio.draft.tries.length - 1;
    }
    garmentStudio.showMask = false;
  } else if (act.kind === "keep_pass") {
    garmentStudio.passes = [...act.prevPasses, act.chosen];
    garmentStudio.draft = null;
    garmentStudio.brush?.clear();
    garmentStudio.hasMask = false;
    garmentStudio.showMask = true;
    garmentStudio.compareOn = false;
  } else if (act.kind === "discard") {
    garmentStudio.passes = [];
    garmentStudio.draft = null;
    garmentStudio.compareOn = false;
    garmentStudio.showMask = true;
  }
  garmentSyncUi();
  return true;
}

function switchGarmentStudioTry(delta) {
  const d = garmentStudio.draft;
  if (!d || d.tries.length < 2) return;
  const next = Math.max(0, Math.min(d.tries.length - 1, (d.idx | 0) + delta));
  if (next === d.idx) return;
  d.idx = next;
  garmentSyncUi();
}

function keepGarmentStudioPassAndNext() {
  const d = garmentStudio.draft;
  if (!d || !d.tries.length || garmentStudio.busy) return;
  const prevPasses = garmentStudio.passes.slice();
  const prevDraft = garmentCloneDraft(garmentStudio.draft);
  const prevMask = garmentStudio.brush ? garmentStudio.brush.getMask().slice() : null;
  const prevShowMask = garmentStudio.showMask;
  const chosen = d.tries[Math.max(0, Math.min(d.tries.length - 1, d.idx | 0))];
  garmentStudio.passes.push(chosen);
  garmentStudio.draft = null;
  garmentStudio.brush?.clear();
  garmentStudio.hasMask = false;
  garmentStudio.showMask = true;
  if (garmentStudio.brush) garmentStudio.brush.el.style.opacity = "1";
  garmentStudio.compareOn = false;
  garmentPushUndo({ kind: "keep_pass", chosen, prevPasses, prevDraft, prevMask, prevShowMask });
  garmentSyncUi();
  toast(`Pass ${garmentStudio.passes.length} kept — paint the next garment region or click Apply.`);
}

function discardGarmentStudioDraft(recordUndo = true) {
  const had = garmentStudio.passes.length > 0 || Boolean(garmentStudio.draft?.tries?.length);
  if (recordUndo && had) {
    garmentPushUndo({
      kind: "discard",
      prevPasses: garmentStudio.passes.slice(),
      prevDraft: garmentCloneDraft(garmentStudio.draft),
      prevShowMask: garmentStudio.showMask,
    });
  }
  garmentStudio.passes = [];
  garmentStudio.draft = null;
  garmentStudio.compareOn = false;
  garmentStudio.showMask = true;
  if (garmentStudio.brush) garmentStudio.brush.el.style.opacity = "1";
  garmentSyncUi();
}

function garmentSyncUi() {
  if (!garmentStudio.open) return;
  const entry = garmentActiveEntry();
  const triesCount = garmentStudio.draft?.tries?.length || 0;
  const tryIdx = garmentStudio.draft?.idx | 0;
  const passCount = garmentStudio.passes.length;
  const activeObj = typeof getActiveOutfitObj === "function" ? getActiveOutfitObj() : null;

  const titleEl = $("garment-studio-title");
  if (titleEl) {
    titleEl.textContent = `Garment Inpaint · ${garmentStudio.pendingNewName || activeObj?.name || garmentStudio.variantId || "Garment"}`;
  }

  const baseImg = $("garment-studio-base-img");
  if (baseImg) {
    baseImg.hidden = !garmentStudio.showBase && Boolean(entry);
  }
  const prevImg = $("garment-studio-prev-img");
  if (prevImg) {
    if (entry?.previewUrl) {
      if (prevImg.getAttribute("src") !== entry.previewUrl) prevImg.src = entry.previewUrl;
      prevImg.hidden = false;
    } else {
      prevImg.hidden = true;
      prevImg.removeAttribute("src");
    }
  }

  const stage = $("garment-studio-stage");
  if (stage) stage.classList.toggle("checkerboard", garmentStudio.checker);

  document.querySelectorAll("#garment-studio-zoom-seg [data-gz]").forEach((b) => {
    b.classList.toggle("active", b.dataset.gz === garmentStudio.zoomMode);
  });
  const checkerBtn = $("btn-garment-studio-checker");
  if (checkerBtn) {
    checkerBtn.classList.toggle("active", garmentStudio.checker);
    checkerBtn.setAttribute("aria-pressed", String(garmentStudio.checker));
  }
  const baseBtn = $("btn-garment-studio-base");
  if (baseBtn) {
    baseBtn.classList.toggle("active", garmentStudio.showBase);
    baseBtn.setAttribute("aria-pressed", String(garmentStudio.showBase));
  }
  const cmpBtn = $("btn-garment-studio-compare");
  if (cmpBtn) {
    cmpBtn.hidden = !entry;
    if (!entry) garmentStudio.compareOn = false;
    cmpBtn.classList.toggle("active", garmentStudio.compareOn);
    cmpBtn.setAttribute("aria-pressed", String(garmentStudio.compareOn));
  }
  const undoBtn = $("btn-garment-studio-undo");
  if (undoBtn) undoBtn.disabled = garmentStudio.busy || !garmentStudio.undoStack.length;
  const redoBtn = $("btn-garment-studio-redo");
  if (redoBtn) redoBtn.disabled = garmentStudio.busy || !garmentStudio.redoStack.length;
  const discardBtn = $("btn-garment-studio-discard");
  if (discardBtn) discardBtn.disabled = garmentStudio.busy || !entry;
  const applyBtn = $("btn-garment-studio-apply");
  if (applyBtn) {
    applyBtn.disabled = garmentStudio.busy || !entry;
    applyBtn.classList.toggle("primary", !garmentStudio.busy && Boolean(entry));
  }

  if (garmentStudio.brush) {
    garmentStudio.brush.setDisabled(garmentStudio.busy || garmentStudio.spaceDown);
    garmentStudio.brush.el.style.opacity = garmentStudio.showMask ? "1" : "0";
  }

  garmentStudio.panel?.update({
    prompt: garmentStudio.prompt,
    negative: garmentStudio.negative,
    basePrompt: garmentStudio.basePrompt,
    basePromptDefault: garmentDefaultBasePrompt(),
    denoise: garmentStudio.denoise,
    passCount,
    triesCount,
    tryIdx,
    passes: garmentStudio.passes,
    activeTry: triesCount ? garmentStudio.draft.tries[tryIdx] : null,
    busy: garmentStudio.busy,
    busyLabel: "Inpainting garment…",
    canGenerate: Boolean(garmentStudio.hasMask || triesCount > 0),
  });

  garmentStudio.bar?.update({
    mode: garmentStudio.brushMode,
    size: garmentStudio.brushSize,
    showMask: garmentStudio.showMask,
    hasMask: garmentStudio.hasMask,
    triesCount,
    tryIdx,
    busy: garmentStudio.busy,
  });

  garmentSyncCompareClip();
}

async function runGarmentStudioPreview() {
  if (!garmentStudio.open || garmentStudio.busy || !garmentStudio.brush) return;
  if (!garmentStudio.hasMask) {
    toast("Paint a garment mask on the character first.", true);
    return;
  }
  const prompt = garmentStudio.prompt.trim();
  const negative = garmentStudio.negative.trim();
  const maskUrl = garmentStudio.brush.toPngDataUrl();
  const mask_b64 = maskUrl.replace(/^data:[^;]+;base64,/, "");
  const prevPass = garmentPassBase();
  const seed = garmentStudio.draft?.tries?.length
    ? Math.floor(Math.random() * 2147483647)
    : (typeof xsSeedValue === "function" ? xsSeedValue("tpose") : -1);

  garmentStudio.busy = true;
  garmentSyncUi();
  setBusy(true, "Inpainting garment…", "garment_preview");
  try {
    const out = await runEditorJob(uiState.busyLabel, "tpose.garment_inpaint_preview", {
      ...(garmentStudio.variantId ? { variant: garmentStudio.variantId } : {}),
      mask_b64,
      outfit_prompt: prompt,
      ...(negative ? { outfit_negative: negative } : {}),
      base_prompt: garmentStudio.basePrompt,
      denoise: garmentStudio.denoise,
      seed,
      ...(prevPass ? {
        prev_stripped_b64: prevPass.strippedB64,
        prev_composited_b64: prevPass.compositedB64,
      } : {}),
    });
    if (!out || out.interrupted) {
      if (out?.interrupted) notifyStopped();
      return;
    }
    const tryEntry = {
      previewUrl: `data:image/png;base64,${out.preview_b64}`,
      strippedB64: out.preview_b64,
      compositedB64: out.composited_b64,
      rawB64: out.raw_b64 || out.preview_b64,
      seed: out.seed ?? null,
      prompt: prompt || (negative ? `-${negative}` : "Garment"),
    };
    const prevDraftIdx = garmentStudio.draft ? (garmentStudio.draft.idx | 0) : 0;
    const prevShowMask = garmentStudio.showMask;
    if (!garmentStudio.draft) {
      garmentStudio.draft = { tries: [tryEntry], idx: 0 };
    } else {
      garmentStudio.draft.tries.push(tryEntry);
      garmentStudio.draft.idx = garmentStudio.draft.tries.length - 1;
    }
    garmentPushUndo({ kind: "try", entry: tryEntry, prevDraftIdx, prevShowMask });
    garmentStudio.showMask = false;
    garmentSyncUi();
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message || "Garment inpaint failed.", true);
  } finally {
    garmentStudio.busy = false;
    setBusy(false);
    garmentSyncUi();
  }
}

async function applyGarmentStudio() {
  const entry = garmentActiveEntry();
  if (!entry || garmentStudio.busy) return;
  garmentStudio.busy = true;
  garmentSyncUi();
  setBusy(true, "Applying garment…", "garment_apply");
  try {
    await withSuppressedStateSnapshot(async () => {
      let targetVariant = garmentStudio.variantId || uiState.activeOutfit;
      if (garmentStudio.pendingNewName) {
        const created = await ps.call("outfits.create", {
          name: garmentStudio.pendingNewName,
          outfit_kind: "garment",
          outfit_prompt: garmentStudio.prompt.trim(),
          outfit_negative: garmentStudio.negative.trim(),
        });
        targetVariant = created?.active_variant || created?.variant?.id;
        if (!targetVariant) throw new Error("Could not create garment outfit.");
        garmentStudio.variantId = targetVariant;
        garmentStudio.pendingNewName = null;
      }
      const out = await runEditorJob(uiState.busyLabel, "tpose.garment_inpaint_apply", {
        variant: targetVariant,
        stripped_b64: entry.strippedB64,
        raw_b64: entry.rawB64,
        outfit_prompt: garmentStudio.prompt.trim(),
        outfit_negative: garmentStudio.negative.trim(),
        seed: entry.seed,
      });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped();
        return;
      }
      garmentStudio.passes = [];
      garmentStudio.draft = null;
      garmentStudio.undoStack = [];
      garmentStudio.redoStack = [];
      garmentStudio.brush?.clear();
      garmentStudio.hasMask = false;
      await applySessionSnapshot(await editorState(), false);
      toast("Garment applied (base body stripped).");
      closeGarmentInpaintStudio(true);
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message || "Could not apply garment.", true);
  } finally {
    garmentStudio.busy = false;
    setBusy(false);
    garmentSyncCardSummary();
    if (garmentStudio.open) garmentSyncUi();
  }
}

async function openGarmentInpaintStudio(opts = {}) {
  const pendingNewName = typeof opts?.pendingNewName === "string" && opts.pendingNewName.trim()
    ? opts.pendingNewName.trim()
    : null;
  if (!pendingNewName && !(typeof isActiveGarment === "function" && isActiveGarment())) return;
  const baseObj = typeof getBaseOutfitObj === "function" ? getBaseOutfitObj() : null;
  const baseUrl = baseObj && baseObj.has_tpose && baseObj.tpose_url ? baseObj.tpose_url : "";
  if (!baseUrl) {
    toast("Generate or upload Default Outfit T-pose first.", true);
    return;
  }
  const overlay = $("garment-inpaint-overlay");
  const baseImg = $("garment-studio-base-img");
  if (!overlay || !baseImg) return;

  garmentEnsureWidgets();

  if (pendingNewName) {
    garmentStudio.pendingNewName = pendingNewName;
    garmentStudio.variantId = null;
    garmentStudio.passes = [];
    garmentStudio.draft = null;
    garmentStudio.undoStack = [];
    garmentStudio.redoStack = [];
    garmentStudio.hasMask = false;
    garmentStudio.brush?.clear();
    garmentStudio.prompt = "";
    garmentStudio.negative = "";
    garmentStudio.basePrompt = garmentDefaultBasePrompt();
  } else {
    garmentStudio.pendingNewName = null;
    const variantId = uiState.activeOutfit || "default";
    if (garmentStudio.variantId !== variantId) {
      garmentStudio.variantId = variantId;
      garmentStudio.passes = [];
      garmentStudio.draft = null;
      garmentStudio.undoStack = [];
      garmentStudio.redoStack = [];
      garmentStudio.hasMask = false;
      garmentStudio.brush?.clear();
      garmentStudio.basePrompt = garmentDefaultBasePrompt();
    }
    garmentStudio.prompt = ($("swap-outfit-prompt")?.value || "").trim();
    garmentStudio.negative = ($("swap-outfit-negative")?.value || "").trim();
  }
  garmentStudio.baseUrl = baseUrl;
  garmentStudio.open = true;
  garmentStudio.zoomMode = "fit";
  garmentStudio.panX = 0;
  garmentStudio.panY = 0;
  garmentStudio.showMask = true;
  garmentStudio.showBase = true;
  garmentStudio.compareOn = false;

  overlay.hidden = false;
  garmentSyncUi();

  const onLoaded = () => {
    garmentStudio.imgW = baseImg.naturalWidth || 512;
    garmentStudio.imgH = baseImg.naturalHeight || 512;
    garmentMountBrush(garmentStudio.imgW, garmentStudio.imgH);
    garmentLayoutCanvas();
    garmentSyncUi();
  };
  baseImg.onload = onLoaded;
  if (baseImg.getAttribute("src") !== baseUrl) {
    baseImg.src = baseUrl;
  } else if (baseImg.complete && baseImg.naturalWidth) {
    onLoaded();
  }

  const stage = $("garment-studio-stage");
  if (stage && !garmentStudio.resizeObs && typeof ResizeObserver === "function") {
    garmentStudio.resizeObs = new ResizeObserver(() => {
      if (garmentStudio.open) garmentLayoutCanvas();
    });
    garmentStudio.resizeObs.observe(stage);
  }
}

async function closeGarmentInpaintStudio(force = false) {
  if (!garmentStudio.open) return true;
  if (!force && garmentActiveEntry()) {
    const ok = typeof ps?.confirm === "function"
      ? await ps.confirm({
          title: "Discard garment preview?",
          message: "You have an unapplied garment preview. Close and discard it?",
          okLabel: "Discard & Close",
          cancelLabel: "Keep Editing",
        })
      : window.confirm("Discard unapplied garment preview?");
    if (!ok) return false;
    discardGarmentStudioDraft(false);
    garmentStudio.undoStack = [];
    garmentStudio.redoStack = [];
  }
  garmentStudio.open = false;
  garmentStudio.pendingNewName = null;
  garmentStudio.panning = false;
  garmentStudio.spaceDown = false;
  const overlay = $("garment-inpaint-overlay");
  if (overlay) overlay.hidden = true;
  garmentSyncCardSummary();
  return true;
}

function initGarmentInpaintStudio() {
  $("btn-open-garment-inpaint")?.addEventListener("click", () => openGarmentInpaintStudio());
  $("btn-garment-studio-close")?.addEventListener("click", () => closeGarmentInpaintStudio(false));
  $("btn-garment-studio-undo")?.addEventListener("click", () => undoGarmentStudio());
  $("btn-garment-studio-redo")?.addEventListener("click", () => redoGarmentStudio());
  $("btn-garment-studio-discard")?.addEventListener("click", () => discardGarmentStudioDraft(true));
  $("btn-garment-studio-apply")?.addEventListener("click", applyGarmentStudio);
  $("btn-garment-studio-checker")?.addEventListener("click", () => {
    garmentStudio.checker = !garmentStudio.checker;
    garmentSyncUi();
  });
  $("btn-garment-studio-base")?.addEventListener("click", () => {
    garmentStudio.showBase = !garmentStudio.showBase;
    garmentSyncUi();
  });
  $("btn-garment-studio-compare")?.addEventListener("click", () => {
    if (!garmentActiveEntry()) return;
    garmentStudio.compareOn = !garmentStudio.compareOn;
    garmentSyncUi();
  });
  document.querySelectorAll("#garment-studio-zoom-seg [data-gz]").forEach((btn) => {
    btn.addEventListener("click", () => {
      garmentStudio.zoomMode = btn.dataset.gz;
      garmentStudio.panX = 0;
      garmentStudio.panY = 0;
      garmentLayoutCanvas();
      garmentSyncUi();
    });
  });

  // Wheel zoom & Space/Right-drag pan on stage
  const stage = $("garment-studio-stage");
  if (stage) {
    stage.addEventListener("contextmenu", (e) => e.preventDefault());
    stage.addEventListener("wheel", (e) => {
      if (!garmentStudio.open) return;
      e.preventDefault();
      const oldZoom = garmentStudio.zoom || garmentFitScale();
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      const nextZoom = Math.max(0.2, Math.min(12, oldZoom * factor));
      const ratio = nextZoom / oldZoom;
      const rect = stage.getBoundingClientRect();
      const mx = e.clientX - (rect.left + rect.width / 2);
      const my = e.clientY - (rect.top + rect.height / 2);
      garmentStudio.panX = mx - (mx - garmentStudio.panX) * ratio;
      garmentStudio.panY = my - (my - garmentStudio.panY) * ratio;
      garmentStudio.zoomMode = "custom";
      garmentStudio.zoom = nextZoom;
      garmentLayoutCanvas();
      garmentSyncUi();
    }, { passive: false });
    stage.addEventListener("pointerdown", (e) => {
      if (!garmentStudio.open) return;
      if (e.button === 1 || e.button === 2 || (e.button === 0 && garmentStudio.spaceDown)) {
        e.preventDefault();
        garmentStudio.panning = true;
        garmentStudio.panStart = { x: e.clientX, y: e.clientY, px: garmentStudio.panX, py: garmentStudio.panY };
        stage.classList.add("is-panning");
      }
    });
    window.addEventListener("pointermove", (e) => {
      if (!garmentStudio.panning || !garmentStudio.panStart) return;
      garmentStudio.panX = garmentStudio.panStart.px + (e.clientX - garmentStudio.panStart.x);
      garmentStudio.panY = garmentStudio.panStart.py + (e.clientY - garmentStudio.panStart.y);
      garmentLayoutCanvas();
    });
    window.addEventListener("pointerup", () => {
      if (!garmentStudio.panning) return;
      garmentStudio.panning = false;
      garmentStudio.panStart = null;
      stage.classList.remove("is-panning");
    });
  }

  // Compare divider drag
  const cmpLine = $("garment-studio-cmp-line");
  if (cmpLine) {
    let dragging = false;
    cmpLine.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      dragging = true;
    });
    window.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const wrap = $("garment-studio-canvas-wrap");
      if (!wrap) return;
      const r = wrap.getBoundingClientRect();
      if (!r.width) return;
      garmentStudio.compareSplit = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      garmentSyncCompareClip();
    });
    window.addEventListener("pointerup", () => { dragging = false; });
  }

  // Keyboard shortcuts while Garment Inpaint Studio is open (capture phase so 3D viewport shortcuts never fire behind overlay)
  window.addEventListener("keydown", (e) => {
    if (!garmentStudio.open) return;
    const tag = (e.target && e.target.tagName || "").toUpperCase();
    const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopImmediatePropagation();
      closeGarmentInpaintStudio(false);
      return;
    }
    if (typing) return;
    if (e.code === "Space" && !e.repeat) {
      e.preventDefault();
      e.stopImmediatePropagation();
      garmentStudio.spaceDown = true;
      garmentStudio.brush?.setDisabled(true);
      $("garment-studio-stage")?.classList.add("is-space-pan");
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      e.stopImmediatePropagation();
      if (e.shiftKey) redoGarmentStudio();
      else undoGarmentStudio();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
      e.preventDefault();
      e.stopImmediatePropagation();
      redoGarmentStudio();
      return;
    }
    if (e.key.toLowerCase() === "b") {
      e.preventDefault();
      e.stopImmediatePropagation();
      garmentStudio.brushMode = "paint";
      garmentStudio.brush?.setMode("paint");
      garmentSyncUi();
    } else if (e.key.toLowerCase() === "e") {
      e.preventDefault();
      e.stopImmediatePropagation();
      garmentStudio.brushMode = "erase";
      garmentStudio.brush?.setMode("erase");
      garmentSyncUi();
    } else if (e.key === "[") {
      e.preventDefault();
      e.stopImmediatePropagation();
      garmentStudio.brushSize = Math.max(2, garmentStudio.brushSize - 2);
      garmentStudio.brush?.setSize(garmentStudio.brushSize);
      garmentSyncUi();
    } else if (e.key === "]") {
      e.preventDefault();
      e.stopImmediatePropagation();
      garmentStudio.brushSize = Math.min(48, garmentStudio.brushSize + 2);
      garmentStudio.brush?.setSize(garmentStudio.brushSize);
      garmentSyncUi();
    }
  }, true);
  document.addEventListener("keyup", (e) => {
    if (!garmentStudio.open) return;
    if (e.code === "Space") {
      garmentStudio.spaceDown = false;
      garmentStudio.brush?.setDisabled(garmentStudio.busy);
      $("garment-studio-stage")?.classList.remove("is-space-pan");
    }
  });
}
