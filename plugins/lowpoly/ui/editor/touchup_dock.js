// =========================================================================
// 3D Touch-Up Dock (Paint, Eyedropper & Vertex Sculpt)
// =========================================================================

// ==== POLISH-B (B25): swatches keep their spot. A color already shown stays where it is (picking
// it or painting with it no longer moves it to the front under the cursor); a new color takes the
// place of one that left the row, else goes at the end. ====
function stableSwatchOrder(colors) {
  const want = new Set(colors);
  const slots = (uiState.swatchSlots || []).map((c) => (want.has(c) ? c : null));
  const fresh = colors.filter((c) => !slots.includes(c));
  for (let i = 0; i < slots.length && fresh.length; i++) if (slots[i] === null) slots[i] = fresh.shift();
  const out = slots.filter((c) => c !== null).concat(fresh);
  uiState.swatchSlots = out;
  return out;
}
// ==== /POLISH-B ====

const RECENT_SWATCH_LIMIT = 8;
let _brushPaletteRenderedKey = "";

function normalizeBrushHex(value) {
  const s = String(value || "").trim();
  const m6 = /^#?([0-9a-f]{6})$/i.exec(s);
  if (m6) return `#${m6[1].toLowerCase()}`;
  const m3 = /^#?([0-9a-f]{3})$/i.exec(s);
  if (m3) return `#${m3[1].toLowerCase().replace(/./g, (c) => c + c)}`;
  return "";
}

function flattenBrushRampColors(ramps) {
  const seen = new Set();
  const out = [];
  (ramps || []).forEach((r) => {
    ((r && r.colors) || []).forEach((c) => {
      const h = normalizeBrushHex(c);
      if (h && !seen.has(h)) {
        seen.add(h);
        out.push(h);
      }
    });
  });
  return out;
}

function resolveBrushPaletteColors() {
  // 1. Active outfit's effective palette (Palette swap if active, else outfit's paint_palette)
  const effPal = typeof tshEffectivePalette === "function" ? tshEffectivePalette() : null;
  if (effPal && typeof ppalIsLimited === "function" && ppalIsLimited(effPal)) {
    const cols = flattenBrushRampColors(effPal.ramps);
    if (cols.length) return { colors: cols, source: "outfit", label: ppalName(effPal) };
  }

  // 2. No limit: the quantized model palette (<= 64 unique colors) when Pixel mode is checked
  if (
    $("brush-pixel-art")?.checked &&
    typeof LiteViewer !== "undefined" &&
    LiteViewer &&
    typeof LiteViewer.getModelPalette === "function"
  ) {
    const raw = LiteViewer.getModelPalette() || [];
    if (raw.length > 0 && raw.length <= 64) {
      const seen = new Set();
      const cols = [];
      raw.forEach((c) => {
        const h = normalizeBrushHex(c);
        if (h && !seen.has(h)) {
          seen.add(h);
          cols.push(h);
        }
      });
      if (cols.length > 0 && cols.length <= 64) {
        return { colors: cols, source: "model", label: "Model palette" };
      }
    }
  }

  // 3. Empty / hidden — never fake or unselected Lospec swatches
  return { colors: [], source: "none", label: "" };
}

function ensureBrushPaletteSwatches() {
  let host = $("brush-palette-swatches");
  if (host) return host;
  // the palette strip sits behind the color swatch, in its popover (#brush-color-pop)
  const opts = $("brush-color-pop") || $("touchup-paint-opts");
  if (!opts) return null;
  const doc = opts.ownerDocument || document;
  host = doc.createElement("div");
  host.id = "brush-palette-swatches";
  host.className = "brush-palette-swatches";
  if (typeof host.setAttribute === "function") {
    host.setAttribute("role", "listbox");
    host.setAttribute("aria-label", "Project palette colors");
  }
  host.hidden = true;
  const rec = $("recent-swatches");
  if (rec && rec.parentNode === opts && typeof opts.insertBefore === "function") {
    opts.insertBefore(host, rec);
  } else {
    opts.appendChild(host);
  }
  return host;
}

function syncBrushPaletteActiveSwatch() {
  const host = $("brush-palette-swatches");
  if (!host || !host.children) return;
  const cur = normalizeBrushHex($("brush-color")?.value);
  Array.from(host.children).forEach((btn) => {
    const on = !!cur && btn.dataset && btn.dataset.hex === cur;
    if (btn.classList) btn.classList.toggle("active", on);
    if (typeof btn.setAttribute === "function") {
      btn.setAttribute("aria-selected", on ? "true" : "false");
    }
  });
}

function syncRecentActiveSwatch() {
  const wrap = $("recent-swatches");
  if (!wrap || !wrap.children) return;
  const cur = normalizeBrushHex($("brush-color")?.value);
  Array.from(wrap.children).forEach((btn) => {
    const hex = (btn.dataset && btn.dataset.hex) || normalizeBrushHex(btn.title);
    if (btn.classList) btn.classList.toggle("active", !!cur && hex === cur);
  });
}

function refreshBrushPaletteSwatches() {
  const host = ensureBrushPaletteSwatches();
  if (!host) return;
  const { colors, label } = resolveBrushPaletteColors();
  // a limited outfit palette paints with its colors; No limit keeps the free picker
  const effPal = typeof tshEffectivePalette === "function" ? tshEffectivePalette() : null;
  const isEffLim = !!(effPal && typeof ppalIsLimited === "function" && ppalIsLimited(effPal));
  const custom = document.querySelector("#brush-color-pop .brush-custom-color");
  if (custom) custom.hidden = isEffLim && colors.length > 0;
  if (!colors.length) {
    _brushPaletteRenderedKey = "";
    host.innerHTML = "";
    host.hidden = true;
    return;
  }
  host.hidden = false;
  host.title = label ? `${label} (${colors.length} colors)` : `Palette (${colors.length} colors)`;
  const key = colors.join(",");
  if (key === _brushPaletteRenderedKey && host.children && host.children.length === colors.length) {
    syncBrushPaletteActiveSwatch();
    return;
  }
  _brushPaletteRenderedKey = key;
  host.innerHTML = "";
  const doc = host.ownerDocument || document;
  colors.forEach((hex) => {
    const b = doc.createElement("button");
    b.type = "button";
    b.className = "swatch-btn";
    if (!b.dataset) b.dataset = {};
    b.dataset.hex = hex;
    if (!b.style) b.style = {};
    b.style.background = hex;
    b.title = hex;
    if (typeof b.setAttribute === "function") {
      b.setAttribute("role", "option");
      b.setAttribute("aria-label", `Palette color ${hex}`);
    }
    b.onclick = () => {
      if ($("brush-color")) $("brush-color").value = hex;
      syncBrushPaletteActiveSwatch();
      syncRecentActiveSwatch();
      pushBrushOptionsToViewer();
      openBrushColorPop(false);
    };
    host.appendChild(b);
  });
  syncBrushPaletteActiveSwatch();
}
if (typeof window !== "undefined") {
  window.refreshBrushPaletteSwatches = refreshBrushPaletteSwatches;
}

function renderRecentSwatches() {
  const wrap = $("recent-swatches");
  if (wrap) {
    const cur = normalizeBrushHex($("brush-color")?.value);
    wrap.innerHTML = "";
    wrap.title = "Recent colors";
    const seen = new Set();
    const colors = [];
    for (const hex of uiState.recentColors || []) {
      const norm = normalizeBrushHex(hex);
      if (!norm || seen.has(norm)) continue;
      seen.add(norm);
      colors.push(norm);
      if (colors.length >= RECENT_SWATCH_LIMIT) break;
    }
    wrap.hidden = colors.length === 0;
    if (colors.length > 0) {
      const doc = wrap.ownerDocument || document;
      stableSwatchOrder(colors).forEach((hex) => { // POLISH-B (B25): same color, same spot
        const b = doc.createElement("button");
        b.type = "button";
        b.className = "swatch-btn" + (hex === cur ? " active" : "");
        if (!b.dataset) b.dataset = {};
        b.dataset.hex = hex;
        if (!b.style) b.style = {};
        b.style.background = hex;
        b.title = hex;
        b.onclick = () => {
          if ($("brush-color")) $("brush-color").value = hex;
          pushRecentColor(hex);
          pushBrushOptionsToViewer();
          openBrushColorPop(false);
        };
        wrap.appendChild(b);
      });
    } else {
      uiState.swatchSlots = [];
    }
  }
  refreshBrushPaletteSwatches();
}

// The color swatch in Paint's options shows the brush color; clicking it opens the palette, the
// recent colors and a custom color picker in a popover above it.
function syncBrushSwatchChip() {
  const chip = $("brush-swatch-chip");
  if (chip && chip.style && $("brush-color")) chip.style.background = $("brush-color").value;
}

function openBrushColorPop(open) {
  const pop = $("brush-color-pop");
  const btn = $("brush-swatch-btn");
  if (!pop || !btn) return;
  if (!open) {
    if (pop.hidden) return;
    pop.hidden = true;
    btn.setAttribute("aria-expanded", "false");
    btn.classList.remove("active");
    return;
  }
  refreshBrushPaletteSwatches();
  pop.hidden = false;
  btn.setAttribute("aria-expanded", "true");
  btn.classList.add("active");
  // above the swatch (the options row is the bottom edge of the view), inside the window
  const r = btn.getBoundingClientRect();
  pop.style.left = `${Math.max(6, Math.min(window.innerWidth - pop.offsetWidth - 6, r.left))}px`;
  pop.style.top = `${Math.max(6, r.top - pop.offsetHeight - 6)}px`;
}

function initBrushColorPop() {
  const btn = $("brush-swatch-btn");
  const pop = $("brush-color-pop");
  if (!btn || !pop || btn.dataset.ready) return;
  btn.dataset.ready = "1";
  btn.onclick = (e) => {
    e.stopPropagation();
    openBrushColorPop(pop.hidden);
  };
  document.addEventListener("mousedown", (e) => {
    if (!pop.hidden && !pop.contains(e.target) && !btn.contains(e.target)) openBrushColorPop(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !pop.hidden) {
      e.stopPropagation();
      openBrushColorPop(false);
    }
  }, true);
  syncBrushSwatchChip();
}

function pushRecentColor(hex) {
  const norm = normalizeBrushHex(hex);
  if (!norm) return;
  uiState.recentColors = [norm, ...(uiState.recentColors || []).filter((c) => normalizeBrushHex(c) !== norm)].slice(
    0,
    RECENT_SWATCH_LIMIT
  );
  renderRecentSwatches();
}

function syncSoftnessSliderForPixelArt() {
  const isPixel = !!$("brush-pixel-art")?.checked;
  const target = isPixel ? (uiState.pixelBrushSoftness ?? 0) : (uiState.smoothBrushSoftness ?? 0);
  const softEl = $("brush-softness");
  if (softEl) softEl.value = String(target);
  const valEl = $("brush-softness-val");
  if (valEl) valEl.textContent = Number(target).toFixed(2);
  uiState._lastPixelArtForSoftness = isPixel;
}

function syncStrengthSliderForTool(tool = uiState.editTool) {
  const isPixel = !!$("brush-pixel-art")?.checked;
  if (uiState._lastPixelArtForSoftness !== isPixel) {
    syncSoftnessSliderForPixelArt();
  }
  const strEl = $("brush-strength");
  const valEl = $("brush-strength-val");
  if (!strEl || !valEl) return;
  let target = null;
  if (tool === "bucket") {
    target = uiState.bucketStrength;
  } else if (tool === "paint" || tool === "erase" || tool === "transparent") { // PAINT-ALPHA
    target = isPixel ? uiState.pixelPaintStrength : uiState.smoothPaintStrength;
  } else if (tool === "detail") {
    target = uiState.detailStrength ?? 1.0; // DETAIL-BRUSH: full strength = 2x / 0.5x per stroke
  }
  if (target !== null) {
    strEl.value = String(target);
    valEl.textContent = Number(target).toFixed(2);
  }
}

function hasEditableMesh() {
  const a = outfitFacts();
  return a.hasHp || a.hasLp || a.hasBaked || a.hasFinal || a.hasRigged;
}

function syncBrushMirrorForTool() {
  const btn = $("btn-mirror-x");
  if (!btn) return;
  const menu = $("btn-mirror-menu");
  const freeRig = ["joints", "weights"].includes(uiState.editTool) && displayedRigInfo()?.preset === "free";
  const reason = uiState.knifeOn ? "Only Box and Cylinder cuts have their own Mirror X."
    : gpInPartMode() ? "Parts move independently."
    : freeRig ? "Free rigs have no mirrored joints." : "";
  const blocked = !!reason;
  const hasMesh = hasEditableMesh();
  btn.disabled = menu.disabled = blocked || !hasMesh;
  menu.setAttribute("aria-disabled", String(menu.disabled));
  btn.title = reason || (hasMesh ? "Mirror edits across the X axis (X)" : "Load a mesh to mirror edits.");
  menu.title = menu.disabled ? btn.title : "Mirror X options";
  if (blocked && uiState.mirrorX) {
    uiState.mirrorX = false;
    LiteViewer.setBrushOptions({ mirrorX: false });
  }
  if (btn.disabled) {
    LiteViewer.setMirrorAdjusting(false);
    $("mirror-center-menu").open = false;
  }
  const on = !!uiState.mirrorX;
  btn.classList.toggle("active", on);
  btn.setAttribute("aria-pressed", on ? "true" : "false");
}

function toggleMirrorX() {
  if ($("btn-mirror-x")?.disabled) return;
  uiState.mirrorX = !uiState.mirrorX;
  syncBrushMirrorForTool();
  pushBrushOptionsToViewer();
}

function syncBrushPixelArtFromAtlas() {
  const pxChk = $("brush-pixel-art");
  if (!pxChk) return;
  // Pixel brush on for a palette-limited texture, or a small nearest-filtered atlas (pixel art)
  const atlas = getActiveOutfitObj()?.atlas_info;
  const pixelAtlas = !!(atlas && atlas.nearest && atlas.width && atlas.width <= 512);
  const effPal = typeof tshEffectivePalette === "function" ? tshEffectivePalette() : null;
  const isEffLim = !!(effPal && typeof ppalIsLimited === "function" && ppalIsLimited(effPal));
  const next = isEffLim || pixelAtlas;
  if (pxChk.checked !== next) {
    pxChk.checked = next;
    syncStrengthSliderForTool(uiState.editTool);
    syncSoftnessSliderForPixelArt();
    renderRecentSwatches();
  } else {
    if (uiState._lastPixelArtForSoftness !== next) {
      syncSoftnessSliderForPixelArt();
    }
    refreshBrushPaletteSwatches();
  }
  pushBrushOptionsToViewer();
}

function pushBrushOptionsToViewer() {
  const isPixel = !!$("brush-pixel-art")?.checked;
  const prevPixel = uiState._lastPixelArtForSoftness ?? false;
  if (prevPixel !== isPixel) {
    syncSoftnessSliderForPixelArt();
  } else if ($("brush-softness")) {
    const sv = parseFloat($("brush-softness").value);
    if (Number.isFinite(sv)) {
      if (isPixel) uiState.pixelBrushSoftness = sv;
      else uiState.smoothBrushSoftness = sv;
    }
    uiState._lastPixelArtForSoftness = isPixel;
  }
  syncBrushSwatchChip();
  if (!LiteViewer || typeof LiteViewer.setBrushOptions !== "function") return;
  LiteViewer.setBrushOptions({
    color: $("brush-color").value,
    size: parseInt($("brush-size").value || "18", 10),
    strength: parseFloat($("brush-strength").value || "1"),
    softness: parseFloat($("brush-softness")?.value ?? "0"),
    mirrorX: !!uiState.mirrorX,
    mirrorCenter: uiState.mirrorCenter,
    pixelArt: isPixel,
    ditherMode: typeof tsh !== "undefined" && typeof tshLimited === "function" && tshLimited() ? tshCfg().dither : "none",
    bucketTolerance: parseInt($("bucket-tolerance")?.value || "32", 10),
    wiggleMode: uiState.wiggleMode || "paint",
    grabMode: uiState.grabMode || "part", // MOVE-PIECE
    detailMode: uiState.detailMode || "more", // DETAIL-BRUSH
    fillMode: uiState.fillMode || "color", // HIDDEN-FILL
    fillClear: !!uiState.fillClear, // PAINT-ALPHA
    lineMode: !!uiState.lineMode, // PIXEL-LINE
    fillTri: !!uiState.fillTri, // PIXEL-TRI
    paintTri: !!uiState.paintTri, // PAINT-TRI
    fillColor: uiState.fillColor !== false,
    lineWidth: parseInt($("line-width")?.value || "1", 10),
  });
}

function initBrushPaletteHooks() {
  const pxChk = $("brush-pixel-art");
  if (pxChk && !pxChk._brushSoftnessBound) {
    pxChk._brushSoftnessBound = true;
    pxChk.addEventListener("change", () => {
      if (uiState._lastPixelArtForSoftness !== !!pxChk.checked) {
        syncSoftnessSliderForPixelArt();
      }
      refreshBrushPaletteSwatches();
      pushBrushOptionsToViewer();
    });
  }
  const softEl = $("brush-softness");
  if (softEl && !softEl._brushSoftnessBound) {
    softEl._brushSoftnessBound = true;
    softEl.addEventListener("input", () => {
      const sv = parseFloat(softEl.value);
      if (Number.isFinite(sv)) {
        if ($("brush-pixel-art")?.checked) uiState.pixelBrushSoftness = sv;
        else uiState.smoothBrushSoftness = sv;
      }
    });
  }
  if (typeof LiteViewer !== "undefined" && LiteViewer && !LiteViewer._brushPalModelHooked) {
    LiteViewer._brushPalModelHooked = true;
    const prevLoaded = LiteViewer.onModelLoaded;
    LiteViewer.onModelLoaded = (info) => {
      if (typeof prevLoaded === "function") prevLoaded(info);
      refreshBrushPaletteSwatches();
    };
  }
  refreshBrushPaletteSwatches();
}

// Wiggle brush mode toggle. `held` = mode forced by a held modifier (Shift → smooth, Ctrl/Alt → remove),
// shown on the buttons while the wiggle tool is active.
function renderWiggleModeButtons(held = null) {
  const shown = held || uiState.wiggleMode || "paint";
  document.querySelectorAll(".wiggle-mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.wiggleMode === shown);
    btn.classList.toggle("held", !!held && btn.dataset.wiggleMode === held);
  });
}

// GRAB-PART: Grab's Region (the brush) | Part (select a part: gizmo, Role, Delete) | Select (vertex selection)
function setGrabMode(mode) {
  uiState.grabMode = mode === "part" ? "part" : mode === "select" ? "select" : "region";
  document.querySelectorAll(".grab-mode-btn").forEach((b) => {
    const active = b.dataset.grabMode === uiState.grabMode;
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", String(active));
  });
  pushBrushOptionsToViewer();
  if (uiState.grabMode === "select" && typeof vsPushOptionsToViewer === "function") vsPushOptionsToViewer();
  if (typeof gpSyncPivot === "function") gpSyncPivot();
  if (typeof vsSyncOpts === "function") vsSyncOpts();
  syncEditButtonsState();
}

function initGrabModeToggle() {
  uiState.grabMode = uiState.grabMode || "part";
  document.querySelectorAll(".grab-mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.grabMode === uiState.grabMode);
    btn.onclick = () => setGrabMode(btn.dataset.grabMode);
  });
}

function initWiggleModeToggle() {
  initGrabModeToggle();
  uiState.wiggleMode = uiState.wiggleMode || "paint";
  document.querySelectorAll(".wiggle-mode-btn").forEach((btn) => {
    btn.onclick = () => {
      uiState.wiggleMode = btn.dataset.wiggleMode || "paint";
      renderWiggleModeButtons();
      pushBrushOptionsToViewer();
      syncEditButtonsState();
    };
  });
  const onMods = (e) => {
    if (uiState.editTool !== "wiggle") return;
    const held = e.shiftKey ? "smooth" : e.ctrlKey || e.altKey ? "erase" : null;
    renderWiggleModeButtons(held);
  };
  window.addEventListener("keydown", onMods);
  window.addEventListener("keyup", onMods);
  window.addEventListener("blur", () => renderWiggleModeButtons());
  renderWiggleModeButtons();
}

let jointsReqSeq = 0;

async function enterJointsTool() {
  const reqId = ++jointsReqSeq;
  try {
    syncBrushMirrorForTool("joints");
    pushBrushOptionsToViewer();
    const variant = uiState.activeOutfit || "default";
    const candidate = uiState.rigPreviewId;
    const data = await ps.call("rig.joints", { variant, candidate: candidate || undefined });
    if (uiState.editTool !== "joints" || reqId !== jointsReqSeq || candidate !== uiState.rigPreviewId) return;
    if (LiteViewer && typeof LiteViewer.setJointsData === "function") {
      LiteViewer.setJointsData(data);
    }
    uiState.hoveredJoint = null;
    syncBrushMirrorForTool("joints");
    pushBrushOptionsToViewer();
    if (LiteViewer && typeof LiteViewer.setEditTool === "function") {
      LiteViewer.setEditTool("joints");
    }
    syncEditButtonsState();
  } catch (err) {
    if (uiState.editTool !== "joints" || reqId !== jointsReqSeq) return;
    toast(err.message, true);
    setActiveEditTool("orbit");
  }
}

function setActiveEditTool(tool) {
  const next = tool || "orbit";
  if (next !== uiState.editTool) LiteViewer.setMirrorAdjusting(false);
  if (next !== uiState.editTool && typeof closeToolMenus === "function") closeToolMenus(); // a tool's More ▾ closes with it
  if (next !== "orbit" && uiState.knifeOn) setKnifeActive(false); // ONE-EDIT-MODEL: drawn lines stay pending
  if (next !== "orbit" && next !== "stamp" && next !== "surface" && typeof psToolOff === "function") psToolOff(); // PAGE-API: a plugin's tool (its stamp / surface brush is its own)
  uiState.editTool = next;
  syncBrushMirrorForTool(next);
  syncStrengthSliderForTool(next);
  pushBrushOptionsToViewer();
  if (next === "joints") {
    LiteViewer.setEditTool("joints");
    syncAnimTransport();
    enterJointsTool();
    return;
  }
  if (LiteViewer && typeof LiteViewer.setEditTool === "function") {
    LiteViewer.setEditTool(next);
  }
  syncEditButtonsState();
}

// EDIT-BAR / OPTIONS ROW: the active tool's name (left of the options row) and the key / gesture hint
// at its right end. Hints name keys and gestures only; with no tool the row says how to move the view.
const TOOL_NAMES = {
  paint: "Paint",
  eyedropper: "Paint",
  erase: "Erase",
  transparent: "See-through",
  sculpt_smooth: "Smooth",
  sculpt_grab: "Grab",
  knife: "Cut",
  detail: "Density",
  wiggle: "Jiggle",
  joints: "Joints",
  weights: "Weights",
};
const ORBIT_HINT = "Drag to turn · Right-drag to pan · Wheel to zoom";

function touchupToolName(tool, knifeOn) {
  if (knifeOn && tool === "orbit") return TOOL_NAMES.knife;
  if (tool === "bucket") return uiState.fillClear ? TOOL_NAMES.transparent : TOOL_NAMES.paint;
  if (tool === "sculpt_grab" && uiState.grabMode === "part") return "Parts";
  if (tool === "stamp") return LiteViewer?.getStampLayerInfo?.(LiteViewer.activeStampLayer?.())?.label || ""; // a page-API stamp brush
  if (tool === "surface") return LiteViewer?.getSurfaceBrushInfo?.(LiteViewer.activeSurfaceBrush?.())?.label || ""; // a page-API surface brush
  return TOOL_NAMES[tool] || "";
}

function touchupHint(tool, knifeOn) {
  if (knifeOn && tool === "orbit") {
    const selInfo = LiteViewer?.getSelectedKnifeInfo?.() || null;
    const selIsCsg = !!(selInfo && selInfo.data && (selInfo.data.kind === "box" || selInfo.data.kind === "cylinder"));
    const sel = uiState.knifeSel >= 0 || !!selInfo || !!LiteViewer?.hasKnifeCutSelection?.();
    if (sel) {
      return selIsCsg
        ? "Drag handles to resize · Drag body to move · Del deletes"
        : "Drag corner or edge · Del deletes · Esc deselects";
    }
    const shape = typeof knifeShapeValue === "function" ? knifeShapeValue() : "plane";
    if (shape === "box") return "Drag on mesh to place world-aligned box · Depth sets thickness";
    if (shape === "cylinder") return "Drag center to radius on mesh · Depth sets length";
    return "Drag to cut · Ctrl+drag starts off the mesh";
  }
  const isLine = !!uiState.lineMode && (tool === "paint" || tool === "transparent");
  switch (tool) {
    case "orbit":
      return (typeof PropsUI !== "undefined" && typeof PropsUI.scaleRefHint === "function" && PropsUI.scaleRefHint()) ||
        (typeof tshHint === "function" ? tshHint(ORBIT_HINT) : ORBIT_HINT);
    case "paint":
      return isLine ? "[ ] width · Alt+click picks" : "[ ] size · Alt+click picks";
    case "eyedropper":
      return "Click the model to pick";
    case "transparent":
      return isLine ? "[ ] width · E brings texels back" : "[ ] size · E brings texels back";
    case "bucket": {
      if (uiState.fillMode === "hidden") return "Ctrl+click whole area · Shift+click one patch · Alt+click picks";
      const triAlone = !!uiState.fillTri && uiState.fillColor === false;
      return (triAlone ? "Click or drag fills triangles · R toggles Tri" : "R toggles Tri") + (uiState.fillClear ? " · E brings texels back" : " · Alt+click picks");
    }
    case "erase": {
      const nTex = (typeof stepNo === "function" && stepNo("texture", 3)) || 3;
      return LiteViewer?.hasProjectionBase?.() ? "[ ] size" : `Needs a re-bake (${nTex} Texture › Generate)`;
    }
    case "sculpt_smooth":
      return "[ ] size · Shift+[ ] strength";
    case "sculpt_grab": {
      if (uiState.grabMode === "select") return "Drag · Shift+ · Alt−";
      if (uiState.grabMode !== "part") return "[ ] size · Shift+[ ] strength";
      const rem = (LiteViewer?.getPartToolState?.()?.parts || []).filter((p) => !p.removed).length;
      return rem >= 2 ? "Del deletes · Esc deselects" : "Esc deselects";
    }
    case "detail":
      return "Shift flips · Ctrl erases · [ ] size";
    case "wiggle":
      return "Ctrl removes · Shift smooths · [ ] size";
    case "joints":
      return "Drag a joint · Drag empty space to turn";
    case "weights":
      return typeof weightsHint === "function" ? weightsHint() : "";
    case "stamp":
      return "Ctrl erases · [ ] size"; // a page-API stamp brush
    case "surface":
      return "[ ] size"; // a page-API surface brush (its rail tool usually names its keys)
    default:
      return "[ ] size · Shift+[ ] strength";
  }
}

const PENDING_LABELS = {
  rig: { label: "Rig preview", tool: "joints" },
  extensions: { label: "Plugin edits", tool: "orbit" },
  pictures: { label: "Pictures", psJump: () => openPicture(picPendingKeys()[0]) },
  paint: { label: "Paint", tool: "paint" },
  sculpt: { label: "Sculpt / Grab", tool: "sculpt_grab" },
  detail: { label: "Density (Shape)", tool: "detail", target: "mesh" },
  "detail:mesh": { label: "Density (Shape)", tool: "detail", target: "mesh" },
  texel: { label: "Density (Texture)", tool: "detail", target: "texture" },
  "detail:texture": { label: "Density (Texture)", tool: "detail", target: "texture" },
  wiggle: { label: "Jiggle", tool: "wiggle" },
  joints: { label: "Joints", tool: "joints" },
  weights: { label: "Weights", tool: "weights" },
  knife: { label: "Cut lines", tool: "knife" },
  "app:knife": { label: "Cut lines", tool: "knife" },
  remove: { label: "Deleted parts", tool: "part" },
  pivot: { label: "Part pivots", tool: "part" },
  "app:pivot": { label: "Part pivots", tool: "part" },
  shading: { label: "Tune", tool: "shading" },
};

// Open a side card (unfolded) and bring it into view; optionally open a drawer in it.
function openSideCard(cardId, drawerId = null) {
  const card = $(cardId);
  if (!card) return;
  if (card.classList.contains("is-collapsed") && typeof setStageCardCollapsed === "function") {
    setStageCardCollapsed(card, false);
    uiState.userToggledCards?.add?.(card.id);
  }
  if (drawerId && $(drawerId)) $(drawerId).open = true;
  ($(drawerId) || card).scrollIntoView?.({ block: "nearest" });
}

function jumpToPendingTool(info) {
  const pop = $("edit-pending-pop");
  if (pop) pop.hidden = true;
  $("edit-pending")?.setAttribute("aria-expanded", "false");
  if (!info) return;
  if (info.psJump) return info.psJump(); // PAGE-API: a plugin's pending edit opens its tool or card
  if (info.tool === "shading") return openSideCard("card-colors");
  if (info.tool === "knife") {
    if (!uiState.knifeOn && typeof setKnifeActive === "function") setKnifeActive(true);
    return;
  }
  if (info.tool === "part") {
    if (typeof setGrabMode === "function") setGrabMode("part");
    setActiveEditTool("sculpt_grab");
    return;
  }
  if (info.tool === "detail" && info.target && typeof setDetailTargetUi === "function") {
    setDetailTargetUi(info.target);
  }
  setActiveEditTool(info.tool);
}

// EDIT-BAR: "No changes", or how many pending steps (touch-ups, Size & Shading, the palette) Apply would keep ("3 changes").
function renderEditPending(dirty) {
  const el = $("edit-pending");
  if (!el) return;
  const c = typeof LiteViewer?.getUnsavedEditCount === "function" ? LiteViewer.getUnsavedEditCount() : null;
  const palN = typeof tshCount === "function" ? tshCount() : 0;
  const queued = ps.pending.keys("3d");
  const other = Math.max(0, ps.extensions.pending() - Number(queued.includes("mesh-edits")));
  const has = !!(c ? c.dirty : dirty) || palN > 0 || other > 0;
  let text = "No changes";
  if (has) {
    const n = (c ? c.count : 0) + palN + other;
    text = n ? `${n}${c && c.more ? "+" : ""} change${n === 1 && !(c && c.more) ? "" : "s"}` : "Changes";
  }
  el.textContent = text;
  el.classList.toggle("has", has);
  el.title = has ? "Click to see what is pending" : "";

  const pop = $("edit-pending-pop");
  if (!pop) return;
  if (!has) {
    pop.hidden = true;
    el.setAttribute("aria-expanded", "false");
    pop.innerHTML = "";
    return;
  }
  const byKey = { ...((c && c.byKey) || {}) };
  if (typeof tshPending === "function" && tshPending()) byKey.shading = 1;
  if (queued.includes("rig")) byKey.rig = 1;
  if (queued.includes("weight-fix-resolution")) byKey.weights = (byKey.weights || 0) + 1;
  byKey.pictures = picPendingKeys().length;
  const extensions = other - byKey.pictures - Number(queued.includes("rig")) - Number(queued.includes("weight-fix-resolution"));
  if (extensions > 0) byKey.extensions = extensions;
  const entries = Object.entries(byKey).filter(([, n]) => n > 0);
  pop.innerHTML = "";
  const head = document.createElement("div");
  head.className = "edit-pending-head";
  head.textContent = "Pending until Apply";
  pop.appendChild(head);
  entries.forEach(([k, n]) => {
    const meta = PENDING_LABELS[k] || (typeof psPendingMeta === "function" && psPendingMeta(k)) || { label: k, tool: "orbit" };
    const row = document.createElement("button");
    row.type = "button";
    row.className = "edit-pending-row";
    row.title = `Open ${meta.label}`;
    const lb = document.createElement("span");
    lb.textContent = meta.label;
    const cnt = document.createElement("span");
    cnt.className = "mono-dim";
    cnt.textContent = `${n}`;
    row.append(lb, cnt);
    row.onclick = () => jumpToPendingTool(meta);
    pop.appendChild(row);
  });
}

(function bindEditPendingPopover() {
  const init = () => {
    const el = $("edit-pending");
    const pop = $("edit-pending-pop");
    if (!el || !pop || el.dataset.popBound) return;
    el.dataset.popBound = "1";
    const toggle = (e) => {
      if (!el.classList.contains("has")) return;
      e.stopPropagation();
      const next = pop.hidden;
      pop.hidden = !next;
      el.setAttribute("aria-expanded", next ? "true" : "false");
    };
    el.addEventListener("click", toggle);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        toggle(e);
      }
    });
    document.addEventListener("pointerdown", (e) => {
      if (pop.hidden) return;
      if (e.target instanceof Node && (pop.contains(e.target) || el.contains(e.target))) return;
      pop.hidden = true;
      el.setAttribute("aria-expanded", "false");
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !pop.hidden) {
        pop.hidden = true;
        el.setAttribute("aria-expanded", "false");
      }
    });
  };
  if (document.readyState === "loading") window.addEventListener("DOMContentLoaded", init);
  else init();
})();

function syncTouchupKnife() {
  const knifeTool = $("btn-touchup-knife");
  if (knifeTool) {
    const hasHp = outfitFacts().hasHp;
    const isSolid = typeof activeKnifeApplied !== "function" || activeKnifeApplied() >= 0;
    const canKnife = hasHp && isSolid;
    const nMesh = (typeof stepNo === "function" && stepNo("mesh", 2)) || 2;
    knifeTool.disabled = !canKnife || !!uiState.busy;
    knifeTool.title = canKnife
      ? "Cut (K)"
      : hasHp
        ? "Cut (K) needs a solid mesh (Make Solid)"
        : `Cut (K) needs a generated mesh (step ${nMesh})`;
  }
}

function syncEditButtonsState(stateFromViewer = null) {
  if (!uiState.busy) publishEditorPendingEdits().catch(err => toast(err.message, true));
  const st = stateFromViewer || {
    tool: uiState.editTool,
    canUndo: typeof LiteViewer?.canUndo === "function" ? LiteViewer.canUndo() : false,
    canRedo: typeof LiteViewer?.canRedo === "function" ? LiteViewer.canRedo() : false,
    dirty: typeof LiteViewer?.hasUnsavedEdits === "function" ? LiteViewer.hasUnsavedEdits() : false,
    dirtyJoints: typeof LiteViewer?.hasDirtyJoints === "function" ? LiteViewer.hasDirtyJoints() : false,
  };
  const tool = st.tool || uiState.editTool || "orbit";
  uiState.editTool = tool;

  const knifeOn = !!uiState.knifeOn;
  const activeExtTool = ps.tools.active();
  document.querySelectorAll(".touchup-tool[data-tool]").forEach((btn) => {
    const t = btn.dataset.tool || "";
    btn.classList.toggle("active", t === "knife" ? knifeOn : t.startsWith("ps:") ? activeExtTool === t.slice(3) : t === tool);
  });
  if (typeof syncDirectToolOptions === "function") syncDirectToolOptions();
  syncTouchupKnife();
  const jointsTool = document.querySelector('.touchup-tool[data-tool="joints"]');
  if (jointsTool) {
    const baseRigLocked = typeof isBaseRigSelected === "function" && isBaseRigSelected();
    jointsTool.disabled = baseRigLocked || !!uiState.busy;
    jointsTool.title = baseRigLocked ? "Edit joints on Default Outfit" : "Joints (J)";
  }
  const grabTool = document.querySelector('.touchup-tool[data-tool="sculpt_grab"]');
  if (grabTool) {
    grabTool.title =
      uiState.grabMode === "part"
        ? "Parts (M)"
        : uiState.grabMode === "select"
          ? "Select (Q)"
          : "Grab / Parts (M)";
  }
  if ($("knife-panel")) $("knife-panel").hidden = !knifeOn;
  if ($("touchup-joints-opts")) $("touchup-joints-opts").hidden = tool !== "joints";
  if (tool !== "joints" && $("joint-cursor-label")) $("joint-cursor-label").hidden = true;

  const isToolActive = tool !== "orbit";
  const isPaint = tool === "paint" || tool === "bucket" || tool === "eyedropper";
  const isBucket = tool === "bucket";
  const isClear = tool === "transparent"; // PAINT-ALPHA
  const isWiggle = tool === "wiggle";
  const isDetail = tool === "detail"; // DETAIL-BRUSH
  const isStamp = tool === "stamp" || tool === "surface"; // a page-API stamp / surface brush: size only
  const isJoints = tool === "joints";
  syncAnimTransport();
  if ($("touchup-wiggle-opts")) $("touchup-wiggle-opts").hidden = !isWiggle;
  const isSelectMode = tool === "sculpt_grab" && uiState.grabMode === "select";
  const isPieceMove = tool === "sculpt_grab" && (uiState.grabMode === "part" || isSelectMode); // GRAB-PART / SELECT
  if ($("touchup-grab-opts")) $("touchup-grab-opts").hidden = tool !== "sculpt_grab";
  if ($("grab-select-sep")) $("grab-select-sep").hidden = !isSelectMode;
  if ($("grab-select-opts")) $("grab-select-opts").hidden = !isSelectMode;
  if ($("btn-paint-wiggle")) $("btn-paint-wiggle").classList.toggle("active", isWiggle);
  $("touchup-paint-opts").hidden = !(isPaint || isClear);
  $("touchup-paint-opts").classList.toggle("is-clear", isClear); // PAINT-ALPHA: no color for See-through
  if (!(isPaint || isClear)) openBrushColorPop(false);
  renderPaintLayerCount();
  $("touchup-shared-opts").hidden = !isToolActive || isPieceMove; // GRAB-PART: no brush in Part mode
  const isLine = !!uiState.lineMode && (tool === "paint" || tool === "transparent"); // PIXEL-LINE
  $("touchup-brush-sliders").hidden = isJoints || tool === "eyedropper" || isPieceMove;
  $("touchup-line-wrap").hidden = !isLine; // PIXEL-LINE: width in texels replaces size / strength / softness
  const triAlone = isBucket && !!uiState.fillTri && uiState.fillColor === false && uiState.fillMode !== "hidden"; // PIXEL-TRI
  $("touchup-str-wrap").hidden = isLine || triAlone || isStamp; // Tri alone: a hard flat fill, no strength / tolerance
  $("touchup-size-wrap").hidden = isBucket || isLine;
  $("touchup-soft-wrap").hidden = isBucket || isDetail || isLine || isStamp; // DETAIL-BRUSH: fixed smooth falloff
  $("touchup-tol-wrap").hidden = !isBucket || triAlone;

  if (typeof st.wiggleVerts === "number") {
    uiState.wiggleActiveVerts = st.wiggleVerts;
  }

  // Options row: the tool's name at the left, its keys and gestures at the right end
  const panel = $("touchup-panel");
  if (panel) panel.classList.toggle("has-tool", isToolActive || knifeOn || !!activeExtTool);
  const nameEl = $("touchup-tool-name");
  if (nameEl) nameEl.textContent = activeExtensionToolLabel() || touchupToolName(tool, knifeOn);
  const hintEl = $("touchup-hint");
  hintEl.textContent = extensionToolHints.get(ps.tools.active()) || touchupHint(tool, knifeOn);

  // ONE-EDIT-MODEL: edit bar: one Undo / Redo for every tool + Palette (and the last Apply), the pending count,
  // Discard and Apply. A new edit after undoing an Apply makes that Apply final (no Redo over it).
  const ah = uiState.applyHistory || {};
  const palDirty = typeof tshCount === "function" && tshCount() > 0;
  const shadeUndoOk = typeof tshCanUndo === "function" && tshCanUndo();
  const shadeRedoOk = typeof tshCanRedo === "function" && tshCanRedo();
  const anyDirty = !!st.dirty || palDirty || ps.extensions.pending() > 0;
  const anyUndo = !!st.canUndo || shadeUndoOk;
  const anyRedo = !!st.canRedo || shadeRedoOk;
  if (anyDirty && ah.can_redo) dropLastApply(); // TEXTURE-VIEWS: an added view isn't an edit (it survives Undo of an Apply)
  const hasMesh = hasEditableMesh();
  if ($("edit-bar")) $("edit-bar").classList.toggle("no-mesh", !hasMesh);
  ["hud-wire", "hud-texture", "hud-wiggle", "hud-ps1", "hud-ortho"].forEach((id) => {
    if ($(id)) $(id).disabled = !hasMesh;
  });
  syncBrushMirrorForTool();
  document.querySelectorAll(".view-menu").forEach((menu) => {
    menu.querySelector("summary").setAttribute("aria-disabled", String(!hasMesh));
    if (!hasMesh) menu.open = false;
  });
  $("view-navigation").hidden = !hasMesh;
  viewControls.sync();

  const undoIsApply = !anyUndo && !!ah.can_undo;
  const redoIsApply = !anyRedo && !!ah.can_redo;
  $("btn-edit-undo").disabled = !!uiState.busy || !(anyUndo || ah.can_undo);
  $("btn-edit-redo").disabled = !!uiState.busy || !(anyRedo || ah.can_redo);
  $("btn-edit-undo").classList.toggle("is-apply-step", undoIsApply);
  $("btn-edit-redo").classList.toggle("is-apply-step", redoIsApply);
  $("btn-edit-undo").title = undoIsApply ? `Undo ${lastStepName(false)} · Ctrl+Z` : "Ctrl+Z";
  $("btn-edit-redo").title = redoIsApply ? `Redo ${lastStepName(true)} · Ctrl+Y` : "Ctrl+Y";
  $("btn-edit-reset").disabled = !!uiState.busy || !anyDirty;
  const saveBtn = $("btn-save-edits");
  const diffSwapPending = typeof tshNeedsDiffusionSwap === "function" && tshNeedsDiffusionSwap();
  const diffPreviewReady = diffSwapPending && typeof tshDiffPreviewMatches === "function" && tshDiffPreviewMatches();
  saveBtn.textContent = "Apply";
  saveBtn.disabled = uiState.busy || !anyDirty;
  saveBtn.classList.toggle("dirty", anyDirty);
  saveBtn.title = diffSwapPending
    ? (diffPreviewReady ? "Apply commits the previewed palette swap" : "Apply runs diffusion palette swap")
    : "";
  renderEditPending(anyDirty);
  if (typeof tshSyncCompare === "function") tshSyncCompare();
  hiddenFillSyncUi(tool); // HIDDEN-FILL
  detailSyncUi(tool); // DETAIL-BRUSH
  brushFillSyncUi(tool); // BRUSH-FILL
  weightSyncUi(tool); // WEIGHT-PAINT
  if (typeof gpSyncOpts === "function") gpSyncOpts(); // GRAB-PART
  if (typeof vsSyncOpts === "function") vsSyncOpts(); // VERTEX-SELECT
  if (typeof gpSyncPivot === "function" && typeof partsUi !== "undefined") gpSyncPivot();
  if (typeof psSyncTools === "function") psSyncTools(); // PAGE-API: plugin tools on the rail and their options
  if (typeof picSyncEditBar === "function") picSyncEditBar(); // PICTURE-EDIT
}

// ==== ONE-EDIT-MODEL: one Apply for every pending 3D edit, in a safe order ====
//   1 weight fixes  2 paint / sculpt / jiggle  3 joints (re-rig)  4 pivots  5 density strokes saved
//   6 one rebuild (cut lines and cut edits, or Shape density) + its re-bake, or a re-bake for new bake
//   settings  7 texture density  8 Size & Shading (the palette first of all)  9 areas' and plugins' pending edits (`extra`, ps.pending)
// The engine copies the outfit first (/edits/apply/begin) and after (/end), so Undo right after an
// Apply puts it back as one step and Redo puts it forward again.
// A step that fails before the rebuild puts the outfit back and keeps every edit pending (the view is
// not reloaded). Once the mesh is rebuilt it is kept: a failed re-bake (REBUILD-REBAKE-FAIL) loads the
// rebuilt mesh and offers Re-Bake.
let excludedEditKeys = [];
function save3dEdits({ applies = [] } = {}) {
  return guardInFlight("applyEdits", async () => {
    excludedEditKeys = applies;
    try {
      return await applyEditsRun();
    } finally {
      excludedEditKeys = [];
    }
  });
}

let _skipTexCfgInEditorEdits = false;

function editorEditPayload(oid) {
  const maxFaces = parseInt($("faces-slider").value || "3000", 10);
  const f = LiteViewer.getDirtyFlags();
  const tp = _skipTexCfgInEditorEdits ? { tex_cfg: null } : tshPayload();
  const p = { detail: !!f.dirtyDetail, texel: !!f.dirtyTexel, knife: knifePending() };
  const ed = f.dirty ? LiteViewer.exportEdits() : {};
  p.weights = !!(ed.dirtyWeights && ed.weights);
  p.surface = !!(ed.dirtyTexture || ed.dirtyGeometry || ed.dirtyWiggle || ed.removedBase64); // GRAB-PART: deleted parts
  p.joints = !!f.dirtyJoints;
  p.pivots = typeof partsPendingPivots === "function" ? partsPendingPivots() : [];
  // captured before anything is sent: the final reload replaces the model
  const jointPositions = p.joints ? LiteViewer.getJointPositions?.() || null : null;
  const meshStamps = p.detail ? LiteViewer.getDetailStamps?.("mesh") || [] : null;
  const texStamps = p.texel ? LiteViewer.getDetailStamps?.("texture") || [] : null;
  const cuts = p.knife ? knifeApplyPayload() : null;
  const w = ed.weights;
  return {
    variant: oid,
    weights: p.weights ? { vertex_count: w.vertexCount, bones: w.bones, vidx_b64: w.vidxB64, joints_b64: w.jointsB64, weights_b64: w.weightsB64 } : undefined,
    surface: p.surface ? {
      texture_png_b64: ed.textureDataUrl ? ed.textureDataUrl.replace(/^data:[^;]+;base64,/, "") : undefined,
      positions_b64: ed.positionsBase64 || undefined, wiggle_b64: ed.wiggleBase64 || undefined, removed_b64: ed.removedBase64 || undefined,
    } : undefined,
    joints: p.joints ? { joint_positions: jointPositions } : undefined,
    pivots: p.pivots.length ? p.pivots : undefined,
    detail: meshStamps ?? undefined, texel: texStamps ?? undefined, cuts: cuts ?? undefined, max_faces: maxFaces,
    tex_cfg: tp.tex_cfg ?? undefined,
  };
}

let registeringEditorEdit = null;
let droppingEditorEdit = null;
function publishEditorPendingEdits() {
  const localDirty = LiteViewer.getDirtyFlags().keys.some(key => !key.startsWith("app:pending:")) || !!tshCount();
  const key = "mesh-edits";
  if (!localDirty) {
    if (ps.pending.keys("3d").includes(key) && !droppingEditorEdit) {
      droppingEditorEdit = ps.pending.drop([key]).catch(err => toast(err.message, true))
        .finally(() => { droppingEditorEdit = null; publishEditorPendingEdits(); });
    }
    return droppingEditorEdit || Promise.resolve();
  }
  if (droppingEditorEdit) return droppingEditorEdit.then(publishEditorPendingEdits);
  if (ps.pending.keys("3d").includes(key)) return Promise.resolve();
  if (!registeringEditorEdit) {
    const variant = uiState.activeOutfit;
    registeringEditorEdit = ps.pending.add({
      key, label: "Apply", screen: "3d", item: variant, value: true, previous: null,
      action: "character.editor_edits",
      args: () => editorEditPayload(variant),
      show(value) {
        if (!value && !droppingEditorEdit && (LiteViewer.hasUnsavedEdits() || tshCount())) discardEdits();
      },
    }).finally(() => { registeringEditorEdit = null; });
  }
  return registeringEditorEdit;
}

function deselectToolsAfterApply() {
  if (uiState.knifeOn && typeof setKnifeActive === "function") setKnifeActive(false);
  LiteViewer?.clearKnifeCutSelection?.();
  if (uiState.editTool && uiState.editTool !== "orbit" && typeof setActiveEditTool === "function") {
    setActiveEditTool("orbit");
  }
  if (typeof psToolOff === "function") psToolOff();
  if (typeof tshSelect === "function" && typeof tsh !== "undefined" && tsh.sel) tshSelect(null);
}

async function applyEditsRun() {
  const f = LiteViewer.getDirtyFlags();
  const tp = typeof tshPayload === "function" ? tshPayload() : { tex_cfg: null };
  const hasPal = !!tp.tex_cfg;
  const plugin = ps.extensions.pending();
  if (!f.dirty && !hasPal && !plugin) {
    toast("No changes to apply.");
    return true;
  }
  const oid = uiState.activeOutfit || "default";
  const maxFaces = parseInt($("faces-slider").value || "3000", 10);
  const p = {
    detail: !!f.dirtyDetail,
    texel: !!f.dirtyTexel,
    knife: typeof knifePending === "function" && knifePending(),
    shading: !!tp.tex_cfg,
  };
  const count = ((LiteViewer.getUnsavedEditCount?.() || {}).count || 0) + (typeof tshCount === "function" ? tshCount() : 0);
  const rebuild = p.knife || p.detail;
  // Nothing is lost silently: a rebuild says what it redoes and drops, and asks first
  if (rebuild) {
    if (!(await confirmRebuildStalesFaces(maxFaces))) return false; // POLISH-B (B26)
    const loss = meshReplaceLosses(getActiveOutfitObj(), { fresh: false }); // SAFE-OPS-UI (C2 / H3)
    if (loss.lost.length) {
      const pick = await askChoice({
        title: "Rebuild the mesh?",
        message: [`Applying ${p.knife ? "cuts" : "density"} rebuilds the low-poly mesh. Lost: ${loss.lost.join("; ")}.`, ...loss.notes],
        choices: [CHOICE_CANCEL, { id: "go", label: "Apply Anyway", danger: true, primary: true }],
      });
      if (!pick) return false;
    }
  }
  if (p.texel && !(await confirmTexelDensityResample())) return false; // TEXEL-DENSITY

  // Close the Knife side-view immediately on Apply so the split pane doesn't linger during rebuild.
  if (uiState.knifeOn && typeof setKnifeActive === "function") setKnifeActive(false);
  LiteViewer?.clearKnifeCutSelection?.();

  const needsDiffSwap = hasPal && typeof tshNeedsDiffusionSwap === "function" && tshNeedsDiffusionSwap();
  const changes = count ? count + (count === 1 ? " change" : " changes") : "changes";

  if (needsDiffSwap) {
    const queuedKeys = ps.pending.keys("3d");
    const hasOtherLocal = !!f.dirty;
    const hasOtherPlugin = Math.max(0, plugin - Number(queuedKeys.includes("mesh-edits"))) > 0;
    let appliedOther = false;
    let partial = null;
    return await withSuppressedStateSnapshot(async () => {
      try {
        if (hasOtherLocal || hasOtherPlugin) {
          setBusy(true, "Applying changes…");
          _skipTexCfgInEditorEdits = true;
          try {
            if (hasOtherLocal) {
              await publishEditorPendingEdits();
            } else if (ps.pending.keys("3d").includes("mesh-edits")) {
              await ps.pending.drop(["mesh-edits"]);
            }
            partial = await ps.extensions.apply(["rig.accept", "rig.weights.resolve", "character.editor_edits"]);
          } finally {
            _skipTexCfgInEditorEdits = false;
          }
          if (partial?.interrupted) return false;
          appliedOther = true;
          if (f.dirtyGeometry) SAFE_OPS_SCULPTED.add(oid);
          if (typeof knifeForgetPending === "function") knifeForgetPending();
          if (p.knife && uiState.knifeOn && typeof setKnifeActive === "function") setKnifeActive(false);
          if (typeof partsHistClear === "function") partsHistClear();
          LiteViewer.resetEdits?.(false);
          if (partial?.partial) {
            await applySessionSnapshot(null, true);
            notifyPartialMeshEdit(partial);
            return true;
          }
        }
        const hasCachedPreview = typeof tshDiffPreviewMatches === "function" && tshDiffPreviewMatches();
        setBusy(
          true,
          "Swapping palette…",
          hasCachedPreview ? "generic" : "paint"
        );
        const out = await runEditorJob(uiState.busyLabel, "texture.palette_swap", {
          variant: oid,
          palette: tp.tex_cfg.palette_swap,
          tex_cfg: tp.tex_cfg,
          bake_cfg: typeof readBakeCfg === "function" ? readBakeCfg() : undefined,
        });
        if (out?.interrupted) {
          if (appliedOther) await applySessionSnapshot(null, true);
          notifyStopped();
          return false;
        }
        if (typeof tshCommitted === "function") tshCommitted();
        if (ps.pending.keys("3d").includes("mesh-edits")) {
          await ps.pending.drop(["mesh-edits"]);
        }
        await applySessionSnapshot(null, true);
        deselectToolsAfterApply();
        toast(out?.method === "diffusion" && !appliedOther ? "Palette swapped." : "Applied " + changes + ".");
        return true;
      } catch (err) {
        if (appliedOther) await applySessionSnapshot(null, true).catch(() => {});
        if (typeof isAbortError === "function" && isAbortError(err)) {
          notifyStopped();
        } else {
          toast(`${err.message} Your edits are still pending.`, true);
        }
        return false;
      } finally {
        _skipTexCfgInEditorEdits = false;
        setBusy(false);
        syncEditButtonsState();
      }
    });
  }

  setBusy(true, "Applying changes…");
  return await withSuppressedStateSnapshot(async () => {
    try {
      await publishEditorPendingEdits();
      const partial = await ps.extensions.apply(["rig.accept", "rig.weights.resolve", "character.editor_edits"]);
      if (partial?.interrupted) return false;
      if (f.dirtyGeometry) SAFE_OPS_SCULPTED.add(oid);
      if (typeof knifeForgetPending === "function") knifeForgetPending();
      if (p.knife && uiState.knifeOn && typeof setKnifeActive === "function") setKnifeActive(false);
      if (typeof partsHistClear === "function") partsHistClear();
      if (p.shading && typeof tshCommitted === "function") tshCommitted();
      await applySessionSnapshot(null, true);
      if (partial?.partial) {
        notifyPartialMeshEdit(partial);
      } else {
        deselectToolsAfterApply();
        toast(p.knife && uiState.kind === "prop" ? "Cuts applied. Click Find Parts." : "Applied " + changes + ".");
      }
      return true;
    } catch (err) {
      toast(`${err.message} Your edits are still pending.`, true);
      return false;
    } finally {
      setBusy(false);
      syncEditButtonsState();
    }
  });
}

// Discard (edit bar): every pending edit (touch-ups, Tune) goes, as one step Undo brings back.
function discardEdits() {
  if (uiState.busy) return false;
  const a = !!LiteViewer?.resetEdits?.(true);
  const b = typeof tshDiscard === "function" && tshDiscard();
  const pending = ps.extensions.pending();
  if (pending) ps.extensions.discard().catch(err => toast(err.message, true));
  return a || b || pending > 0;
}

// Before something replaces the model: pending edits are dropped for good (drawn cut lines and
// pivots too, which a reload would otherwise leave behind).
async function discardPendingEdits() {
  LiteViewer?.resetEdits?.(false);
  if (typeof tshDrop === "function") tshDrop();
  if (typeof knifeForgetPending === "function") knifeForgetPending();
  if (typeof partsHistClear === "function" && typeof partsShowPending === "function" && partsUi && Object.keys(partsUi.pending || {}).length) {
    partsHistClear();
    partsShowPending();
  }
  if (ps.extensions.pending()) await ps.extensions.discard();
  syncEditButtonsState();
}

// The step Undo / Redo crosses: the last Apply, or a texture job (Texture, Refine, Re-Bake).
function lastStepName(redo, label = uiState.applyHistory?.[redo ? "redo_label" : "undo_label"] || "Apply") {
  return label === "Apply" ? "the last Apply" : label;
}

// Undo past the last Apply or texture job (one step), and Redo it again.
async function stepLastApply(redo) {
  const oid = uiState.activeOutfit || "default";
  const stepName = lastStepName(redo);
  setBusy(true, redo ? `Redoing ${stepName}…` : `Undoing ${stepName}…`);
  return await withSuppressedStateSnapshot(async () => {
    try {
      const result = await (redo ? ps.history.redo() : ps.history.undo());
      const st = await editorState();
      if (typeof knifeForgetPending === "function") knifeForgetPending();
      await applySessionSnapshot(st, true);
      const label = lastStepName(redo, (redo ? result.redone : result.undone).label);
      toast(redo ? `Redone: ${label}.` : `Undone: ${label}.`);
      return true;
    } catch (err) {
      toast(err.message, true);
      uiState.applyHistory = null;
      return false;
    } finally {
      setBusy(false);
      syncEditButtonsState();
    }
  });
}

// A new edit after undoing an Apply: that Apply is final (the engine forgets its copies).
function dropLastApply() {
  uiState.applyHistory = null;
}
// ==== /ONE-EDIT-MODEL ====
