/* Polysprite · Props & Vehicles mode (P1 static props + item icons).
 *
 * app.js keeps the shared flow; this file only adds what a prop project needs on top:
 * the Object identity (category, view), the optional Clean View wording of card 1, the
 * Mesh card's Front & Size controls, and the Export card's Icons row.
 * Visibility is CSS-driven: body.kind-prop hides `.char-only` and shows `.prop-only`
 * (app.js sets the class from state.kind in applySessionSnapshot, then calls PropsUI.apply).
 */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const isProp = () => uiState.kind === "prop";
  const fmtM = (v) => {
    const n = Number(v);
    if (!Number.isFinite(n)) return "—";
    return n >= 10 ? n.toFixed(1) : n >= 0.1 ? n.toFixed(2) : n.toFixed(3);
  };
  const DIM_LABEL = { length: "long", width: "wide", height: "high" };

  // Swap the wording of shared elements for props. The character wording is remembered each time
  // before it is replaced and only put back where this file changed it, so app.js stays in charge
  // of character text (e.g. "Generate Outfit T-Pose").
  function swapText(el, propText) {
    if (!el) return;
    if (isProp()) {
      if (el.textContent !== propText) el.dataset.charText = el.textContent;
      el.textContent = propText;
    } else if (el.dataset.charText !== undefined && el.textContent === propText) {
      el.textContent = el.dataset.charText;
    }
  }
  function swapAttr(el, attr, propValue) {
    if (!el) return;
    const key = `char${attr[0].toUpperCase()}${attr.slice(1)}`;
    const cur = el.getAttribute(attr) || "";
    if (isProp()) {
      if (cur !== propValue) el.dataset[key] = cur;
      el.setAttribute(attr, propValue);
    } else if (el.dataset[key] !== undefined && cur === propValue) {
      el.setAttribute(attr, el.dataset[key]);
    }
  }
  function remember(el, key, value) {
    if (el && el.dataset[key] === undefined) el.dataset[key] = value;
  }

  let lastState = null;
  let scaleRefHintFn = () => "";

  function propCfg() {
    return (lastState && lastState.prop) || uiState.prop || {};
  }

  function activeMetrics() {
    const o = typeof getActiveOutfitObj === "function" ? getActiveOutfitObj() : null;
    const m = o && o.align_metrics;
    return m && m.prop ? m : null;
  }

  function hasMesh() {
    const a = outfitFacts();
    return !!(a.hasHp || a.hasLp || a.hasFinal || a.hasRigged);
  }

  /* ---------- Identity (Object card) ---------- */
  function identityExtras() {
    if (!isProp()) return {};
    return {
      category: $("prop-category")?.value || "other",
      view: $("prop-view")?.value || "auto",
    };
  }

  function identitySame(f, c) {
    if (!isProp()) return true;
    return (f.category || "other") === (c.category || "other") && (f.view || "auto") === (c.view || "auto");
  }

  async function saveObjectFields() {
    try {
      // the whole form, so a category / view change doesn't wipe a name or tags not saved yet
      const st = await ps.call("prop.settings", { category: $("prop-category").value, view: $("prop-view").value });
      await applySessionSnapshot(st);
    } catch (err) {
      toast(err.message, true);
    }
  }

  /* ---------- Mesh card: Front & Size ---------- */
  function sizeInputsFromState(force = false) {
    const cfg = propCfg();
    const dimEl = $("prop-size-dim");
    const mEl = $("prop-size-m");
    if (!dimEl || !mEl) return;
    const editing = document.activeElement === mEl || document.activeElement === dimEl;
    if (editing && !force) return;
    if (!force && mEl.dataset.userSet === "1") return;
    if (cfg.size_dim) dimEl.value = cfg.size_dim;
    if (cfg.size_m) mEl.value = fmtM(cfg.size_m);
  }

  function renderSizePresets() {
    const sel = $("prop-size-preset");
    const presets = propCfg().size_presets || [];
    if (!sel || sel.dataset.filled === String(presets.length)) return;
    sel.innerHTML = '<option value="">Size preset…</option>';
    presets.forEach((p) => {
      const o = document.createElement("option");
      o.value = p.id;
      o.textContent = p.label;
      sel.appendChild(o);
    });
    sel.dataset.filled = String(presets.length);
  }

  function dimsText(m) {
    if (!m || !m.dims_m) return "";
    const d = m.dims_m;
    return `${fmtM(d.length)} × ${fmtM(d.width)} × ${fmtM(d.height)} m`;
  }

  function renderFrontSize() {
    const m = activeMetrics();
    const readout = $("prop-dims-readout");
    if (readout) {
      readout.textContent = m ? dimsText(m) : hasMesh() ? "Not aligned (re-import or apply a size)" : "No mesh yet";
      readout.title = m
        ? `Length × width × height · front +Z · turned ${((Number(m.yaw_deg) % 360) + 360) % 360 | 0}° from the shape model's pose (auto ${Math.round(Number(m.auto_yaw_deg || 0))}°)`
        : "";
    }
  }

  async function propAlign(body, label) {
    if (!hasMesh()) return toast("Build or import the 3D mesh first.", true);
    if (uiState.busy) return; // BUGBASH-F6: e.g. the size preset select fires while a job runs
    // BUGBASH-F15: moving the mesh drops its rigged copy (baked clips): say so first
    const o = getActiveOutfitObj();
    if (o && o.has_rigged_mesh) {
      const pick = await askChoice({
        title: "Move the rigged prop?",
        message: [
          "Turning, flipping or resizing moves the mesh, so its rigged copy (the baked clips) no longer fits and is removed.",
          "The clips are baked again from the parts afterwards; check them in Parts & Motion.",
        ],
        choices: [CHOICE_CANCEL, { id: "go", label: "Move Anyway", primary: true, danger: true }],
      });
      if (!pick) return;
    }
    if (!(await confirmMeshReplace("Front & Size"))) return; // BUGBASH-F5: the reload drops unsaved touch-ups
    setBusy(true, label);
    try {
      const mirrorBounds = LiteViewer.getMirrorResizeBounds();
      return await withSuppressedStateSnapshot(async () => {
        const st = await runEditorJob(label, "prop.align", { variant: uiState.activeOutfit, ...body });
        if (!st || st.interrupted) {
          if (st?.interrupted) notifyStopped();
          return null;
        }
        const snap = await editorState();
        await applyMirrorResizeSnapshot(snap, mirrorBounds);
        return st;
      });
    } catch (err) {
      if (isAbortError(err)) notifyStopped();
      else toast(err.message, true);
    } finally {
      setBusy(false);
    }
  }

  let sizeApplyTimer = null;
  let sizingInFlight = false;
  let lastSubmittedSizeKey = "";

  async function applySize({ fromAuto = false } = {}) {
    if (sizeApplyTimer) {
      clearTimeout(sizeApplyTimer);
      sizeApplyTimer = null;
    }
    if (sizingInFlight) return;
    if (fromAuto && (!hasMesh() || uiState.busy)) return;
    const dim = $("prop-size-dim").value || "length";
    const val = parseFloat($("prop-size-m").value || "0");
    if (!(val >= 0.001 && val <= 1000)) {
      if (!fromAuto) toast("Enter a size between 0.001 and 1000 m.", true);
      return;
    }
    const key = `${dim}:${fmtM(val)}`;
    const curM = activeMetrics();
    if (fromAuto && (key === lastSubmittedSizeKey || (curM && curM.dims_m && fmtM(curM.dims_m[dim]) === fmtM(val)))) {
      return;
    }
    sizingInFlight = true;
    lastSubmittedSizeKey = key;
    try {
      const st = await propAlign({ size_dim: dim, size_m: val }, "Sizing prop…");
      if (st) {
        delete $("prop-size-m").dataset.userSet;
        if (typeof LiteViewer !== "undefined" && typeof LiteViewer.resetCamera === "function") LiteViewer.resetCamera();
        toast(`Prop sized: ${fmtM(val)} m ${DIM_LABEL[dim]}.`);
      } else {
        lastSubmittedSizeKey = "";
        if (fromAuto) {
          delete $("prop-size-m").dataset.userSet;
          sizeInputsFromState(true);
        }
      }
    } finally {
      sizingInFlight = false;
    }
  }

  /* ---------- Export card: icons ---------- */
  async function renderIcons(st) {
    const grid = $("prop-icons-grid");
    if (!grid) return;
    const icons = (st && st.prop_icons) || [];
    grid.innerHTML = "";
    const stale = icons.some((i) => i.stale);
    grid.classList.toggle("stale", stale);
    const urls = await Promise.all(icons.map(icon => ps.assets.url(icon.url)));
    icons.forEach((ic, index) => {
      const a = document.createElement("a");
      a.href = "#";
      a.onclick = event => {
        event.preventDefault();
        ps.assets.download(ic.url).catch(err => toast(err.message, true));
      };
      a.download = "";
      a.title = `Download the ${ic.size}px icon`;
      const img = document.createElement("img");
      img.src = urls[index];
      img.alt = `${ic.size}px icon`;
      const shown = ic.size <= 32 ? ic.size * 2 : ic.size <= 64 ? ic.size : 64;
      img.width = shown;
      img.height = shown;
      const cap = document.createElement("span");
      cap.textContent = `${ic.size}`;
      a.append(img, cap);
      grid.appendChild(a);
    });
    // the Angle list shows the angle the icons were rendered from (unless the user is choosing one)
    const yawSel = $("prop-icon-yaw");
    const yaw = icons.length && icons[0].yaw != null ? Number(icons[0].yaw) : null;
    if (yawSel && yaw != null && document.activeElement !== yawSel) {
      const norm = (v) => ((Math.round(Number(v)) % 360) + 540) % 360 - 180; // -180..179
      const opt = [...yawSel.options].find((o) => norm(o.value) === norm(yaw));
      if (opt) yawSel.value = opt.value;
    }
    const badge = $("prop-icons-badge");
    if (badge) {
      badge.textContent = icons.length ? (stale ? "Out of date" : `${icons.length} sizes`) : "Not rendered";
      badge.className = icons.length && !stale ? "tag-badge" : "tag-badge muted";
      badge.title = stale ? "The mesh or texture changed since the icons were rendered: render again (export re-renders them)" : "";
    }
  }

  async function renderIconsNow() {
    if (!hasMesh()) return toast("Build the 3D mesh first (texture it for colored icons).", true);
    setBusy(true, "Rendering item icons…");
    try {
      await withSuppressedStateSnapshot(async () => {
        const st = await runEditorJob("Rendering item icons…", "prop.icons_render", {
          variant: uiState.activeOutfit,
          outline: $("prop-icon-outline").value || "outer",
          shading: $("prop-icon-shading").value || "soft",
          yaw: Number($("prop-icon-yaw")?.value ?? 45),
        });
        if (!st || st.interrupted) {
          if (st?.interrupted) notifyStopped();
          return;
        }
        await applySessionSnapshot(await editorState());
        toast(`Rendered ${st.icons.length} icons.`);
      });
    } catch (err) {
      if (isAbortError(err)) notifyStopped();
      else toast(err.message, true);
    } finally {
      setBusy(false);
    }
  }

  /* ---------- Buttons enabled state (syncEditorControls re-runs it after every busy toggle) ---------- */
  function syncButtons() {
    const ready = !uiState.busy && isProp() && hasMesh();
    ["btn-prop-turn-left", "btn-prop-turn-right", "btn-prop-flip", "btn-prop-icons"].forEach((id) => {
      if ($(id)) $(id).disabled = !ready;
    });
  }

  /* ---------- Wording of shared cards ---------- */
  function applyWording(st) {
    const prop = isProp();
    swapAttr($("btn-gen-tpose"), "title", "Generate a clean view of the object");
    swapAttr($("btn-upload-tpose"), "title", "Upload a PNG as the Clean View");
    swapAttr($("btn-clear-tpose"), "title", "Clear the Clean View so Generate 3D Mesh uses the Concept");
    swapAttr($("char-name"), "placeholder", "e.g. Toon Tank");
    swapAttr($("char-appearance"), "placeholder", "wooden treasure chest, iron bands, brass lock");
    swapAttr($("char-notes"), "placeholder", "Optional notes about the object…");
    swapAttr($("mode-tab-3d"), "title", "Optional clean view, 3D mesh, texture, parts and export");
    const src = $("mesh-source");
    if (src) {
      const auto = src.querySelector('option[value="auto"]');
      const tp = src.querySelector('option[value="tpose"]');
      swapText(auto, "Auto (Clean View if ready, else Concept)");
      swapText(tp, `Clean View (card ${(typeof stepNo === "function" && stepNo("tpose", 1)) || 1})`);
    }
    const psrc = $("paint-source");
    if (psrc) {
      const tp = psrc.querySelector('button[value="tpose"]');
      swapText(tp, "Clean View");
    }
    const animBind = document.querySelector('#anim-select option[value="bind"]');
    if (animBind) animBind.textContent = prop ? "Still" : "Bind Pose";
    if (prop) {
      const cats = propCfg().categories || {};
      const cat = cats[propCfg().category] || null;
      if (cat && $("prop-tri-hint")) $("prop-tri-hint").textContent = `${cat.label}: ${cat.tri_hint.replace(/^[^:]*:\s*/, "")}`;
    }
  }

  /* ---------- Main entry from applySessionSnapshot ---------- */
  function apply(st) {
    if (!st) return;
    if (st.prop || "has_banana_glb" in st || "has_human_glb" in st) {
      lastState = {
        ...(lastState || {}),
        ...(st.prop ? { prop: st.prop } : {}),
        ...("has_banana_glb" in st ? { has_banana_glb: !!st.has_banana_glb } : {}),
        ...("has_human_glb" in st ? { has_human_glb: !!st.has_human_glb } : {}),
      };
    }
    applyWording(st);
    if (isProp()) {
      const c = st.character || uiState.character || {};
      if ($("prop-category") && document.activeElement !== $("prop-category")) $("prop-category").value = c.category || "other";
      if ($("prop-view") && document.activeElement !== $("prop-view")) $("prop-view").value = c.view || "auto";
      renderSizePresets();
      sizeInputsFromState();
      renderFrontSize();
      if ("prop_icons" in st) renderIcons(st).catch(err => toast(err.message, true));
    }
    syncButtons();
  }

  function init() {
    $("prop-category")?.addEventListener("change", async () => {
      const cats = propCfg().categories || {};
      const cat = cats[$("prop-category").value];
      await saveObjectFields();
      // Before there's a mesh, the triangle budget follows the category
      if (cat && !hasMesh() && $("faces-slider")) {
        $("faces-slider").value = cat.tris;
        $("faces-slider").dispatchEvent(new Event("input"));
      }
      delete $("prop-size-m")?.dataset.userSet;
      sizeInputsFromState(true);
    });
    $("prop-view")?.addEventListener("change", () => {
      schedulePromptPreview();
      saveObjectFields();
    });
    $("btn-prop-turn-left")?.addEventListener("click", () => propAlign({ rotate_quarter: 1 }, "Turning prop…"));
    $("btn-prop-turn-right")?.addEventListener("click", () => propAlign({ rotate_quarter: 3 }, "Turning prop…"));
    $("btn-prop-flip")?.addEventListener("click", () => propAlign({ flip: true }, "Flipping prop…"));
    $("prop-size-m")?.addEventListener("input", () => {
      $("prop-size-m").dataset.userSet = "1";
      lastSubmittedSizeKey = "";
    });
    $("prop-size-m")?.addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      e.preventDefault();
      $("prop-size-m").blur();
      applySize({ fromAuto: true });
    });
    $("prop-size-m")?.addEventListener("change", () => {
      if (sizeApplyTimer) clearTimeout(sizeApplyTimer);
      sizeApplyTimer = setTimeout(() => applySize({ fromAuto: true }), 220);
    });
    $("prop-size-dim")?.addEventListener("change", () => {
      // Show the current size along the newly picked dimension
      const m = activeMetrics();
      if (m && m.dims_m) $("prop-size-m").value = fmtM(m.dims_m[$("prop-size-dim").value]);
      $("prop-size-m").dataset.userSet = "1";
    });
    $("prop-size-preset")?.addEventListener("change", () => {
      const p = (propCfg().size_presets || []).find((x) => x.id === $("prop-size-preset").value);
      if (!p) return;
      $("prop-size-dim").value = p.size_dim;
      $("prop-size-m").value = fmtM(p.size_m);
      $("prop-size-m").dataset.userSet = "1";
      $("prop-size-preset").value = "";
      if (hasMesh()) applySize();
    });
    $("btn-prop-icons")?.addEventListener("click", renderIconsNow);
    // Scale references (20 cm banana / 1.70 m human / 3D point-to-point ruler)
    const fmtDist = (m) => (m < 1 ? `${(m * 100).toFixed(1)} cm (${m.toFixed(3)} m)` : `${m.toFixed(2)} m (${Math.round(m * 100)} cm)`);
    const fmtDelta = (m) => (m < 1 ? `${(m * 100).toFixed(1)} cm` : `${m.toFixed(2)} m`);
    const formatScaleRefHint = (st) => {
      if (!st || !st.on) return "";
      const kind = st.kind || "banana";
      if (kind === "ruler") {
        const r = st.ruler;
        if (!r || !r.hasA) return "Ruler · Click start point on mesh or floor · Esc to hide";
        const tail = st.pinned ? "Click to measure again" : "Shift = axis lock · Click to pin";
        return `Ruler: ${fmtDist(r.dist)} · ΔH ${fmtDelta(r.dy)} · ${tail} · Esc to hide`;
      }
      const label = kind === "human" ? "Human for scale (1.70 m)" : "Banana for scale (20 cm)";
      return st.pinned
        ? `${label}, pinned · Click to move · Esc to hide`
        : `${label} · Move cursor to measure · Click to pin · Esc to hide`;
    };
    scaleRefHintFn = () => {
      if (typeof LiteViewer === "undefined" || typeof LiteViewer.getScaleBananaState !== "function") return "";
      return formatScaleRefHint(LiteViewer.getScaleBananaState());
    };
    const syncScaleRefUi = (st) => {
      const on = !!(st && st.on);
      const kind = (st && st.kind) || "banana";
      [
        ["btn-banana-scale", "banana"],
        ["btn-human-scale", "human"],
        ["btn-ruler-scale", "ruler"],
      ].forEach(([id, k]) => {
        const btn = $(id);
        if (!btn) return;
        const active = on && kind === k;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      });
      const hint = $("touchup-hint");
      if (hint && (!uiState.editTool || uiState.editTool === "orbit") && !uiState.knifeOn) {
        if (on) {
          hint.textContent = formatScaleRefHint(st);
        } else if (typeof syncEditButtonsState === "function") {
          syncEditButtonsState();
        }
      }
    };
    const toggleScaleRef = (kind) => {
      if (typeof LiteViewer === "undefined" || typeof LiteViewer.setScaleBanana !== "function") return;
      const cur = LiteViewer.getScaleBananaState ? LiteViewer.getScaleBananaState() : { on: false, kind: "banana" };
      if (cur.on && cur.kind === kind) {
        LiteViewer.setScaleBanana(false);
        return;
      }
      if (kind === "ruler") {
        LiteViewer.setScaleBanana(true, { kind: "ruler" });
        return;
      }
      const isHuman = kind === "human";
      const glbUrl = isHuman
        ? lastState && lastState.has_human_glb ? "/static/vendor/human.glb" : ""
        : lastState && lastState.has_banana_glb ? "/static/vendor/banana.glb" : "";
      LiteViewer.setScaleBanana(true, { kind, sizeM: isHuman ? 1.7 : 0.2, glbUrl });
    };
    if (typeof LiteViewer !== "undefined") {
      LiteViewer.onScaleBananaChanged = syncScaleRefUi;
    }
    $("btn-banana-scale")?.addEventListener("click", () => toggleScaleRef("banana"));
    $("btn-human-scale")?.addEventListener("click", () => toggleScaleRef("human"));
    $("btn-ruler-scale")?.addEventListener("click", () => toggleScaleRef("ruler"));
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || typeof LiteViewer === "undefined" || typeof LiteViewer.getScaleBananaState !== "function") return;
      if (LiteViewer.getScaleBananaState().on) {
        LiteViewer.setScaleBanana(false);
      }
    });
    // a new angle re-renders icons that are already there (a second or two on the CPU)
    $("prop-icon-yaw")?.addEventListener("change", () => {
      if ($("prop-icons-grid")?.children.length && !uiState.busy) renderIconsNow();
    });
  }

  window.PropsUI = { apply, identityExtras, identitySame, dimsText, syncButtons, scaleRefHint: () => scaleRefHintFn() };
  if (document.readyState === "loading") window.addEventListener("DOMContentLoaded", init);
  else init();
})();
