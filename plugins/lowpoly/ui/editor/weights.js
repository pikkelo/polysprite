/* ==== WEIGHT-PAINT ==== */
// Weights tool (H) in the touch-up bar's Rig group: bone picker (a little body map in a popover),
// brush modes, Set value, Lock / Flex / Smooth Bone, the influences under the cursor and the saved
// fixes of the outfit (outfit.weight_fixes: {count, status ok | stale | error}). The brush and its
// maths live in viewer.js WEIGHT-PAINT; Save Edits posts the changed rows to /mesh/weights/save,
// where they become per-vertex overrides that every re-rig re-applies.
const WP_GROUPS = [
  ["head", "Head"],
  ["armR", "Arm R"],
  ["body", "Body"],
  ["armL", "Arm L"],
  ["legR", "Leg R"],
  ["legL", "Leg L"],
  ["extra", "Extras"],
];

function weightInfo() {
  return (typeof LiteViewer?.getWeightInfo === "function" && LiteViewer.getWeightInfo()) || { ready: false };
}

// Keys and gestures for the options row's right end (touchup_dock.js touchupHint)
function weightsHint() {
  const info = weightInfo();
  if (!info.ready) return "Run Auto-Rig first";
  // WEIGHTS-POLISH: welded bodies: the highlighted same-colored piece inside the brush
  if (info.mode === "part") return "Click a piece · [ ] reach · Alt+click picks a bone";
  return "Alt+click picks a bone · Ctrl = Sub · Shift = Smooth";
}

function renderWeightModeButtons(held = null) {
  const shown = held || weightInfo().mode || "add";
  document.querySelectorAll(".wp-mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.wpMode === shown);
    btn.classList.toggle("held", !!held && btn.dataset.wpMode === held);
  });
}

function weightSideClass(b) {
  if (!b) return "";
  return b.group === "extra" ? "wp-side-x" : b.side === "L" ? "wp-side-l" : b.side === "R" ? "wp-side-r" : "wp-side-c";
}

function renderWeightBonePopover() {
  const pop = $("wp-bone-pop");
  if (!pop) return;
  const bones = LiteViewer?.getWeightBones?.() || [];
  const sel = weightInfo().sel;
  pop.innerHTML = "";
  const grid = document.createElement("div");
  grid.className = "wp-bone-grid";
  for (const [group, title] of WP_GROUPS) {
    const list = bones.filter((b) => b.group === group);
    if (!list.length) continue;
    const col = document.createElement("div");
    col.className = `wp-bone-col wp-col-${group}`;
    const h = document.createElement("div");
    h.className = "wp-bone-col-title";
    h.textContent = title;
    col.appendChild(h);
    for (const b of list) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `hud-btn wp-bone-chip ${weightSideClass(b)}`;
      chip.classList.toggle("active", b.idx === sel);
      chip.classList.toggle("locked", !!b.locked);
      chip.dataset.bone = String(b.idx);
      chip.title = `${b.label} (${b.name})${b.locked ? " · locked" : ""} · Shift+click locks / unlocks`;
      chip.textContent = group.startsWith("arm") || group.startsWith("leg") ? b.label.replace(/\.[LR]$/, "") : b.label;
      chip.onclick = (e) => {
        if (e.shiftKey) LiteViewer?.toggleWeightLock?.(b.idx);
        else {
          LiteViewer?.selectWeightBone?.(b.idx);
          openWeightBonePopover(false);
        }
        renderWeightBonePopover();
        syncEditButtonsState();
      };
      col.appendChild(chip);
    }
    grid.appendChild(col);
  }
  pop.appendChild(grid);
  const foot = document.createElement("div");
  foot.className = "wp-bone-foot mono-dim";
  foot.textContent = "Character's right is on the left (front view) · Shift+click locks a bone";
  pop.appendChild(foot);
}

function openWeightBonePopover(open) {
  const pop = $("wp-bone-pop");
  const btn = $("wp-bone-btn");
  if (!pop || !btn) return;
  if (!open) {
    pop.hidden = true;
    btn.setAttribute("aria-expanded", "false");
    btn.classList.remove("open");
    return;
  }
  renderWeightBonePopover();
  pop.hidden = false;
  btn.setAttribute("aria-expanded", "true");
  btn.classList.add("open");
  // above the button, kept inside the window (the options row scrolls, so the popover is not in it)
  const r = btn.getBoundingClientRect();
  const w = pop.offsetWidth;
  const h = pop.offsetHeight;
  pop.style.left = `${Math.max(6, Math.min(window.innerWidth - w - 6, r.left))}px`;
  pop.style.top = `${Math.max(6, r.top - h - 6)}px`;
}

function pendingWeightFixResolution() {
  return ps.pending.value("weight-fix-resolution")?.resolution ?? null;
}

function weightFixStatusText(wf, info) {
  const parts = [];
  const resolution = pendingWeightFixResolution();
  if (wf && wf.count) {
    if (wf.status === "stale") parts.push(resolution
      ? `${resolution === "discard" ? "Discard old fixes" : "Re-apply old fixes"} pending`
      : `${wf.count} old fixes need review`);
    else if (wf.status === "error") parts.push(`${wf.count} fixes failed to apply`);
    else parts.push(`${wf.count} fix${wf.count === 1 ? "" : "es"} saved`);
  }
  if (info.changedVerts) parts.push(`${info.changedVerts} unsaved`);
  return parts.join(" · ");
}

function weightSyncUi(tool = uiState.editTool) {
  const info = weightInfo();
  const toolBtn = $("btn-touchup-weights");
  if (toolBtn) {
    toolBtn.disabled = !info.ready && tool !== "weights";
    toolBtn.title = info.ready ? "Weights (H)" : "Weights (H) - Run Auto-Rig first";
  }
  const opts = $("touchup-weights-opts");
  if (!opts) return;
  opts.hidden = tool !== "weights";
  if (tool !== "weights") {
    openWeightBonePopover(false);
    if ($("weight-cursor-label")) $("weight-cursor-label").hidden = true;
    return;
  }
  const bones = LiteViewer?.getWeightBones?.() || [];
  const b = bones[info.sel];
  $("wp-bone-name").textContent = info.label || "Pick a bone";
  const sw = opts.querySelector(".wp-bone-swatch");
  if (sw) sw.className = `wp-bone-swatch ${weightSideClass(b)}`;
  $("btn-wp-lock").classList.toggle("active", !!info.locked);
  $("btn-wp-lock").textContent = info.locked ? "Locked" : "Lock";
  $("btn-wp-flex").classList.toggle("active", !!info.flex);
  $("wp-value-wrap").hidden = info.mode !== "replace";
  ["wp-bone-btn", "btn-wp-lock", "btn-wp-flex", "btn-wp-smooth-bone"].forEach((id) => {
    if ($(id)) $(id).disabled = !info.ready;
  });
  renderWeightModeButtons();
  const wf = getActiveOutfitObj()?.weight_fixes || null;
  const st = $("wp-fix-status");
  st.textContent = weightFixStatusText(wf, info);
  st.classList.toggle("warn", !!(wf && wf.status !== "ok"));
  st.title = wf
    ? "Painted weights are kept with the outfit and re-applied after every re-rig (joint edits, clip changes, Apply). A rebuilt mesh needs Re-apply."
    : "Painted weights are saved with Apply and re-applied after every re-rig.";
  $("btn-wp-reapply").hidden = !(wf && wf.status && wf.status !== "ok");
  $("btn-wp-discard").hidden = !(wf && wf.count);
  if (!$("wp-bone-pop").hidden) renderWeightBonePopover();
}

function showWeightCursor(h) {
  const lbl = $("weight-cursor-label");
  const pane = document.querySelector("#panel-3d .viewport-view"); // the labels sit in the view box
  if (!lbl || !pane) return;
  if (!h || uiState.editTool !== "weights" || !h.text) {
    lbl.hidden = true;
    return;
  }
  const r = pane.getBoundingClientRect();
  lbl.textContent = h.text;
  lbl.hidden = false;
  const box = lbl.getBoundingClientRect();
  lbl.style.left = `${Math.max(0, Math.min(h.clientX - r.left + 16, r.width - box.width))}px`;
  lbl.style.top = `${Math.max(0, Math.min(h.clientY - r.top + 14, r.height - box.height))}px`;
}

async function weightFixAction(path, busyLabel, done) {
  if (uiState.busy) return; // BUGBASH-F5
  if (getActiveOutfitObj()?.weight_fixes?.status === "stale") {
    const resolution = path === "rig.weights.clear" ? "discard" : "reapply";
    const key = "weight-fix-resolution";
    const before = ps.pending.value(key);
    if (before?.resolution === resolution) return;
    const value = { resolution };
    await ps.pending.add({ key, label: "Old weight fixes", value, previous: null,
      action: "rig.weights.resolve", args: pending => ({ variant: uiState.activeOutfit || "default", resolution: pending.resolution }),
      show: () => weightSyncUi(), screen: "3d", step: "rig" });
    LiteViewer.pushAppEdit(`pending:${key}`, before, value);
    return;
  }
  if (!(await confirmMeshReplace("Updating the weight fixes"))) return;
  setBusy(true, busyLabel);
  try {
    const st = animState();
    if (st && st.clip !== "bind" && st.paused) uiState.animPose = { clip: st.clip, time: st.time }; // keep the frame
    await withSuppressedStateSnapshot(async () => {
      const res = await runEditorJob(busyLabel, path, { variant: uiState.activeOutfit || "default" });
      if (!res || res.interrupted) {
        if (res?.interrupted) notifyStopped();
        return;
      }
      uiState.activeMeshStage = "rigged";
      await applySessionSnapshot(await editorState(), true);
      toast(done(res));
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
    syncEditButtonsState();
  }
}

function initWeightPaint() {
  if (!$("touchup-weights-opts") || $("touchup-weights-opts").dataset.ready) return;
  $("touchup-weights-opts").dataset.ready = "1";
  document.querySelectorAll(".wp-mode-btn").forEach((btn) => {
    btn.onclick = () => {
      LiteViewer?.setWeightOptions?.({ mode: btn.dataset.wpMode });
      syncEditButtonsState();
    };
  });
  const onMods = (e) => {
    if (uiState.editTool !== "weights") return;
    renderWeightModeButtons(e.shiftKey ? "smooth" : e.ctrlKey ? "subtract" : null);
  };
  window.addEventListener("keydown", onMods);
  window.addEventListener("keyup", onMods);
  window.addEventListener("blur", () => renderWeightModeButtons());
  $("wp-value").oninput = () => {
    const v = parseFloat($("wp-value").value || "0.5");
    $("wp-value-val").textContent = v.toFixed(2);
    LiteViewer?.setWeightOptions?.({ value: v });
  };
  $("btn-wp-lock").onclick = () => {
    LiteViewer?.toggleWeightLock?.();
    syncEditButtonsState();
  };
  $("btn-wp-flex").onclick = () => {
    LiteViewer?.setWeightFlex?.(!weightInfo().flex);
    syncEditButtonsState();
  };
  $("btn-wp-smooth-bone").onclick = () => {
    if (LiteViewer?.smoothWeightBone?.(4)) toast(`Smoothed ${weightInfo().label}'s weights.`);
    else toast("Nothing to smooth for this bone (locked, or no weight on the mesh).");
  };
  $("wp-bone-btn").onclick = (e) => {
    e.stopPropagation();
    openWeightBonePopover($("wp-bone-pop").hidden);
  };
  document.addEventListener("pointerdown", (e) => {
    const pop = $("wp-bone-pop");
    if (!pop || pop.hidden) return;
    if (pop.contains(e.target) || $("wp-bone-btn").contains(e.target)) return;
    openWeightBonePopover(false);
  }, true);
  document.addEventListener("keydown", (e) => {
    const pop = $("wp-bone-pop");
    if (e.key === "Escape" && pop && !pop.hidden) {
      e.preventDefault();
      e.stopPropagation();
      openWeightBonePopover(false);
    }
  }, true);
  $("btn-wp-reapply").onclick = () =>
    weightFixAction("rig.weights.reapply", "Applying weight fixes…", (res) => {
      const wf = res.weight_fixes || {};
      return `Re-applied weight fixes: ${wf.applied || 0} of ${res.transferred_from || 0} painted vertices found on this mesh.`;
    });
  $("btn-wp-discard").onclick = async () => {
    const wf = getActiveOutfitObj()?.weight_fixes;
    const ok = await confirmDelete({
      title: wf?.status === "stale" ? "Discard the old weight fixes?" : "Discard the weight fixes?",
      lines: wf?.status === "stale" ? [`Remove ${wf.count} old fixes on Apply. New strokes stay.`]
        : [`${wf ? wf.count : 0} painted vertices go back to the auto-rig weights.`],
      label: "Discard Fixes",
    });
    if (ok) weightFixAction("rig.weights.clear", "Resetting weights…", () => "Discarded the weight fixes: auto weights again.");
  };
  if (LiteViewer) {
    LiteViewer.onWeightBoneChanged = () => {
      if (uiState.editTool === "weights") syncEditButtonsState();
      else weightSyncUi();
    };
    LiteViewer.onWeightHover = showWeightCursor;
  }
}
/* ==== /WEIGHT-PAINT ==== */
