function paintSeedPicked() {
  const o = getActiveOutfitObj();
  if (!o || o.paint_seed === undefined || o.paint_seed === null || o.paint_seed < 0) return null;
  return { seed: o.paint_seed, label: "Texture" };
}

async function paintAndBake() {
  if (!(await confirmMeshReplace("Texture Model"))) return;
  setBusy(true, "Painting texture…", "paint");
  try {
    const cfg = readBakeCfg();
    const paintPalette = typeof tshGenPalettePayload === "function" ? tshGenPalettePayload() : null;
    const paintSeed = typeof xsSeedValue === "function" ? xsSeedValue("paint") : -1;
    await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob(uiState.busyLabel, "texture.paint", {
        paint_backend: cfg.paint_backend,
        paint_quality: cfg.paint_backend === "anima_mvpaint" ? cfg.paint_quality : undefined,
        paint_resolution: cfg.paint_resolution,
        ...(paintPalette ? { palette: paintPalette } : {}),
        seed: paintSeed >= 0 ? paintSeed : -1,
        bake_cfg: cfg,
        paint_source: cfg.paint_source,
        refine: false,
        refine_cfg: readRefineCfg(),
      });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped();
        return;
      }
      if (typeof tsh !== "undefined") tsh.genPalTouched = false;
      LiteViewer.setOption("nearestFilter", $("tex-nearest").checked);
      $("hud-nearest").classList.toggle("active", $("tex-nearest").checked);
      const snap = await editorState();
      if (out.normals) snap.normals = out.normals;
      if (out.painted) snap.painted = out.painted;
      if (out.refined) snap.refined = out.refined;
      uiState.activeMeshStage = snap.has_rigged || snap.has_rigged_mesh ? "rigged" : "final";
      if (snap.has_refined && snap.refined && snap.refined.length) {
        uiState.viewMode = "refined";
      } else if (uiState.viewMode === "refined") {
        uiState.viewMode = "painted";
      }
      await applySessionSnapshot(snap, true);
      viewerShadingForTexture(); // VIEW-SHADING
      toast("Texture done.");
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function refineTexture() {
  const frontOnly = ($("refine-scope") ? $("refine-scope").value : "front") === "front";
  if (!(await confirmMeshReplace("Refine"))) return;
  setBusy(true, "Refining texture…", "refine");
  try {
    const refinePal = typeof tshRefinePalettePayload === "function" ? tshRefinePalettePayload() : null;
    const useDepth = $("refine-use-depth") ? $("refine-use-depth").checked : true;
    await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob(uiState.busyLabel, "texture.refine", {
        prompt: readRefineCfg().prompt || undefined,
        negative: "",
        lora_file: $("refine-lora").value || undefined,
        lora_strength: effectiveStyleLoraStrength("refine-lora", "refine-lora-strength"),
        denoise: parseFloat($("refine-denoise").value || "0.22"),
        control_strength: parseFloat($("refine-cnet-strength").value || "0.22"),
        cn_type: "depth",
        use_depth: useDepth,
        cfg: 1.0,
        seed: parseInt($("refine-seed").value || "-1", 10),
        front_only: frontOnly,
        edge_hold: $("refine-edge-hold") ? $("refine-edge-hold").checked : true,
        use_palette: $("refine-use-palette") ? $("refine-use-palette").checked : true,
        ...(refinePal ? { palette: refinePal } : {}),
        bake: true,
        bake_cfg: readBakeCfg(),
        variant: uiState.activeOutfit,
      });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped();
        return;
      }
      const snap = await editorState();
      uiState.viewMode = "refined";
      LiteViewer.setOption("nearestFilter", $("tex-nearest").checked);
      $("hud-nearest").classList.toggle("active", $("tex-nearest").checked);
      uiState.activeMeshStage = snap.has_rigged || snap.has_rigged_mesh ? "rigged" : "final";
      await applySessionSnapshot(snap, true);
      viewerShadingForTexture(); // VIEW-SHADING
      toast(`Refined (seed ${out.seed ?? 0}).`);
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function clearRefineTexture() {
  if (!(await confirmMeshReplace("Clear Refine"))) return;
  const btn = $("btn-clear-refine");
  const prevText = btn ? btn.textContent : "Clear Refine";
  if (btn) btn.textContent = "Clearing…";
  const label = "Clearing refinements…";
  setBusy(true, label, "generic");
  const run = async () => {
    const out = await runEditorJob(label, "texture.clear_refine", {
      variant: uiState.activeOutfit || "default",
      bake_cfg: readBakeCfg(),
    });
    if (out?.interrupted) {
      notifyStopped();
      return;
    }
    const snap = await editorState();
    uiState.viewMode = "painted";
    uiState.activeMeshStage = snap.has_rigged || snap.has_rigged_mesh ? "rigged" : "final";
    await applySessionSnapshot(snap, true);
    viewerShadingForTexture();
    toast("Cleared refined views and rebaked from painted views.");
  };
  try {
    if (typeof withSuppressedStateSnapshot === "function") await withSuppressedStateSnapshot(run);
    else await run();
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    if (btn) btn.textContent = prevText;
    setBusy(false);
  }
}

// Bake the painted views onto the mesh again (after a rebuild whose re-bake failed).
async function rebakeOnly() {
  if (!(await confirmMeshReplace("Re-Bake"))) return;
  setBusy(true, "Baking texture…", "generic");
  try {
    await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob(uiState.busyLabel, "texture.bake", {
        variant: uiState.activeOutfit || "default",
        bake_cfg: readBakeCfg(),
      });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped();
        return;
      }
      const snap = await editorState();
      uiState.activeMeshStage = snap.has_rigged || snap.has_rigged_mesh ? "rigged" : "final";
      await applySessionSnapshot(snap, true);
      toast("Re-baked UV texture.");
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

// Paint layer: touch-ups over the projection, re-applied by the server after rebuilds / re-bakes.
async function refreshProjectionBase() {
  const o = getActiveOutfitObj();
  const outfit = encodeURIComponent(uiState.activeOutfit || "default");
  LiteViewer?.setProjectionBase?.(o && o.has_paint_base ? await ps.assets.url("/api/plugins/lowpoly/mesh/paint-base?variant=" + outfit + "&revision=" + encodeURIComponent(o.paint_base_rev)) : null);
  renderPaintLayerCount();
}

let _sculptBaseSeq = 0;
function refreshSculptBase() {
  const seq = ++_sculptBaseSeq;
  const o = getActiveOutfitObj();
  if (!o || (!o.sculpted && !o.sculpt_layer)) {
    LiteViewer?.setSculptBasePositions?.(null);
    return;
  }
  const outfit = encodeURIComponent(uiState.activeOutfit || "default");
  ps.assets.bytes("/api/plugins/lowpoly/mesh/sculpt-base?variant=" + outfit)
    .then((buf) => {
      if (seq !== _sculptBaseSeq) return;
      LiteViewer?.setSculptBasePositions?.(buf && buf.byteLength >= 12 ? new Float32Array(buf) : null);
    })
    .catch(() => {
      if (seq === _sculptBaseSeq) LiteViewer?.setSculptBasePositions?.(null);
    });
}

// Texture › Touch-up Paint: Clear Touch-up Paint is enabled while the outfit has saved touch-ups.
function renderPaintLayerCount() {
  const btn = $("btn-clear-paint-layer");
  if (!btn) return;
  const n = getActiveOutfitObj()?.paint_layer_texels || 0;
  btn.disabled = !n || !!uiState.busy;
}

async function clearPaintLayer() {
  // Saving first would only add strokes to the layer that is about to be cleared.
  const pick = await askChoice({
    title: "Clear touch-up paint?",
    message: [
      "Remove every saved touch-up and show the plain projection?",
      viewerHasUnsavedEdits() ? "Your unsaved touch-ups in the 3D view are discarded too." : "",
    ],
    choices: [CHOICE_CANCEL, { id: "clear", label: "Clear Touch-up Paint", danger: true, primary: true }],
  });
  if (!pick) return;
  setBusy(true, "Clearing paint…");
  try {
    await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob("Clearing paint…", "texture.patch", {
        variant: uiState.activeOutfit,
        reset: true,
      });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped();
        return;
      }
      await applySessionSnapshot(await editorState(), true);
      toast("Touch-up paint cleared.");
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
    renderPaintLayerCount();
  }
}

function isDefaultRigged() {
  const base = getBaseOutfitObj();
  return !!(base && base.has_rigged_mesh);
}
function isBaseRigAvailable() {
  return (uiState.activeOutfit || "default") !== "default" && isDefaultRigged();
}
function selectedRigType() {
  const o = getActiveOutfitObj() || {};
  const raw = o.rig_mode || (o.skeleton_source === "default" ? "base" : "mixamo_22");
  if (raw === "base" && !isBaseRigAvailable()) return "mixamo_22";
  return raw;
}
function selectedWeightMethod() {
  const o = getActiveOutfitObj() || {};
  return o.weight_method === "reskin" ? "reskin" : "transfer";
}
function isBaseRigSelected() {
  return isBaseRigAvailable() && selectedRigType() === "base";
}
function displayedRigInfo() {
  const o = getActiveOutfitObj() || {};
  return uiState.rigPreviewId && o.rig_candidate?.id === uiState.rigPreviewId ? o.rig_candidate.info : o.rig_info;
}
function renderRigType() {
  const o = getActiveOutfitObj() || {};
  const preset = selectedRigType();
  const baseAvail = isBaseRigAvailable();
  const isMatchBase = baseAvail && preset === "base";
  const skelRow = $("rig-skel-row");
  if (skelRow) skelRow.hidden = !baseAvail;
  for (const [id, on] of [["rig-skel-base", isMatchBase], ["rig-skel-own", !isMatchBase]]) {
    const b = $(id); if (!b) continue;
    b.classList.toggle("active", on); b.setAttribute("aria-pressed", String(on));
  }
  const typeRow = $("rig-type-row");
  if (typeRow) typeRow.hidden = isMatchBase;
  for (const [id, value] of [["rig-type-humanoid", "mixamo_22"], ["rig-type-free", "free"]]) {
    const b = $(id); if (!b) continue;
    b.classList.toggle("active", preset === value); b.setAttribute("aria-pressed", String(preset === value));
  }
  const wm = selectedWeightMethod();
  const baseMore = $("rig-base-more");
  if (baseMore) baseMore.hidden = !isMatchBase;
  for (const [id, value] of [["rig-weight-transfer", "transfer"], ["rig-weight-reskin", "reskin"]]) {
    const b = $(id); if (!b) continue;
    b.classList.toggle("active", wm === value); b.setAttribute("aria-pressed", String(wm === value));
  }
  const rigidWrap = $("rig-rigid-loose-wrap");
  if (rigidWrap) rigidWrap.hidden = wm !== "transfer";
  const staleEl = $("rig-base-stale");
  if (staleEl) staleEl.hidden = !((uiState.activeOutfit || "default") !== "default" && o.base_skeleton_stale);
  const info = displayedRigInfo();
  const baseRigLocked = isMatchBase || ((uiState.activeOutfit || "default") !== "default" && (info?.preset === "base" || info?.skeleton_source === "default"));
  const tuneBtn = $("btn-tune-joints");
  if (tuneBtn) {
    if (baseRigLocked) {
      tuneBtn.disabled = true;
      tuneBtn.title = "Edit joints on Default Outfit";
    } else {
      tuneBtn.disabled = !info || !!uiState.busy;
      tuneBtn.title = "Adjust 3D rig joint positions interactively (J)";
    }
  }
  const jointsTool = document.querySelector('.touchup-tool[data-tool="joints"]');
  if (jointsTool) {
    jointsTool.disabled = baseRigLocked || !!uiState.busy;
    jointsTool.title = baseRigLocked ? "Edit joints on Default Outfit" : "Joints (J)";
  }
  if ((info?.preset === "free" || baseRigLocked) && uiState.editTool === "joints") {
    if (info?.preset === "free") {
      uiState.mirrorX = false;
      LiteViewer.setBrushOptions?.({ mirrorX: false });
    }
    if (baseRigLocked && typeof setActiveEditTool === "function") setActiveEditTool("orbit");
  }
}
async function rigActiveMesh() {
  if (!(await confirmMeshReplace("Auto-Rig"))) return;
  const preset = selectedRigType();
  const body = {
    variant: uiState.activeOutfit, preset, include_test_anims: true,
    selected_clips: Array.from(uiState.selectedClips),
  };
  if (preset === "base") {
    body.weight_method = selectedWeightMethod();
    body.rigid_loose_parts = !!($("rig-rigid-loose")?.checked ?? true);
  }
  setBusy(true, "Rigging model…", "rig");
  try {
    await withSuppressedStateSnapshot(async () => {
      const st = await runEditorJob(uiState.busyLabel, "rig.auto", body);
      if (!st || st.interrupted) {
        if (st?.interrupted) notifyStopped();
        return;
      }
      const candidate = st.candidate_id;
      if (!candidate) throw new Error("Rigging did not produce a rig candidate.");
      await ps.call("rig.accept", { candidate_id: candidate, variant: uiState.activeOutfit });
      uiState.rigPreviewId = null;
      uiState.rigPreviewHost = null;
      $("viewport")?.classList.remove("rig-preview");
      uiState.activeMeshStage = "rigged";
      uiState.skeletonVisible = true;
      await applySessionSnapshot(await editorState(), true);
      if ($("hud-skeleton")) {
        $("hud-skeleton").checked = true;
        $("hud-skeleton").classList.add("active");
      }
      LiteViewer.setSkeletonVisible?.(true);
      if (typeof viewControls !== "undefined" && typeof viewControls.sync === "function") viewControls.sync();
      if (preset !== "base") setActiveEditTool("joints");
      else if (uiState.editTool !== "orbit") setActiveEditTool("orbit");
      renderRigType();
      toast("Rig applied.");
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally { setBusy(false); }
}

async function uploadAnimFile(file) {
  if (!file) return;
  if (!(await confirmMeshReplace("Importing an animation"))) {
    if ($("file-anim")) $("file-anim").value = "";
    return;
  }
  setBusy(true, `Importing ${file.name}…`);
  try {
    const data = await fileBase64(file);
    await withSuppressedStateSnapshot(async () => {
      const st = await runEditorJob(uiState.busyLabel, "anims.import", {
        variant: uiState.activeOutfit,
        filename: file.name,
        data,
      });
      if (!st || st.interrupted) {
        if (st?.interrupted) notifyStopped();
        return;
      }
      if (st.mesh_url) uiState.activeMeshStage = "rigged";
      await applySessionSnapshot(await editorState(), !!st.mesh_url);
      const imported = Array.isArray(st.imported) ? st.imported : [];
      if (imported.length > 0) {
        const firstClip = imported[0];
        const sel = $("anim-select");
        if (sel && !sel.disabled && Array.from(sel.options).some((o) => o.value === firstClip)) {
          sel.value = firstClip;
          if (uiState.editTool !== "orbit") setActiveEditTool("orbit");
          LiteViewer?.playAnimation?.(firstClip);
        }
        toast(`Imported & retargeted: ${imported.join(", ")}`);
      } else {
        toast("Custom animation imported.");
      }
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
    if ($("file-anim")) $("file-anim").value = "";
  }
}

async function autoSeedWiggle() {
  // ==== SAFE-OPS-UI (H4): the seed overwrites saved (hand-painted) wiggle on every mesh ====
  const wo = getActiveOutfitObj();
  if (wo && wo.rig_info && wo.rig_info.has_wiggle) {
    const pick = await askChoice({
      title: "Replace wiggle?",
      message: [
        "This outfit already has wiggle (jiggle) weights. Auto-Seed overwrites them, including any you painted by hand.",
        "There is no undo once it runs.",
      ],
      choices: [CHOICE_CANCEL, { id: "seed", label: "Auto-Seed Anyway", danger: true, primary: true }],
    });
    if (!pick) return;
  }
  // ==== /SAFE-OPS-UI ====
  if (!(await confirmMeshReplace("Auto-Seed Wiggle"))) return;
  setBusy(true, "Setting jiggle weights…");
  try {
    await withSuppressedStateSnapshot(async () => {
      const st = await runEditorJob(uiState.busyLabel, "rig.auto_wiggle", {
        variant: uiState.activeOutfit || "default",
        intensity: 1.0,
      });
      if (!st || st.interrupted) {
        if (st?.interrupted) notifyStopped();
        return;
      }
      if (st.active_kind) uiState.activeMeshStage = st.active_kind;
      await applySessionSnapshot(await editorState(), true);
      const vCount = st.wiggle_info ? st.wiggle_info.wiggle_active_verts || 0 : uiState.wiggleActiveVerts;
      toast(`Seeded jiggle on ${Number(vCount).toLocaleString("en-US")} vertices.`);
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
  }
}
