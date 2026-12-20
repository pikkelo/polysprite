function meshSeedPicked() {
  const activeO = typeof getActiveOutfitObj === "function" ? getActiveOutfitObj() : null;
  const seed = activeO && Number.isInteger(activeO.mesh_seed) && activeO.mesh_seed >= 0 ? activeO.mesh_seed : null;
  return seed !== null ? { seed, label: "" } : null;
}

function meshSeedValue() { return xsSeedValue("mesh"); }
function syncMeshSeedUi() { xsSyncSeed("mesh"); }
function initMeshSeedControls() { xsSeedInit("mesh", { getPicked: meshSeedPicked, action: "lowpoly.seed_lock" }); }

async function generateLowPolyMesh() {
  const maxFaces = parseInt($("faces-slider").value || "3000", 10);
  const meshSource = $("mesh-source").value || "auto";
  const activeO = getActiveOutfitObj();
  // ==== POLISH-B (B19): no T-pose yet and the source is Auto: say it builds from the concept ====
  if (uiState.kind !== "prop" && meshSource === "auto" && !(activeO && activeO.has_tpose)) {
    const pick = await askChoice({
      title: "No T-pose yet",
      message: [
        "Build the 3D mesh from the concept anyway?",
        "A clean clay T-pose (step 1, about 10–20 s) usually meshes better: arms apart, no background or shading for the shape model to guess.",
      ],
      choices: [CHOICE_CANCEL, { id: "concept", label: "Use the Concept" }, { id: "tpose", label: "Make the T-Pose First", primary: true }],
    });
    if (!pick) return;
    if (pick === "tpose") {
      const card = $("btn-gen-tpose") && $("btn-gen-tpose").closest(".stage-card");
      if (card) card.scrollIntoView({ block: "center", behavior: "smooth" });
      setTimeout(() => {
        const b = $("btn-gen-tpose");
        if (b) {
          b.focus();
          b.classList.add("ps-lit");
          setTimeout(() => b.classList.remove("ps-lit"), 1600);
        }
      }, 250);
      return;
    }
  }
  // ==== /POLISH-B ====
  if ((uiState.activeOutfit || "default") !== "default" && meshSource === "concept") {
    // Building an extra outfit from the 2D concept gives it the Default Outfit's clothes
    const pick = await askChoice({
      title: "Use the concept for this outfit?",
      message: [
        `3D Shape Input is set to 2D Concept, so '${(activeO && (activeO.name || activeO.id)) || "this outfit"}' gets the Default Outfit's clothes.`,
        "To mesh this outfit's own clothes, generate its T-pose (step 1) and use Auto or T-Pose.",
      ],
      choices: [CHOICE_CANCEL, { id: "go", label: "Use the Concept Anyway", primary: true }],
    });
    if (!pick) return;
  }
  if (!(await confirmMeshReplace("Generate 3D Mesh", { dropsShapeEdits: true }))) return;
  const outfitBefore = getActiveOutfitObj();
  const firstMesh = !(outfitBefore && (outfitBefore.has_hp_mesh || outfitBefore.has_lp_mesh || outfitBefore.has_final_mesh));
  setBusy(true, "Building mesh…", "mesh");
  try {
    const shapeSel = $("mesh-shape-model");
    const shapeModel = shapeSel && shapeSel.value ? shapeSel.value : undefined;
    await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob(uiState.busyLabel, "mesh.generate", {
        max_faces: maxFaces,
        mesh_source: meshSource,
        target_height: characterHeight(),
        shape_model: shapeModel,
        seed: meshSeedValue(),
      });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped(); // Activity logs "stopped"; the previous mesh stays
        return;
      }
      uiState.activeMeshStage = "lp";
      const snap = await editorState();
      await applySessionSnapshot(snap, true);
      if (firstMesh) viewerShadingForFirstMesh(); // VIEW-SHADING
      // The new mesh is what to look at next, unless a picture still has edits to apply.
      if (getActiveOutfitObj()?.id === outfitBefore?.id && !picPendingEdits().length) closePictures();
      toast("Mesh ready.");
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

function knifeShapeValue() {
  const s = uiState.knifeShape;
  return s === "box" || s === "cylinder" ? s : "plane";
}

function knifeOpValue() {
  return uiState.knifeOp === "carve" ? "carve" : "separate";
}

function syncKnifeControlsUI() {
  const shape = knifeShapeValue();
  const selInfo = LiteViewer?.getSelectedKnifeInfo?.() || null;
  const selData = selInfo && selInfo.data;
  const selIsCsg = !!(selData && (selData.kind === "box" || selData.kind === "cylinder"));
  const showCsg = shape !== "plane" || selIsCsg;
  const shownOp = selIsCsg ? (selData.mode === "carve" ? "carve" : "separate") : knifeOpValue();
  const shownMirror = selIsCsg ? !!selData.mirror_x : !!uiState.knifeMirrorX;

  document.querySelectorAll(".knife-shape-btn").forEach((b) => {
    const on = b.dataset.knifeShape === shape;
    b.classList.toggle("active", on);
    b.setAttribute("aria-pressed", String(on));
  });
  const opSeg = $("knife-op-seg");
  if (opSeg) opSeg.hidden = !showCsg;
  document.querySelectorAll(".knife-op-btn").forEach((b) => {
    const on = b.dataset.knifeOp === shownOp;
    b.classList.toggle("active", on);
    b.setAttribute("aria-pressed", String(on));
  });
  const mirBtn = $("btn-knife-mirror");
  if (mirBtn) {
    mirBtn.hidden = !showCsg;
    mirBtn.classList.toggle("active", shownMirror);
    mirBtn.setAttribute("aria-pressed", String(shownMirror));
  }
  const gapWrap = $("knife-gap-wrap");
  if (gapWrap) gapWrap.hidden = showCsg && shownOp === "carve";

  LiteViewer?.setKnifeOptions?.({
    depth: parseFloat($("knife-depth")?.value || "20") / 100,
    shape,
    op: knifeOpValue(),
    mirrorX: !!uiState.knifeMirrorX,
  });
}

function setKnifeShape(shape) {
  uiState.knifeShape = shape === "box" || shape === "cylinder" ? shape : "plane";
  syncKnifeControlsUI();
  if (uiState.knifeOn && $("touchup-hint")) syncEditButtonsState();
}

function setKnifeOp(op) {
  uiState.knifeOp = op === "carve" ? "carve" : "separate";
  LiteViewer?.updateSelectedKnifeProps?.({ mode: uiState.knifeOp });
  syncKnifeControlsUI();
  if (uiState.knifeOn && $("touchup-hint")) syncEditButtonsState();
}

function toggleKnifeMirrorX() {
  const selInfo = LiteViewer?.getSelectedKnifeInfo?.() || null;
  const selIsCsg = !!(selInfo && selInfo.data && (selInfo.data.kind === "box" || selInfo.data.kind === "cylinder"));
  const next = selIsCsg ? !selInfo.data.mirror_x : !uiState.knifeMirrorX;
  uiState.knifeMirrorX = next;
  LiteViewer?.updateSelectedKnifeProps?.({ mirror_x: next });
  syncKnifeControlsUI();
}

// ONE-EDIT-MODEL: leaving the Cut tool keeps drawn lines and cut edits pending (they stay on the
// model); the edit bar's Apply sends them with everything else.
function setKnifeActive(on) {
  if (on) LiteViewer.setMirrorAdjusting(false);
  if (on && typeof psToolOff === "function") psToolOff(); // PAGE-API: a plugin's tool
  uiState.knifeOn = !!on;
  if (on && uiState.editTool !== "orbit") setActiveEditTool("orbit");
  if (!on) uiState.knifeSel = -1;
  syncKnifeControlsUI();
  LiteViewer?.setKnifeMode?.(uiState.knifeOn);
  $("knife-panel").hidden = !uiState.knifeOn;
  $("btn-knife").classList.toggle("knife-on", uiState.knifeOn);
  $("btn-knife").textContent = uiState.knifeOn ? "Exit Cut Tool" : "Cut Tool (K)";
  renderKnifeList();
  // back in Cut with drawn lines: the newest one is selected, with its handles and side view
  const drawn = LiteViewer?.getKnifeCuts?.().length || 0;
  if (uiState.knifeOn && drawn) LiteViewer?.selectPendingKnifeCut?.(drawn - 1);
  syncKnifeControlsUI();
  syncKnifeButtons(drawn);
  syncEditButtonsState(); // the Cut tool lives in the touch-up bar: show its options row + hint
}

function activeKnifeApplied() {
  const o = getActiveOutfitObj();
  return o && typeof o.knife_cuts === "number" ? o.knife_cuts : -1;
}

// Applied cuts: `knifeSaved` mirrors the server, `knifeEdit` is the editable working copy. Loaded with
// every model (ONE-EDIT-MODEL: the working copy is pending state in the one history).
async function refreshAppliedKnifeCuts() {
  try {
    const outfit = encodeURIComponent(uiState.activeOutfit || "default");
    const st = await ps.call("mesh.knife.state", { variant: decodeURIComponent(outfit) });
    uiState.knifeSaved = Array.isArray(st.cuts) ? st.cuts : [];
  } catch (_) {
    uiState.knifeSaved = [];
  }
  uiState.knifeEdit = JSON.parse(JSON.stringify(uiState.knifeSaved));
  uiState.knifeSel = -1;
  knifeHist.quiet++;
  try {
    renderKnifeList();
  } finally {
    knifeHist.quiet--;
  }
}

// ==== ONE-EDIT-MODEL: drawn lines and applied-cut edits are steps in the one 3D history ====
// A step's snapshot: { pending: drawn lines [{data, suggested}], edit: the applied-cut working copy }.
const knifeHist = { snap: null, quiet: 0, loadSeq: 0 };

function knifeSnapshot() {
  return {
    pending: LiteViewer?.getPendingKnifeState?.() || [],
    edit: JSON.parse(JSON.stringify(uiState.knifeEdit || [])),
  };
}

// Whether the lines and cut list differ from what the model was loaded with: the history counts
// cut steps only while this holds, so a line drawn and removed again leaves no change.
function knifeHasPending() {
  const base = { pending: [], edit: JSON.parse(JSON.stringify(uiState.knifeSaved || [])) };
  return JSON.stringify(knifeSnapshot()) !== JSON.stringify(base);
}

// After any change to the lines or the cut list: one history step (none when nothing changed).
function knifeNote() {
  if (knifeHist.quiet) return;
  const cur = knifeSnapshot();
  const prev = knifeHist.snap || { pending: [], edit: JSON.parse(JSON.stringify(uiState.knifeSaved || [])) };
  if (JSON.stringify(cur) === JSON.stringify(prev)) return;
  knifeHist.snap = cur;
  LiteViewer?.pushAppEdit?.("knife", prev, cur);
}

// Undo / Redo / Discard put a snapshot back.
function knifeRestore(snap) {
  knifeHist.quiet++;
  try {
    uiState.knifeEdit = JSON.parse(JSON.stringify((snap && snap.edit) || []));
    if ((uiState.knifeSel ?? -1) >= uiState.knifeEdit.length) uiState.knifeSel = -1;
    LiteViewer?.setPendingKnifeCuts?.((snap && snap.pending) || []);
    renderKnifeList();
  } finally {
    knifeHist.quiet--;
  }
  knifeHist.snap = knifeSnapshot();
}

// A new model: the applied cuts come from the engine. Lines still drawn on the old one (none after an
// Apply or a Discard) stay pending as one new step.
async function knifeOnModelLoaded() {
  const seq = ++knifeHist.loadSeq;
  await refreshAppliedKnifeCuts();
  if (seq !== knifeHist.loadSeq) return;
  knifeHist.snap = { pending: [], edit: JSON.parse(JSON.stringify(uiState.knifeSaved || [])) };
  knifeNote();
  syncKnifeButtons(LiteViewer?.getKnifeCuts?.().length || 0);
}

// Drops every drawn line and cut edit for good (the model is about to be replaced, or after Apply).
function knifeForgetPending() {
  knifeHist.quiet++;
  try {
    LiteViewer?.clearKnifeCuts?.();
    uiState.knifeEdit = JSON.parse(JSON.stringify(uiState.knifeSaved || []));
    uiState.knifeSel = -1;
    renderKnifeList();
  } finally {
    knifeHist.quiet--;
  }
  knifeHist.snap = knifeSnapshot();
}

// What Apply sends to /mesh/knife-set: the edited applied cuts, then the drawn lines.
function knifeApplyPayload() {
  const fresh = LiteViewer?.getKnifeCuts?.() || [];
  const gap = Math.max(0.3, parseFloat($("knife-gap").value || "1.2")) / 100;
  return [...(uiState.knifeEdit || []), ...fresh.map((c) => ({ ...c, gap: Number.isFinite(c.gap) ? c.gap : gap, enabled: true }))];
}

function deleteSelectedKnifeCutApp() {
  if (!uiState.knifeOn) return false;
  if (LiteViewer?.deleteSelectedKnifeCut?.()) return true;
  const idx = uiState.knifeSel ?? -1;
  const list = uiState.knifeEdit || [];
  if (idx >= 0 && idx < list.length) {
    list.splice(idx, 1);
    uiState.knifeSel = -1;
    renderKnifeList();
    knifeNote();
    return true;
  }
  return false;
}

function knifePending() {
  return !excludedEditKeys.includes("app:knife") && ((LiteViewer?.getKnifeCuts?.() || []).length > 0 || knifeEditsDirty());
}
// ==== /ONE-EDIT-MODEL ====

function knifeEditsDirty() {
  return JSON.stringify(uiState.knifeEdit || []) !== JSON.stringify(uiState.knifeSaved || []);
}

function renderKnifeList() {
  const wrap = $("knife-applied-list");
  if (!wrap) return;
  const list = uiState.knifeEdit || [];
  wrap.closest("details").hidden = !list.length;
  wrap.innerHTML = "";
  list.forEach((c, i) => {
    const row = document.createElement("div");
    row.className = "knife-row" + (i === uiState.knifeSel ? " selected" : "") + (c.enabled === false ? " off" : "");
    row.title = "Click to select this cut. Drag a corner or edge to tilt and resize (Shift stays flat), drag the plane to move, Del removes";
    row.onmouseenter = () => LiteViewer?.hoverAppliedKnifeCut?.(i);
    row.onmouseleave = () => LiteViewer?.hoverAppliedKnifeCut?.(-1);

    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.checked = c.enabled !== false;
    chk.title = "Enable / disable this cut";
    chk.onclick = (e) => e.stopPropagation();
    chk.onchange = () => {
      c.enabled = chk.checked;
      renderKnifeList();
      knifeNote();
    };

    const isCsg = c.kind === "box" || c.kind === "cylinder";
    const isCarve = isCsg && c.mode === "carve";
    const name = document.createElement("span");
    const icon = c.kind === "box" ? "□ " : c.kind === "cylinder" ? "○ " : "╱ ";
    const label = c.kind === "box" ? `Box ${i + 1}` : c.kind === "cylinder" ? `Cyl ${i + 1}` : `Cut ${i + 1}`;
    name.textContent = icon + label;
    if (isCsg) {
      const badge = document.createElement("span");
      badge.className = "knife-badge " + (isCarve ? "carve" : "separate");
      badge.textContent = isCarve ? "Carve" : "Sep";
      name.appendChild(badge);
      if (c.mirror_x) {
        const mb = document.createElement("span");
        mb.className = "knife-badge mirror";
        mb.textContent = "×2";
        name.appendChild(mb);
      }
    }

    let gapEl;
    if (isCarve) {
      gapEl = document.createElement("span");
      gapEl.className = "mono-dim";
      gapEl.textContent = "—";
      gapEl.title = "Carve removes volume directly (no seam gap)";
    } else {
      const gap = document.createElement("input");
      gap.type = "number";
      gap.min = "0.3";
      gap.max = "6";
      gap.step = "0.1";
      gap.value = (Number(c.gap || 0.012) * 100).toFixed(1);
      gap.title = "Gap (cm)";
      gap.onclick = (e) => e.stopPropagation();
      gap.onchange = () => {
        c.gap = Math.max(0.3, Math.min(6, parseFloat(gap.value || "1.2"))) / 100;
        syncKnifeButtons(uiState.knifeCount || 0);
        knifeNote();
      };
      gapEl = gap;
    }

    const del = document.createElement("button");
    del.type = "button";
    del.className = "tiny danger";
    del.textContent = "×";
    del.title = "Remove this cut";
    del.onclick = (e) => {
      e.stopPropagation();
      list.splice(i, 1);
      if (uiState.knifeSel === i) uiState.knifeSel = -1;
      else if (uiState.knifeSel > i) uiState.knifeSel -= 1;
      renderKnifeList();
      knifeNote();
    };

    row.onclick = () => {
      uiState.knifeSel = uiState.knifeSel === i ? -1 : i;
      renderKnifeList();
    };
    row.append(chk, name, gapEl, del);
    wrap.appendChild(row);
  });
  // outside the Cut tool the applied cuts show only while they have pending edits
  LiteViewer?.setAppliedKnifeCuts?.(uiState.knifeOn || knifeEditsDirty() ? list : [], uiState.knifeOn ? uiState.knifeSel ?? -1 : -1);
  syncKnifeButtons(uiState.knifeCount || 0);
}

function syncKnifeButtons(count) {
  uiState.knifeCount = count;
  const applied = activeKnifeApplied();
  const reset = $("btn-knife-reset");
  if (reset && !uiState.busy) reset.disabled = applied <= 0;
  const status = $("knife-status");
  if (status) {
    status.textContent =
      applied < 0
        ? "Needs a solid mesh (Make Solid)"
        : applied > 0
          ? `${applied} applied`
          : count > 0
            ? ""
            : "No cuts yet";
  }
  syncMeshOptionsUI();
  if (uiState.knifeOn && $("touchup-hint")) syncEditButtonsState(); // hint follows draw / selected-cut state
}

function syncMeshOptionsUI() {
  const a = outfitFacts();
  const hasAnyMesh = !!(a.hasHp || a.hasLp || a.hasFinal || a.hasRigged);
  const isSolid = activeKnifeApplied() >= 0;
  const remeshBtn = $("btn-remesh-solid");
  if (remeshBtn) {
    remeshBtn.disabled = !hasAnyMesh || isSolid || !!uiState.busy;
    remeshBtn.title = isSolid
      ? "Already has a solid SDF volume"
      : hasAnyMesh
        ? "Build a solid SDF volume to enable Cut (K)"
        : "Needs a 3D mesh first";
  }
}

async function remeshAsSolid() {
  if (!(await confirmMeshReplace("Make Solid", { rebuildsLp: true }))) return;
  const maxFaces = parseInt($("faces-slider")?.value || "3000", 10);
  setBusy(true, "Making mesh solid…");
  try {
    await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob(uiState.busyLabel, "mesh.remesh_solid", {
        variant: uiState.activeOutfit || "default",
        max_faces: maxFaces,
      });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped();
        return;
      }
      await applySessionSnapshot(await editorState(), true);
      await refreshAppliedKnifeCuts();
      toast("Solid volume ready: Cut (K) enabled.");
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
    syncMeshOptionsUI();
    syncEditButtonsState();
  }
}

function notifyPartialMeshEdit(out) {
  if (out.failed_step === "re-bake") {
    toast(`The mesh was rebuilt, but its texture couldn't be re-baked: ${out.error.detail}`, true, {
      action: { label: "Re-Bake Views", onClick: () => rebakeOnly() },
    });
  } else {
    toast(`The mesh was rebuilt, but ${out.failed_step} couldn't be applied: ${out.error.detail}`, true);
  }
}

async function runKnifeRequest(path, body, label) {
  setBusy(true, label);
  try {
    const operation = { "/mesh/knife-set": "knife_set", "/mesh/knife-cut": "knife_cut", "/mesh/knife-undo": "knife_undo", "/mesh/knife-reset": "knife_reset" }[path];
    if (!operation) throw new Error("Unknown cut operation.");
    return await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob(label, "mesh.knife." + operation.slice("knife_".length), body);
      if (!out || out.interrupted) return out;
      knifeForgetPending();
      await applySessionSnapshot(await editorState(), true);
      await refreshAppliedKnifeCuts();
      if (out.partial) notifyPartialMeshEdit(out);
      return out;
    });
  } finally {
    setBusy(false);
    syncKnifeButtons(LiteViewer?.getKnifeCuts?.().length || 0);
  }
}

// 2 Mesh › Fix Shape & Mesh Options › Remove All Cuts. ONE-EDIT-MODEL: it asks first, and Undo in the
// 3D edit bar brings the cuts back (the engine keeps a copy, as for Apply).
async function resetKnifeCuts() {
  // ==== SAFE-OPS-UI (H5): one click wiped every applied cut ====
  const nCuts = (getActiveOutfitObj() || {}).knife_cuts || 0;
  if (nCuts > 0) {
    const pick = await askChoice({
      title: "Remove all cuts?",
      message: [
        `This removes all ${nCuts} cut${nCuts === 1 ? "" : "s"} from this outfit and rebuilds the mesh without them.`,
        "Undo in the 3D view brings them back.",
      ],
      choices: [CHOICE_CANCEL, { id: "reset", label: "Remove All Cuts", danger: true, primary: true }],
    });
    if (!pick) return;
  }
  // ==== /SAFE-OPS-UI ====
  if (!(await confirmMeshReplace("Removing all cuts", { rebuildsLp: true }))) return; // SAFE-OPS-UI (C2)
  const oid = uiState.activeOutfit || "default";
  try {
    const out = await runKnifeRequest(
      "/mesh/knife-reset",
      { max_faces: parseInt($("faces-slider").value || "3000", 10), variant: oid },
      "Removing cuts…"
    );
    if (!out || out.interrupted) {
      if (out?.interrupted) notifyStopped();
      return;
    }
    if (!out.partial) toast("All cuts removed.");
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    syncEditButtonsState();
  }
}

// ==== POLISH-B (B26): a rebuild changes the UVs, so what plugins made on them goes out of date.
// Ask first, naming what is redone and what goes stale; no dialog when nothing would go stale.
async function confirmRebuildStalesFaces(maxFaces) {
  const { stale } = await outfitWarnings("mesh");
  if (!stale.length) return true;
  const a = outfitFacts();
  const redo = [`the low-poly mesh at ~${fmtInt(maxFaces)} triangles`];
  if (a.hasPainted || a.hasFinal) redo.push("the texture bake (touch-ups are re-applied)");
  if (a.hasRigged) redo.push("the rig and clips");
  const pick = await askChoice({
    title: "Rebuild the mesh?",
    message: [`Rebuild redoes ${redo.join(", ")}.`, `Out of date after this: ${stale.join(", ")}.`],
    choices: [CHOICE_CANCEL, { id: "go", label: "Rebuild", primary: true }],
  });
  return pick === "go";
}
// ==== /POLISH-B ====

function redecimateMesh() {
  return guardInFlight("redecimateMesh", redecimateMeshRun); // BUGBASH-F12
}
async function redecimateMeshRun() {
  const maxFaces = parseInt($("faces-slider").value || "3000", 10);
  if (!(await confirmRebuildStalesFaces(maxFaces))) return;
  if (!(await confirmMeshReplace("Rebuild at Tri Count", { rebuildsLp: true }))) return;
  setBusy(true, "Simplifying mesh…");
  try {
    await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob(uiState.busyLabel, "mesh.redecimate", { max_faces: maxFaces, variant: uiState.activeOutfit });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped();
        return;
      }
      await applySessionSnapshot(await editorState(), true);
      if (out.partial) notifyPartialMeshEdit(out);
      else toast(`Re-decimated to ~${maxFaces} faces.`);
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally { setBusy(false); }
}

// Character height (m) used for new meshes and Fit to Height. Starts from the default outfit's
// alignment, until the user types a value.
function characterHeight() {
  const v = parseFloat($("mesh-height")?.value || "1.8");
  return Number.isFinite(v) && v >= 0.2 && v <= 20 ? v : 1.8;
}

function syncCharacterHeight() {
  const el = $("mesh-height");
  if (!el) return;
  const proj = (uiState.project && uiState.project.path) || "";
  if (uiState.characterHeightProject !== proj) {
    uiState.characterHeightProject = proj; // another project: forget the typed height
    delete el.dataset.userSet;
  }
  if (el.dataset.userSet === "1" || document.activeElement === el) return;
  const m = getBaseOutfitObj()?.align_metrics;
  const h = m && (m.target_height ?? (m.outfit_metrics ? null : m.aligned_crown_height));
  el.value = Number(h || 1.8).toFixed(2);
}

async function alignActiveMesh() {
  const height = characterHeight();
  const isDefault = (uiState.activeOutfit || "default") === "default";
  const fitJoints = !!(getActiveOutfitObj() || {}).has_custom_joints; // SAFE-OPS-UI (H9): align clears joint_overrides
  const fitRigged = outfitFacts().hasRigged;
  if (fitRigged || fitJoints) {
    const pick = await askChoice({
      title: "Fit to height?",
      message: [
        isDefault
          ? `Re-fit this mesh to ${height.toFixed(2)} m and stand it on the floor.`
          : "Re-align this outfit to the Default Outfit's height and position.",
        fitRigged ? "This removes the rig and baked clips: run 4 Auto-Rig again afterwards." : null,
        fitJoints ? "It also clears your hand-placed joints: the next Auto-Rig places them automatically." : null, // SAFE-OPS-UI (H9)
      ],
      choices: [CHOICE_CANCEL, { id: "fit", label: "Fit to Height", primary: true }],
    });
    if (!pick) return;
  }
  if (!(await confirmMeshReplace("Fit to Height"))) return;
  setBusy(true, isDefault ? "Sizing mesh…" : "Aligning outfit…");
  try {
    const mirrorBounds = LiteViewer.getMirrorResizeBounds();
    await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob(uiState.busyLabel, "mesh.align", { variant: uiState.activeOutfit, target_height: height });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped();
        return;
      }
      const snap = await editorState();
      await applyMirrorResizeSnapshot(snap, mirrorBounds);
      toast(isDefault ? `Mesh fitted to ${height.toFixed(2)} m.` : "Outfit aligned to the Default Outfit.");
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function uploadMeshFile(file) {
  if (!file) return;
  if (!(await confirmMeshReplace("Import GLB", { dropsShapeEdits: true }))) {
    $("file-mesh").value = "";
    return;
  }
  const maxFaces = parseInt($("faces-slider").value || "3000", 10);
  setBusy(true, "Importing mesh…");
  try {
    const data = await fileBase64(file);
    await withSuppressedStateSnapshot(async () => {
      const out = await runEditorJob(uiState.busyLabel, "mesh.import", {
        variant: uiState.activeOutfit,
        data,
        filename: file.name,
        max_faces: maxFaces,
        decimate: $("import-decimate").checked,
      });
      if (!out || out.interrupted) {
        if (out?.interrupted) notifyStopped();
        return;
      }
      uiState.activeMeshStage = "lp";
      const snap = await editorState();
      resetMirrorCenter();
      await applySessionSnapshot(snap, true);
      toast("Imported GLB ready.");
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else if (err.code === "plugin_failed" && /needed more than \d+ MB of memory/.test(err.message)) {
      toast("This GLB is too big to import. Reduce its textures or export it without embedded extras.", true);
    } else toast(err.message, true);
  } finally {
    setBusy(false);
    $("file-mesh").value = "";
  }
}
