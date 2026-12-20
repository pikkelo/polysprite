/* ==== PROPS-PARTS: 4 Parts & Motion card (props only) ==== */
// Server: /props/parts*. The skinned preview is the outfit's rigged.glb,
// so the viewport, clip select and transport show exactly what gets exported.
const partsUi = {
  st: null,
  sel: [],
  primary: null,
  hover: null,
  inFlight: false,
  skipFetch: false,
  fetchTimer: 0,
  dragId: null,
  lastOutfit: null,
};

// ==== ONE-EDIT-MODEL: pivot moves (drag, or Auto) are pending edits in the one 3D history ====
// partsUi.pending: { [part id]: {pivot: [x, y, z]} (moved) | {pivot_auto: true} (the detected spot) };
// the edit bar's Apply sends them in one /props/parts call. partsUi.autoPivot remembers each part's
// detected pivot (seen while it had no hand-placed one), so a pending Auto shows where it goes.
function partsHistClear() {
  partsUi.pending = {};
}

function partsPendingPivots() {
  return Object.entries(partsUi.pending || {}).map(([id, st]) => ({ id, ...st }));
}

// The parts as the view shows them: the engine's, with the pending pivot moves on top.
function partsShownParts() {
  const parts = (partsUi.st && partsUi.st.parts) || [];
  const pend = partsUi.pending || {};
  const auto = partsUi.autoPivot || {};
  return parts.map((p) => {
    const st = pend[p.id];
    if (!st) return p;
    const pivot = st.pivot ? st.pivot.slice() : (auto[p.id] || p.pivot || []).slice();
    return { ...p, pivot, custom: { ...(p.custom || {}), pivot: !!st.pivot } };
  });
}

function partsShowPending() {
  LiteViewer.setPartsData(partsShownParts());
  gpFeedViewer(); // GRAB-PART
  gpSyncPivot();
  renderPartsCard();
  if (typeof syncEditButtonsState === "function") syncEditButtonsState();
}

function partsMovePivot(id, after) {
  const before = JSON.parse(JSON.stringify(partsUi.pending || {}));
  const next = { ...before, [id]: after };
  const p = ((partsUi.st && partsUi.st.parts) || []).find((q) => q.id === id);
  // back to what the engine has: nothing pending for this part
  if (p && ((after.pivot_auto && !(p.custom && p.custom.pivot)) || (after.pivot && p.custom && p.custom.pivot && JSON.stringify(after.pivot) === JSON.stringify(p.pivot)))) delete next[id];
  if (JSON.stringify(before) === JSON.stringify(next)) return;
  partsUi.pending = next;
  LiteViewer.pushAppEdit("pivot", before, JSON.parse(JSON.stringify(next)));
  partsShowPending();
}

// Undo / Redo / Discard put a snapshot back.
function partsRestorePending(snap) {
  partsUi.pending = JSON.parse(JSON.stringify(snap || {}));
  partsShowPending();
}
// ==== /ONE-EDIT-MODEL ====

// Detect Parts guesses roles (wheel, turret, lid...) only when asked; otherwise every detached piece
// is a still part (role "none") until the user gives it a role
function partsGuessRoles() {
  return !!($("parts-guess-roles") && $("parts-guess-roles").checked);
}

function partsOutfitId() {
  return uiState.activeOutfit || "default";
}

function partsIsProp() {
  return uiState.kind === "prop";
}

function partsById(id) {
  return partsShownParts().find((p) => p.id === id) || null; // ONE-EDIT-MODEL: with pending pivots
}

function partsQueueFetch(delay = 60) {
  clearTimeout(partsUi.fetchTimer);
  partsUi.fetchTimer = setTimeout(partsFetch, delay);
}

async function partsFetch() {
  if (!partsIsProp()) {
    if (partsUi.st) {
      partsUi.st = null;
      LiteViewer.setPartsData([]);
    }
    gpFeedViewer(); // GRAB-PART: a character's parts are its loose pieces
    gpSyncOpts();
    return;
  }
  try {
    const st = await ps.call("prop.parts_get", { variant: partsOutfitId() });
    partsSetState(st);
    // The mesh changed under a prop rig (re-align, re-mesh): rebuild the preview quietly.
    if (st.has_parts && !st.baked && !uiState.busy && !partsUi.inFlight && !(LiteViewer.hasUnsavedEdits && LiteViewer.hasUnsavedEdits())) {
      partsPost("prop.parts_bake", {}, { quiet: true });
    }
  } catch (_) {}
}

function partsSetState(ps) {
  if (!ps) return;
  const outfitChanged = partsUi.lastOutfit !== ps.variant;
  partsUi.lastOutfit = ps.variant;
  partsUi.st = ps;
  partsUi.autoPivot = partsUi.autoPivot || {};
  (ps.parts || []).forEach((p) => {
    if (!(p.custom && p.custom.pivot) && Array.isArray(p.pivot)) partsUi.autoPivot[p.id] = p.pivot.slice();
  });
  const ids = new Set((ps.parts || []).map((p) => p.id));
  if (outfitChanged) {
    partsUi.sel = [];
    partsUi.primary = null;
    partsHistClear();
  }
  if (ps.selected && ids.has(ps.selected)) {
    partsUi.sel = [ps.selected];
    partsUi.primary = ps.selected;
  }
  partsUi.sel = partsUi.sel.filter((id) => ids.has(id));
  if (!ids.has(partsUi.primary)) partsUi.primary = partsUi.sel[0] || null;
  if (partsUi.hover && !ids.has(partsUi.hover)) partsUi.hover = null;
  LiteViewer.setPartsData(partsShownParts());
  gpFeedViewer(); // GRAB-PART: the view's parts are the found ones now
  const vs = LiteViewer?.getPartToolState?.();
  if (vs && partsUi.primary && !vs.parts.some((p) => p.id === partsUi.primary)) {
    partsUi.sel = [];
    partsUi.primary = null;
  }
  LiteViewer?.selectToolPart?.(partsUi.primary);
  gpSyncPivot();
  renderPartsCard();
  if (typeof renderOutfitSelectors === "function") renderOutfitSelectors();
}

const PARTS_BUSY_LABELS = {
  "prop.parts_detect": "Finding parts…",
  "prop.parts_merge": "Merging parts…",
  "prop.parts_split": "Splitting part…",
  "prop.parts_bake": "Baking parts…",
  "prop.parts_edit": "Updating parts…",
};

async function partsPost(action, body, opts = {}) {
  if (partsUi.inFlight) return null;
  if (LiteViewer.hasUnsavedEdits && LiteViewer.hasUnsavedEdits()) {
    if (!opts.quiet) toast("Apply or discard your changes first.", true);
    return null;
  }
  const willBake = !body || body.bake !== false;
  const busyLabel = opts.busyLabel || (willBake ? PARTS_BUSY_LABELS[action] || "" : "");
  const useJob = !opts.quiet && willBake && action in PARTS_BUSY_LABELS;
  partsUi.inFlight = true;
  renderPartsCard();
  const busy = !opts.quiet && busyLabel ? (setBusy(true, busyLabel, "parts"), true) : false;
  try {
    return await withSuppressedStateSnapshot(async () => {
      const payload = { variant: partsOutfitId(), ...body };
      const res = useJob
        ? await runEditorJob(busyLabel, action, payload)
        : await ps.call(action, payload);
      if (!res || res.interrupted) {
        if (res?.interrupted && !opts.quiet) notifyStopped();
        return null;
      }
      if (res.parts_state) partsSetState(res.parts_state);
      if (res.parts_state && res.parts_state.mesh_url) {
        LiteViewer.resetPartTest();
        partsUi.skipFetch = true;
        uiState.activeMeshStage = "rigged";
        await applySessionSnapshot(await editorState(), true);
      }
      const notes = (res.parts_state && res.parts_state.notes) || [];
      if (opts.toast) toast(opts.toast + (notes.length && opts.showNotes ? ` ${notes.join(" ")}` : ""));
      return res;
    });
  } catch (err) {
    if (isAbortError(err)) {
      if (!opts.quiet) notifyStopped();
    } else if (!opts.quiet) {
      toast(err.message, true);
    }
    return null;
  } finally {
    partsUi.inFlight = false;
    if (busy) setBusy(false);
    renderPartsCard();
  }
}

function partsUpdate(update, opts = {}) {
  const pid = partsUi.primary;
  if (!pid) return null;
  return partsPost("prop.parts_edit", { parts: [{ id: pid, ...update }] }, opts);
}

function partsAxisLabel(a) {
  if (!Array.isArray(a)) return "";
  const k = [0, 1, 2].reduce((m, i) => (Math.abs(a[i]) > Math.abs(a[m]) ? i : m), 0);
  if (Math.abs(a[k]) > 0.999) return (a[k] < 0 ? "-" : "+") + "XYZ"[k];
  return `(${a.map((v) => Number(v).toFixed(2)).join(", ")})`;
}

function partsRoleLabel(role) {
  const r = ((partsUi.st && partsUi.st.roles) || []).find((x) => x.id === role);
  return r ? r.label : role;
}

function partsIsSpinner(p) {
  return !!p && (p.role === "wheel" || p.role === "rotor" || p.role === "track" || p.axis_preset === "spin_auto");
}

// ==== GRAB-PART: one part concept. The viewer's Grab › Part owns the parts on screen (loose pieces, or a
// prop's found parts); the list here and the options row under the view show the same ones. ====
function gpViewParts() {
  const st = LiteViewer?.getPartToolState?.();
  return (st && st.parts) || [];
}

function gpFound() {
  return !!(partsIsProp() && partsUi.st && partsUi.st.has_parts && partsUi.st.baked);
}

function gpInPartMode() {
  return uiState.editTool === "sculpt_grab" && uiState.grabMode === "part";
}

// What the user sees as the part's role: a still part (and the base the others hang on) is "Still"
function gpRoleLabel(role) {
  if (!role || role === "none" || role === "root") return "Still";
  return partsRoleLabel(role);
}

// A part's name as shown (the bone name keeps its underscores for game engines)
function gpName(n) {
  return String(n || "").replace(/_/g, " ");
}

function gpMoves(p) {
  return !!p && p.role !== "none" && p.role !== "root" && p.axis_preset !== "fixed";
}

// The viewer gets the found parts (with their bones) on a prop, else nothing: every loose piece is a part
function gpFeedViewer() {
  const parts = gpFound() ? partsShownParts().map((p) => ({ id: p.id, name: p.name, role: p.role, bones: p.bones })) : [];
  LiteViewer?.setPartToolParts?.(parts);
}

// Select a part (null lets go) in the view, the list and the options row
function gpSelect(id, additive = false) {
  if (additive && gpFound() && id) {
    partsUi.sel = partsUi.sel.includes(id) ? partsUi.sel.filter((x) => x !== id) : [...partsUi.sel, id];
    partsUi.primary = partsUi.sel.includes(id) ? id : partsUi.sel[partsUi.sel.length - 1] || null;
  } else {
    partsUi.sel = id ? [id] : [];
    partsUi.primary = id || null;
  }
  LiteViewer?.selectToolPart?.(partsUi.primary);
  LiteViewer?.resetPartTest?.();
  if ($("part-test")) $("part-test").value = "0";
  gpSyncPivot();
  renderPartsCard();
}

// The pivot dot shows while a part whose role moves it is selected in Grab › Part
let gpPivotKey = "";
function gpSyncPivot() {
  const p = gpFound() ? partsById(partsUi.primary) : null;
  const on = !!(p && gpMoves(p) && gpInPartMode());
  const key = `${p ? p.id : ""}|${on}|${partsUi.st ? partsUi.st.parts?.length : 0}`;
  if (key === gpPivotKey && (LiteViewer?.getPartsViewState?.().gizmo || false) === on) return;
  gpPivotKey = key;
  LiteViewer?.setPartSelection?.([], p ? p.id : null);
  LiteViewer?.setPartGizmo?.(on);
  LiteViewer?.setPartPicking?.(false);
}

// Clicking a part in the list: Grab › Part with that part selected
function gpEnterPartMode() {
  const card = $("card-parts");
  if (card && card.classList.contains("is-collapsed") && typeof setStageCardCollapsed === "function") {
    setStageCardCollapsed(card, false);
  }
  if (uiState.grabMode !== "part") setGrabMode("part");
  if (uiState.editTool !== "sculpt_grab") setActiveEditTool("sculpt_grab");
}

function renderPartsCard() {
  const card = $("card-parts");
  if (!card || !$("btn-parts-detect")) return;
  const st = partsUi.st;
  const found = gpFound();
  const eng = (st && st.parts) || [];
  const view = gpViewParts();
  const locked = uiState.busy || partsUi.inFlight;
  const det = $("btn-parts-detect");
  det.disabled = locked || !(st && st.has_mesh);
  det.textContent = "Find Parts";
  det.title = found ? "Re-detect loose pieces (asks before replacing names and roles)" : "";
  $("btn-parts-merge").disabled = locked || !found || partsUi.sel.length < 2;
  $("btn-parts-split").disabled = locked || !found || partsUi.sel.length !== 1;

  const hint = $("parts-hint");
  if (!st || !st.has_mesh) hint.textContent = "";
  else if (found && eng.length === 1) hint.textContent = "Single piece";
  else if (st.reconciled) hint.textContent = "Parts refreshed";
  else hint.textContent = "";
  if (typeof renderSuggestCutsButton === "function") renderSuggestCutsButton(); // SUGGEST-CUTS
  syncSuggestedPartNames(st);

  renderPartsList(view, found, locked);
  renderPartEditor(locked);

  const sum = $("parts-summary");
  const ri = st && st.rig_info;
  if (found && ri) {
    const anims = ri.animations || [];
    sum.textContent = anims.length ? `Clips: ${anims.map(clipDisplayName).join(", ")}` : "";
    sum.title = (st.notes || ri.notes || []).filter(Boolean).join("\n");
  } else {
    sum.textContent = "";
    sum.title = "";
  }
  const rigSel = $("export-prop-rig");
  if (rigSel && st && st.export_mode && document.activeElement !== rigSel) rigSel.value = st.export_mode;
  gpSyncOpts();
}

function renderPartsList(view, found, locked) {
  const list = $("parts-list");
  list.innerHTML = "";
  list.hidden = !view.length;
  const eng = found ? new Map(partsShownParts().map((p) => [p.id, p])) : new Map();
  const root = found && partsUi.st ? partsUi.st.root : null;
  view.forEach((v) => {
    const p = eng.get(v.id);
    const row = document.createElement("div");
    row.className = "parts-row";
    row.dataset.partId = v.id;
    row.setAttribute("role", "option");
    const sel = partsUi.sel.includes(v.id);
    row.setAttribute("aria-selected", sel ? "true" : "false");
    row.classList.toggle("selected", sel);
    row.classList.toggle("primary", v.id === partsUi.primary);
    row.classList.toggle("gone", !!v.removed);
    row.draggable = !locked && !!p && v.id !== root;
    const name = document.createElement("span");
    name.className = "parts-row-name";
    name.textContent = gpName(v.name);
    const role = document.createElement("span");
    role.className = "parts-row-role";
    role.textContent = v.removed ? "deleted" : gpRoleLabel(p ? p.role : null).toLowerCase();
    row.append(name, role);
    row.addEventListener("click", (e) => {
      const additive = e.ctrlKey || e.metaKey || e.shiftKey;
      gpEnterPartMode();
      if (!additive && partsUi.sel.length === 1 && partsUi.sel[0] === v.id) return gpSelect(null); // click again: let go
      gpSelect(v.id, additive);
    });
    row.addEventListener("mouseenter", () => row.classList.add("hover"));
    row.addEventListener("mouseleave", () => row.classList.remove("hover"));
    if (p) {
      row.addEventListener("dragstart", (e) => {
        partsUi.dragId = p.id;
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData("text/plain", p.id);
        row.classList.add("dragging");
      });
      row.addEventListener("dragend", () => {
        partsUi.dragId = null;
        row.classList.remove("dragging");
        list.querySelectorAll(".drop-target").forEach((el) => el.classList.remove("drop-target"));
      });
      row.addEventListener("dragover", (e) => {
        if (!partsUi.dragId || partsUi.dragId === p.id) return;
        e.preventDefault();
        row.classList.add("drop-target");
      });
      row.addEventListener("dragleave", () => row.classList.remove("drop-target"));
      row.addEventListener("drop", (e) => {
        e.preventDefault();
        row.classList.remove("drop-target");
        const src = partsUi.dragId || e.dataTransfer.getData("text/plain");
        partsUi.dragId = null;
        if (!src || src === p.id) return;
        const srcName = (partsById(src) || {}).name || "Part";
        partsPost("prop.parts_edit", { parts: [{ id: src, parent: p.id }] }, { toast: `${srcName} now moves with ${p.name}` });
      });
    }
    list.appendChild(row);
  });
}

// The options row of Grab › Part: the selected part's name, Role, Delete and More, or (nothing selected)
// Find Parts and the part count
function gpSyncOpts() {
  const none = $("grab-part-none");
  const selBox = $("grab-part-sel");
  if (!none || !selBox) return;
  const inPart = gpInPartMode();
  const vs = LiteViewer?.getPartToolState?.() || { parts: [] };
  const v = vs.sel ? vs.parts.find((p) => p.id === vs.sel) : null;
  none.hidden = !inPart || !!v;
  selBox.hidden = !inPart || !v;
  const n = vs.parts.length;
  $("grab-part-count").textContent = `${n} part${n === 1 ? "" : "s"}`;
  const st = partsUi.st;
  if (!v) return;
  $("grab-part-name").textContent = gpName(v.name);
  const resetXformBtn = $("btn-part-reset-xform");
  if (resetXformBtn) resetXformBtn.disabled = !!uiState.busy || !vs.selMoved || !!v.removed;
  const delBtn = $("btn-part-delete");
  if (v.removed) {
    delBtn.textContent = "Restore";
    delBtn.classList.remove("danger");
    delBtn.disabled = !!uiState.busy;
  } else {
    delBtn.textContent = "Delete";
    delBtn.classList.add("danger");
    delBtn.disabled = !!uiState.busy || vs.parts.filter((p) => !p.removed).length < 2; // the last part stays
  }
  const roleSel = $("part-role");
  const roles = ((st && st.roles) || []).filter((r) => r.id !== "root");
  if (roleSel.options.length !== roles.length) {
    roleSel.innerHTML = "";
    roles.forEach((r) => roleSel.add(new Option(r.id === "none" ? "Still" : r.label, r.id)));
  }
  const p = gpFound() ? partsById(v.id) : null;
  if (document.activeElement !== roleSel) roleSel.value = p && p.role !== "root" ? p.role : "none";
  roleSel.disabled = !!uiState.busy || partsUi.inFlight || !!v.removed || !!(p && p.role === "root") || !(st && st.has_mesh);
  roleSel.title = p && p.role === "root" ? "The base the other parts hang on" : "";
  $("part-name-wrap").hidden = !p;
  $("part-motion-fields").hidden = !gpMoves(p);
  $("btn-part-reset").parentElement.hidden = !p;
}

let _partRoleSavedTimer = null;
function flashPartRoleSaved() {
  const el = $("part-role-saved");
  if (!el) return;
  el.hidden = false;
  if (_partRoleSavedTimer) clearTimeout(_partRoleSavedTimer);
  _partRoleSavedTimer = setTimeout(() => {
    el.hidden = true;
    _partRoleSavedTimer = null;
  }, 1800);
}

async function gpSetRole(role) {
  const vs = LiteViewer?.getPartToolState?.() || {};
  if (!vs.sel) return;
  if (gpFound() && partsById(vs.sel)) {
    partsUi.primary = vs.sel;
    await partsUpdate({ role }); // the Role box and the list show it
    gpSyncPivot();
    flashPartRoleSaved();
    return;
  }
  // a loose piece on a prop whose parts aren't found yet: find them (all still), then give this one its role
  const at = vs.selCenter;
  const res = await partsPost("prop.parts_detect", { guess_roles: false }, { busyLabel: "Finding parts…" });
  const parts = (res && res.parts_state && res.parts_state.parts) || [];
  if (!parts.length || !at) return gpSyncOpts();
  let best = null;
  let bd = Infinity;
  parts.forEach((p) => {
    const c = (p.stats && p.stats.center) || p.pivot;
    if (!c) return;
    const d = Math.hypot(c[0] - at[0], c[1] - at[1], c[2] - at[2]);
    if (d < bd) {
      bd = d;
      best = p;
    }
  });
  if (!best) return;
  gpSelect(best.id);
  if (best.role === "root") return;
  partsUi.primary = best.id;
  await partsUpdate({ role });
  gpSyncPivot();
  flashPartRoleSaved();
}

function gpNudge() {
  const num = (id, def = 0) => {
    const raw = $(id) ? Number($(id).value) : def;
    return Number.isFinite(raw) ? raw : def;
  };
  const mv = [num("part-move-x") / 100, num("part-move-y") / 100, num("part-move-z") / 100];
  const turn = [num("part-turn-x"), num("part-turn-y"), num("part-turn-z")];
  const sc = [
    Math.max(0.05, num("part-scale-x", 100) / 100),
    Math.max(0.05, num("part-scale-y", 100) / 100),
    Math.max(0.05, num("part-scale-z", 100) / 100),
  ];
  ["part-move-x", "part-move-y", "part-move-z", "part-turn-x", "part-turn-y", "part-turn-z"].forEach((id) => {
    if ($(id)) $(id).value = "0";
  });
  ["part-scale-x", "part-scale-y", "part-scale-z"].forEach((id) => {
    if ($(id)) $(id).value = "100";
  });
  const hasScale = sc.some((x) => Math.abs(x - 1) > 1e-4);
  if (!mv.some((x) => x) && !turn.some((x) => x) && !hasScale) return;
  LiteViewer?.nudgeToolPart?.(null, mv, turn, hasScale ? sc : undefined);
}

function gpResetTransform() {
  if (uiState.busy) return false;
  return !!LiteViewer?.resetToolPartTransform?.(null);
}

function gpDelete() {
  const vs = LiteViewer?.getPartToolState?.();
  if (!vs || !vs.sel || uiState.busy) return false;
  if (vs.parts.filter((p) => !p.removed).length < 2) return false; // the last part stays
  return !!LiteViewer.deleteToolPart(vs.sel);
}

function gpToggleDelete() {
  const vs = LiteViewer?.getPartToolState?.();
  if (!vs || !vs.sel || uiState.busy) return false;
  const v = vs.parts.find((p) => p.id === vs.sel);
  if (v && v.removed) return !!LiteViewer.restoreToolPart?.(vs.sel);
  return gpDelete();
}

async function gpFindParts() {
  const has = partsUi.st && partsUi.st.has_parts;
  if (has) {
    const pick = await askChoice({
      title: "Find parts again?",
      message: ["Names, roles and pivots start over."],
      choices: [CHOICE_CANCEL, { id: "yes", label: "Find Again", primary: true, danger: true }],
    });
    if (pick !== "yes") return;
  }
  gpSelect(null);
  partsHistClear();
  const res = await partsPost("prop.parts_detect", { guess_roles: partsGuessRoles() }, { busyLabel: "Finding parts…" });
  if (res && res.parts_state) {
    const n = (res.parts_state.parts || []).length;
    toast(`${n} part${n === 1 ? "" : "s"} found`);
  }
}
// ==== /GRAB-PART ====

function renderPartEditor(locked) {
  const p = gpFound() ? partsById(partsUi.primary) : null;
  if (!p) return;
  const st = partsUi.st;
  const isRoot = p.id === st.root;
  const setVal = (id, v) => {
    const el = $(id);
    if (el && document.activeElement !== el) el.value = v;
  };
  setVal("part-name", gpName(p.name));
  const parSel = $("part-parent");
  parSel.innerHTML = "";
  if (isRoot) parSel.add(new Option("Nothing", ""));
  else {
    const desc = new Set([p.id]);
    let grew = true;
    while (grew) {
      grew = false;
      st.parts.forEach((q) => {
        if (q.parent && desc.has(q.parent) && !desc.has(q.id)) {
          desc.add(q.id);
          grew = true;
        }
      });
    }
    st.parts.filter((q) => !desc.has(q.id)).forEach((q) => parSel.add(new Option(gpName(q.name), q.id)));
  }
  parSel.value = p.parent || "";
  parSel.disabled = locked || isRoot;
  setVal("part-axis-preset", p.axis_preset || "custom");
  $("part-axis-readout").textContent = partsAxisLabel(p.axis);
  const lim = p.limits || {};
  const spinner = partsIsSpinner(p);
  document.querySelectorAll(".part-lim-angle").forEach((el) => (el.hidden = spinner));
  document.querySelectorAll(".part-lim-rpm").forEach((el) => (el.hidden = !spinner));
  setVal("part-lim-min", Number(lim.min ?? 0));
  setVal("part-lim-max", Number(lim.max ?? 0));
  setVal("part-lim-rpm", Number(lim.rpm ?? 0));
  setVal("part-chain", String(p.chain || 1));
  const pv = p.pivot || [0, 0, 0];
  $("part-pivot-readout").textContent = `${pv.map((v) => Number(v).toFixed(2)).join(", ")}${p.custom && p.custom.pivot ? " · moved" : ""}`;
  $("btn-part-pivot-auto").disabled = locked || !(p.custom && p.custom.pivot);
  $("part-reason").textContent = p.reason && p.role !== "none" && p.role !== "root" ? p.reason : "";
  const test = $("part-test");
  let lo = Number(lim.min ?? 0);
  let hi = Number(lim.max ?? 0);
  if (spinner || isRoot || (lo === 0 && hi === 0)) {
    lo = -180;
    hi = 180;
  }
  test.min = String(Math.min(lo, 0));
  test.max = String(Math.max(hi, 0));
  $("part-test-val").textContent = `${test.value}°`;
  ["part-name", "part-axis-preset", "part-lim-min", "part-lim-max", "part-lim-rpm", "part-chain", "btn-part-reset"].forEach((id) => {
    if ($(id)) $(id).disabled = locked;
  });
  document.querySelectorAll("[data-part-axis]").forEach((b) => (b.disabled = locked));
  test.disabled = !st.baked;
}

function initPartsCard() {
  if (!$("card-parts") || !$("btn-parts-detect") || $("card-parts").dataset.partsReady) return;
  $("card-parts").dataset.partsReady = "1";
  $("btn-parts-detect").onclick = gpFindParts; // GRAB-PART
  if ($("btn-part-reset-xform")) $("btn-part-reset-xform").onclick = gpResetTransform;
  $("btn-part-delete").onclick = gpToggleDelete;
  ["part-move-x", "part-move-y", "part-move-z", "part-turn-x", "part-turn-y", "part-turn-z", "part-scale-x", "part-scale-y", "part-scale-z"].forEach((id) => {
    if (!$(id)) return;
    $(id).onchange = gpNudge;
    $(id).onkeydown = (e) => {
      if (e.key === "Enter") e.target.blur();
    };
  });
  LiteViewer.onPartToolSelect = (id) => gpSelect(id);
  LiteViewer.onPartToolChanged = (st) => {
    // while a part is dragged, the hint slot reads how far it has gone (or turned)
    const hint = $("touchup-hint");
    if (st && st.dragging) {
      if (hint && st.dragLabel) {
        hint.textContent = st.dragLabel;
        hint.classList.add("live");
      }
      return;
    }
    if (hint && hint.classList.contains("live")) {
      hint.classList.remove("live");
      hint.textContent = touchupHint(uiState.editTool, uiState.knifeOn);
    }
    renderPartsCard();
  };
  $("btn-parts-merge").onclick = () => partsPost("prop.parts_merge", { ids: partsUi.sel }, { toast: "Parts merged" });
  $("btn-parts-split").onclick = () => partsPost("prop.parts_split", { id: partsUi.sel[0] }, { toast: "Part split" });
  $("part-name").onchange = (e) => partsUpdate({ name: e.target.value });
  $("part-name").onkeydown = (e) => {
    if (e.key === "Enter") e.target.blur();
  };
  $("part-role").onchange = (e) => gpSetRole(e.target.value); // GRAB-PART
  $("part-parent").onchange = (e) => partsUpdate({ parent: e.target.value });
  $("part-axis-preset").onchange = (e) => partsUpdate({ axis_preset: e.target.value });
  const limits = () => {
    const p = partsById(partsUi.primary);
    if (!p) return;
    const lim = partsIsSpinner(p) ? { rpm: Number($("part-lim-rpm").value) } : { min: Number($("part-lim-min").value), max: Number($("part-lim-max").value) };
    partsUpdate({ limits: lim });
  };
  ["part-lim-min", "part-lim-max", "part-lim-rpm"].forEach((id) => ($(id).onchange = limits));
  $("part-chain").onchange = (e) => partsUpdate({ chain: Number(e.target.value) });
  document.querySelectorAll("[data-part-axis]").forEach((btn) => {
    btn.onclick = () => {
      const p = partsById(partsUi.primary);
      if (!p) return;
      const k = btn.dataset.partAxis;
      if (k === "auto") {
        const def = ((partsUi.st.role_defaults || {})[p.role] || {}).axis_preset || "hinge_auto";
        partsUpdate({ axis_preset: def });
        return;
      }
      const i = "xyz".indexOf(k);
      const cur = p.axis || [0, 1, 0];
      const sign = Math.abs(cur[i]) > 0.999 && cur[i] > 0 ? -1 : 1; // a second click flips the sign
      const axis = [0, 0, 0];
      axis[i] = sign;
      partsUpdate({ axis });
    };
  });
  $("btn-part-pivot-auto").onclick = () => partsUi.primary && partsMovePivot(partsUi.primary, { pivot_auto: true });
  $("btn-part-reset").onclick = () => partsUpdate({ reset: true }, { toast: "Part reset to the detected guesses" });
  const test = $("part-test");
  test.oninput = () => {
    $("part-test-val").textContent = `${test.value}°`;
    if (partsUi.primary) LiteViewer.setPartTestAngle(partsUi.primary, Number(test.value));
  };
  test.ondblclick = () => {
    test.value = "0";
    $("part-test-val").textContent = "0°";
    LiteViewer.resetPartTest();
  };
  const rigSel = $("export-prop-rig");
  if (rigSel) {
    rigSel.addEventListener("change", () => {
      if (partsUi.st && partsUi.st.has_parts) partsPost("prop.parts_edit", { export_mode: rigSel.value, bake: false }, { quiet: true });
    });
  }

  LiteViewer.onPartPivotDragged = (id, xyz) => {
    partsUi.primary = id;
    partsMovePivot(id, { pivot: xyz });
  };
  LiteViewer.onPartPicked = (id, info) => {
    if (!partsIsProp()) return;
    const additive = !!(info && info.additive);
    if (!id) {
      if (!additive && partsUi.sel.length) gpSelect(null); // a click on empty space clears the selection
      return;
    }
    gpSelect(id, additive);
    const row = document.querySelector(`#parts-list [data-part-id="${id}"]`);
    if (row && row.scrollIntoView) row.scrollIntoView({ block: "nearest" });
  };
  LiteViewer.onPartsStoppedAnimation = () => {
    const sel = $("anim-select");
    if (sel) sel.value = "bind";
    syncAnimTransport();
  };

  // Refresh after every model (re)load and when a job finishes.
  const prevLoaded = LiteViewer.onModelLoaded;
  LiteViewer.onModelLoaded = (info) => {
    if (typeof prevLoaded === "function") prevLoaded(info);
    gpFeedViewer(); // GRAB-PART: the new model's parts
    if (partsUi.skipFetch) {
      partsUi.skipFetch = false;
      renderPartsCard();
      return;
    }
    partsQueueFetch();
  };
  partsQueueFetch(400);
}

// "Use Suggested": offers the part names the app found, as long as some differ.
function syncSuggestedPartNames(partsState) {
  const bar = $("parts-names-bar");
  const cnt = $("parts-names-count");
  const btn = $("btn-parts-use-suggested");
  if (!bar || !cnt || !btn) return;
  const sug = (partsState && partsState.suggested_names) || {};
  const parts = (partsState && partsState.parts) || [];
  const updates = [];
  for (const p of parts) {
    const target = sug[p.id];
    if (!p.custom?.name && target && target !== p.name) updates.push({ id: p.id, name: target });
  }
  bar.hidden = updates.length === 0;
  cnt.textContent = `${updates.length} to name`;
  btn.onclick = async () => {
    if (!updates.length) return;
    await partsPost("prop.parts_edit", { parts: updates });
  };
}

/* ==== SUGGEST-CUTS: Parts card "Suggest Cuts" ==== */
// The shape model welds a turret to its hull or a lid to its chest, so Detect Parts finds one
// piece. GET /props/parts/suggest-cuts proposes knife cuts (turret ring, barrel root, lid seam,
// narrow necks). They are previewed as pending Cut-tool lines (the Cut tool turns on, so the
// usual corner / edge / depth handles adjust them); Apply Cuts & Detect sends them with the
// outfit's applied cuts to /mesh/knife-set (the Cut tool's own Apply path: re-carve the shape,
// rebuild the low-poly mesh, re-bake a painted texture), then runs Detect Parts.
const cutsUi = { open: false, res: null, items: [], loading: false, applying: false, sel: null, knifeByUs: false, appliedAtOpen: -1, step: "" };

function cutsWanted() {
  const parts = (partsUi.st && partsUi.st.parts) || [];
  const cat = ($("prop-category") && $("prop-category").value) || "other";
  return parts.length === 1 && (cat === "vehicle" || cat === "furniture");
}

function cutsLocked() {
  return !!(uiState.busy || partsUi.inFlight || cutsUi.loading || cutsUi.applying);
}

// Pull handle edits (and Undo Line removals) of the suggested planes back from the viewer.
function cutsSyncFromViewer() {
  if (!cutsUi.open || !uiState.knifeOn || !LiteViewer.getSuggestedKnifeCuts) return;
  const live = LiteViewer.getSuggestedKnifeCuts();
  const byId = new Map(live.map((s) => [s.id, s.data]));
  cutsUi.items.forEach((it) => {
    if (byId.has(it.id)) it.data = byId.get(it.id);
    else if (it.on && cutsUi.pushed) it.on = false; // removed in the viewer (Undo Line)
  });
}

function cutsPushToViewer() {
  if (!LiteViewer.setSuggestedKnifeCuts) return;
  if (!uiState.knifeOn) {
    setKnifeActive(true);
    cutsUi.knifeByUs = true;
  }
  LiteViewer.setSuggestedKnifeCuts(cutsUi.items.filter((it) => it.on).map((it) => ({ id: it.id, data: it.data })));
  cutsUi.pushed = true;
  if (cutsUi.sel && cutsUi.items.some((it) => it.id === cutsUi.sel && it.on)) LiteViewer.selectSuggestedKnifeCut(cutsUi.sel);
}

function cutsClose() {
  cutsSyncFromViewer();
  cutsUi.open = false;
  cutsUi.pushed = false;
  cutsUi.sel = null;
  if (LiteViewer.setSuggestedKnifeCuts) LiteViewer.setSuggestedKnifeCuts([]);
  const others = (LiteViewer.getKnifeCuts?.() || []).length;
  if (uiState.knifeOn && cutsUi.knifeByUs && !others) setKnifeActive(false);
  cutsUi.knifeByUs = false;
  renderSuggestCuts();
}

function renderSuggestCutsButton() {
  const btn = $("btn-parts-suggest");
  if (!btn) return;
  const st = partsUi.st;
  if (cutsUi.open && (!partsIsProp() || (cutsUi.res && cutsUi.res.variant !== partsOutfitId()))) cutsClose();
  btn.disabled = cutsLocked() || !(st && st.has_mesh);
  const want = cutsWanted() && !cutsUi.open;
  btn.classList.toggle("primary", want);
  btn.classList.toggle("small", !want);
  btn.textContent = cutsUi.loading ? "Looking…" : cutsUi.open ? "Suggest Again" : "Suggest Cuts";
  btn.title = !(st && st.has_mesh)
    ? `Locked: make the mesh first (step ${typeof stepNo === "function" ? stepNo("mesh", 2) : 2})`
    : "Find where fused parts meet (turret ring, gun barrel, lid seam, narrow necks) and preview cuts there";
  const hint = $("parts-hint");
  if (cutsUi.open && hint && !(partsUi.st && (partsUi.st.parts || []).length > 1)) {
    hint.textContent = cutsUi.res && !cutsUi.res.can_carve ? "Mesh can't be carved" : "";
  } else if (want && hint) {
    hint.textContent = "Single piece";
  }
}

function renderSuggestCuts() {
  renderSuggestCutsButton();
  const box = $("parts-cuts");
  if (!box) return;
  box.hidden = !cutsUi.open;
  if (!cutsUi.open || !cutsUi.res) return;
  const res = cutsUi.res;
  const locked = cutsLocked();
  const list = $("parts-cuts-list");
  list.innerHTML = "";
  list.hidden = !cutsUi.items.length;
  cutsUi.items.forEach((it) => {
    const row = document.createElement("div");
    row.className = "parts-row parts-cut-row" + (it.id === cutsUi.sel ? " selected" : "") + (it.on ? "" : " off");
    row.title = `${it.why}.${it.on ? " Click to select its plane: drag the corners / edges in the viewport to adjust it." : ""}`;
    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.checked = !!it.on;
    chk.disabled = locked;
    chk.title = "Use this cut";
    chk.onclick = (e) => e.stopPropagation();
    chk.onchange = () => {
      cutsSyncFromViewer();
      it.on = chk.checked;
      if (!it.on && cutsUi.sel === it.id) cutsUi.sel = null;
      cutsPushToViewer();
      renderSuggestCuts();
    };
    const name = document.createElement("span");
    name.className = "parts-row-name";
    name.textContent = it.label;
    const split = document.createElement("span");
    split.className = "parts-row-axis mono-dim";
    const off = Array.isArray(it.pieces) && it.pieces.length > 1 ? it.pieces.slice(1).reduce((a, b) => a + b, 0) : 0;
    split.textContent = off > 0 ? `splits off ${off < 0.01 ? "<1" : Math.round(off * 100)} %` : "no split?";
    split.title = off > 0
      ? "Share of the volume this cut separates (checked on a voxel copy of the mesh)"
      : "On a voxel copy of the mesh this cut doesn't separate anything by itself: check its plane";
    const conf = document.createElement("span");
    const c = Number(it.confidence) || 0;
    conf.className = "tag-badge " + (c >= 0.7 ? "" : c >= 0.5 ? "amber" : "muted");
    conf.textContent = c >= 0.7 ? "likely" : c >= 0.5 ? "maybe" : "unsure";
    conf.title = `Confidence ${Math.round(c * 100)} %`;
    row.append(chk, name, split, conf);
    row.onclick = () => {
      if (locked || !it.on) return;
      cutsUi.sel = cutsUi.sel === it.id ? null : it.id;
      if (cutsUi.sel) {
        if (!uiState.knifeOn) cutsPushToViewer();
        LiteViewer.selectSuggestedKnifeCut?.(cutsUi.sel);
      } else LiteViewer.selectSuggestedKnifeCut?.("");
      renderSuggestCuts();
    };
    list.appendChild(row);
  });

  const ticked = cutsUi.items.filter((it) => it.on).length;
  $("parts-cuts-pieces").textContent = cutsUi.items.length ? `${ticked} of ${cutsUi.items.length} ticked` : "";
  const lines = [];
  if (cutsUi.applying) lines.push(cutsUi.step || "Working…");
  else {
    if (!res.can_carve) lines.push(res.carve_note || "Imported mesh — cannot carve");
    if (!cutsUi.items.length) lines.push("No cuts suggested");
    (res.notes || []).forEach((n) => lines.push(n));
  }
  $("parts-cuts-hint").textContent = lines.join("\n");
  const apply = $("btn-parts-cuts-apply");
  apply.disabled = locked || !res.can_carve || !(ticked || (LiteViewer.getKnifeCuts?.() || []).length);
  apply.title = !res.can_carve
    ? "Imported meshes cannot be carved"
    : res.textured
      ? "Apply checked cuts and find parts (new cut faces get a flat fill)"
      : "Apply checked cuts and find parts";
  $("btn-parts-cuts-close").disabled = cutsUi.applying;
}

async function cutsSuggest() {
  if (cutsLocked() || uiState.busy) return;
  cutsUi.loading = true;
  setBusy(true, "Looking for cut lines…", "parts");
  renderSuggestCuts();
  let res = null;
  try {
    res = await runEditorJob("Looking for cut lines…", "prop.parts_suggest_cuts", { variant: partsOutfitId() });
    if (res?.interrupted) {
      notifyStopped();
      res = null;
    }
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    cutsUi.loading = false;
    setBusy(false);
  }
  if (!res) return renderSuggestCuts();
  if (cutsUi.open) cutsClose();
  cutsUi.res = res;
  cutsUi.items = (res.cuts || []).map((c) => ({
    id: c.id, label: c.label, why: c.why, confidence: c.confidence, pieces: c.pieces, expect: c.expect,
    data: { ...c.cut }, on: !!c.default_on,
  }));
  cutsUi.open = true;
  cutsUi.sel = null;
  cutsUi.appliedAtOpen = activeKnifeApplied();
  if (cutsUi.items.length) cutsPushToViewer();
  renderSuggestCuts();
  const n = cutsUi.items.length;
  toast(n ? `${n} cut${n === 1 ? "" : "s"} suggested: ${cutsUi.items.map((it) => it.label).join(", ")}` : "No clear place to cut found.", !n);
}

function cutsApply() {
  return guardInFlight("cutsApply", cutsApplyRun); // BUGBASH-F12: awaits before cutsUi.applying / busy
}
async function cutsApplyRun() {
  const res = cutsUi.res;
  if (!res || cutsLocked()) return;
  if (!res.can_carve) return toast(res.carve_note || "This mesh can't be carved.", true);
  cutsSyncFromViewer();
  const n = LiteViewer.getKnifeCuts().length;
  if (!n) return toast("Tick at least one cut (or draw one with the Cut tool).", true);
  const all = knifeApplyPayload();
  if (res.textured) {
    const pick = await askChoice({
      title: "Cut the textured mesh?",
      message: ["New cut faces get a flat fill; touch them up with Fill."],
      choices: [CHOICE_CANCEL, { id: "go", label: "Apply Cuts & Find Parts", primary: true }],
    });
    if (!pick) return;
  }
  if (!(await confirmMeshReplace("Applying cuts", { rebuildsLp: true, applies: ["app:knife"] }))) return; // SAFE-OPS-UI (C2)
  cutsUi.applying = true;
  cutsUi.step = "Cutting mesh…";
  renderSuggestCuts();
  try {
    const cutOut = await runKnifeRequest(
      "/mesh/knife-set",
      { cuts: all, variant: uiState.activeOutfit },
      "Cutting mesh…"
    );
    if (!cutOut || cutOut.interrupted) {
      if (cutOut?.interrupted) notifyStopped();
      return;
    }
    cutsUi.step = "Finding parts…";
    renderSuggestCuts();
    cutsUi.knifeByUs = uiState.knifeOn || cutsUi.knifeByUs;
    cutsUi.applying = false;
    cutsClose();
    clearTimeout(partsUi.fetchTimer);
    partsUi.sel = [];
    partsUi.primary = null;
    const det = await partsPost("prop.parts_detect", { guess_roles: partsGuessRoles() }, { busyLabel: "Finding parts…" });
    const parts = (det && det.parts_state && det.parts_state.parts) || [];
    const names = parts.map((p) => `${p.name} (${partsRoleLabel(p.role)})`).join(", ");
    toast(
      `${n} cut${n === 1 ? "" : "s"} applied · ${parts.length} part${parts.length === 1 ? "" : "s"} found${names ? `: ${names}` : ""}`,
      parts.length < 2
    );
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    cutsUi.applying = false;
    cutsUi.step = "";
    renderSuggestCuts();
    renderPartsCard();
  }
}

function initSuggestCuts() {
  if (!$("btn-parts-suggest") || $("btn-parts-suggest").dataset.cutsReady) return;
  $("btn-parts-suggest").dataset.cutsReady = "1";
  $("btn-parts-suggest").onclick = cutsSuggest;
  $("btn-parts-cuts-apply").onclick = cutsApply;
  $("btn-parts-cuts-close").onclick = cutsClose;
  // Handle drags end on pointerup in the viewer: read the edited planes back afterwards.
  const vp = $("viewport");
  if (vp) vp.addEventListener("pointerup", () => cutsUi.open && setTimeout(() => (cutsSyncFromViewer(), renderSuggestCuts()), 0), true);
  // A mesh reload clears pending lines: put the suggestions back, unless cuts were applied
  // meanwhile with the Cut tool's own Apply (then the suggestions are stale).
  const prevLoaded = LiteViewer.onModelLoaded;
  LiteViewer.onModelLoaded = (info) => {
    if (typeof prevLoaded === "function") prevLoaded(info);
    if (!cutsUi.open || cutsUi.applying) return;
    if (activeKnifeApplied() !== cutsUi.appliedAtOpen) {
      cutsClose();
      return;
    }
    if (cutsUi.pushed && uiState.knifeOn) setTimeout(cutsPushToViewer, 0);
  };
  renderSuggestCuts();
}
/* ==== /SUGGEST-CUTS ==== */
