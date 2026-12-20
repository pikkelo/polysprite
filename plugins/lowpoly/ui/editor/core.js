/* Procedural UI controller for Polysprite · Character Studio. */

const $ = (id) => document.getElementById(id);

let TPOSE_ASPECTS = [];
let DEFAULT_TPOSE_ASPECT = "1:1";
let TPOSE_RESOLUTION = null;

function tposeAspectById(id) {
  return TPOSE_ASPECTS.find((a) => a.id === id) || TPOSE_ASPECTS.find((a) => a.id === DEFAULT_TPOSE_ASPECT);
}

function tposeAspectIdForSize(w, h) {
  const nw = Number(w), nh = Number(h);
  if (!Number.isFinite(nw) || !Number.isFinite(nh) || nw <= 0 || nh <= 0) return DEFAULT_TPOSE_ASPECT;
  const exact = TPOSE_ASPECTS.find((a) => a.width === nw && a.height === nh);
  if (exact) return exact.id;
  const ratio = nw / nh;
  let best = tposeAspectById(DEFAULT_TPOSE_ASPECT), bestDiff = Infinity;
  for (const a of TPOSE_ASPECTS) {
    const d = Math.abs(a.width / a.height - ratio);
    if (d < bestDiff) { bestDiff = d; best = a; }
  }
  return best.id;
}

const DEFAULT_ANIM_LIBRARY = [
  { id: "Idle_Breathe", label: "Idle", default: true },
  { id: "Idle_Alert", label: "Combat Idle", default: true },
  { id: "Walk_Cycle", label: "Walk", default: true },
  { id: "Run_Cycle", label: "Run", default: true },
  { id: "Jump_Arc", label: "Jump", default: true },
  { id: "Fall_Loop", label: "Fall", default: false },
  { id: "Attack_Slash", label: "Slash", default: true },
  { id: "Cast_Spell", label: "Cast", default: false },
  { id: "Hurt_Flinch", label: "Hurt", default: false },
  { id: "Sit_Pose", label: "Sit", default: false },
  { id: "Wave_Hello", label: "Wave", default: true },
];

const CORE_ANIM_CLIPS = [
  "Idle_Breathe",
  "Idle_Alert",
  "Walk_Cycle",
  "Run_Cycle",
  "Jump_Arc",
  "Attack_Slash",
  "Wave_Hello",
];

const uiState = {
  kind: "character", // project kind from /state: "character" | "prop" (props & vehicles)
  busy: false,
  activeMode: "3d",
  conceptUrl: null,
  customRefUrl: null,
  conceptSize: null,
  lastSeed: null,

  character: { character_name: "", gender_tag: "1other", appearance_tags: "", notes: "" }, // POLISH-A (B1): neutral body type

  activeOutfit: "default",
  outfits: [],
  animLibrary: DEFAULT_ANIM_LIBRARY.slice(),
  selectedClips: new Set(CORE_ANIM_CLIPS),
  customAnims: [],
  wiggleActiveVerts: 0,
  activeMeshStage: null, // hp | lp | final | rigged
  loadedMeshUrl: null,
  loadedOutfitId: null,
  liveTposePreview: null, // { variantId, url } while a T-pose job runs: only that outfit's card shows it
  ghostEnabled: false,
  baseOverlayStyle: null,
  baseOverlayOpacity: 0.35,
  layeredOutfits: new Set(),
  exportBundle: "separate",
  vertexSelectShape: "box",
  vertexSelectThrough: false,
  vertexSelectClearanceMm: 4,
  vertexSelectSoftRadiusMm: 0,
  skeletonVisible: false,
  editTool: "orbit",
  hoveredJoint: null,
  mirrorX: false,
  mirrorCenter: 0,
  bucketStrength: 1.0,
  pixelPaintStrength: 1.0,
  smoothPaintStrength: 1.0,
  pixelBrushSoftness: 0,
  smoothBrushSoftness: 0,
  recentColors: [],

  normals: [],
  painted: [],
  refined: [],
  swapped: [],
  hasRefined: false,
  defaultRefinePrompt: "",
  viewMode: "painted", // refined | painted | normals
  mvPreviewOpen: false,
  mvPreviewIdx: 0,
  mvPreviewMode: "cube", // cube | flat
  paintedCameras: [], // [elev, azim] of each painted view
  busyKind: "generic", // tpose | mesh | paint | refine | export | parts | rig | garment_* | generic
  interruptedRequested: false,

  setupStatus: null,
  setupAutoOpened: false,
  setupPollTimer: null,
  setupPollInFlight: false,

  project: { name: null, path: null, folder: "", exists: false }, // mirrors state.project from the server
};


const TEXTAREA_AUTO_MAX_PX = 240;

function autoGrowTextarea(ta) {
  if (!ta || ta.tagName !== "TEXTAREA") return;
  if (ta.offsetParent === null) return;
  ta.style.height = "auto";
  const sh = ta.scrollHeight || 0;
  if (sh <= 0) {
    ta.style.height = "";
    return;
  }
  const cs = typeof getComputedStyle === "function" ? getComputedStyle(ta) : null;
  const borderExtra =
    cs && cs.boxSizing === "border-box"
      ? (parseFloat(cs.borderTopWidth) || 0) + (parseFloat(cs.borderBottomWidth) || 0)
      : 0;
  const full = sh + borderExtra;
  const next = Math.min(full, TEXTAREA_AUTO_MAX_PX);
  ta.style.height = `${next}px`;
  ta.style.overflowY = full > TEXTAREA_AUTO_MAX_PX ? "auto" : "hidden";
}

function autoGrowAllTextareas(root = document) {
  if (!root || typeof root.querySelectorAll !== "function") return;
  root.querySelectorAll("textarea").forEach(autoGrowTextarea);
}

const toast = (text, error, opts) => ps.toast(text, error, opts);
const isProp = () => uiState.kind === "prop";
const isAbortError = err => err?.name === "AbortError" || err?.code === "cancelled";
const notifyStopped = () => toast("Stopped.");
const CHOICE_CANCEL = { id: null, label: "Cancel" };

const askChoice = options => ps.confirm(options);
function setBusy(on, label = "Working…", kind = "generic") {
  uiState.localBusy = on;
  uiState.busyKind = on ? kind : "generic";
  uiState.busyLabel = label;
  syncEditorBusy();
}
function syncEditorBusy() {
  uiState.busy = !!uiState.localBusy || ps.busy();
  document.querySelectorAll('[data-lock-busy]').forEach(button => { button.disabled = uiState.busy; });
  syncLivePreviewPanels();
  syncEditorControls();
  if (typeof xsSyncMenu === "function") xsSyncMenu();
}
// Each control's owner, after the blanket busy lock above: its own readiness has the last word.
function syncEditorControls() {
  buildControl?.render();
  syncContextualBusyButtons();
  if (typeof renderPaintLayerCount === "function") renderPaintLayerCount();
  syncTouchupKnife();
  if (typeof tshOnBusy === "function") tshOnBusy(uiState.busy);
  if (typeof garmentSyncCardSummary === "function") garmentSyncCardSummary();
  if (typeof renderPartsCard === "function") renderPartsCard();
  if (typeof renderSuggestCuts === "function") renderSuggestCuts();
  window.PropsUI?.syncButtons();
}
function runEditorJob(label, action, args) {
  return ps.runJob(label, action, args, {
    toast: false, rethrow: true, syncState: false,
    onPreview(url, step, meta) {
      syncLivePreviewPanels(
        step,
        meta?.total || 0,
        url,
        meta,
        meta?.previewMeta || null
      );
    },
  });
}
const editorState = () => ps.call("character.editor_state");
const preBusyInFlight = new Set();
async function guardInFlight(key, fn) {
  if (preBusyInFlight.has(key)) return undefined;
  preBusyInFlight.add(key);
  try {
    return await fn();
  } finally {
    preBusyInFlight.delete(key);
  }
}

async function confirmMeshReplace(action, { dropsShapeEdits = false, rebuildsLp = false, switchingOutfits = false, applies = [] } = {}) {
  const { n, hasTune, hasPluginEdits, hasEdits } = pendingMeshEdits(applies);
  const has3dTouchups = n > 0;
  const o = getActiveOutfitObj();
  const cuts = dropsShapeEdits && o && o.knife_cuts > 0 ? o.knife_cuts : 0;
  const texels = dropsShapeEdits && o ? o.paint_layer_texels || 0 : 0;
  // ==== SAFE-OPS-UI (C2 / H3): everything else the rebuild / new shape drops ====
  const loss = dropsShapeEdits || rebuildsLp ? meshReplaceLosses(o, { fresh: dropsShapeEdits }) : { lost: [], notes: [] };
  if (dropsShapeEdits || rebuildsLp) {
    const ext = await outfitWarnings("mesh"); // what plugins keep on this outfit
    loss.lost.push(...ext.lost);
    if (ext.stale.length) loss.notes.push(`Out of date after this: ${ext.stale.join(", ")}.`);
  }
  if (!hasEdits && !cuts && !texels && !loss.lost.length) return true;
  // ==== /SAFE-OPS-UI ====

  const lines = [];
  const thing = uiState.kind === "prop" ? "object" : "outfit";
  if (cuts || texels || (dropsShapeEdits && loss.lost.length)) {
    const lost = [];
    if (cuts) lost.push(`${cuts} knife cut${cuts === 1 ? "" : "s"}`);
    if (texels) lost.push(`the paint layer (${Number(texels).toLocaleString("en-US")} touched-up texels)`);
    lost.push(...loss.lost); // SAFE-OPS-UI (H3)
    const list = lost.length > 1 ? `${lost.slice(0, -1).join(", ")} and ${lost[lost.length - 1]}` : lost[0];
    lines.push(`${action} builds a brand-new shape for this ${thing} and discards ${list}.`);
  }
  // ==== SAFE-OPS-UI (C2): rebuild of the low-poly mesh from the high-poly one ====
  if (rebuildsLp && loss.lost.length) {
    lines.push(`${action} rebuilds the low-poly mesh from the high-poly one. Lost: ${loss.lost.join("; ")}.`);
  }
  if (loss.lost.length) lines.push(...loss.notes);
  // ==== /SAFE-OPS-UI ====
  if (hasEdits) {
    const prefix = cuts || texels ? "You also have" : "You have";
    if (has3dTouchups && !hasTune && !hasPluginEdits) {
      lines.push(
        `${prefix} ${n ? `${n} ` : ""}unsaved 3D touch-up${n === 1 ? "" : "s"} in the 3D view: ` +
          `apply them first, or discard them.`
      );
    } else if (hasTune && !has3dTouchups && !hasPluginEdits) {
      lines.push(`${prefix} unsaved Tune settings: apply them first, or discard them.`);
    } else if (hasPluginEdits && !has3dTouchups && !hasTune) {
      lines.push(`${prefix} unsaved plugin changes: apply them first, or discard them.`);
    } else {
      const parts = [];
      if (has3dTouchups) parts.push(`${n ? `${n} ` : ""}unsaved 3D touch-up${n === 1 ? "" : "s"}`);
      if (hasTune) parts.push("unsaved Tune settings");
      if (hasPluginEdits) parts.push("unsaved plugin changes");
      const list = parts.length > 1 ? `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}` : (parts[0] || "unsaved changes");
      lines.push(`${prefix} ${list}: apply them first, or discard them.`);
    }
  }

  let choices;
  if (dropsShapeEdits || !hasEdits) {
    // Saving touch-ups first is pointless: the new shape replaces them anyway.
    // SAFE-OPS-UI (C2): no unsaved edits, only rebuild losses -> plain go / cancel.
    choices = [CHOICE_CANCEL, { id: "continue", label: `${action} Anyway`, danger: true, primary: true }];
  } else {
    choices = [
      CHOICE_CANCEL,
      { id: "discard", label: "Discard Changes", danger: true },
      { id: "save", label: "Apply & Continue", primary: true },
    ];
  }
  const unsavedTitle = hasTune && !has3dTouchups && !hasPluginEdits
    ? "Unsaved Tune settings"
    : has3dTouchups && !hasTune && !hasPluginEdits
      ? "Unsaved touch-ups"
      : "Unsaved changes";
  const discardOnSwitch = switchingOutfits && await ps.preferences.get("skipSwitchOutfit").catch(() => null) === "1";
  const pick = discardOnSwitch ? "discard" : await askChoice({
    // SAFE-OPS-UI (C2 / H3): title covers the rebuild losses too
    title: dropsShapeEdits && (cuts || texels || loss.lost.length) ? `Replace this ${thing}'s mesh?` : loss.lost.length ? "Rebuild the mesh?" : unsavedTitle,
    message: lines,
    choices,
  });
  if (!pick) return false;
  if (pick === "save") {
    if (!(await save3dEdits({ applies }))) return false;
    if (pendingMeshEdits(applies).hasEdits) {
      toast(`The changes weren't applied, so ${action} was cancelled.`, true);
      return false;
    }
  }
  if (hasEdits && pick !== "save") await discardPendingEdits();
  if (dropsShapeEdits && o) SAFE_OPS_SCULPTED.delete(o.id); // SAFE-OPS-UI (C2) / DATA-SAFETY: only a new shape drops it
  return true;
}

// What plugins say a change to an outfit loses or leaves out of date (`change`: "mesh" or "export").
async function outfitWarnings(change, oid = uiState.activeOutfit || "default") {
  try {
    const d = await ps.call("outfits.warnings", { change, variant: oid });
    return { lost: (d && d.lost) || [], stale: (d && d.stale) || [] };
  } catch (_) {
    return { lost: [], stale: [] };
  }
}

// ==== SAFE-OPS-UI (C2 / H3): what a low-poly rebuild (`fresh` = false) or a brand-new shape
// (Generate 3D Mesh / Import GLB, `fresh` = true) drops, from what the UI already knows.
// Returns { lost: [...phrases], notes: [...sentences] }; only items that apply.
const SAFE_OPS_SCULPTED = new Set(); // outfit ids with sculpt saved this session (save-edits sent positions)
function meshReplaceLosses(o, { fresh = false } = {}) {
  const lost = [];
  const notes = [];
  if (!o) return { lost, notes };
  const textured = !!(o.has_final_mesh || o.has_baked_mesh);
  const rigged = !!o.has_rigged_mesh;
  // DATA-SAFETY: saved sculpt is stored as a sculpt layer and carried onto a rebuilt low-poly mesh;
  // only a brand-new shape (or a sculpt saved before the layer existed) loses it
  const sculptCarried = !!o.sculpt_layer || SAFE_OPS_SCULPTED.has(o.id);
  const sculpted = !!o.sculpted || sculptCarried;
  const hasViews = !!o.has_views || ((o.id || "default") === (uiState.activeOutfit || "default") && (uiState.painted || []).length > 0);
  if (sculpted && (fresh || !sculptCarried)) lost.push("saved sculpt edits");
  else if (sculpted) notes.push("Saved sculpt edits are carried over onto the rebuilt mesh.");
  if (fresh) {
    if (o.rig_info && o.rig_info.has_wiggle) lost.push("the wiggle (jiggle) weights");
    if (o.has_custom_joints) lost.push("hand-placed joints");
    if (textured) lost.push("the texture (re-make it with 3 Texture)");
    if (rigged) lost.push(uiState.kind === "prop" ? "the rig (set it up again in Parts & Motion)" : "the rig (run Auto-Rig again)");
    if (o.weight_fixes && o.weight_fixes.count) notes.push("Weight fixes no longer match the new mesh.");
  } else {
    if (textured && !hasViews) lost.push("the texture and its touch-ups (no cached bake views: the texture must be re-made with 3 Texture)");
    if (rigged) notes.push("The rig is re-made automatically.");
  }
  return { lost, notes };
}
// ==== /SAFE-OPS-UI ====

async function confirmDelete({ title, lines = [], label = "Delete" }) {
  const pick = await askChoice({
    title,
    message: lines,
    choices: [CHOICE_CANCEL, { id: "delete", label, danger: true, primary: true }],
  });
  return pick === "delete";
}

function readPixelStyleAxis(inputId) {
  return clampPixelStyle($(inputId)?.value);
}

function pendingMeshEdits(applies = []) {
  const { byKey } = LiteViewer.getUnsavedEditCount();
  const n = Object.entries(byKey).reduce((sum, [key, count]) => applies.includes(key) ? sum : sum + count, 0);
  const hasTune = !!tshCount();
  const hasPluginEdits = ps.extensions.pending() > Number(ps.pending.keys("3d").includes("mesh-edits"));
  return { n, hasTune, hasPluginEdits, hasEdits: n > 0 || hasTune || hasPluginEdits };
}

function viewerHasUnsavedEdits() {
  return pendingMeshEdits().hasEdits;
}
function syncVisibility() {
  syncStyleStrengthUi();
}
function fileBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}
