/* Universal project lifecycle, pending-edit guards, choice dialog & Ctrl+S versioning. */

function noteProjectStatus(_path, _method, data) {
  const p = data && typeof data.project === "object" && data.project ? data.project : null;
  if (p) {
    const pPath = p.path || "";
    const pName = p.name || p.title || (pPath ? pPath.split("/").pop() : "");
    const pFolder = p.folder ?? (pPath.includes("/") ? pPath.slice(0, pPath.lastIndexOf("/")) : "");
    const pExists = "exists" in p ? !!p.exists : Boolean(pPath);
    uiState.project = { name: pName, path: pPath, folder: pFolder, exists: pExists };
    renderProjectStatus();
  }
}

function uiPendingEditCount() {
  let n = 0;
  if (typeof window.psPendingAllKeys === "function") {
    n += window.psPendingAllKeys().length;
  }
  if (typeof xsAllPendingCount === "function") {
    n += xsAllPendingCount();
  }
  return n;
}

// Keep the studio informed while the window holds edits waiting for Apply.
const pendingReport = { path: "", sent: -1, at: 0 };
async function reportPendingEdits() {
  const path = uiState.project?.path;
  if (!path) return;
  const count = uiPendingEditCount();
  const now = Date.now();
  if (path === pendingReport.path && count === pendingReport.sent && now - pendingReport.at < 20000) return;
  Object.assign(pendingReport, { path, sent: count, at: now });
  try {
    await api("/projects/pending", { method: "POST", body: JSON.stringify({ path, count }) });
  } catch (_) {
    if (pendingReport.at === now) pendingReport.sent = -1;
  }
}
setInterval(reportPendingEdits, 2000);

function renderProjectStatus() {
  const p = uiState.project || {};
  const chip = $("project-chip");
  if (chip) {
    const nameEl = $("project-chip-name");
    if (nameEl) nameEl.textContent = p.name || "";
    chip.title = p.name || "";
    chip.hidden = !p.name;
  }
  const saved = $("project-saved");
  if (saved) saved.hidden = !p.exists;
}

// In-page choice dialog (Confirm / Discard / Apply / Rename).
// Resolves the picked choice id, or null for Cancel / Esc. With `input`, resolves { id, value } or null.
let choiceActiveFinish = null;
function askChoice({ title = "Confirm", message = "", choices = [], input = null } = {}) {
  if (choiceActiveFinish) choiceActiveFinish(null);
  return new Promise((resolve) => {
    const overlay = $("choice-modal-overlay");
    if (!overlay) {
      const ok = confirm([title, ...(Array.isArray(message) ? message : [message])].filter(Boolean).join("\n\n"));
      const def = choices.find((c) => c.primary) || choices[choices.length - 1];
      resolve(ok && def ? (input ? { id: def.id, value: input.value || "" } : def.id) : null);
      return;
    }
    $("choice-modal-title").textContent = title;
    const msgEl = $("choice-modal-msg");
    msgEl.innerHTML = "";
    (Array.isArray(message) ? message : [message]).filter(Boolean).forEach((line) => {
      const p = document.createElement("p");
      p.textContent = line;
      msgEl.appendChild(p);
    });
    const inp = $("choice-modal-input");
    inp.hidden = !input;
    if (input) {
      inp.value = input.value || "";
      inp.placeholder = input.placeholder || "";
    }
    const actions = $("choice-modal-actions");
    actions.innerHTML = "";
    const primary = choices.find((c) => c.primary) || null;
    const finish = (id) => {
      if (choiceActiveFinish !== finish) return;
      choiceActiveFinish = null;
      overlay.hidden = true;
      document.removeEventListener("keydown", onKey, true);
      if (id === null || id === undefined) resolve(null);
      else resolve(input ? { id, value: inp.value.trim() } : id);
    };
    const onKey = (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        finish(null);
      } else if (e.key === "Enter" && input && primary && document.activeElement === inp) {
        e.preventDefault();
        e.stopPropagation();
        finish(primary.id);
      }
    };
    choices.forEach((c) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "small" + (c.primary ? " primary" : "") + (c.danger ? " danger" : "");
      b.textContent = c.label;
      if (c.title) b.title = c.title;
      b.onclick = () => finish(c.id);
      actions.appendChild(b);
    });
    overlay.hidden = false;
    choiceActiveFinish = finish;
    document.addEventListener("keydown", onKey, true);
    if (input) {
      inp.focus();
      inp.select();
    } else {
      (actions.querySelector(".primary") || actions.lastElementChild)?.focus();
    }
  });
}

const CHOICE_CANCEL = { id: null, label: "Cancel" };

async function confirmLeaveProject(action) {
  if (typeof agentJobBlocks === "function" && (await agentJobBlocks())) return false;
  const n = uiPendingEditCount();
  if (!n) return true;
  const pick = await askChoice({
    title: "Apply your edits?",
    message: [`${n} edit${n === 1 ? " is" : "s are"} waiting for Apply. ${action} leaves this project.`],
    choices: [
      CHOICE_CANCEL,
      { id: "discard", label: "Discard Edits", danger: true },
      { id: "apply", label: "Apply & Continue", primary: true },
    ],
  });
  if (!pick) return false;
  if (pick === "apply") return await applyAllPendingEdits();
  if (typeof window.psPendingDiscardAll === "function") window.psPendingDiscardAll();
  if (typeof xsDiscardAllPending === "function") xsDiscardAllPending();
  return true;
}

async function applyAllPendingEdits() {
  if (typeof xsApplyAllPending === "function" && !(await xsApplyAllPending())) return false;
  if (typeof window.psPendingApplyAll === "function") {
    return await window.psPendingApplyAll();
  }
  return true;
}

async function startNewProject(newKind, folder = "", initialize = null) {
  const kindInfo = typeof shellKindInfo === "function" ? shellKindInfo(newKind) : null;
  const kindLabel = (kindInfo && kindInfo.label) || newKind || "project";
  setBusy(true, `Starting new ${kindLabel.toLowerCase()}…`);
  try {
    await api("/projects/create", { method: "POST", body: JSON.stringify({ kind: newKind, folder: folder || "" }) });
    if (initialize) await initialize().catch(err => toast(err.message, true));
    const st = await api("/state");
    await applySessionSnapshot(st, true);
    if (kindInfo && kindInfo.default_screen && document.querySelector(`[data-mode-panel="${CSS.escape(kindInfo.default_screen)}"]`)) {
      setStudioMode(kindInfo.default_screen);
    }
    toast(newKind === "prop" ? "Started a new prop / vehicle." : `Started new ${kindLabel.toLowerCase()}.`);
    return true;
  } catch (err) {
    toast(err.message, true);
    return false;
  } finally {
    setBusy(false);
  }
}

async function confirmDelete({ title, lines = [], label = "Delete" }) {
  const pick = await askChoice({
    title,
    message: lines,
    choices: [CHOICE_CANCEL, { id: "delete", label, danger: true, primary: true }],
  });
  return pick === "delete";
}

async function openProjectByPath(path) {
  setBusy(true, `Opening ${String(path).split("/").pop()}…`, "project_open");
  try {
    await api("/projects/open", { method: "POST", body: JSON.stringify({ path }) });
    const st = await api("/state");
    await showOpenedProject(st);
    return true;
  } catch (err) {
    toast(err.message, true);
    return false;
  } finally {
    setBusy(false);
  }
}

async function showOpenedProject(st) {
  await applySessionSnapshot(st, true);
  const kindInfo = typeof shellKindInfo === "function" ? shellKindInfo(uiState.kind) : null;
  if (kindInfo && kindInfo.default_screen && document.querySelector(`[data-mode-panel="${CSS.escape(kindInfo.default_screen)}"]`)) {
    setStudioMode(kindInfo.default_screen);
  }
}

async function keepProjectVersion(label = "") {
  if (uiState.busy) return null;
  if (uiPendingEditCount() && !(await applyAllPendingEdits())) return null;
  if (uiState.project && !uiState.project.exists) {
    toast("Nothing to keep yet");
    return null;
  }
  setBusy(true, "Keeping version…", "project_open");
  try {
    const out = await api("/versions/keep", {
      method: "POST",
      body: JSON.stringify({ label, by_you: true }),
    });
    if (out.kept) toast(label ? `Kept "${out.version.label}"` : `Kept a version of ${uiState.project?.name || "this project"}`);
    else if (out.renamed) toast(`No changes since the last version: named it "${out.version.label}"`);
    else toast("No changes since the last version");
    return out;
  } catch (err) {
    toast(err.message, true);
    return null;
  } finally {
    setBusy(false);
  }
}

function onProjectSaveShortcut(e) {
  if (!(e.ctrlKey || e.metaKey) || e.altKey || String(e.key).toLowerCase() !== "s") return false;
  e.preventDefault();
  e.stopPropagation();
  if (uiState.busy) return true;
  if (document.querySelector(".models-modal-overlay:not([hidden])")) return true;
  keepProjectVersion();
  return true;
}
if (window.psKeyDispatch) {
  window.psKeyDispatch.register("project-save", onProjectSaveShortcut, { phase: "capture", priority: 40 });
} else {
  window.addEventListener("keydown", onProjectSaveShortcut, true);
}
