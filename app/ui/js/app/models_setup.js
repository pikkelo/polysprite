/* ======================================================================== */
/* Models & Storage Setup Modal + Live Model Reload                         */
/* ======================================================================== */

async function setupApi(path, opts = {}) {
  const res = await fetch(`/api/setup${path}`, {
    headers: opts.body instanceof FormData ? {} : { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = data.detail || JSON.stringify(data);
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

function cleanBackendDisplayName(raw) {
  return String(raw || "")
    .replace(/\s*\((?:Shape|Paint|MIT|Apache[^)]*|OpenRAIL[^)]*|Tencent[^)]*|Self-Owned)\)\s*/gi, " ")
    .replace(/\s{2,}/g, " ")
    .trim();
}

// ---------------------------------------------------------------------------------------------
// Models & Storage: the groups (setup status `groups`) on the left; the picked group's state,
// files and choices on the right. The top Download takes everything the app needs; each group
// has its own; optional files (Hunyuan3D-2 Paint) download only from their own row.

const setupUi = {
  tab: "models",
  group: "pics",
  epOpen: false,
  keyShow: false,
  test: null,
  testing: false,
  downloadJobs: [],
  downloadState: null,
  savedProjectsDir: "",
};
const loraTriggersUi = { items: null, folder: "models/anima/loras/", loading: false };

function installedLoraFiles() {
  return loraTriggersUi.files?.filter(setupLoraInstalled) ?? null;
}

function installedStyleLoras() {
  return loraTriggersUi.items?.filter(item => setupLoraInstalled(item.file)) ?? null;
}

function setupLoraInstalled(file) {
  return !uiState.setupStatus?.items.some(item => !item.present && item.rel_path?.toLowerCase() === file.toLowerCase());
}

const SETUP_LORA_NAMES = {
  "loras/pixel_painterly.safetensors": "Pixel Art Painterly",
  "loras/pixel_retro.safetensors": "Pixel Art Retro",
};

const LORA_SOURCE_META = {
  builtin: { label: "Built in", cls: "amber" },
  sidecar: { label: "Sidecar", cls: "sel" },
  metadata: { label: "Metadata", cls: "dim" },
  custom: { label: "Custom", cls: "sel" },
};

async function loadLoraTriggers() {
  loraTriggersUi.loading = true;
  try {
    const trigRes = await ps.call("settings.lora_triggers.list", {}).catch(() => null);
    loraTriggersUi.items = Array.isArray(trigRes?.loras) ? trigRes.loras : [];
    loraTriggersUi.files = trigRes?.all_loras || [];
    loraTriggersUi.pixel = trigRes?.pixel_lora_file || "";
    loraTriggersUi.names = trigRes?.lora_names || {};
    if (trigRes?.folder) loraTriggersUi.folder = trigRes.folder;
  } catch (_) {
    if (loraTriggersUi.items === null) loraTriggersUi.items = [];
  } finally {
    loraTriggersUi.loading = false;
  }
  if ($("models-modal-overlay") && !$("models-modal-overlay").hidden && uiState.setupStatus) {
    setupRenderList(uiState.setupStatus);
    if (setupUi.group === "loras") setupRenderPanel(uiState.setupStatus);
  }
}

async function saveLoraTrigger(payload) {
  try {
    const res = await ps.call("settings.lora_triggers.set", payload);
    if (Array.isArray(res?.loras)) loraTriggersUi.items = res.loras;
    if (res?.folder) loraTriggersUi.folder = res.folder;
    if (uiState.setupStatus && $("models-modal-overlay") && !$("models-modal-overlay").hidden) {
      setupRenderList(uiState.setupStatus);
      if (setupUi.group === "loras") setupLorasSync();
    }
    if (typeof schedulePromptPreview === "function") schedulePromptPreview();
    return res;
  } catch (err) {
    toast(err.message, true);
    return null;
  }
}

function setupLoraApplyRow(row, item) {
  const badge = row.querySelector(".setup-lora-badge");
  const meta = LORA_SOURCE_META[item.source];
  if (badge) {
    badge.className = `tag-badge setup-lora-badge${meta ? ` ${meta.cls}` : ""}`;
    badge.textContent = meta ? meta.label : "";
    badge.hidden = !meta;
  }
  const trigInp = row.querySelector(".setup-lora-trig");
  if (trigInp && document.activeElement !== trigInp) {
    trigInp.value = item.triggers || "";
  }
  const strInp = row.querySelector(".setup-lora-str");
  if (strInp && document.activeElement !== strInp) {
    strInp.value = Number(item.strength ?? 1).toFixed(2);
  }
  const resetBtn = row.querySelector(".setup-lora-reset");
  if (resetBtn) resetBtn.disabled = !item.customized;
}

function setupLorasSync() {
  const list = $("setup-lora-list");
  const items = installedStyleLoras();
  if (!list || !Array.isArray(items)) {
    if (uiState.setupStatus) setupRenderPanel(uiState.setupStatus);
    return;
  }
  const rows = Array.from(list.querySelectorAll(".setup-lora-row"));
  const sameOrder = rows.length === items.length && rows.every((r, i) => r.dataset.loraFile === items[i].file);
  if (!sameOrder) {
    if (uiState.setupStatus) setupRenderPanel(uiState.setupStatus);
    return;
  }
  rows.forEach((row, i) => setupLoraApplyRow(row, items[i]));
}

function setupLoraRow(item) {
  const row = setupEl("div", "setup-table setup-lora-card setup-lora-row");
  row.dataset.loraFile = item.file;

  const top = setupEl("div", "setup-lora-top");
  const baseName = String(item.file || "").replace(/^loras\//i, "");
  top.append(
    setupEl("span", "setup-fnm", item.name || baseName),
    setupEl("span", "setup-path setup-lora-file", baseName),
  );
  if (Number(item.size_mb) > 0) {
    top.append(setupEl("span", "setup-size", setupMb(item.size_mb)));
  }
  const badge = setupEl("span", "tag-badge setup-lora-badge", "");
  top.append(badge);

  const ctrl = setupEl("div", "setup-lora-ctrl");

  const trigField = setupEl("label", "setup-lora-field");
  trigField.append(setupEl("span", "setup-lora-flab", "Trigger words"));
  const trigInp = setupEl("input", "setup-lora-trig");
  trigInp.type = "text";
  trigInp.spellcheck = false;
  trigInp.autocomplete = "off";
  trigInp.placeholder = "Optional trigger words";
  trigInp.setAttribute("aria-label", `Trigger words for ${item.name || baseName}`);
  trigInp.onchange = () => saveLoraTrigger({ file: item.file, triggers: trigInp.value });
  trigInp.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); trigInp.blur(); } };
  trigField.append(trigInp);

  const strField = setupEl("label", "setup-lora-field");
  strField.append(setupEl("span", "setup-lora-flab", "Strength"));
  const strWrap = setupEl("div", "setup-lora-str-wrap");
  strWrap.append(setupEl("span", "setup-lora-x", "×"));
  const strInp = setupEl("input", "setup-lora-str");
  strInp.type = "number";
  strInp.min = "0";
  strInp.max = "2";
  strInp.step = "0.05";
  strInp.setAttribute("aria-label", `Strength scale for ${item.name || baseName}`);
  strInp.onchange = () => {
    const raw = parseFloat(strInp.value);
    const clamped = Number.isFinite(raw) ? Math.max(0, Math.min(2, raw)) : 1.0;
    const rounded = Math.round(clamped * 100) / 100;
    strInp.value = rounded.toFixed(2);
    saveLoraTrigger({ file: item.file, strength: rounded });
  };
  strInp.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); strInp.blur(); } };
  strWrap.append(strInp);
  strField.append(strWrap);

  const resetBtn = setupBtn("Reset", "tiny setup-lora-reset", () => saveLoraTrigger({ file: item.file, reset: true }), {
    "data-lora-reset": item.file,
  });

  ctrl.append(trigField, strField, resetBtn);
  row.append(top, ctrl);
  setupLoraApplyRow(row, item);
  return row;
}

function setupLorasDetail(panel) {
  const head = setupEl("div", "setup-dhead");
  const titleWrap = setupEl("div", "setup-lora-headl");
  titleWrap.append(
    setupEl("h3", "", "Style LoRAs"),
    setupEl("span", "setup-path", loraTriggersUi.folder || "models/anima/loras/"),
  );
  const acts = setupEl("span", "setup-right");
  acts.append(
    setupBtn("Open Folder", "tiny", () => openAppFolder("loras"), { id: "btn-setup-loras-folder" }),
    setupBtn("Refresh", "tiny", async () => {
      await refreshSetupStatus();
      await loadLoraTriggers();
    }, { id: "btn-setup-loras-refresh" }),
  );
  head.append(titleWrap, acts);
  panel.append(head);

  const items = installedStyleLoras();
  if (items === null) {
    panel.append(setupEl("div", "setup-dim", "Reading Style LoRAs…"));
    return;
  }

  const list = setupEl("div", "setup-flist setup-lora-list");
  list.id = "setup-lora-list";
  const row = setupEl("label", "setup-table setup-lora-top setup-pixel-lora");
  const select = setupEl("select", "setup-fnm");
  const files = installedLoraFiles() || [];
  const pixel = files.includes(loraTriggersUi.pixel) ? loraTriggersUi.pixel : "";
  if (!pixel) select.add(new Option("", ""));
  const labels = files.map((file) => loraTriggersUi.names?.[file] || file);
  files.forEach((file, i) => {
    // Two files with one label stay apart by their file names.
    const shared = labels.filter((label) => label === labels[i]).length > 1;
    select.add(new Option(shared ? `${labels[i]} (${file.replace(/^loras\//, "")})` : labels[i], file));
  });
  select.value = pixel;
  select.disabled = !files.length;
  select.onchange = async () => {
    select.disabled = true;
    try {
      await ps.call("anima.pixel_lora.set", { file: select.value });
    } catch (err) {
      toast(err.message, true);
    }
    await loadLoraTriggers();
  };
  row.append(setupEl("span", "setup-fnm", "Pixel Art LoRA"), select);
  list.append(row);
  if (!files.length) {
    const empty = setupEl("div", "setup-table setup-lora-empty");
    empty.append(setupEl("div", "setup-dim", "No style LoRAs in models/anima/loras/ yet. Drop .safetensors files there and click Refresh."));
    list.append(empty);
  } else {
    items.forEach((item) => list.append(setupLoraRow(item)));
  }
  panel.append(list);
}

function setupMb(mb) {
  const n = Number(mb) || 0;
  return n >= 1000 ? `${(n / 1024).toFixed(1)} GB` : `${Math.round(n)} MB`;
}

function setupEl(tag, cls = "", text = null) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== null) e.textContent = text;
  return e;
}

function setupBtn(label, cls, onClick, attrs = {}) {
  const b = setupEl("button", cls, label);
  b.type = "button";
  b.onclick = onClick;
  for (const [k, v] of Object.entries(attrs)) b.setAttribute(k, v);
  return b;
}

function setupBar(pct) {
  const bar = setupEl("span", "setup-bar");
  const fill = document.createElement("i");
  fill.style.width = `${(Math.max(0, Math.min(1, pct)) * 100).toFixed(1)}%`;
  bar.appendChild(fill);
  return bar;
}

// The group's files: [{id, name, path, mb, present, downloadable, wanted, damaged}], and its optional ones.
// wanted: the app uses it (a required file, a downloadable model, the active backend; the language model
// only while something uses it).
function setupGroupFiles(st, gid) {
  const files = [];
  const optional = [];
  const seen = new Set();
  (st.items || []).forEach((it) => {
    if (it.group !== gid || seen.has(it.id)) return;
    seen.add(it.id);
    const f = { id: it.id, model_id: it.model_id || "", owner: it.owner || "", group: it.group, name: cleanBackendDisplayName(it.name), path: it.display_path || it.rel_path, mb: Number(it.size_mb) || 0, present: !!it.present,
                downloadable: it.downloadable !== false, damaged: !!it.damaged, sources: it.sources,
                wanted: gid === "llm"
                  ? Boolean(it.model_id) && (!llmUi.cfg || llmUi.cfg.default === llmUi.cfg.app_key)
                  : !!it.required || it.downloadable !== false };
    (it.optional ? optional : files).push(f);
  });
  (st.backends || []).forEach((b) => {
    if (b.group !== gid || seen.has(b.item_id)) return;
    seen.add(b.item_id);
    const f = { id: b.item_id, model_id: b.item_id || "", owner: b.owner || "", group: b.group, name: cleanBackendDisplayName(b.ui_label || b.name), path: b.rel_path, mb: Number(b.size_mb) || 0, present: !!b.present,
                downloadable: !!b.downloadable, wanted: !!b.active, damaged: false };
    (b.optional ? optional : files).push(f);
  });
  // An optional backend (the painter) first, then its helpers.
  optional.sort((a, b) => b.mb - a.mb);
  return { files, optional };
}

function setupDl(st) { return st.download || {}; }

// The state of a group: ready | missing | downloading | failed | damaged | local (a missing file that
// ships with the app) and, for the language model, off | endpoint | unset.
function setupGroupState(st, gid) {
  const { files } = setupGroupFiles(st, gid);
  const ids = new Set(files.map((f) => f.id));
  const dl = setupDl(st);
  if (dl.active && ids.has(dl.current_id)) return "downloading";
  if (!dl.active && dl.error && ids.has(dl.failed_id)) return "failed";
  if (gid === "llm" && llmUi.cfg) {
    const key = llmUi.cfg.default;
    if (key === "off") return "off";
    if (key.startsWith("e:")) return (llmUi.cfg.endpoint || {}).endpoint ? "endpoint" : "unset";
    if (key !== llmUi.cfg.app_key) return llmTaskState("default").state === "ready" ? "ready" : "unusable";
    return files.length > 0 && files.every((f) => f.present) ? "ready" : "missing";
  }
  const need = files.filter((f) => f.wanted && !f.present);
  if (need.some((f) => f.damaged)) return "damaged";
  if (need.some((f) => f.downloadable)) return "missing";
  if (need.length) return "local";
  return "ready";
}

// What the group's Download takes: its missing downloadable files (the language model's even when unused).
function setupGroupNeed(st, gid) {
  const { files } = setupGroupFiles(st, gid);
  return files.filter((f) => !f.present && f.downloadable && (f.wanted || gid === "llm"));
}
const setupNeedMb = (need) => need.reduce((a, f) => a + f.mb, 0);

function setupGroupProgress(st, gid) {
  const dl = setupDl(st);
  const need = setupGroupNeed(st, gid);
  const cur = need.find((f) => f.id === dl.current_id);
  const part = dl.bytes_total ? dl.bytes_done / dl.bytes_total : 0;
  const total = setupNeedMb(need) || 1;
  const done = cur ? part * cur.mb : 0;
  return { pct: done / total, done, total };
}

function setupStartGroup(gid) {
  const st = uiState.setupStatus;
  if (st) startSetupDownload(setupGroupNeed(st, gid).map((f) => f.id));
}

// Left: one short status per group.
function setupListStatus(st, gid) {
  const state = setupGroupState(st, gid);
  const s = setupEl("span", "setup-lst");
  const ink = (cls, text) => { s.classList.add(cls); s.textContent = text; return s; };
  if (state === "ready") return ink("ok-ink", `Ready · ${setupMb(setupGroupFiles(st, gid).files.reduce((a, f) => a + f.mb, 0))}`);
  if (state === "missing") return ink("warn-ink", `${setupMb(setupNeedMb(setupGroupNeed(st, gid)))} to download`);
  if (state === "downloading") {
    const p = setupGroupProgress(st, gid);
    s.classList.add("busy-ink");
    s.append(setupBar(p.pct), `${Math.round(p.pct * 100)}%`);
    return s;
  }
  if (state === "failed") return ink("err-ink", "Stopped");
  if (state === "damaged") return ink("warn-ink", "File damaged");
  if (state === "local") return ink("warn-ink", "Missing files");
  if (state === "off") return ink("dim-ink", "Off");
  if (state === "endpoint") return ink("ok-ink", "My endpoint");
  if (state === "unusable") return ink("warn-ink", "Can't use it");
  return ink("warn-ink", "Not set");
}

// Right, beside the group's name: its action.
function setupPanelStatus(st, gid) {
  const wrap = setupEl("span", "setup-right");
  const state = setupGroupState(st, gid);
  const need = setupGroupNeed(st, gid);
  const dl = setupDl(st);
  if (state === "ready") {
    wrap.append(setupEl("span", "setup-size", setupMb(setupGroupFiles(st, gid).files.reduce((a, f) => a + f.mb, 0))),
                setupEl("span", "setup-tag", "Ready"));
  } else if (state === "downloading") {
    const p = setupGroupProgress(st, gid);
    wrap.append(setupBar(p.pct), setupEl("span", "setup-size", `${setupMb(p.done)} / ${setupMb(p.total)}`),
                setupBtn("Stop", "tiny danger", cancelSetupDownload));
  } else if (need.length && (state === "missing" || state === "failed" || state === "damaged")) {
    if (state === "failed") wrap.append(setupEl("span", "setup-tag err-ink", "Stopped"));
    const label = state === "failed" ? "Retry" : state === "damaged" ? `Repair ${setupMb(setupNeedMb(need))}` : `Download ${setupMb(setupNeedMb(need))}`;
    const b = setupBtn(label, "tiny", () => setupStartGroup(gid), { "data-group-download": gid });
    b.disabled = !!dl.active;
    wrap.append(b);
  } else if (state === "local") {
    wrap.append(setupEl("span", "setup-tag warn-ink", "Missing files"));
  } else if (state === "off") {
    wrap.append(setupEl("span", "setup-tag dim-ink", "Off"));
  } else if (state === "endpoint") {
    wrap.append(setupEl("span", "setup-tag", "My endpoint"));
  } else if (state === "unset") {
    wrap.append(setupEl("span", "setup-tag warn-ink", "Not set"));
  } else if (state === "unusable") {
    wrap.append(setupEl("span", "setup-tag warn-ink", "Can't use it"));
  }
  return wrap;
}

function setupFileRow(f, right = []) {
  const row = setupEl("div", "setup-frw");
  row.dataset.file = f.id;
  const main = setupEl("div", "setup-main");
  main.append(setupEl("div", "setup-fnm", f.name), setupEl("div", "setup-path", f.path || ""));
  if (!f.present) {
    for (const source of f.sources || []) {
      const repo = source.repo ? ` (${source.repo})` : "";
      const backups = source.backups ? ` · ${source.backups} ${source.backups === 1 ? "backup" : "backups"}` : "";
      main.append(setupEl("div", "setup-dim setup-source", `Downloads from ${source.host}${repo}${backups}`));
    }
  }
  row.append(main, setupEl("span", "setup-size", setupMb(f.mb)), ...right);
  return row;
}

function setupFileTags(f) {
  if (f.present) return [];
  if (f.damaged) return [setupEl("span", "setup-tag warn-ink", "Damaged")];
  if (f.wanted && !f.downloadable) return [setupEl("span", "setup-tag warn-ink", "Missing")];
  return [];
}

// An optional file: its own Download (never part of a group's or the top Download).
function setupOptionalRow(st, f) {
  const dl = setupDl(st);
  const right = [];
  if (f.present) right.push(setupEl("span", "setup-tag dim-ink", "Ready"));
  else if (dl.active && dl.current_id === f.id) {
    right.push(setupBar(dl.bytes_total ? dl.bytes_done / dl.bytes_total : 0), setupBtn("Stop", "tiny danger", cancelSetupDownload));
  } else if (f.downloadable) {
    const b = setupBtn(`Download ${setupMb(f.mb)}`, "tiny", () => startSetupDownload([f.id]), { "data-optional-download": f.id });
    b.disabled = !!dl.active;
    right.push(b);
  }
  return setupFileRow(f, right);
}

function setupSetRow(label, sub, ...right) {
  const row = setupEl("div", "setup-setrow");
  const l = setupEl("span", "setup-setl", label);
  if (sub) l.append(setupEl("s", "", sub));
  row.append(l, ...right);
  return row;
}

// The language model group in Models: focused on downloading & managing local GGUF weights.
// Default model & endpoint configuration live in Settings › Agents (renderAgentsLlmPanel).
function setupLlmDetail(st, panel) {
  const cfg = llmUi.cfg;
  panel.append(setupSetRow("Built-in", "", setupBtn("Open Folder", "tiny", () => openAppFolder("llm"),
                                                     { title: "Put .gguf files, or a folder with a model and its mmproj, in models/llm" })));
  const list = setupEl("div", "setup-flist");
  list.id = "setup-llm-models";
  const dl = setupDl(st);
  const { files } = setupGroupFiles(st, "llm");
  files.forEach((f) => {
    const right = [];
    if (f.present) right.push(setupEl("span", "setup-tag dim-ink", "Ready"));
    else if (dl.active && dl.current_id === f.id) right.push(setupBar(dl.bytes_total ? dl.bytes_done / dl.bytes_total : 0));
    else if (f.damaged) right.push(setupEl("span", "setup-tag warn-ink", "Damaged"));
    list.append(setupFileRow(f, right));
  });
  const added = ((cfg && cfg.models) || []).filter((m) => !m.app);
  added.forEach((m) => {
    const right = m.problem ? [setupEl("span", "setup-tag warn-ink", m.problem)]
      : m.vision ? [setupEl("span", "setup-tag dim-ink", "Sees images")] : [];
    const row = setupFileRow({ id: m.key, name: m.name, path: m.path, mb: m.size_mb }, right);
    row.querySelector(".setup-fnm").append(setupEl("s", "", " · added"));
    list.append(row);
  });
  if (!files.length && !added.length) {
    const empty = setupEl("div", "setup-table");
    empty.append(setupEl("div", "setup-dim", "No local .gguf language models in models/llm/ yet. Click Open Folder to add one, or configure an endpoint in Settings › Agents."));
    list.append(empty);
  }
  panel.append(list);
}

// Settings › Agents › Language model: default model picker, built-in download link when missing, and external endpoint.
function renderAgentsLlmPanel(st) {
  const panel = $("settings-agents-llm-panel");
  if (!panel) return;
  const available = pluginsDlgState.plugins.some(hasLlmTasks);
  panel.parentElement.hidden = !available;
  if (!available) return panel.replaceChildren();
  const act = document.activeElement;
  if (act && panel.contains(act) && act.tagName === "INPUT" && act.type !== "checkbox") return;
  panel.replaceChildren();
  const cfg = llmUi.cfg;
  if (!cfg) {
    panel.append(setupEl("div", "setup-dim", "Reading the language model settings…"));
    return;
  }

  const sel = setupEl("select");
  sel.id = "setup-llm-default";
  sel.setAttribute("aria-label", "Default model");
  llmFillSelect(sel, "default");
  sel.onchange = () => llmSave({ default: sel.value }).then(() => renderSetupModal(uiState.setupStatus));
  const pick = setupSetRow("Default model", "", sel);
  llmMountTemperature(pick, "default");
  panel.append(pick);

  // If the built-in app model is selected and its local weights aren't ready, offer a direct jump to Models › Language model.
  if (st && cfg.default === cfg.app_key) {
    const state = setupGroupState(st, "llm");
    const need = setupGroupNeed(st, "llm");
    if (state === "downloading") {
      const p = setupGroupProgress(st, "llm");
      const right = setupEl("span", "setup-right");
      right.append(setupBar(p.pct), setupEl("span", "setup-size", `${setupMb(p.done)} / ${setupMb(p.total)}`),
                   setupBtn("Manage in Models…", "tiny", () => openModelsModal(false, "llm", { tab: "models" })));
      panel.append(setupSetRow("Built-in weights", "", right));
    } else if (state !== "ready") {
      const msg = state === "damaged" ? "File damaged" : need.length ? `${setupMb(setupNeedMb(need))} to download` : "Not downloaded";
      const right = setupEl("span", "setup-right");
      right.append(setupEl("span", "setup-tag warn-ink", msg),
                   setupBtn("Download in Models…", "tiny", () => openModelsModal(false, "llm", { tab: "models" })));
      panel.append(setupSetRow("Built-in weights", "", right));
    }
  }

  const ep = cfg.endpoint || {};
  const n = (ep.models || []).length;
  const sub = ep.endpoint ? `${ep.endpoint}${n ? ` · ${n} model${n > 1 ? "s" : ""}` : ""}` : "Not set";
  const showFields = setupUi.epOpen || (cfg.default && cfg.default.startsWith("e:") && !ep.endpoint);
  panel.append(setupSetRow("My endpoint", sub, ...(showFields ? [] : [setupBtn("Edit", "tiny", () => {
    setupUi.epOpen = true;
    renderAgentsLlmPanel(uiState.setupStatus);
    $("setup-ep-url")?.focus();
  })])));
  if (showFields) panel.append(setupEndpointFields(ep));
}

function setupEndpointFields(ep) {
  const grid = setupEl("div", "setup-table setup-epf");
  grid.id = "setup-ep-fields";

  const epType = ep.endpoint_type === "openai_compatible" ? "openai_compatible" : "llama_cpp";
  const typeSeg = setupEl("span", "setup-seg setup-wide");
  typeSeg.id = "setup-ep-type";
  typeSeg.setAttribute("role", "group");
  typeSeg.setAttribute("aria-label", "Server type");
  [
    ["llama_cpp", "llama.cpp"],
    ["openai_compatible", "OpenAI-compatible"],
  ].forEach(([val, label]) => {
    const b = setupBtn(label, "tiny", () => llmSave({ endpoint_type: val }).then(() => renderAgentsLlmPanel(uiState.setupStatus)),
                       { "data-ep-type": val });
    b.classList.toggle("active", epType === val);
    typeSeg.append(b);
  });
  grid.append(setupEl("span", "setup-elab", "Server"), typeSeg);

  const url = setupEl("input");
  url.type = "text";
  url.id = "setup-ep-url";
  url.placeholder = epType === "llama_cpp" ? "http://127.0.0.1:8080/v1" : "https://api.openai.com/v1";
  url.spellcheck = false;
  url.autocomplete = "off";
  url.value = ep.endpoint || "";
  url.onchange = () => llmSave({ endpoint: url.value.trim() }).then(() => { setupUi.test = null; renderSetupModal(uiState.setupStatus); });
  url.onkeydown = (e) => { if (e.key === "Enter") url.blur(); };
  grid.append(setupEl("span", "setup-elab", "Address"), url);
  grid.lastChild.classList.add("setup-wide");

  const found = setupEl("span", "setup-found", (ep.models || []).length ? ep.models.join(", ") : "Test to list them");
  if (!(ep.models || []).length) found.classList.add("dim-ink");
  const test = setupBtn("Test", "small", setupTestEndpoint);
  test.id = "btn-setup-ep-test";
  test.disabled = setupUi.testing;
  grid.append(setupEl("span", "setup-elab", "Models"), found, test);
  if (setupUi.testing || setupUi.test) {
    const t = setupUi.test;
    const line = setupEl("div", "setup-tstat setup-wide", setupUi.testing ? "Testing…"
      : t.ok ? `Connected · ${t.models.length} model${t.models.length === 1 ? "" : "s"}` : `Can't reach it: ${t.detail}`);
    line.id = "setup-ep-test-status";
    if (setupUi.testing) line.classList.add("dim-ink");
    else if (!t.ok) line.classList.add("err-ink");
    grid.append(setupEl("span"), line);
  }

  const key = setupEl("input");
  key.type = setupUi.keyShow ? "text" : "password";
  key.id = "setup-ep-key";
  key.placeholder = ep.has_api_key ? (ep.api_key_masked || "Saved") : "Optional";
  key.autocomplete = "off";
  key.spellcheck = false;
  key.onchange = () => { if (key.value.trim()) llmSave({ api_key: key.value.trim() }).then(() => renderSetupModal(uiState.setupStatus)); };
  const keyBtns = setupEl("span", "setup-seg");
  keyBtns.append(setupBtn(setupUi.keyShow ? "Hide" : "Show", "small", () => {
    setupUi.keyShow = !setupUi.keyShow;
    key.type = setupUi.keyShow ? "text" : "password";
    keyBtns.firstChild.textContent = setupUi.keyShow ? "Hide" : "Show";
  }));
  if (ep.has_api_key) keyBtns.append(setupBtn("Clear", "small", () => llmSave({ api_key: "" }).then(() => renderSetupModal(uiState.setupStatus))));
  grid.append(setupEl("span", "setup-elab", "API key"), key, keyBtns);

  if (epType === "llama_cpp") {
    const both = setupEl("span", "setup-both");
    const seg = setupEl("span", "setup-seg");
    seg.id = "setup-ep-evict";
    ["auto", "off"].forEach((m) => {
      const b = setupBtn(m === "auto" ? "Auto" : "Off", "tiny", () => llmSave({ local_llm_evict: m }).then(() => renderSetupModal(uiState.setupStatus)),
                         { "data-evict": m });
      b.classList.toggle("active", (ep.local_llm_evict || "auto") === m);
      seg.append(b);
    });
    both.append(setupEl("span", "setup-elab", "Free GPU memory"), seg);
    grid.append(setupEl("span"), both);
  }
  if (epType === "llama_cpp") {
    const det = setupEl("details", "settings-sub setup-wide setup-ep-details");
    det.id = "setup-ep-slots-hint";
    det.append(
      setupEl("summary", "", "Server flags"),
      setupEl("div", "setup-ep-flags", "Run llama-server in router mode (--models-dir or --models-preset) with --slot-save-path <dir>."),
    );
    grid.append(setupEl("span"), det);
  }
  return grid;
}

async function setupTestEndpoint() {
  const url = $("setup-ep-url");
  const typed = url ? url.value.trim() : "";
  if (typed !== ((llmUi.cfg && llmUi.cfg.endpoint.endpoint) || "")) {
    if (!(await llmSave({ endpoint: typed }))) return;
  }
  setupUi.testing = true;
  setupUi.test = null;
  renderSetupModal(uiState.setupStatus);
  try {
    const res = await llmFetch("/test", {});
    setupUi.test = { ok: !!res.ok, models: res.models || [], detail: res.detail || "no answer" };
  } catch (err) {
    setupUi.test = { ok: false, models: [], detail: err.message };
  }
  setupUi.testing = false;
  await llmLoad().catch(() => {});
  renderSetupModal(uiState.setupStatus);
}

function setupVisibleGroups(st) {
  const uses = pluginsDlgState.plugins.filter(hasLlmTasks).flatMap(p => p.llm_tasks.map(t => t.label)).join(" · ");
  return (st.groups || []).flatMap(g => g.id !== "llm" ? [g] : uses ? [{ ...g, sub: uses }] : []);
}

// The header: what needs doing, and the one action for it.
function setupHeadInfo(st) {
  const groups = setupVisibleGroups(st);
  const dl = setupDl(st);
  if (dl.active) {
    const g = groups.find((x) => setupGroupFiles(st, x.id).files.concat(setupGroupFiles(st, x.id).optional).some((f) => f.id === dl.current_id));
    const of = dl.total_items > 1 ? ` · ${Math.min(dl.total_items, (dl.completed_items || 0) + 1)} of ${dl.total_items}` : "";
    return { text: `Downloading ${g ? g.name.toLowerCase() : "models"}${of}`, cls: "busy", action: "stop" };
  }
  const failed = groups.find((g) => setupGroupState(st, g.id) === "failed");
  if (failed) return { text: "A download stopped", cls: "err", action: "retry", group: failed.id };
  const damaged = groups.find((g) => setupGroupState(st, g.id) === "damaged");
  if (damaged) return { text: "A file is damaged", cls: "warn", action: "repair", group: damaged.id };
  const need = setupTopDownloads(st);
  if (need.length) {
    const named = groups.filter((g) => need.some((f) => setupGroupFiles(st, g.id).files.some((x) => x.id === f.id)));
    const all = named.length >= groups.length - 1 && groups.filter((g) => g.id !== "llm").every((g) => named.includes(g));
    const text = all ? "Nothing downloaded yet" : named.length === 1 ? `${named[0].name} isn't downloaded` : `${named.length} groups to download`;
    return { text, cls: "warn", action: "download", mb: setupNeedMb(need) };
  }
  const local = groups.find((g) => setupGroupState(st, g.id) === "local");
  if (local) return { text: `${local.name} is missing files`, cls: "warn" };
  const lm = groups.some(g => g.id === "llm") && setupGroupState(st, "llm");
  if (lm === "unset") return { text: "Set up your endpoint", cls: "warn" };
  if (lm === "unusable") return { text: "Pick another language model", cls: "warn" };
  return { text: "Everything is ready", cls: "" };
}

// The top Download: every missing file the app needs (the language model while something uses it).
function setupTopDownloads(st) {
  return setupVisibleGroups(st).flatMap((g) => setupGroupFiles(st, g.id).files)
    .filter((f) => f.wanted && !f.present && f.downloadable);
}

function setupRenderHead(st) {
  const h = setupHeadInfo(st);
  const onModels = setupUi.tab === "models";
  const dlBtn = $("btn-setup-download");
  const stop = $("btn-setup-cancel");
  if (dlBtn) {
    dlBtn.hidden = !onModels || !["download", "retry", "repair"].includes(h.action);
    dlBtn.disabled = false;
    dlBtn.textContent = h.action === "download" ? `Download ${setupMb(h.mb)}` : h.action === "retry" ? "Retry" : "Repair";
    dlBtn.onclick = () => (h.action === "download" ? startSetupDownload(setupTopDownloads(st).map((f) => f.id)) : setupStartGroup(h.group));
  }
  if (stop) {
    stop.hidden = !onModels || h.action !== "stop";
    stop.disabled = false;
  }
  const dot = $("settings-models-dot");
  if (dot) {
    const dlActive = !!setupDl(st).active;
    const needsAttention = st.ready === false || h.cls === "err" || h.cls === "warn";
    dot.hidden = !dlActive && !needsAttention;
    dot.classList.toggle("busy", dlActive);
  }
}

function setupRenderList(st) {
  const list = $("setup-group-list");
  if (!list) return;
  list.replaceChildren();
  setupVisibleGroups(st).forEach((g) => {
    const row = setupEl("div", `setup-grow${setupUi.group === g.id ? " sel" : ""}`);
    row.id = `setup-group-${g.id}`;
    row.dataset.group = g.id;
    row.tabIndex = 0;
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", String(setupUi.group === g.id));
    const top = setupEl("div", "setup-gtop");
    top.append(setupEl("span", "setup-gname", g.name), setupListStatus(st, g.id));
    row.append(top, setupEl("div", "setup-gsub", g.sub));
    const pick = () => {
      setupUi.group = g.id;
      renderSetupModal(uiState.setupStatus);
    };
    row.onclick = pick;
    row.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } };
    list.append(row);
  });

  const loraItems = installedLoraFiles();
  const loraStatusText = loraItems === null ? "Loading…"
    : loraItems.length === 0 ? "None installed"
      : `${loraItems.length} installed`;
  const loraRow = setupEl("div", `setup-grow${setupUi.group === "loras" ? " sel" : ""}`);
  loraRow.id = "setup-group-loras";
  loraRow.dataset.group = "loras";
  loraRow.tabIndex = 0;
  loraRow.setAttribute("role", "option");
  loraRow.setAttribute("aria-selected", String(setupUi.group === "loras"));
  const loraTop = setupEl("div", "setup-gtop");
  loraTop.append(setupEl("span", "setup-gname", "Style LoRAs"), setupEl("span", "setup-lst dim-ink", loraStatusText));
  loraRow.append(loraTop, setupEl("div", "setup-gsub", "Trigger words · Strength scale"));
  const pickLoras = () => {
    setupUi.group = "loras";
    if (loraTriggersUi.items === null && !loraTriggersUi.loading) loadLoraTriggers();
    renderSetupModal(uiState.setupStatus);
  };
  loraRow.onclick = pickLoras;
  loraRow.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickLoras(); } };
  list.append(loraRow);
}

function setupRenderPanel(st) {
  const panel = $("setup-group-panel");
  if (!panel) return;
  // Don't rebuild under someone typing in panel fields.
  const act = document.activeElement;
  if (act && panel.contains(act) && act.tagName === "INPUT" && act.type !== "checkbox") return;
  if (setupUi.group === "loras") {
    panel.replaceChildren();
    panel.dataset.group = "loras";
    setupLorasDetail(panel);
    return;
  }
  const groups = setupVisibleGroups(st);
  const g = groups.find(x => x.id === setupUi.group) || groups[0];
  panel.replaceChildren();
  if (!g) return;
  panel.dataset.group = g.id;
  const head = setupEl("div", "setup-dhead");
  head.append(setupEl("h3", "", g.name), setupPanelStatus(st, g.id));
  panel.append(head);
  const download = setupDl(st);
  const { files, optional } = setupGroupFiles(st, g.id);
  if (download.active && download.stage && [...files, ...optional].some(f => f.id === download.current_id)) {
    panel.append(setupEl("div", "setup-dim", download.stage));
  }
  if (g.id === "llm") {
    setupLlmDetail(st, panel);
    return;
  }
  const list = setupEl("div", "setup-flist");
  files.forEach((f) => list.append(setupFileRow(f, setupFileTags(f))));
  panel.append(list);
  if (optional.length) {
    panel.append(setupSetRow("Optional", ""));
    const opt = setupEl("div", "setup-flist");
    opt.id = "setup-optional";
    optional.forEach((f) => opt.append(setupOptionalRow(st, f)));
    panel.append(opt);
  }
}

function modelErrorText(message, group = missingModelGroup(message)) {
  return group ? `Download ${group.name} in Settings › Models.` : message;
}

function missingModelGroup(message) {
  const missing = message.match(/\bmodel not found:\s*(\S+)/i) || message.match(/model file '([^']+)' isn't downloaded/i);
  const status = uiState.setupStatus;
  if (!missing || !status) return null;
  const key = missing[1].trim().replace(/\\/g, "/");
  const path = key.startsWith("models/") ? key : "models/" + key;
  const item = status.items.find(i => i.model_id === key || i.display_path === path ||
    (i.display_path?.endsWith("/") && path.startsWith(i.display_path))) ||
    status.items.find(i => i.rel_path === key);
  return status.groups.find(g => g.id === item?.group);
}

function normalizeSetupStatus(status) {
  if (!status || typeof status !== "object") return null;
  const raw = status.items || status.models ? status : status.status || status;
  if (Array.isArray(raw.groups) && raw.groups.length > 0 && Array.isArray(raw.items)) {
    return raw;
  }

  const models = Array.isArray(raw.models) ? raw.models : [];
  const llmModels = Array.isArray(raw.llm_models) ? raw.llm_models : [];
  const groups = [
    { id: "pics", name: "Concept & portraits", sub: "Concept · T-Pose · Portraits" },
    { id: "mesh", name: "3D model", sub: "3D Mesh" },
    { id: "tex", name: "Texture", sub: "Texture · Paint" },
    { id: "rig", name: "Rig & animate", sub: "Auto-Rig · Weights" },
  ];
  if (raw.has_builtin) groups.push({ id: "llm", name: "Language model", sub: "" });
  const names = {
    "anima-turbo-v1.1-q8_0.gguf": "Anima Turbo 1.1 Diffusion",
    "qwen_3_06b_base.safetensors": "Qwen3 0.6B Text Encoder",
    "vae/qwen_image_vae.safetensors": "Qwen Image VAE",
    "adapters/anima_ref_adapter_v2_r64.safetensors": "Anima Reference Adapter v2",
    "adapters/alpha.safetensors": "Anima Alpha Adapter",
    "loras/pixel_art.safetensors": "Anima Pixel Art LoRA",
    "adapters/front_tpose.safetensors": "Front T-Pose",
    "vae/pixel_tae.safetensors": "Anima Pixel Fast Decoder",
    "vae/pixel_alpha_tae.safetensors": "Anima Pixel Alpha Decoder",
    "vae/alpha_tae.safetensors": "Anima Fast Alpha Decoder",
    "loras/gamecg.safetensors": "Anima Game CG Style LoRA",
    ...SETUP_LORA_NAMES,
    "preview_tae.safetensors": "Hunyuan3D-2 Paint Preview Decoder",
    "mesh-encoder.gguf": "Rigging Mesh encoder",
    "tokenrig.gguf": "Rigging Skeleton",
    "skin-vae.gguf": "Rigging Skin weights",
  };
  const orderedNames = Object.keys(names);
  const modelRoot = String(raw.models_root || "").replace(/\\/g, "/").replace(/\/+$/, "");
  const items = [];
  models.forEach((model) => {
    let group = groups.find((g) => g.id === model.group || g.name === model.group);
    if (!group) {
      group = { id: `${model.owner}::${model.id}`, name: model.group || model.label, sub: "" };
      groups.push(group);
    }
    const directory = String(model.dir || "").replace(/\\/g, "/");
    const prefix = modelRoot && directory.startsWith(`${modelRoot}/`) ? `models/${directory.slice(modelRoot.length + 1)}/` : "";
    const bundledFiles = model.id === "hy3d_paint" ? model.files.filter(file => !file.optional) : [];
    if (bundledFiles.length) {
      const missing = bundledFiles.filter(file => !file.present);
      items.push({
        id: `${model.owner}::${model.id}`,
        group: group.id,
        model_id: model.id,
        owner: model.owner,
        name: model.label,
        display_path: prefix,
        order: orderedNames.length,
        size_mb: bundledFiles.reduce((sum, file) => sum + file.expected_bytes, 0) / (1024 * 1024),
        present: missing.length === 0,
        downloadable: missing.some(file => file.downloadable),
        only_files: missing.filter(file => file.downloadable).map(file => file.rel_path),
        required: false,
        optional: true,
        damaged: missing.some(file => file.damaged),
        sources: [...new Map(bundledFiles.filter(file => file.source).map(file => [JSON.stringify(file.source), file.source])).values()],
      });
    }
    model.files.filter(file => !bundledFiles.includes(file)).forEach((file) => {
      const pos = orderedNames.indexOf(file.rel_path);
      const decoderInGroup = model.id === "anima_adapters" && ["vae/pixel_tae.safetensors", "vae/alpha_tae.safetensors"].includes(file.rel_path);
      items.push({
        id: `${model.owner}::${model.id}::${file.rel_path}`,
        group: group.id,
        model_id: model.id,
        owner: model.owner,
        name: Object.hasOwn(names, file.rel_path) ? names[file.rel_path] : model.files.length === 1 ? model.label : file.rel_path.split("/").pop(),
        display_path: prefix + file.rel_path,
        rel_path: file.rel_path,
        order: pos < 0 ? orderedNames.length : pos,
        size_mb: file.expected_bytes / (1024 * 1024),
        present: file.present,
        downloadable: file.downloadable,
        required: model.required && !file.optional,
        optional: group.id !== "llm" && (model.id === "hy3d_paint" || (file.optional && !decoderInGroup)),
        damaged: file.damaged,
        sources: file.source ? [file.source] : [],
      });
    });
  });
  items.sort((a, b) => a.order - b.order);
  if (!items.some((item) => item.group === "llm")) {
    llmModels.forEach((model) => {
      items.push({
        id: `llm::${model.id}`,
        group: "llm",
        name: model.id,
        rel_path: `llm/${model.id}`,
        size_mb: model.size_bytes / (1024 * 1024),
        present: true,
        downloadable: false,
        required: false,
        optional: false,
        damaged: false,
      });
    });
  }

  const missing = items.filter((it) => it.required && !it.present);
  const missingMb = missing.reduce((acc, it) => acc + (Number(it.size_mb) || 0), 0);
  const projectsDir = raw.projects_dir || setupUi.savedProjectsDir || "";
  const download = setupUi.downloadState || raw.download || { active: false };

  return {
    ...raw,
    groups,
    items,
    hy3d_allowed: models.some(model => model.id === "hy3d_shape"),
    hy3d_paint_present: items.some(item => item.model_id === "hy3d_paint" && item.only_files && item.present),
    backends: Array.isArray(raw.backends) ? raw.backends : [],
    ready: missing.length === 0,
    missing_count: missing.length,
    missing_mb: missingMb,
    projects_dir: projectsDir,
    download,
  };
}

function renderSetupModal(status) {
  if (!status) return;
  const st = normalizeSetupStatus(status);
  if (!st) return;
  uiState.setupStatus = st;
  const groups = setupVisibleGroups(st);
  if (setupUi.group !== "loras" && !groups.some(g => g.id === setupUi.group)) {
    setupUi.group = groups[0]?.id;
  }

  const openBtn = $("btn-open-models");
  if (openBtn) {
    openBtn.classList.toggle("needs-setup", st.ready === false);
    openBtn.title = st.ready === false ? `Settings (${st.missing_count} to download)` : "Settings";
  }
  const modelsPath = st.models_root || "";
  const freeText = st.models_free_mb ? `· ${setupMb(st.models_free_mb)} free` : "";
  const path = $("setup-models-root-path");
  if (path) {
    path.textContent = modelsPath;
    path.title = modelsPath;
  }
  const free = $("setup-free");
  if (free) free.textContent = freeText;
  const genModelsPath = $("settings-models-path");
  if (genModelsPath) {
    genModelsPath.textContent = modelsPath;
    genModelsPath.title = modelsPath;
  }
  const genModelsFree = $("settings-models-free");
  if (genModelsFree) genModelsFree.textContent = freeText;
  const genProjectsPath = $("settings-projects-path");
  if (genProjectsPath) {
    genProjectsPath.textContent = st.projects_dir || "";
    genProjectsPath.title = st.projects_dir || "";
  }
  const dlActive = !!setupDl(st).active;
  $("setup-sources-custom").hidden = !st.custom_download_sources;
  const sourceError = $("setup-sources-error");
  sourceError.textContent = st.download_sources_error || "";
  sourceError.hidden = !st.download_sources_error;
  if ($("btn-setup-browse")) $("btn-setup-browse").disabled = dlActive;
  if ($("btn-settings-browse-models")) $("btn-settings-browse-models").disabled = dlActive;

  setupRenderHead(st);
  setupRenderList(st);
  setupRenderPanel(st);
  renderAgentsLlmPanel(st);
}

function stopSetupDownloadPoll() {
  if (uiState.setupPollTimer) {
    clearInterval(uiState.setupPollTimer);
    uiState.setupPollTimer = null;
  }
  uiState.setupPollInFlight = false;
}

function startSetupDownloadPoll() {
  if (uiState.setupPollTimer) return;
  uiState.setupPollTimer = setInterval(async () => {
    if (uiState.setupPollInFlight) return;
    uiState.setupPollInFlight = true;
    try {
      const tracked = Array.isArray(setupUi.downloadJobs) ? setupUi.downloadJobs : [];
      if (!tracked.length) {
        setupUi.downloadState = null;
        stopSetupDownloadPoll();
        return;
      }
      const listRes = await api("/jobs");
      const byId = new Map(((listRes && listRes.jobs) || []).map((j) => [j.id, j]));
      let activeJob = null;
      let activeTrack = null;
      let completed = 0;
      let failedMsg = "";
      let failedItemId = "";
      for (const tr of tracked) {
        const j = byId.get(tr.jobId);
        if (!j || j.status === "queued" || j.status === "running") {
          if (!activeTrack) {
            activeTrack = tr;
            activeJob = j || null;
          }
        } else {
          completed += 1;
          if ((j.status === "failed" || j.status === "error") && !failedMsg) {
            failedMsg = j.error?.detail || j.detail || `Download failed for ${tr.id}.`;
            failedItemId = tr.itemId || "";
          }
        }
      }
      if (activeTrack) {
        const frac = activeJob && Number.isFinite(Number(activeJob.progress?.fraction)) ? Math.max(0, Math.min(1, Number(activeJob.progress?.fraction))) : 0;
        setupUi.downloadState = {
          active: true,
          total_items: tracked.length,
          completed_items: completed,
          current_id: activeTrack.itemId || "",
          stage: activeJob?.progress?.stage || "",
          bytes_done: Math.round(frac * 100),
          bytes_total: 100,
          error: "",
          failed_id: "",
        };
        if (uiState.setupStatus) {
          uiState.setupStatus.download = setupUi.downloadState;
          renderSetupModal(uiState.setupStatus);
        }
        llmSet(llmUi.cfg);
        return;
      }
      stopSetupDownloadPoll();
      setupUi.downloadJobs = [];
      setupUi.downloadState = failedMsg
        ? { active: false, error: failedMsg, failed_id: failedItemId }
        : { active: false };
      const st = await refreshSetupStatus({ autoOpenIfMissing: false });
      await llmLoad().catch(() => {});
      if (uiState.setupStatus) renderSetupModal(uiState.setupStatus);
      refreshStatus();
      loadLoraTriggers();
      liveSyncChanged(); // pages that show what is installed read it again
      if (failedMsg) {
        toast(failedMsg, true);
      } else if (st && st.ready) {
        toast("Everything is downloaded.");
      } else {
        toast("Download complete.");
      }
    } catch (_) {
    } finally {
      uiState.setupPollInFlight = false;
    }
  }, 1000);
}

const SETTINGS_TABS = ["models", "general", "agents", "logs", "about"];

const QUALITY_NOTES = {
  standard: "More steps and larger texture views. Best for desktop GPUs.",
  fast: "Fewer steps and 512 px texture views. Faster on handhelds and 8 GB cards.",
};

function settingsRenderQuality(info) {
  const q = info && info.quality === "fast" ? "fast" : "standard";
  document.querySelectorAll("#settings-quality-seg button[data-quality]").forEach((b) => {
    b.classList.toggle("active", b.dataset.quality === q);
  });
  const note = $("settings-quality-note");
  if (note) note.textContent = QUALITY_NOTES[q] || QUALITY_NOTES.standard;
}

async function settingsLoadQuality() {
  try {
    settingsRenderQuality(await ps.call("studio.quality_settings", {}));
  } catch (_) {}
}

async function settingsSaveQuality(quality) {
  const seg = $("settings-quality-seg");
  const btns = seg ? Array.from(seg.querySelectorAll("button[data-quality]")) : [];
  btns.forEach((b) => { b.disabled = true; });
  try {
    const data = await ps.call("studio.set_quality", { quality });
    settingsRenderQuality(data);
    liveSyncChanged();
  } catch (err) {
    toast(err.message, true);
    settingsLoadQuality();
  } finally {
    btns.forEach((b) => { b.disabled = false; });
  }
}

function settingsSyncGeneral() {
  const cel = $("settings-opt-celebrate");
  if (cel) {
    try {
      cel.checked = localStorage.getItem("polysprite.celebrate") !== "0";
    } catch (_) {
      cel.checked = true;
    }
  }
  document.querySelectorAll("[data-outfit-preference]").forEach((input) => {
    input.checked = localStorage.getItem(`ps.preference.lowpoly.${input.dataset.outfitPreference}`) === "1";
  });
  api("/projects").then(({ folder }) => {
    if (!folder) return;
    setupUi.savedProjectsDir = String(folder);
    if (uiState.setupStatus) renderSetupModal({ ...uiState.setupStatus, projects_dir: folder });
  }).catch(() => {});
  settingsLoadQuality();
}

function settingsRenderEngineLog(info) {
  if (!info) return;
  const on = !!info.enabled;
  const chk = $("chk-settings-engine-log");
  if (chk) chk.checked = on;
  const pathEl = $("settings-engine-log-path");
  if (pathEl && info.path) {
    pathEl.textContent = info.path;
    pathEl.title = info.path;
  }
}

async function engineLogSettings(enabled) {
  const headers = { "Content-Type": "application/json", "X-Polysprite-Client": PS_CLIENT_ID };
  const options = enabled === undefined
    ? { headers }
    : { headers, method: "POST", body: JSON.stringify({ enabled }) };
  const response = await fetch("/api/settings/engine-log", options);
  const info = await response.json();
  if (!response.ok) throw new Error(info.detail || "Couldn't change the engine log.");
  return { enabled: info.enabled, path: info.file };
}

async function settingsLoadEngineLog() {
  try {
    settingsRenderEngineLog(await engineLogSettings());
  } catch (_) {}
}

async function settingsSaveEngineLog(enabled) {
  const chk = $("chk-settings-engine-log");
  if (chk) chk.disabled = true;
  try {
    settingsRenderEngineLog(await engineLogSettings(enabled));
  } catch (err) {
    toast(err.message, true);
    settingsLoadEngineLog();
  } finally {
    if (chk) chk.disabled = false;
  }
}

function settingsSyncActivitySummary() {
  const el = $("settings-activity-summary");
  if (!el) return;
  const items = Array.isArray(uiState.activity) ? uiState.activity : [];
  if (!items.length) {
    el.textContent = "No jobs this session";
    return;
  }
  const errs = items.filter((x) => x.status === "error").length;
  el.textContent = `${items.length} event${items.length === 1 ? "" : "s"} this session${errs ? ` · ${errs} error${errs === 1 ? "" : "s"}` : ""}`;
}

function setSettingsTab(tab) {
  const next = SETTINGS_TABS.includes(tab) ? tab : "models";
  setupUi.tab = next;
  SETTINGS_TABS.forEach((t) => {
    const btn = $(`settings-tab-${t}`);
    const pane = $(`settings-pane-${t}`);
    const active = t === next;
    if (btn) {
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
    if (pane) pane.hidden = !active;
  });
  if (uiState.setupStatus) setupRenderHead(uiState.setupStatus);
  if (next === "models" && loraTriggersUi.items === null && !loraTriggersUi.loading) {
    loadLoraTriggers();
  } else if (next === "general") {
    settingsSyncGeneral();
    if (typeof vramLoadTierInfo === "function") vramLoadTierInfo();
  } else if (next === "agents") {
    if (typeof agentAskSettingLoad === "function") agentAskSettingLoad();
    renderAgentsLlmPanel(uiState.setupStatus);
  } else if (next === "logs") {
    settingsLoadEngineLog();
    settingsSyncActivitySummary();
  } else if (next === "about") {
    if (typeof loadAboutNotices === "function") loadAboutNotices();
    if (typeof loadAboutVersion === "function") loadAboutVersion();
  }
}

async function refreshSetupStatus({ autoOpenIfMissing = false } = {}) {
  try {
    const info = await api("/setup/info");
    const norm = normalizeSetupStatus(info);
    renderSetupModal(norm);
    if (norm && norm.download && norm.download.active) {
      startSetupDownloadPoll();
    }
    if (autoOpenIfMissing && norm && norm.ready === false && !uiState.setupAutoOpened) {
      uiState.setupAutoOpened = true;
      openModelsModal(false, null, { tab: "models" });
    }
    return norm;
  } catch (_) {
    return null;
  }
}

// group: open at this group ("llm" for the language model); endpoint: with your endpoint's fields open.
function openModelsModal(refresh = true, group = null, { endpoint = false, tab = null } = {}) {
  if (typeof positionTopOverlays === "function") positionTopOverlays();
  if ($("plugins-modal-overlay")) $("plugins-modal-overlay").hidden = true;
  if (group) setupUi.group = group;
  setupUi.epOpen = !!endpoint;
  setupUi.test = null;
  const targetTab = tab || (group ? "models" : setupUi.tab || "models");
  $("models-modal-overlay").hidden = false;
  setSettingsTab(targetTab);
  if (uiState.setupStatus) renderSetupModal(uiState.setupStatus);
  llmLoad().then(() => renderSetupModal(uiState.setupStatus)).catch(() => {});
  loadLoraTriggers();
  if (refresh) refreshSetupStatus({ autoOpenIfMissing: false });
  if (typeof vramLoadTierInfo === "function") vramLoadTierInfo();
}

function openSettingsModal(tab = "models", opts = {}) {
  openModelsModal(opts.refresh !== false, opts.group || null, { endpoint: !!opts.endpoint, tab });
}

function closeModelsModal() {
  $("models-modal-overlay").hidden = true;
}

async function applySetupModelsRoot(root) {
  try {
    const response = await fetch("/api/setup/models-root", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Polysprite-Client": PS_CLIENT_ID },
      body: JSON.stringify({ models_root: root }),
    });
    const settings = await response.json();
    if (!response.ok) throw new Error(settings.detail || "Couldn't change the models folder.");
    renderSetupModal(settings);
    const st = (await refreshSetupStatus({ autoOpenIfMissing: false })) || uiState.setupStatus;
    await llmLoad().catch(() => {});
    if (uiState.setupStatus) renderSetupModal(uiState.setupStatus);
    refreshStatus();
    liveSyncChanged();
    toast(st.ready ? "Models folder changed." : `Models folder changed (${st.missing_count ?? 0} to download).`);
  } catch (err) {
    toast(err.message, true);
  }
}

async function browseSetupFolder() {
  const browseBtn = $("btn-setup-browse");
  browseBtn.disabled = true;
  try {
    const res = await setupApi("/pick-folder", {
      method: "POST",
      body: JSON.stringify({}),
    });
    if (res.path) await applySetupModelsRoot(res.path);
  } catch (err) {
    toast(err.message, true);
  } finally {
    browseBtn.disabled = !!(uiState.setupStatus && uiState.setupStatus.download?.active);
  }
}

function resolveDownloadTargets(st, itemIds) {
  const targets = new Map();
  const items = Array.isArray(st?.items) ? st.items : [];
  const picked = itemIds?.length
    ? items.filter((item) => itemIds.includes(item.id) || itemIds.includes(item.group))
    : setupTopDownloads(st);
  picked.forEach((item) => {
    if (!item.model_id || !item.downloadable || item.present) return;
    const key = `${item.owner}::${item.model_id}`;
    if (!targets.has(key)) {
      targets.set(key, { owner: item.owner, id: item.model_id, groupId: item.group, itemId: item.id, onlyFiles: [] });
    }
    targets.get(key).onlyFiles.push(...(item.only_files || [item.rel_path]));
  });
  return Array.from(targets.values());
}

async function startSetupDownload(itemIds = null) {
  try {
    const st = uiState.setupStatus || (await refreshSetupStatus({ autoOpenIfMissing: false })) || {};
    const targets = resolveDownloadTargets(st, itemIds);
    if (!targets.length) {
      toast("Pick a downloadable model group.");
      return;
    }
    const jobs = [];
    for (const t of targets) {
      const res = await api("/models/download", {
        method: "POST",
        body: JSON.stringify({ owner: t.owner, id: t.id, only_files: t.onlyFiles }),
      });
      if (res && res.job && res.job.id) {
        jobs.push({ jobId: res.job.id, owner: t.owner, id: t.id, itemId: t.itemId, groupId: t.groupId });
      }
    }
    if (jobs.length) {
      setupUi.downloadJobs = jobs;
      setupUi.downloadState = {
        active: true,
        total_items: jobs.length,
        completed_items: 0,
        current_id: jobs[0].itemId || "",
        bytes_done: 0,
        bytes_total: 100,
        error: "",
        failed_id: "",
      };
      st.download = setupUi.downloadState;
      renderSetupModal(st);
      llmSet(llmUi.cfg);
      startSetupDownloadPoll();
    } else {
      await refreshSetupStatus({ autoOpenIfMissing: false });
      refreshStatus();
    }
  } catch (err) {
    toast(err.message, true);
  }
}

async function cancelSetupDownload() {
  const cancelBtn = $("btn-setup-cancel");
  if (cancelBtn) cancelBtn.disabled = true;
  try {
    const jobs = Array.isArray(setupUi.downloadJobs) ? setupUi.downloadJobs.slice() : [];
    for (const j of jobs) {
      await api(`/jobs/${encodeURIComponent(j.jobId)}/cancel`, {
        method: "POST",
        body: "{}",
      }).catch(() => null);
    }
    setupUi.downloadJobs = [];
    setupUi.downloadState = { active: false };
    stopSetupDownloadPoll();
    await refreshSetupStatus({ autoOpenIfMissing: false });
  } catch (err) {
    if (cancelBtn) cancelBtn.disabled = false;
    toast(err.message, true);
  }
}

function initModelsSetupModal() {
  $("btn-open-models").onclick = () => {
    if (!$("models-modal-overlay").hidden) closeModelsModal();
    else openModelsModal(true);
  };
  $("btn-close-models").onclick = closeModelsModal;
  $("models-modal-overlay").addEventListener("click", (e) => {
    if (e.target === $("models-modal-overlay")) closeModelsModal();
  });
  $("models-modal-overlay").addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModelsModal();
  });
  document.querySelectorAll(".settings-tab[data-settings-tab]").forEach((btn) => {
    btn.addEventListener("click", () => setSettingsTab(btn.dataset.settingsTab));
  });
  $("btn-setup-browse").onclick = browseSetupFolder;
  $("btn-setup-open-folder").onclick = () => openAppFolder("models");
  $("btn-setup-edit-sources").onclick = async () => {
    try {
      const response = await fetch("/api/setup/edit-model-sources", { method: "POST" });
      if (!response.ok) throw new Error((await response.json()).detail || "Couldn't open download sources.");
      await refreshSetupStatus();
    } catch (err) {
      toast(err.message, true);
    }
  };
  window.addEventListener("focus", () => {
    if (!$("models-modal-overlay").hidden && setupUi.tab === "models") refreshSetupStatus();
  });
  $("btn-setup-cancel").onclick = cancelSetupDownload;
  $("btn-settings-open-models")?.addEventListener("click", () => openAppFolder("models"));
  $("btn-settings-browse-models")?.addEventListener("click", browseSetupFolder);
  $("btn-settings-open-projects")?.addEventListener("click", () => openAppFolder("project-folder", null, ""));
  $("btn-settings-browse-projects")?.addEventListener("click", () => {
    if (typeof pickProjectsFolder === "function") pickProjectsFolder();
  });
  $("settings-quality-seg")?.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-quality]");
    if (b) settingsSaveQuality(b.dataset.quality);
  });
  settingsLoadQuality();
  const keyboard = $("settings-steam-keyboard");
  async function syncKeyboard() {
    try {
      const { settings } = await api("/settings");
      keyboard.closest(".settings-row").hidden = typeof settings.steam_keyboard !== "boolean";
      keyboard.checked = settings.steam_keyboard === true;
    } catch (_) {}
  }
  liveSyncOn("hello", syncKeyboard);
  liveSyncOn("settings", syncKeyboard);
  keyboard.addEventListener("change", async () => {
    keyboard.disabled = true;
    try {
      await api("/settings", { method: "POST", body: JSON.stringify({ steam_keyboard: keyboard.checked }) });
    } catch (err) {
      keyboard.checked = !keyboard.checked;
      toast(err.message, true);
    } finally {
      keyboard.disabled = false;
    }
  });
  $("settings-opt-celebrate")?.addEventListener("change", (e) => {
    try {
      localStorage.setItem("polysprite.celebrate", e.target.checked ? "1" : "0");
    } catch (_) {}
  });
  document.querySelectorAll("[data-outfit-preference]").forEach((input) => {
    input.addEventListener("change", () => {
      localStorage.setItem(`ps.preference.lowpoly.${input.dataset.outfitPreference}`, input.checked ? "1" : "0");
    });
  });
  $("chk-settings-engine-log")?.addEventListener("change", (e) => settingsSaveEngineLog(e.target.checked));
  $("btn-settings-open-logs")?.addEventListener("click", () => openAppFolder("logs"));
  $("btn-settings-open-activity")?.addEventListener("click", () => {
    closeModelsModal();
    $("btn-activity")?.click();
  });
  llmOnChange(() => {
    if (!$("models-modal-overlay").hidden && uiState.setupStatus) renderSetupModal(uiState.setupStatus);
  });
}
