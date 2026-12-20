/* ======================================================================== */
/* Language model choices shared by Settings, plugin drawers and the       */
/* Plugins dialog (each plugin task's model). A model is a key:            */
/* b:<built-in id>, e:<endpoint model> or off; a task can also follow the  */
/* default ("default").                                                    */
/* ======================================================================== */

const llmUi = { cfg: null, listeners: new Set(), loading: null };

async function llmFetch(path = "", body = undefined) {
  const opts = { method: body === undefined ? "GET" : "POST",
                 headers: { "Content-Type": "application/json", "X-Polysprite-Actor": "ui",
                            ...(typeof PS_CLIENT_ID !== "undefined" ? { "X-Polysprite-Client": PS_CLIENT_ID } : {}) } };
  if (body !== undefined) opts.body = JSON.stringify(body);
  const res = await fetch(`/api/lite/settings/llm${path}`, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error((data && data.detail) || `HTTP ${res.status}`);
  return data;
}

function llmSet(cfg) {
  llmUi.cfg = cfg;
  llmUi.listeners.forEach((fn) => { try { fn(cfg); } catch (_) {} });
  return cfg;
}

// Fresh settings (the built-in list is the models folder as it is now).
function llmLoad() {
  if (!llmUi.loading) {
    llmUi.loading = llmFetch().then(llmSet).finally(() => { llmUi.loading = null; });
  }
  return llmUi.loading;
}

async function llmSave(patch) {
  try {
    return llmSet(await llmFetch("", patch));
  } catch (err) {
    if (typeof toast === "function") toast(err.message, true);
    llmLoad().catch(() => {});
    return null;
  }
}

function llmOnChange(fn) { llmUi.listeners.add(fn); }

// The key a task uses: its own, or the default's ("default" for a task that follows it).
function llmTaskKey(task) {
  const cfg = llmUi.cfg;
  if (!cfg) return "default";
  if (task === "default") return cfg.default;
  return (cfg.tasks || {})[task] || "default";
}
function llmResolved(task) {
  const k = llmTaskKey(task);
  return k === "default" ? (llmUi.cfg ? llmUi.cfg.default : "off") : k;
}

function llmBuiltin(key) {
  return ((llmUi.cfg && llmUi.cfg.models) || []).find((m) => m.key === key) || null;
}

function llmName(key) {
  const cfg = llmUi.cfg;
  if (key === "off") return "Off";
  if (!key) return "";
  if (key.startsWith("e:")) return key.slice(2);
  const m = llmBuiltin(key);
  if (m) return m.name;
  return (cfg && cfg.names && cfg.names[key]) || key.slice(2);
}

function llmAppMb() {
  const st = typeof uiState !== "undefined" ? uiState.setupStatus : null;
  const rows = ((st && st.items) || []).filter((it) => it.group === "llm");
  return rows.reduce((a, it) => a + (Number(it.size_mb) || 0), 0) || 3903;
}

function llmMb(mb) { return mb >= 1000 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`; }

// The model menu: [{key, label, group, disabled}]. Built-in models first, then the endpoint's, then Off.
function llmOptions(task) {
  const cfg = llmUi.cfg;
  if (!cfg) return [];
  const out = [];
  if (task !== "default") out.push({ key: "default", label: `Default · ${llmName(cfg.default)}`, group: "" });
  const usable = (cfg.models || []).filter((m) => m.format);
  if (cfg.app_key && !usable.some((m) => m.key === cfg.app_key)) {
    out.push({ key: cfg.app_key, label: `${llmName(cfg.app_key)} · ${llmMb(llmAppMb())}`, group: "Built-in" });
  }
  usable.forEach((m) => out.push({ key: m.key, label: `${m.name}${m.vision ? " · sees images" : ""}`, group: "Built-in" }));
  const ep = cfg.endpoint || {};
  const found = ep.models || [];
  if (found.length) found.forEach((name) => out.push({ key: `e:${name}`, label: name, group: "My endpoint" }));
  else out.push({ key: "", label: ep.endpoint ? "Test it to list its models" : "Not set up", group: "My endpoint", disabled: true });
  const cur = llmTaskKey(task);
  if (cur && cur !== "default" && cur !== "off" && !out.some((o) => o.key === cur)) {
    out.push({ key: cur, label: llmName(cur), group: cur.startsWith("e:") ? "My endpoint" : "Built-in" });
  }
  out.push({ key: "off", label: "Off", group: "" });
  return out;
}

function llmFillSelect(sel, task) {
  if (!sel) return;
  const groups = new Map();
  sel.replaceChildren();
  llmOptions(task).forEach((o) => {
    const opt = document.createElement("option");
    opt.value = o.key;
    opt.textContent = o.label;
    opt.disabled = !!o.disabled;
    if (!o.group) {
      sel.appendChild(opt);
      return;
    }
    if (!groups.has(o.group)) {
      const g = document.createElement("optgroup");
      g.label = o.group;
      groups.set(o.group, g);
      sel.appendChild(g);
    }
    groups.get(o.group).appendChild(opt);
  });
  sel.value = llmTaskKey(task);
}

// The temperature field for the model a task resolves to: the user's choice, else the model's declared
// temperature as the placeholder, else "Server default". Nothing for a task that is off.
function llmTemperatureField(task) {
  const cfg = llmUi.cfg;
  const key = llmResolved(task);
  if (!cfg || key === "off" || !key) return null;
  const input = document.createElement("input");
  input.type = "number";
  input.id = `llm-temperature-${task}`;
  input.min = "0";
  input.max = "2";
  input.step = "0.1";
  input.setAttribute("aria-label", "Temperature");
  const declared = (cfg.default_temperatures || {})[key];
  input.placeholder = declared === undefined ? "Server default" : declared.toFixed(1);
  const chosen = (cfg.temperatures || {})[key];
  input.value = chosen === undefined ? "" : String(chosen);
  input.onchange = () => llmSave({ temperatures: { [key]: input.value.trim() === "" ? null : Number(input.value) } });
  input.onkeydown = (e) => { if (e.key === "Enter") input.blur(); };
  const label = document.createElement("label");
  label.className = "llm-temp";
  label.append("Temperature", input);
  return label;
}

// Put the task's temperature field at the end of `host`, replacing the one there.
function llmMountTemperature(host, task) {
  host.querySelector(".llm-temp")?.remove();
  const field = llmTemperatureField(task);
  if (field) host.append(field);
}

// Whether a task's model can answer now: {state, text}. state: ready | missing | downloading |
// unusable | off | unset (endpoint without an address).
function llmTaskState(task) {
  const cfg = llmUi.cfg;
  if (!cfg) return { state: "ready", text: "" };
  const key = llmResolved(task);
  if (!cfg.has_builtin && !cfg.endpoint.endpoint) return { state: "unset", text: "Not set" };
  if (key === "off") return { state: "off", text: "Off" };
  if (key.startsWith("e:")) {
    return (cfg.endpoint || {}).endpoint ? { state: "ready", text: key.slice(2) } : { state: "unset", text: "Not set" };
  }
  const m = llmBuiltin(key);
  if (m && m.format) return { state: "ready", text: m.name };
  if (m) return { state: "unusable", text: m.problem || "Can't use it" };
  if (key === cfg.app_key) {
    const dl = llmDownload();
    return dl ? { state: "downloading", text: `Downloading ${Math.round(dl * 100)}%`, pct: dl }
      : { state: "missing", text: "Not downloaded" };
  }
  return { state: "unusable", text: "Not in the models folder" };
}

// The language model download's progress (0..1), or 0 when it isn't downloading.
function llmDownload() {
  const st = typeof uiState !== "undefined" ? uiState.setupStatus : null;
  const dl = st && st.download;
  if (!dl || !dl.active || !String(dl.current_id || "").startsWith("llm")) return 0;
  const part = dl.bytes_total ? dl.bytes_done / dl.bytes_total : 0;
  const files = (st.items || []).filter((it) => it.group === "llm");
  const at = files.findIndex((it) => it.id === dl.current_id);
  const mb = (it) => Number(it.size_mb) || 0;
  const total = files.reduce((a, it) => a + mb(it), 0) || 1;
  const done = files.slice(0, Math.max(0, at)).reduce((a, it) => a + mb(it), 0) + (at >= 0 ? part * mb(files[at]) : 0);
  return Math.max(0.01, Math.min(1, done / total));
}

function llmStartDownload() {
  if (typeof startSetupDownload === "function") startSetupDownload(["llm"]);
}

// Settings › Agents (with the endpoint fields open when asked).
function llmOpenSettings(endpoint = false) {
  if (typeof openSettingsModal === "function") openSettingsModal("agents", { endpoint });
  else if (typeof openModelsModal === "function") openModelsModal(true, "llm", { endpoint });
}
