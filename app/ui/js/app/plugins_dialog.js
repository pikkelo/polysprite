/* ======================================================================== */
/* Plugins Dialog, Confirm Prompt, Upload/Drop & Safe Mode                  */
/* ======================================================================== */

const pluginsDlgState = {
  plugins: [],
  safeMode: { on: false, forced: false, chosen: false },
  folders: { user: "", dev: [] },
  devMode: false,
  aiEditing: false,
  selectedName: null,
  installing: new Set(),
  moreOpen: false,
  confirm: null,
  initDone: false,
};

const PLUGIN_SOURCE_ORDER = { bundled: 0, user: 1, dev: 2 };

async function pluginsApi(path, opts = {}) {
  const headers = {
    "X-Polysprite-Actor": "ui",
    ...(typeof PS_CLIENT_ID !== "undefined" ? { "X-Polysprite-Client": PS_CLIENT_ID } : {}),
  };
  if (!opts.rawBody) headers["Content-Type"] = "application/json";
  let res;
  try {
    res = await fetch(`/api/lite/plugins${path}`, {
      ...opts,
      headers: { ...headers, ...(opts.headers || {}) },
    });
  } catch (_) {
    const err = new Error("Can't reach the Polysprite engine.");
    err.status = 0;
    err.code = "offline";
    throw err;
  }
  let body = null;
  const text = await res.text();
  try {
    body = text ? JSON.parse(text) : null;
  } catch (_) {
    body = null;
  }
  if (!res.ok) {
    const detail =
      (body && typeof body.detail === "string" && body.detail) ||
      (typeof errorDetailText === "function" ? errorDetailText(body, null) : null) ||
      `Request failed (HTTP ${res.status}).`;
    const err = new Error(detail);
    err.status = res.status;
    if (body && typeof body === "object") {
      for (const k of ["code", "fix", "prompt", "needs_update", "name", "plugin"]) {
        if (k in body) err[k] = body[k];
      }
    }
    throw err;
  }
  return body;
}

function formatPluginMb(sizeMb, sizeBytes) {
  const mb = Number.isFinite(Number(sizeMb)) && Number(sizeMb) > 0
    ? Number(sizeMb)
    : Number.isFinite(Number(sizeBytes)) && Number(sizeBytes) > 0
      ? Number(sizeBytes) / 1_000_000
      : 0;
  if (!mb) return "";
  if (mb >= 1024) return `${(mb / 1024).toFixed(mb >= 10240 ? 1 : 2)} GB`;
  if (mb >= 0.1) return `${mb.toFixed(mb >= 10 ? 0 : 1)} MB`;
  const kb = Math.max(1, Math.round((Number(sizeBytes) || mb * 1_000_000) / 1000));
  return `${kb} KB`;
}

function sortPluginsList(items) {
  return (items || []).slice().sort((a, b) => {
    const sa = PLUGIN_SOURCE_ORDER[a.source] ?? 9;
    const sb = PLUGIN_SOURCE_ORDER[b.source] ?? 9;
    if (sa !== sb) return sa - sb;
    return String(a.title || a.name).localeCompare(String(b.title || b.name));
  });
}

function applyPluginsListingData(data, preferName = null) {
  if (!data || typeof data !== "object") return;
  pluginsDlgState.plugins = sortPluginsList(Array.isArray(data.plugins) ? data.plugins : []);
  renderSetupModal(uiState.setupStatus);
  pluginsDlgState.safeMode = {
    on: !!(data.safe_mode && data.safe_mode.on),
    forced: !!(data.safe_mode && data.safe_mode.forced),
    chosen: !!(data.safe_mode && data.safe_mode.chosen),
  };
  pluginsDlgState.folders = data.folders && typeof data.folders === "object" ? data.folders : { user: "", dev: [] };
  pluginsDlgState.devMode = !!data.dev_mode;
  pluginsDlgState.aiEditing = !!data.ai_editing;

  const list = pluginsDlgState.plugins;
  if (preferName && list.some((p) => p.name === preferName)) {
    pluginsDlgState.selectedName = preferName;
  } else if (!pluginsDlgState.selectedName || !list.some((p) => p.name === pluginsDlgState.selectedName)) {
    pluginsDlgState.selectedName = list.length ? list[0].name : null;
  }
  renderPluginsChrome();
  if (!$("plugins-modal-overlay")?.hidden) renderPluginsDialog();
}

async function refreshPluginsSummary(preferName = null) {
  try {
    const data = await pluginsApi("");
    applyPluginsListingData(data, preferName);
    return data;
  } catch (_) {
    return null;
  }
}

function renderPluginsChrome() {
  const chip = $("plugins-safe-chip");
  const safe = pluginsDlgState.safeMode;
  if (chip) {
    chip.hidden = !safe.on;
    window.shellSyncEmptyState?.();
    chip.title = safe.forced
      ? "Polysprite started in safe mode"
      : "Safe mode is on — click to manage plugins";
  }
  const ov = $("plugins-modal-overlay");
  const openBtn = $("btn-open-plugins");
  if (openBtn && ov) {
    const isOpen = !ov.hidden;
    openBtn.classList.toggle("active", isOpen);
    openBtn.setAttribute("aria-expanded", String(isOpen));
  }
}

function setPluginsMoreOpen(on) {
  pluginsDlgState.moreOpen = !!on;
  const menu = $("plugins-more-menu");
  const btn = $("btn-plugins-more");
  if (menu) menu.hidden = !pluginsDlgState.moreOpen;
  if (btn) {
    btn.classList.toggle("is-open", pluginsDlgState.moreOpen);
    btn.setAttribute("aria-expanded", String(pluginsDlgState.moreOpen));
  }
}

function syncPluginsMoreAndSafeStrip() {
  const safe = pluginsDlgState.safeMode;
  const strip = $("plugins-safe-strip");
  const stripText = $("plugins-safe-strip-text");
  const leaveBtn = $("btn-plugins-leave-safe");
  if (strip) strip.hidden = !safe.on;
  if (stripText) {
    stripText.textContent = safe.forced
      ? "Safe mode: started with every plugin off. Restart Polysprite normally to leave."
      : "Safe mode: every plugin is off.";
  }
  if (leaveBtn) {
    leaveBtn.hidden = !!safe.forced;
    leaveBtn.disabled = !!safe.forced || !!uiState.busy;
  }

  const togSafe = $("btn-plugins-toggle-safe");
  if (togSafe) {
    togSafe.textContent = safe.on ? "Leave Safe Mode" : "Enter Safe Mode";
    togSafe.disabled = !!safe.forced || !!uiState.busy;
    togSafe.title = safe.forced ? "Started in safe mode. Restart Polysprite normally to leave." : "";
  }
  const aiChk = $("chk-plugins-ai-editing");
  const devBtn = $("btn-plugins-open-dev-folder");
  if (aiChk) {
    aiChk.checked = !!pluginsDlgState.aiEditing;
    aiChk.disabled = !!uiState.busy;
  }
  if (devBtn) devBtn.hidden = !pluginsDlgState.devMode;
}

function renderPluginsList() {
  const listEl = $("plugins-list");
  const dropEl = $("plugins-drop-zone");
  if (!listEl) return;
  const safeOn = pluginsDlgState.safeMode.on;
  listEl.classList.toggle("is-safe", safeOn);

  const plugins = pluginsDlgState.plugins;
  if (dropEl) {
    const hasCustom = plugins.some((p) => p.source === "user" || p.source === "dev");
    dropEl.classList.toggle("is-empty", !hasCustom);
  }

  listEl.replaceChildren();
  plugins.forEach((p) => {
    const sel = p.name === pluginsDlgState.selectedName;
    const isInst = pluginsDlgState.installing.has(p.name);
    const row = document.createElement("div");
    row.className = `plugins-row${sel ? " sel" : ""}`;
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", String(sel));
    row.tabIndex = 0;

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "plugins-row-check";
    cb.setAttribute("aria-label", `Toggle ${p.title || p.name}`);

    if (isInst) {
      cb.checked = true;
      cb.disabled = true;
    } else if (p.state === "needs_update" || p.state === "broken") {
      cb.checked = false;
      cb.disabled = true;
    } else if (safeOn) {
      if (p.state === "safe_mode") {
        cb.checked = true;
        cb.disabled = false;
        cb.classList.add("is-safe-on");
        cb.title = "Turn off before leaving safe mode";
      } else {
        cb.checked = false;
        cb.disabled = true;
      }
    } else {
      cb.checked = p.enabled;
      cb.disabled = false;
    }

    cb.addEventListener("click", (e) => e.stopPropagation());
    cb.addEventListener("change", () => {
      pluginsDlgState.selectedName = p.name;
      if (safeOn) {
        if (p.state === "safe_mode") {
          disablePlugin(p);
        } else {
          cb.checked = false;
        }
        return;
      }
      if (p.enabled) {
        cb.checked = true;
        disablePlugin(p);
      } else {
        cb.checked = false;
        requestEnablePlugin(p);
      }
    });

    const head = document.createElement("div");
    head.className = "plugins-row-head";
    const titleSpan = document.createElement("span");
    titleSpan.className = "plugins-row-title";
    titleSpan.textContent = p.title || p.name;
    head.appendChild(titleSpan);

    if (p.state === "stopped" || p.state === "broken") {
      const dot = document.createElement("span");
      dot.className = "plugins-stopped-dot";
      dot.title = p.state === "stopped" ? "Stopped" : "Broken";
      head.appendChild(dot);
    } else if (p.state === "needs_update") {
      const badge = document.createElement("span");
      badge.className = "plugins-badge-update";
      badge.textContent = "Needs update";
      head.appendChild(badge);
    }

    const src = document.createElement("span");
    src.className = "plugins-src-tag";
    src.textContent = p.approval ? "Needs OK" : p.library ? "Library" : p.source_label || p.source;

    const desc = document.createElement("div");
    desc.className = "plugins-row-desc";
    if (isInst) {
      const bar = document.createElement("span");
      bar.className = "plugins-row-bar";
      bar.appendChild(document.createElement("i"));
      desc.appendChild(bar);
    } else if (p.state === "stopped" || p.state === "broken") {
      desc.classList.add("err");
      desc.textContent = p.problem || "Stopped";
    } else {
      desc.textContent = p.description || p.problem || "";
    }

    row.append(cb, head, src, desc);
    row.addEventListener("click", () => {
      if (pluginsDlgState.selectedName !== p.name) {
        pluginsDlgState.selectedName = p.name;
        renderPluginsList();
        renderPluginDetail();
      }
    });
    row.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        pluginsDlgState.selectedName = p.name;
        renderPluginsList();
        renderPluginDetail();
      }
    });
    listEl.appendChild(row);
  });
  const selEl = listEl.querySelector(".plugins-row.sel");
  if (selEl && typeof selEl.scrollIntoView === "function") {
    selEl.scrollIntoView({ block: "nearest" });
  }
}

function buildPluginPrimaryButton(p) {
  const safeOn = pluginsDlgState.safeMode.on;
  const isInst = pluginsDlgState.installing.has(p.name);
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "small";

  if (isInst) {
    btn.textContent = "Turning on…";
    btn.disabled = true;
    return btn;
  }
  if (safeOn) {
    if (p.state === "safe_mode") {
      btn.textContent = "Turn off";
      btn.onclick = () => disablePlugin(p);
    } else {
      btn.textContent = "Turn on";
      btn.disabled = true;
      btn.title = "Leave safe mode first";
    }
    return btn;
  }
  if (p.state === "on") {
    btn.textContent = "Turn off";
    btn.onclick = () => disablePlugin(p);
  } else if (p.state === "stopped") {
    btn.textContent = "Turn on again";
    btn.onclick = () => requestEnablePlugin(p);
  } else if (p.state === "needs_update" || p.state === "broken") {
    btn.textContent = "Turn on";
    btn.disabled = true;
  } else {
    btn.textContent = "Turn on";
    btn.onclick = () => requestEnablePlugin(p);
  }
  return btn;
}

function createPluginSettingControl(p, s) {
  const row = document.createElement("div");
  row.className = "plugins-set-row";

  if (s.type === "bool") {
    const lbl = document.createElement("label");
    lbl.className = "check-row";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = !!s.value;
    cb.onchange = () => savePluginSetting(p, s.key, cb.checked, cb);
    const span = document.createElement("span");
    span.textContent = s.label;
    lbl.append(cb, span);
    row.appendChild(lbl);
    return row;
  }

  const labelEl = document.createElement("span");
  labelEl.className = "plugins-set-label";
  labelEl.textContent = s.label;
  const ctrl = document.createElement("div");
  ctrl.className = "plugins-set-ctrl";

  if ((s.type === "int" || s.type === "float") && s.min !== null && s.min !== undefined && s.max !== null && s.max !== undefined) {
    const range = document.createElement("input");
    range.type = "range";
    range.min = String(s.min);
    range.max = String(s.max);
    range.step = s.type === "int" ? "1" : String((Number(s.max) - Number(s.min)) / 100 || 0.01);
    range.value = String(s.value ?? s.default ?? s.min);
    range.setAttribute("aria-label", s.label);
    const valEl = document.createElement("span");
    valEl.className = "plugins-set-val";
    const fmt = (v) => (s.type === "int" ? String(Math.round(Number(v))) : Number(v).toFixed(2).replace(/\.?0+$/, (m) => (m.startsWith(".") ? "" : m)));
    valEl.textContent = fmt(range.value);
    range.oninput = () => {
      valEl.textContent = fmt(range.value);
    };
    range.onchange = () => {
      const parsed = s.type === "int" ? parseInt(range.value, 10) : parseFloat(range.value);
      savePluginSetting(p, s.key, parsed, range);
    };
    ctrl.append(range, valEl);
  } else if (s.type === "int" || s.type === "float") {
    const inp = document.createElement("input");
    inp.type = "number";
    if (s.min !== null && s.min !== undefined) inp.min = String(s.min);
    if (s.max !== null && s.max !== undefined) inp.max = String(s.max);
    inp.step = s.type === "int" ? "1" : "any";
    inp.value = String(s.value ?? s.default ?? 0);
    inp.setAttribute("aria-label", s.label);
    inp.onchange = () => {
      const parsed = s.type === "int" ? parseInt(inp.value, 10) : parseFloat(inp.value);
      if (Number.isFinite(parsed)) savePluginSetting(p, s.key, parsed, inp);
    };
    ctrl.appendChild(inp);
  } else if (s.type === "choice") {
    const sel = document.createElement("select");
    sel.setAttribute("aria-label", s.label);
    (s.choices || []).forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      sel.appendChild(opt);
    });
    sel.value = String(s.value ?? s.default ?? "");
    sel.onchange = () => savePluginSetting(p, s.key, sel.value, sel);
    ctrl.appendChild(sel);
  } else {
    const inp = document.createElement("input");
    inp.type = "text";
    inp.value = String(s.value ?? s.default ?? "");
    inp.setAttribute("aria-label", s.label);
    inp.onchange = () => savePluginSetting(p, s.key, inp.value, inp);
    ctrl.appendChild(inp);
  }

  row.append(labelEl, ctrl);
  return row;
}

function hasLlmTasks(p) {
  return p.enabled && p.loaded && p.llm_tasks?.length;
}

// The language model each of the plugin's tasks uses ([llm.<task>] in plugin.toml): the app's one
// model menu, and under it what's missing for that model, with the way to fix it.
function buildPluginLlmSection(p) {
  const sec = document.createElement("div");
  sec.className = "plugins-sec";
  sec.id = "plugins-llm-sec";
  const lbl = document.createElement("span");
  lbl.className = "plugins-sec-label";
  lbl.textContent = "Language model";
  sec.appendChild(lbl);
  p.llm_tasks.forEach(({ task, label }) => {
    const row = document.createElement("div");
    row.className = "plugins-llm-row";
    const name = document.createElement("span");
    name.className = "plugins-llm-label";
    name.textContent = label;
    const sel = document.createElement("select");
    sel.dataset.task = task;
    sel.setAttribute("aria-label", `${label}: language model`);
    llmFillSelect(sel, task);
    sel.onchange = () => llmSave({ tasks: { [task]: sel.value } }).then(() => llmMountTemperature(row, task));
    row.append(name, sel);
    llmMountTemperature(row, task);
    sec.appendChild(row);
    const line = buildPluginLlmLine(task);
    if (line) sec.appendChild(line);
  });
  return sec;
}

function buildPluginLlmLine(task) {
  const st = llmTaskState(task);
  if (st.state === "ready" || st.state === "off") return null;
  const line = document.createElement("div");
  line.className = "plugins-llm-line";
  const txt = document.createElement("span");
  txt.textContent = st.text;
  txt.className = st.state === "downloading" ? "busy-ink" : "warn-ink";
  line.appendChild(txt);
  if (st.state === "downloading") {
    const bar = document.createElement("span");
    bar.className = "setup-bar";
    const fill = document.createElement("i");
    fill.style.width = `${Math.round(st.pct * 100)}%`;
    bar.appendChild(fill);
    line.appendChild(bar);
    return line;
  }
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "tiny";
  if (st.state === "missing") {
    btn.textContent = `Download · ${llmMb(llmAppMb())}`;
    btn.onclick = () => llmStartDownload();
  } else {
    btn.textContent = "Settings…";
    btn.onclick = () => llmOpenSettings(st.state === "unset");
  }
  line.appendChild(btn);
  return line;
}

function renderPluginDetail() {
  const det = $("plugins-detail");
  if (!det) return;
  det.replaceChildren();

  const p = pluginsDlgState.plugins.find((x) => x.name === pluginsDlgState.selectedName);
  if (!p) {
    const empty = document.createElement("div");
    empty.className = "plugins-detail-empty";
    empty.textContent = pluginsDlgState.plugins.length ? "Select a plugin." : "No plugins found.";
    det.appendChild(empty);
    return;
  }

  const head = document.createElement("div");
  head.className = "plugins-detail-head";
  const h3 = document.createElement("h3");
  h3.textContent = p.title || p.name;
  head.append(h3, buildPluginPrimaryButton(p));
  det.appendChild(head);

  const src = document.createElement("div");
  src.className = "plugins-detail-src";
  const srcParts = [p.source_label || p.source];
  if (p.library) srcParts.push("library");
  if (p.version) srcParts.push(`v${p.version}`);
  if (Array.isArray(p.hides) && p.hides.length) srcParts.push(`overrides ${p.hides.join(", ")}`);
  src.textContent = srcParts.join(" · ");
  det.appendChild(src);

  // Status / problem line
  if (p.state === "stopped") {
    const st = document.createElement("div");
    st.className = "plugins-detail-stat err";
    const reason = p.problem || "it failed.";
    st.textContent = /^stopped/i.test(reason) ? reason : `Stopped: ${reason}`;
    det.appendChild(st);
  } else if (p.state === "broken") {
    const st = document.createElement("div");
    st.className = "plugins-detail-stat err";
    st.textContent = `Can't load: ${p.problem || "invalid manifest."}`;
    det.appendChild(st);
  } else if (p.state === "needs_update") {
    const st = document.createElement("div");
    st.className = "plugins-detail-stat warn";
    st.textContent = "Made for a newer Polysprite. It turns on after the app is updated.";
    det.appendChild(st);
  } else if (p.state === "safe_mode") {
    const st = document.createElement("div");
    st.className = "plugins-detail-stat warn";
    st.textContent = "Safe mode is on. Turn off plugins you don't want before leaving safe mode.";
    det.appendChild(st);
  }

  if (p.problems.length) {
    const list = document.createElement("ul");
    list.className = "plugins-detail-stat err";
    p.problems.forEach(({ when, reason }) => {
      const item = document.createElement("li");
      item.textContent = reason;
      item.title = when;
      list.appendChild(item);
    });
    det.appendChild(list);
  }

  if (hasLlmTasks(p)) det.appendChild(buildPluginLlmSection(p));

  // Registered additions when enabled; plugin details before enabling.
  if (p.state === "on") {
    if (p.description) {
      const descEl = document.createElement("div");
      descEl.className = "plugins-claim";
      descEl.textContent = p.description;
      det.appendChild(descEl);
    }

    const addsSec = document.createElement("div");
    addsSec.className = "plugins-sec";
    const lbl = document.createElement("span");
    lbl.className = "plugins-sec-label";
    lbl.textContent = "Adds";
    addsSec.appendChild(lbl);

    const manifest = psPipe.manifest;
    const primary = new Set((manifest?.kinds || []).flatMap(kind => kind.primary_screens || []));
    const screens = (manifest?.screens || []).filter(screen => screen.owner === `plugin:${p.name}` && !primary.has(screen.id));
    const items = screens.map(sc => ({ line: `New screen under More: ${sc.label}`, sc }));
    for (const entry of [...(p.adds || []), ...(p.shares || [])]) {
      const line = entry.replace(/^New screen under Extras:/, "New screen under More:");
      if (!items.some(item => item.line === line)) items.push({ line });
    }
    const mainItems = items.filter(({ line, sc }) => sc || !/^New action:\s*/i.test(line));
    const actionItems = items.filter(({ line, sc }) => !sc && /^New action:\s*/i.test(line));

    const buildAddsList = (listItems, stripActionPrefix = false) => {
      const ul = document.createElement("ul");
      ul.className = `plugins-adds${pluginsDlgState.safeMode.on ? " is-was" : ""}`;
      listItems.forEach(({ line, sc }) => {
        const li = document.createElement("li");
        const text = stripActionPrefix ? line.replace(/^New action:\s*/i, "") : line;
        li.appendChild(document.createTextNode(text));
        if (sc && !pluginsDlgState.safeMode.on) {
          const showBtn = document.createElement("button");
          showBtn.type = "button";
          showBtn.className = "tiny";
          showBtn.textContent = "Show";
          const curKind = (typeof uiState !== "undefined" && uiState.kind) || "";
          const allowed = !Array.isArray(sc.kinds) || !sc.kinds.length || !curKind || sc.kinds.includes(curKind);
          if (!allowed) {
            showBtn.disabled = true;
            showBtn.title = `Available for ${sc.kinds.join(" / ")} projects`;
          } else {
            showBtn.onclick = () => {
              closePluginsModal();
              if (typeof setStudioMode === "function") setStudioMode(sc.id);
            };
          }
          li.appendChild(showBtn);
        }
        ul.appendChild(li);
      });
      return ul;
    };

    if (mainItems.length) {
      addsSec.appendChild(buildAddsList(mainItems, false));
    }
    if (actionItems.length) {
      const detActions = document.createElement("details");
      detActions.className = "plugins-actions-details";
      const sum = document.createElement("summary");
      sum.textContent = `Actions (${actionItems.length})`;
      detActions.append(sum, buildAddsList(actionItems, true));
      addsSec.appendChild(detActions);
    }
    if (!mainItems.length && !actionItems.length) {
      const none = document.createElement("div");
      none.className = "plugins-dl";
      none.textContent = "No workspace items registered.";
      addsSec.appendChild(none);
    }
    det.appendChild(addsSec);
  } else {
    const claimSec = document.createElement("div");
    claimSec.className = "plugins-sec";
    const lbl = document.createElement("span");
    lbl.className = "plugins-sec-label";
    lbl.textContent = "Description";
    claimSec.appendChild(lbl);

    const quote = document.createElement("div");
    quote.className = "plugins-claim";
    if (p.description) {
      const dLine = document.createElement("div");
      dLine.textContent = p.description;
      quote.appendChild(dLine);
    }
    if (p.author) {
      const aLine = document.createElement("div");
      aLine.className = "plugins-author-line";
      aLine.textContent = `Author: ${p.author}`;
      quote.appendChild(aLine);
    }
    if (!quote.childElementCount) {
      const emptyClaim = document.createElement("div");
      emptyClaim.textContent = "No description provided.";
      quote.appendChild(emptyClaim);
    }
    claimSec.appendChild(quote);
    det.appendChild(claimSec);
  }

  // What it may use beyond its own folder: plain lines, enforced on every call, never asked about.
  const currentPermissions = p.permissions.filter((line) => !p.approval?.permission_labels.includes(line));
  if (currentPermissions.length) {
    const permSec = document.createElement("div");
    permSec.className = "plugins-sec";
    const lbl = document.createElement("span");
    lbl.className = "plugins-sec-label";
    lbl.textContent = "Uses";
    const ul = document.createElement("ul");
    ul.className = "plugins-adds plugins-perms";
    currentPermissions.forEach((line) => {
      const li = document.createElement("li");
      li.textContent = line;
      ul.appendChild(li);
    });
    permSec.append(lbl, ul);
    det.appendChild(permSec);
  }

  // Downloads summary (its models)
  const dlLine = document.createElement("div");
  dlLine.className = "plugins-dl";
  dlLine.textContent = p.download_words || "Downloads nothing";
  det.appendChild(dlLine);

  // Models list ([models])
  if (Array.isArray(p.models) && p.models.length) {
    const modSec = document.createElement("div");
    modSec.className = "plugins-sec";
    const lbl = document.createElement("span");
    lbl.className = "plugins-sec-label";
    lbl.textContent = "Models";
    modSec.appendChild(lbl);

    const modList = document.createElement("div");
    modList.className = "plugins-models-list";
    const isInst = pluginsDlgState.installing.has(p.name);
    const canDownload = p.state === "on" && !pluginsDlgState.safeMode.on && !isInst && !uiState.busy;

    p.models.forEach((m) => {
      const mRow = document.createElement("div");
      mRow.className = "plugins-model-row";

      const mMain = document.createElement("div");
      mMain.className = "plugins-model-main";
      const mName = document.createElement("div");
      mName.className = "plugins-model-name";
      mName.textContent = m.label || m.id;
      const mMeta = document.createElement("div");
      mMeta.className = "plugins-model-meta";
      const sz = formatPluginMb(m.size_mb, m.size_bytes);
      mMeta.textContent = [sz, m.license || ""].filter(Boolean).join(" · ");
      mMain.append(mName, mMeta);

      const mAct = document.createElement("div");
      mAct.className = "plugins-model-act";
      if (m.installed) {
        const pill = document.createElement("span");
        pill.className = "tag-badge";
        pill.textContent = "Ready";
        mAct.appendChild(pill);
      } else {
        const dlBtn = document.createElement("button");
        dlBtn.type = "button";
        dlBtn.className = "tiny";
        dlBtn.textContent = "Download";
        dlBtn.disabled = !canDownload;
        if (p.state !== "on") {
          dlBtn.title = `Turn on ${p.title || p.name} first`;
        } else if (pluginsDlgState.safeMode.on) {
          dlBtn.title = "Leave safe mode first";
        }
        dlBtn.onclick = () => downloadPluginModel(p, m);
        mAct.appendChild(dlBtn);
      }

      mRow.append(mMain, mAct);
      modList.appendChild(mRow);
    });

    modSec.appendChild(modList);
    det.appendChild(modSec);
  }

  // Inline settings
  const inlineSettings = p.settings.filter((setting) => !setting.secret && setting.type !== "object");
  if (inlineSettings.length) {
    const setSec = document.createElement("div");
    setSec.className = "plugins-sec";
    const lbl = document.createElement("span");
    lbl.className = "plugins-sec-label";
    lbl.textContent = "Settings";
    setSec.appendChild(lbl);

    const setWrap = document.createElement("div");
    setWrap.className = "plugins-settings";
    inlineSettings.forEach((setting) => setWrap.appendChild(createPluginSettingControl(p, setting)));
    setSec.appendChild(setWrap);
    det.appendChild(setSec);
  }

  if (p.approval) {
    const approval = document.createElement("section");
    approval.className = "plugins-sec";
    const heading = document.createElement("strong");
    heading.className = "plugins-detail-stat warn";
    heading.textContent = "AI changes need your OK";
    approval.appendChild(heading);
    if (p.approval.permission_labels.length) {
      const label = document.createElement("span");
      label.className = "plugins-sec-label";
      label.textContent = "New access it asks for";
      const list = document.createElement("ul");
      list.className = "plugins-adds";
      for (const permission of p.approval.permission_labels) {
        const item = document.createElement("li");
        item.textContent = permission;
        list.appendChild(item);
      }
      approval.append(label, list);
    }
    det.appendChild(approval);
  }

  // Recovery works from the shell even if the developer copy is off or broken.
  const canRevert = p.source === "dev" && Number(p.snapshot_count || 0) > 0;
  const canRemove = p.source === "user" || !!p.removable;
  const canCopyToDev = !!pluginsDlgState.devMode && (p.source === "bundled" || p.source === "user");
  const canRestoreBundled = !!pluginsDlgState.devMode && p.source === "dev" && p.hides.length > 0;
  if (p.approval || canRevert || canRemove || canCopyToDev || canRestoreBundled) {
    const foot = document.createElement("div");
    foot.className = "plugins-detail-foot";
    const footBusy = pluginsDlgState.installing.has(p.name) || !!uiState.busy;
    if (canCopyToDev) {
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "small";
      copyBtn.textContent = "Copy to Dev";
      copyBtn.disabled = footBusy;
      copyBtn.onclick = () => forkPluginToDev(p, copyBtn);
      foot.appendChild(copyBtn);
    }
    if (canRevert) {
      const revBtn = document.createElement("button");
      revBtn.type = "button";
      revBtn.className = "small";
      revBtn.textContent = `Revert (${p.snapshot_count})`;
      revBtn.title = "Restore the previous snapshot of this developer plugin";
      revBtn.disabled = footBusy;
      revBtn.onclick = () => revertDevPlugin(p);
      foot.appendChild(revBtn);
    }
    if (p.approval) {
      const approve = document.createElement("button");
      approve.type = "button";
      approve.className = "small primary";
      approve.textContent = p.approval.permissions.length ? "Approve new access" : "Approve AI changes";
      approve.disabled = footBusy;
      approve.onclick = () => approveDevPlugin(p, approve);
      foot.appendChild(approve);
    }
    if (canRestoreBundled) {
      const rstBtn = document.createElement("button");
      rstBtn.type = "button";
      rstBtn.className = "small danger";
      rstBtn.textContent = p.hides.includes("bundled") ? "Restore Bundled" : "Restore Original";
      rstBtn.disabled = footBusy;
      rstBtn.onclick = () => restoreBundledPlugin(p, rstBtn);
      foot.appendChild(rstBtn);
    }
    if (canRemove) {
      const remBtn = document.createElement("button");
      remBtn.type = "button";
      remBtn.className = "small danger";
      remBtn.textContent = "Remove";
      remBtn.disabled = footBusy;
      remBtn.onclick = () => requestRemovePlugin(p);
      foot.appendChild(remBtn);
    }
    det.appendChild(foot);
  }
}

function renderConfirmPrompt() {
  const ov = $("plugins-confirm-overlay");
  const titleEl = $("plugins-confirm-title");
  const bodyEl = $("plugins-confirm-body");
  const actsEl = $("plugins-confirm-actions");
  if (!ov || !titleEl || !bodyEl || !actsEl) return;

  const st = pluginsDlgState.confirm;
  if (!st) {
    ov.hidden = true;
    bodyEl.replaceChildren();
    actsEl.replaceChildren();
    return;
  }

  ov.hidden = false;
  bodyEl.replaceChildren();
  actsEl.replaceChildren();

  titleEl.textContent = st.title || "Confirm";
  const msg = document.createElement("div");
  msg.className = "plugins-dl";
  msg.textContent = st.message || "";
  bodyEl.appendChild(msg);

  if (st.errorMsg) {
    const errEl = document.createElement("div");
    errEl.className = "plugins-confirm-err";
    errEl.textContent = st.errorMsg;
    bodyEl.appendChild(errEl);
  }

  const cancelBtn = document.createElement("button");
  cancelBtn.type = "button";
  cancelBtn.className = "small";
  cancelBtn.textContent = st.cancelLabel || "Cancel";
  cancelBtn.disabled = !!st.busy;
  cancelBtn.onclick = () => closePluginsConfirm();

  const okBtn = document.createElement("button");
  okBtn.type = "button";
  okBtn.className = `small ${st.danger ? "danger" : "primary"}`;
  okBtn.textContent = st.confirmLabel || "OK";
  okBtn.disabled = !!st.busy;
  okBtn.onclick = () => st.onConfirm?.();

  actsEl.append(cancelBtn, okBtn);
}

function renderPluginsDialog() {
  syncPluginsMoreAndSafeStrip();
  renderPluginsList();
  renderPluginDetail();
  renderConfirmPrompt();
}

function openPluginsConfirm(spec) {
  pluginsDlgState.confirm = spec;
  renderConfirmPrompt();
}

function closePluginsConfirm() {
  if (pluginsDlgState.confirm && pluginsDlgState.confirm.busy) return;
  pluginsDlgState.confirm = null;
  renderConfirmPrompt();
}

async function openPluginsModal() {
  if (typeof positionTopOverlays === "function") positionTopOverlays();
  if ($("models-modal-overlay")) $("models-modal-overlay").hidden = true;
  if ($("guide-overlay")) $("guide-overlay").hidden = true;
  setPluginsMoreOpen(false);
  $("plugins-modal-overlay").hidden = false;
  renderPluginsChrome();
  renderPluginsDialog();
  llmLoad().catch(() => {});
  await refreshPluginsSummary();
}

function closePluginsModal() {
  setPluginsMoreOpen(false);
  pluginsDlgState.confirm = null;
  renderConfirmPrompt();
  const ov = $("plugins-modal-overlay");
  if (ov) ov.hidden = true;
  renderPluginsChrome();
}

async function requestEnablePlugin(p) {
  pluginsDlgState.installing.add(p.name);
  renderPluginsList();
  renderPluginDetail();
  try {
    const info = await pluginsApi("/enable", {
      method: "POST",
      body: JSON.stringify({ name: p.name }),
    });
    if (typeof psPipe !== "undefined" && typeof psPipelineRefresh === "function") await psPipelineRefresh();
    if (typeof window.psRefreshManifest === "function") await window.psRefreshManifest();
    toast(`${(info && info.title) || p.title || p.name} is on`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    pluginsDlgState.installing.delete(p.name);
    await refreshPluginsSummary(p.name);
  }
}

async function disablePlugin(p) {
  try {
    await pluginsApi("/disable", {
      method: "POST",
      body: JSON.stringify({ name: p.name }),
    });
    if (typeof psPipe !== "undefined" && typeof psPipelineRefresh === "function") await psPipelineRefresh();
    if (typeof window.psRefreshManifest === "function") await window.psRefreshManifest();
    toast(`${p.title || p.name} is off`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    await refreshPluginsSummary(p.name);
  }
}

function requestRemovePlugin(p) {
  openPluginsConfirm({
    kind: "remove",
    title: `Remove ${p.title || p.name}?`,
    message: "Its files, settings and data are deleted.",
    cancelLabel: "Cancel",
    confirmLabel: "Remove",
    danger: true,
    onConfirm: () => confirmRemovePlugin(p),
  });
}

async function confirmRemovePlugin(p) {
  if (pluginsDlgState.confirm) {
    pluginsDlgState.confirm.busy = true;
    pluginsDlgState.confirm.errorMsg = "";
    renderConfirmPrompt();
  }
  try {
    await pluginsApi("/remove", {
      method: "POST",
      body: JSON.stringify({ name: p.name, confirm: true }),
    });
    if (pluginsDlgState.confirm) pluginsDlgState.confirm.busy = false;
    closePluginsConfirm();
    if (typeof psPipe !== "undefined" && typeof psPipelineRefresh === "function") psPipelineRefresh();
    toast(`Removed ${p.title || p.name}`);
    await refreshPluginsSummary();
  } catch (err) {
    if (pluginsDlgState.confirm) {
      pluginsDlgState.confirm.busy = false;
      pluginsDlgState.confirm.errorMsg = err.message;
      renderConfirmPrompt();
    } else {
      toast(err.message, true);
    }
  }
}

async function revertDevPlugin(p) {
  try {
    await pluginsApi("/dev/revert", {
      method: "POST",
      body: JSON.stringify({ name: p.name }),
    });
    if (typeof psPipe !== "undefined" && typeof psPipelineRefresh === "function") psPipelineRefresh();
    toast(`Reverted ${p.title || p.name}`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    await refreshPluginsSummary(p.name);
  }
}

async function approveDevPlugin(p, button) {
  button.disabled = true;
  try {
    await pluginsApi("/dev/approve", {
      method: "POST",
      body: JSON.stringify({ name: p.name, snapshot: p.approval.snapshot }),
    });
    await window.psRefreshManifest();
    toast(`Approved ${p.title || p.name}`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    await refreshPluginsSummary(p.name);
  }
}

async function forkPluginToDev(p, btn) {
  if (btn) btn.disabled = true;
  try {
    await pluginsApi("/dev/fork", {
      method: "POST",
      body: JSON.stringify({ name: p.name }),
    });
    if (typeof psPipe !== "undefined" && typeof psPipelineRefresh === "function") psPipelineRefresh();
    toast(`Copied ${p.title || p.name} to Dev`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    await refreshPluginsSummary(p.name);
  }
}

async function restoreBundledPlugin(p, btn) {
  if (btn) btn.disabled = true;
  try {
    await pluginsApi("/dev/unfork", {
      method: "POST",
      body: JSON.stringify({ name: p.name }),
    });
    if (typeof psPipe !== "undefined" && typeof psPipelineRefresh === "function") psPipelineRefresh();
    toast(`Restored ${p.title || p.name}`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    await refreshPluginsSummary(p.name);
  }
}

async function downloadPluginModel(p, m, confirm = false) {
  let busyStarted = false;
  if (confirm && typeof setBusy === "function" && !uiState.busy) {
    setBusy(true, "Downloading model…", "plugin_model");
    busyStarted = true;
  }
  if (confirm) {
    pluginsDlgState.installing.add(p.name);
    renderPluginsDialog();
  }
  try {
    const response = await pluginsApi("/download-model", {
      method: "POST",
      body: JSON.stringify({ name: p.name, model_id: m.id, confirm }),
    });
    if (response.job) {
      const path = `/jobs/${encodeURIComponent(response.job.id)}?wait=20`;
      let job = response.job;
      while (job.status === "queued" || job.status === "running") job = await api(path);
      if (job.status !== "done") throw new Error(job.error?.detail || "Download stopped.");
    }
    toast(`${m.label || m.id} is ready`);
  } catch (err) {
    if (!confirm && err.status === 409 && err.code === "needs_confirm" && err.prompt) {
      openPluginsConfirm({
        kind: "download",
        title: `Download ${m.label || m.id}?`,
        message: err.prompt.question || err.message,
        cancelLabel: "Cancel",
        confirmLabel: "Download",
        onConfirm: () => {
          closePluginsConfirm();
          downloadPluginModel(p, m, true);
        },
      });
      return;
    }
    toast(err.message, true);
  } finally {
    if (confirm) pluginsDlgState.installing.delete(p.name);
    if (busyStarted && typeof setBusy === "function") setBusy(false);
  }
  await refreshPluginsSummary(p.name);
}

async function savePluginSetting(p, key, value, controlEl) {
  if (controlEl) controlEl.disabled = true;
  try {
    const res = await pluginsApi("/settings", {
      method: "POST",
      body: JSON.stringify({ name: p.name, key, value }),
    });
    if (res && Array.isArray(res.settings)) {
      p.settings = res.settings;
    }
  } catch (err) {
    toast(err.message, true);
    await refreshPluginsSummary(p.name);
  } finally {
    if (controlEl) controlEl.disabled = false;
  }
}

async function togglePluginsSafeMode(on) {
  setPluginsMoreOpen(false);
  let busyStarted = false;
  if (typeof setBusy === "function" && !uiState.busy) {
    setBusy(true, on ? "Entering safe mode" : "Leaving safe mode", "plugin_safe");
    busyStarted = true;
  }
  try {
    const data = await pluginsApi("/safe-mode", {
      method: "POST",
      body: JSON.stringify({ on: !!on }),
    });
    applyPluginsListingData(data);
    if (typeof psPipe !== "undefined" && typeof psPipelineRefresh === "function") psPipelineRefresh();
    toast(on ? "Safe mode: every plugin is off" : "Plugins are back on");
  } catch (err) {
    toast(err.message, true);
  } finally {
    if (busyStarted && typeof setBusy === "function") setBusy(false);
  }
}

async function setAiPluginEditing(on, chkEl) {
  if (chkEl) chkEl.disabled = true;
  try {
    const data = await pluginsApi("/ai-editing", {
      method: "POST",
      body: JSON.stringify({ on: !!on }),
    });
    applyPluginsListingData(data);
  } catch (err) {
    toast(err.message, true);
    if (chkEl) chkEl.checked = !!pluginsDlgState.aiEditing;
  } finally {
    if (chkEl) chkEl.disabled = false;
  }
}

async function uploadPluginZip(file) {
  if (!file) return;
  if (!/\.zip$/i.test(file.name || "")) {
    toast("Pick a .zip plugin file.", true);
    return;
  }
  let buf;
  try {
    buf = await file.arrayBuffer();
  } catch (err) {
    toast(`Couldn't read ${file.name}: ${err.message}`, true);
    return;
  }
  await sendPluginZipUpload(buf, file.name, false);
}

async function sendPluginZipUpload(buf, filename, replace) {
  try {
    const info = await pluginsApi(replace ? "/upload?replace=1" : "/upload", {
      method: "POST",
      rawBody: true,
      headers: { "Content-Type": "application/octet-stream" },
      body: buf,
    });
    if (pluginsDlgState.confirm) {
      pluginsDlgState.confirm.busy = false;
      closePluginsConfirm();
    }
    const name = info && info.name ? info.name : null;
    await refreshPluginsSummary(name);
    if (typeof psPipe !== "undefined" && typeof psPipelineRefresh === "function") psPipelineRefresh();
    const title = (info && info.title) || filename;
    toast(replace ? `Updated ${title}` : `Added ${title}. It is off`);
  } catch (err) {
    if (!replace && err.status === 409 && err.code === "needs_confirm") {
      openPluginsConfirm({
        kind: "replace",
        title: `Replace ${err.name || filename}?`,
        message: err.message || "This plugin is already added. Replace its files?",
        cancelLabel: "Cancel",
        confirmLabel: "Replace",
        onConfirm: async () => {
          if (pluginsDlgState.confirm) {
            pluginsDlgState.confirm.busy = true;
            pluginsDlgState.confirm.errorMsg = "";
            renderConfirmPrompt();
          }
          await sendPluginZipUpload(buf, filename, true);
        },
      });
    } else if (pluginsDlgState.confirm && pluginsDlgState.confirm.kind === "replace") {
      pluginsDlgState.confirm.busy = false;
      pluginsDlgState.confirm.errorMsg = err.message;
      renderConfirmPrompt();
    } else {
      toast(err.message, true);
    }
  }
}

function bindPluginDropTargets() {
  const card = document.querySelector(".plugins-modal-card");
  const drop = $("plugins-drop-zone");
  const zipInput = $("plugins-zip-input");
  if (drop && zipInput) {
    drop.addEventListener("click", () => zipInput.click());
    drop.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        zipInput.click();
      }
    });
  }
  if (!card) return;
  let dragDepth = 0;
  const setOver = (on) => {
    card.classList.toggle("is-dragover", on);
    if (drop) drop.classList.toggle("is-dragover", on);
  };
  card.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth += 1;
    setOver(true);
  });
  card.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
  });
  card.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) setOver(false);
  });
  card.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    setOver(false);
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) uploadPluginZip(files[0]);
  });
}

function initPluginsDialog() {
  if (pluginsDlgState.initDone) return;
  pluginsDlgState.initDone = true;

  const ov = $("plugins-modal-overlay");
  if (!ov) return;
  llmOnChange(() => {
    if (!ov.hidden && document.activeElement?.closest?.("#plugins-llm-sec") == null) renderPluginDetail();
  });

  $("btn-open-plugins")?.addEventListener("click", () => {
    if (ov.hidden) openPluginsModal();
    else closePluginsModal();
  });
  ["btn-open-models", "btn-open-guide", "btn-open-about"].forEach((id) => {
    $(id)?.addEventListener("click", () => {
      if (!ov.hidden) closePluginsModal();
    });
  });
  $("plugins-safe-chip")?.addEventListener("click", () => openPluginsModal());
  $("btn-plugins-close")?.addEventListener("click", closePluginsModal);

  ov.addEventListener("click", (e) => {
    if (e.target === ov) closePluginsModal();
  });
  $("plugins-confirm-overlay")?.addEventListener("click", (e) => {
    if (e.target === $("plugins-confirm-overlay")) closePluginsConfirm();
  });

  const zipInput = $("plugins-zip-input");
  $("btn-plugins-add")?.addEventListener("click", () => zipInput?.click());
  zipInput?.addEventListener("change", () => {
    const file = zipInput.files && zipInput.files[0];
    zipInput.value = "";
    if (file) uploadPluginZip(file);
  });

  $("btn-plugins-more")?.addEventListener("click", (e) => {
    e.stopPropagation();
    setPluginsMoreOpen(!pluginsDlgState.moreOpen);
  });
  $("btn-plugins-open-folder")?.addEventListener("click", () => {
    setPluginsMoreOpen(false);
    if (typeof openAppFolder === "function") openAppFolder("plugins");
  });
  $("btn-plugins-open-dev-folder")?.addEventListener("click", () => {
    setPluginsMoreOpen(false);
    if (typeof openAppFolder === "function") openAppFolder("plugins-dev");
  });
  $("btn-plugins-toggle-safe")?.addEventListener("click", () => {
    togglePluginsSafeMode(!pluginsDlgState.safeMode.on);
  });
  $("btn-plugins-leave-safe")?.addEventListener("click", () => {
    togglePluginsSafeMode(false);
  });
  $("chk-plugins-ai-editing")?.addEventListener("change", (e) => {
    setAiPluginEditing(e.target.checked, e.target);
  });

  document.addEventListener("mousedown", (e) => {
    if (!pluginsDlgState.moreOpen) return;
    const menu = $("plugins-more-menu");
    const moreBtn = $("btn-plugins-more");
    if (menu?.contains(e.target) || moreBtn?.contains(e.target)) return;
    setPluginsMoreOpen(false);
  });

  document.addEventListener(
    "keydown",
    (e) => {
      if (e.key !== "Escape" || ov.hidden) return;
      if ($("gpu-pop") && !$("gpu-pop").hidden) return;
      if ($("activity-pop") && !$("activity-pop").hidden) return;
      e.preventDefault();
      e.stopPropagation();
      if (pluginsDlgState.moreOpen) {
        setPluginsMoreOpen(false);
      } else if ($("plugins-confirm-overlay") && !$("plugins-confirm-overlay").hidden) {
        closePluginsConfirm();
      } else {
        closePluginsModal();
      }
    },
    true
  );

  bindPluginDropTargets();

  if (typeof liveSyncOn === "function") {
    liveSyncOn("plugins-changed", () => refreshPluginsSummary());
    liveSyncOn("hello", () => refreshPluginsSummary());
  }
  document.addEventListener("ps:manifest", () => {
    if (!ov.hidden) renderPluginDetail();
  });
  document.addEventListener("ps:busy", () => {
    if (!ov.hidden) renderPluginsDialog();
  });

  refreshPluginsSummary();
}
