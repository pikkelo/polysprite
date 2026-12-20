/* ==== SHELL-MANIFEST: dynamic shell chrome, kinds, primary tabs, split regions & variants ====
   Driven solely by GET /api/lite/ui/manifest and GET /api/lite/state:
   - manifest.kinds: New ▾ dropdown, Projects modal filters & New tiles, universal Variant switcher
     (shown only when kind.uses_variants === true), primary_screens / default_screen.
   - manifest.screens: dynamic primary .mode-tabs, Extra screens under More ▾, generic layout hosts
     (split 4-region grid, workbench, gallery) inside #studio-stage.
   - manifest.slots: screen-declared slot mounting and per-slot capabilities (such as "viewer").
   Zero hardcoded domain panels and zero built-in screen layouts. */
(function () {
  "use strict";

  let manifest = null;
  const splitPanels = new Map(); // screenId -> { panel, regions: Map<region, Element> }
  let variantBarInitDone = false;

  function stageEl() {
    return document.getElementById("studio-stage") || document.body;
  }

  function titleCase(word) {
    const s = String(word || "").trim();
    if (!s) return "";
    return s.replace(/[_-]+/g, " ").replace(/^\w/, (c) => c.toUpperCase());
  }

  function normalizeKind(raw) {
    if (!raw || typeof raw !== "object" || !raw.id) return null;
    const id = String(raw.id);
    const label = String(raw.label || titleCase(id));
    const plural = String(raw.plural || `${label}s`);
    const newLabel = String(raw.new_label || `New ${label}`);
    const primary = Array.isArray(raw.primary_screens) && raw.primary_screens.length
      ? raw.primary_screens.map(String)
      : [];
    return {
      id,
      label,
      plural,
      new_label: newLabel,
      owner: String(raw.owner || "core"),
      primary_screens: primary,
      default_screen: String(raw.default_screen || primary[0] || ""),
      uses_variants: raw.uses_variants === true,
      variant_label: String(raw.variant_label || "Variant"),
    };
  }

  function shellKinds() {
    const raw = manifest && Array.isArray(manifest.kinds) ? manifest.kinds : [];
    return raw.map(normalizeKind).filter(Boolean).sort((a, b) => a.label.localeCompare(b.label));
  }

  function shellKindInfo(kindId) {
    const id = String(kindId || (typeof uiState !== "undefined" && uiState.kind) || "");
    const list = shellKinds();
    const found = id ? list.find((k) => k.id === id) : list[0];
    if (found) return found;
    const label = titleCase(id || "project");
    return {
      id,
      label,
      plural: `${label}s`,
      new_label: `New ${label}`,
      owner: "unknown",
      primary_screens: list[0]?.primary_screens || [],
      default_screen: list[0]?.default_screen || "",
      uses_variants: false,
      variant_label: "Variant",
    };
  }

  function shellKindLabel(kindId, plural = false) {
    const info = shellKindInfo(kindId);
    return plural ? info.plural : info.label;
  }

  function shellScreens() {
    return manifest && Array.isArray(manifest.screens) ? manifest.screens : [];
  }

  function shellScreenInfo(screenId) {
    return shellScreens().find((s) => s && s.id === screenId) || null;
  }

  function shellPrimaryScreenIds(kindId) {
    const info = shellKindInfo(kindId);
    if (Array.isArray(info.primary_screens) && info.primary_screens.length) {
      return info.primary_screens;
    }
    const kind = info.id;
    const matching = shellScreens().filter(
      (s) => s && s.id && (!Array.isArray(s.kinds) || !s.kinds.length || !kind || s.kinds.includes(kind))
    );
    const explicit = matching.filter((s) => s.primary === true).map((s) => s.id);
    if (explicit.length) return explicit;
    return matching.slice(0, 2).map((s) => s.id);
  }

  function shellIsPrimaryScreen(screenId, kindId) {
    return shellPrimaryScreenIds(kindId).includes(String(screenId || ""));
  }

  function shellSyncKindVisibility() {
    const kind = (typeof uiState !== "undefined" && uiState.kind) || "";
    document.body.dataset.kind = kind;

    document.querySelectorAll("[data-kinds]").forEach((el) => {
      const raw = String(el.dataset.kinds || "").trim();
      if (!raw || !kind) {
        delete el.dataset.kindHidden;
        return;
      }
      const allowed = raw.split(/[\s,]+/).filter(Boolean);
      if (allowed.length && !allowed.includes(kind)) el.dataset.kindHidden = "1";
      else delete el.dataset.kindHidden;
    });
    document.querySelectorAll("[data-only-kind]").forEach((el) => {
      const want = String(el.dataset.onlyKind || "").trim();
      if (want && kind && want !== kind) el.dataset.kindHidden = "1";
      else delete el.dataset.kindHidden;
    });

    if (window.psFrames && typeof window.psFrames.syncKindVisibility === "function") {
      window.psFrames.syncKindVisibility(kind);
    }
    shellSyncSplitRegions();
  }

  /* ---- Universal Variant switcher (driven purely by kind.uses_variants & kind.variant_label) ---- */

  function shellSyncVariantUi() {
    const info = shellKindInfo();
    const hasOpenProject = !!(typeof uiState !== "undefined" && uiState.project && (uiState.project.path || uiState.project.exists));
    const uses = hasOpenProject && info.uses_variants === true;
    const singular = info.variant_label || "Variant";

    document.body.dataset.usesVariants = uses ? "true" : "false";
    const bar = document.getElementById("shell-variant-bar");
    if (!bar) return;
    bar.hidden = !uses || shellScreenInfo(uiState.activeMode)?.layout !== "split";
    bar.setAttribute("aria-label", singular);

    const lbl = document.getElementById("shell-variant-label");
    if (lbl) lbl.textContent = singular;

    const addBtn = document.getElementById("btn-shell-variant-add");
    if (addBtn) {
      addBtn.title = `New ${singular}`;
      addBtn.setAttribute("aria-label", `New ${singular}`);
    }

    const sel = document.getElementById("shell-variant-select");
    if (!sel || bar.hidden) return;

    const variants = uiState.variants;
    const active = uiState.activeVariant;
    sel.setAttribute("aria-label", `Active ${singular.toLowerCase()}`);

    const sig = JSON.stringify([variants, active]);
    if (sel.dataset.sig !== sig) {
      sel.dataset.sig = sig;
      sel.replaceChildren(
        ...variants.map((v) => {
          const opt = document.createElement("option");
          opt.value = v.id;
          opt.textContent = v.name || (v.id === "default" ? "Default" : v.id);
          return opt;
        })
      );
      sel.value = variants.some((v) => v.id === active) ? active : variants[0]?.id || "";
    }
  }

  function shellInitVariantBar() {
    if (variantBarInitDone) return;
    variantBarInitDone = true;
    const sel = document.getElementById("shell-variant-select");
    const addBtn = document.getElementById("btn-shell-variant-add");

    sel?.addEventListener("change", async () => {
      const nextId = String(sel.value || "").trim();
      if (!nextId || (typeof uiState !== "undefined" && nextId === uiState.activeVariant)) return;
      if (typeof uiState !== "undefined" && uiState.busy) {
        shellSyncVariantUi();
        return;
      }
      try {
        await api("/variants/select", { method: "POST", body: JSON.stringify({ id: nextId }) });
        const st = await api("/state");
        if (typeof applySessionSnapshot === "function") await applySessionSnapshot(st, false);
      } catch (err) {
        if (typeof toast === "function") toast(err.message, true);
        shellSyncVariantUi();
      }
    });

    addBtn?.addEventListener("click", async () => {
      if (typeof uiState !== "undefined" && uiState.busy) return;
      const info = shellKindInfo();
      const label = info.variant_label || "Variant";
      const pick = typeof askChoice === "function"
        ? await askChoice({
            title: `New ${label}`,
            choices: [CHOICE_CANCEL, { id: "create", label: "Create", primary: true }],
            input: { value: "", placeholder: `${label} name` },
          })
        : null;
      if (!pick || pick.id !== "create") return;
      const rawName = String(pick.value || "").trim();
      const safeId = rawName.toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "");
      if (!safeId) {
        if (typeof toast === "function") toast(`Enter a ${label.toLowerCase()} name.`, true);
        return;
      }
      try {
        await api("/variants/create", { method: "POST", body: JSON.stringify({ id: safeId }) });
        await api("/variants/select", { method: "POST", body: JSON.stringify({ id: safeId }) });
        const st = await api("/state");
        if (typeof applySessionSnapshot === "function") await applySessionSnapshot(st, false);
        if (typeof toast === "function") toast(`Created ${label.toLowerCase()} "${rawName}".`);
      } catch (err) {
        if (typeof toast === "function") toast(err.message, true);
      }
    });
  }

  /* ---- Dynamic header tabs, New ▾ menu & Projects modal filters ---- */

  function shellRenderPrimaryTabs() {
    const nav = document.querySelector(".mode-tabs");
    if (!nav) return;
    const extras = nav.querySelector(":scope > .mode-tabs-extras");
    const kind = (typeof uiState !== "undefined" && uiState.kind) || "";
    const primaryIds = shellPrimaryScreenIds(kind);
    const active = typeof uiState !== "undefined" ? uiState.activeMode : "";

    const previous = new Map([...nav.querySelectorAll(":scope > .mode-tab[data-mode]")].map(el => [el.dataset.mode, el]));

    const kindInfo = shellKindInfo(kind);
    for (const sid of primaryIds) {
      const sc = shellScreenInfo(sid);
      const btn = previous.get(sid) || document.createElement("button");
      previous.delete(sid);
      btn.type = "button";
      btn.id = `mode-tab-${sid}`;
      btn.classList.add("mode-tab");
      btn.classList.toggle("active", active === sid);
      btn.dataset.mode = sid;
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", String(active === sid));
      const baseLabel = (sc && sc.label) || titleCase(sid);
      if (sid === "3d" && baseLabel === "3D" && kindInfo && kindInfo.id && kindInfo.owner !== "unknown") {
        btn.textContent = `3D ${kindInfo.label}`;
      } else {
        btn.textContent = baseLabel;
      }
      btn.title = (sc && sc.title) || btn.textContent;
      btn.onclick = () => {
        if (typeof requestStudioMode === "function") requestStudioMode(sid);
        else if (typeof setStudioMode === "function") setStudioMode(sid);
      };
      if (extras) nav.insertBefore(btn, extras);
      else nav.appendChild(btn);
    }
    previous.forEach(el => el.remove());
    shellSyncEmptyState();
  }

  function shellSyncEmptyState() {
    const stage = stageEl();
    if (!stage) return;
    const kinds = shellKinds();
    const screens = shellScreens().filter((s) => s && s.id && s.tab !== false);
    const hasWorkflow = kinds.length > 0 || screens.length > 0;
    let empty = document.getElementById("shell-empty-state");
    if (hasWorkflow || !manifest) {
      if (empty) empty.hidden = true;
      return;
    }
    if (!empty) {
      empty = document.createElement("div");
      empty.id = "shell-empty-state";
      empty.className = "shell-empty-state";
      const card = document.createElement("div");
      card.className = "viewport-empty-card shell-empty-card";
      const h2 = document.createElement("h2");
      h2.className = "stage-title";
      h2.textContent = "No workflows enabled";
      const p = document.createElement("p");
      p.className = "shell-empty-text";
      const actions = document.createElement("div");
      actions.className = "shell-empty-actions";
      const pluginsBtn = document.createElement("button");
      pluginsBtn.type = "button";
      pluginsBtn.id = "btn-empty-open-plugins";
      pluginsBtn.className = "small primary";
      pluginsBtn.textContent = "Plugins";
      pluginsBtn.onclick = () => document.getElementById("btn-open-plugins")?.click();
      actions.append(pluginsBtn);
      card.append(h2, p, actions);
      empty.appendChild(card);
      stage.appendChild(empty);
    }
    const actions = empty.querySelector(".shell-empty-actions");
    actions.replaceChildren(actions.firstElementChild);
    for (const drawer of document.querySelectorAll("#app-drawer-buttons button")) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "small";
      button.textContent = drawer.textContent;
      button.onclick = () => drawer.click();
      actions.append(button);
    }
    const safe = pluginsDlgState.safeMode;
    empty.querySelector(".shell-empty-text").textContent = safe.on
      ? (safe.forced ? "Restart normally to leave Safe Mode." : "Leave Safe Mode in Plugins.")
      : "Turn on a workflow in Plugins.";
    empty.hidden = false;
  }

  function shellRenderNewKindMenu() {
    const menu = document.getElementById("new-proj-menu");
    if (!menu) return;
    menu.querySelectorAll("[data-new-kind], .new-proj-empty").forEach((el) => el.remove());
    const kinds = shellKinds();
    if (!kinds.length) {
      const note = document.createElement("button");
      note.type = "button";
      note.className = "small new-proj-empty";
      note.setAttribute("role", "menuitem");
      note.textContent = "Open Plugins…";
      note.addEventListener("click", () => {
        if (typeof setNewMenu === "function") setNewMenu(false);
        document.getElementById("btn-open-plugins")?.click();
      });
      menu.appendChild(note);
      return;
    }
    for (const k of kinds) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "small";
      btn.setAttribute("role", "menuitem");
      btn.dataset.newKind = k.id;
      const stripped = String(k.new_label || "").replace(/^New\s+/i, "").trim();
      btn.textContent = stripped || k.label;
      btn.addEventListener("click", async () => {
        if (typeof setNewMenu === "function") setNewMenu(false);
        const folder = typeof newMenu !== "undefined" ? newMenu.folder : "";
        if (typeof confirmLeaveProject === "function" && !(await confirmLeaveProject("A new project"))) return;
        if (typeof closeProjectsModal === "function") closeProjectsModal();
        if (typeof startNewProject === "function") await startNewProject(k.id, folder);
      });
      menu.appendChild(btn);
    }
  }

  function shellRenderProjectsKindFilters() {
    const seg = document.getElementById("projects-filter");
    if (!seg) return;
    const kinds = shellKinds();
    const curFilter = typeof projectsDlg !== "undefined" ? projectsDlg.filter : "all";
    if (curFilter !== "all" && !kinds.some((k) => k.id === curFilter) && typeof projectsDlg !== "undefined") {
      projectsDlg.filter = "all";
    }
    const items = [{ id: "all", label: "All" }, ...kinds.map((k) => ({ id: k.id, label: k.plural }))];
    const buttons = items.map((item) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "small";
      b.dataset.filter = item.id;
      const cnt = document.createElement("span");
      cnt.className = "projects-count";
      b.append(document.createTextNode(`${item.label} `), cnt);
      b.addEventListener("click", () => {
        if (typeof projectsDlg !== "undefined") {
          projectsDlg.filter = item.id;
          if (typeof renderProjectsDialog === "function") renderProjectsDialog();
        }
      });
      return b;
    });
    seg.replaceChildren(...buttons);
    if (typeof renderProjectsHead === "function") {
      try {
        renderProjectsHead();
      } catch (_) {}
    }
  }

  function shellSetKind(kindId) {
    const next = typeof kindId === "string" && kindId.trim() ? kindId.trim() : "";
    if (typeof uiState !== "undefined") uiState.kind = next;
    shellSyncKindVisibility();
    if (typeof uiState !== "undefined" && uiState.psTool && typeof window.psToolOff === "function") {
      const activeBtn = document.querySelector(`.ps-rail-btn[data-tool="${CSS.escape(`ps:${uiState.psTool}`)}"]`);
      if (activeBtn && activeBtn.dataset.kindHidden === "1") window.psToolOff();
    }
    shellSyncVariantUi();
    shellRenderPrimaryTabs();
    if (typeof xsRenderTabs === "function") xsRenderTabs();
    if (typeof xsLeaveIfGone === "function") xsLeaveIfGone();
  }

  /* ---- Generic 4-region layout: "split" host (rail | sidebar | viewport | options) ---- */

  function shellEnsureSplitScreen(sc) {
    if (!sc || !sc.id) return null;
    const id = String(sc.id);
    if (splitPanels.has(id)) {
      const rec = splitPanels.get(id);
      if (rec.panel && rec.panel.isConnected) return rec;
      splitPanels.delete(id);
    }

    const existing = document.querySelector(`[data-mode-panel="${CSS.escape(id)}"]`);
    if (existing) {
      const regions = new Map();
      ["rail", "sidebar", "viewport", "options"].forEach((r) => {
        const el = existing.querySelector(`[data-region="${r}"]`);
        if (el) regions.set(r, el);
      });
      const rec = { panel: existing, regions };
      splitPanels.set(id, rec);
      return rec;
    }

    const panel = document.createElement("div");
    panel.id = `panel-${id}`;
    panel.className = "studio-split xs-screen is-split-screen";
    panel.dataset.modePanel = id;
    panel.dataset.owner = sc.owner || "core";
    panel.dataset.layout = "split";
    panel.hidden = typeof uiState !== "undefined" ? uiState.activeMode !== id : true;

    const rail = document.createElement("div");
    rail.className = "tool-rail ps-region ps-region-rail is-empty";
    rail.dataset.region = "rail";
    rail.setAttribute("role", "toolbar");
    rail.setAttribute("aria-orientation", "vertical");
    rail.setAttribute("aria-label", "Tools");

    const sidebar = document.createElement("aside");
    sidebar.className = "sidebar ps-region ps-region-sidebar is-empty";
    sidebar.dataset.region = "sidebar";

    const main = document.createElement("main");
    main.className = "ps-split-main";

    const viewport = document.createElement("div");
    viewport.className = "ps-region ps-region-viewport is-empty";
    viewport.dataset.region = "viewport";

    const options = document.createElement("div");
    options.className = "options-row ps-region ps-region-options is-empty";
    options.dataset.region = "options";
    options.setAttribute("role", "toolbar");
    options.setAttribute("aria-label", "Tool options");

    main.append(viewport, options);
    panel.append(rail, sidebar, main);
    stageEl().appendChild(panel);

    const regions = new Map([
      ["rail", rail],
      ["sidebar", sidebar],
      ["viewport", viewport],
      ["options", options],
    ]);
    const rec = { panel, regions };
    splitPanels.set(id, rec);

    if (window.PolyspriteTheme && typeof window.PolyspriteTheme.attachResizers === "function") {
      window.PolyspriteTheme.attachResizers(panel);
    }
    return rec;
  }

  function shellGetSplitRegion(screenId, region) {
    const sid = String(screenId || "");
    const reg = String(region || "");
    if (!sid || !reg) return null;
    const sc = shellScreenInfo(sid) || { id: sid, layout: "split", label: titleCase(sid), owner: "core" };
    const entry = shellEnsureSplitScreen(sc);
    if (!entry) return null;
    let host = entry.regions.get(reg);
    if (!host) {
      host = entry.panel.querySelector(`[data-region="${CSS.escape(reg)}"]`);
      if (!host) {
        host = document.createElement("div");
        host.className = `ps-region ps-region-${reg} is-empty`;
        host.dataset.region = reg;
        entry.panel.appendChild(host);
      }
      entry.regions.set(reg, host);
    }
    return host;
  }

  function shellEnsureSlotRegion(slotDecl) {
    if (!slotDecl || !slotDecl.screen || !slotDecl.region) return null;
    const screenId = String(slotDecl.screen);
    const region = String(slotDecl.region);
    const host = shellGetSplitRegion(screenId, region);
    if (!host) return null;
    let slotBox = host.querySelector(`:scope > .ps-slot-host[data-slot-id="${CSS.escape(slotDecl.id)}"]`);
    if (!slotBox) {
      slotBox = document.createElement("div");
      slotBox.className = "ps-slot-host";
      slotBox.dataset.slotId = slotDecl.id;
      slotBox.dataset.region = region;
      host.appendChild(slotBox);
    }
    return slotBox;
  }

  function regionHasVisibleItem(regionEl) {
    if (!regionEl) return false;
    for (const child of Array.from(regionEl.children)) {
      if (child.hidden || child.dataset.kindHidden === "1") continue;
      if (child.classList.contains("ps-slot-host")) {
        for (const item of Array.from(child.children)) {
          if (!item.hidden && item.dataset.kindHidden !== "1") return true;
        }
      } else {
        return true;
      }
    }
    return false;
  }

  function shellSyncSplitRegions(screenId = null) {
    const targets = screenId
      ? (splitPanels.has(screenId) ? [[screenId, splitPanels.get(screenId)]] : [])
      : Array.from(splitPanels.entries());
    for (const [, entry] of targets) {
      if (!entry || !entry.panel || !entry.panel.isConnected) continue;
      let hasRail = false;
      let hasSidebar = false;
      for (const [reg, el] of entry.regions.entries()) {
        const visible = regionHasVisibleItem(el);
        el.classList.toggle("is-empty", !visible);
        if (reg === "rail") hasRail = visible;
        if (reg === "sidebar") hasSidebar = visible;
      }
      entry.panel.classList.toggle("has-rail", hasRail);
      entry.panel.classList.toggle("has-sidebar", hasSidebar);
    }
    if (typeof positionTopOverlays === "function") positionTopOverlays();
  }

  function shellSyncManifest(m) {
    if (!m || typeof m !== "object") return;
    manifest = m;
    for (const sc of shellScreens()) {
      const wantSplit =
        sc &&
        (sc.layout === "split" || (typeof xsUsesSplitRegions === "function" && xsUsesSplitRegions(sc, m)));
      if (wantSplit) shellEnsureSplitScreen(sc);
    }
    shellSyncKindVisibility();
    shellSyncVariantUi();
    shellRenderPrimaryTabs();
    shellRenderNewKindMenu();
    shellRenderProjectsKindFilters();
    if (typeof xsRenderTabs === "function") xsRenderTabs();
    shellSyncSplitRegions();
    shellSyncEmptyState();
  }

  document.addEventListener("ps:manifest", (e) => shellSyncManifest(e.detail));
  document.addEventListener("DOMContentLoaded", () => {
    attachToolbarScroll(document.querySelector(".mode-tabs"));
    shellInitVariantBar();
    shellSyncKindVisibility();
    shellSyncVariantUi();
    shellRenderNewKindMenu();
    shellRenderProjectsKindFilters();
  });

  window.shellKinds = shellKinds;
  window.shellKindInfo = shellKindInfo;
  window.shellKindLabel = shellKindLabel;
  window.shellScreens = shellScreens;
  window.shellScreenInfo = shellScreenInfo;
  window.shellPrimaryScreenIds = shellPrimaryScreenIds;
  window.shellIsPrimaryScreen = shellIsPrimaryScreen;
  window.shellSetKind = shellSetKind;
  window.shellSyncKindVisibility = shellSyncKindVisibility;
  window.shellSyncVariantUi = shellSyncVariantUi;
  window.shellInitVariantBar = shellInitVariantBar;
  window.shellEnsureSplitScreen = shellEnsureSplitScreen;
  window.shellGetSplitRegion = shellGetSplitRegion;
  window.shellEnsureSlotRegion = shellEnsureSlotRegion;
  window.shellSyncSplitRegions = shellSyncSplitRegions;
  window.shellSyncManifest = shellSyncManifest;
  window.shellSyncEmptyState = shellSyncEmptyState;
})();
/* ==== /SHELL-MANIFEST ==== */
