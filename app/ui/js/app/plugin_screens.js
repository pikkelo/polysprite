/* ==== PLUGIN-SCREENS: universal screen host (split, workbench, gallery) inside #studio-stage ====
   Self-contained screen manager driven solely by GET /api/lite/ui/manifest.
   Zero hardcoded domain panels and zero built-in screen layouts. */

const xsDefs = new Map();       // screenId -> def
const xsStates = new Map();     // screenId -> { sel, undo, redo, view, project }
const xsViewMounts = new Map(); // screenId -> { toggles, draw }
const xsWorkbenchMounts = new Map(); // screenId -> workbench opts
const xsCardValues = new Map(); // screenId -> { field: value }
let xsVariantSnapshot = null;
let xsVariantPictures = [];
let xsManifestScreens = [];
let xsPrevMode = "";
let xsMoreOpen = false;
let xsMenuEl = null;
let xsOpenTabs = [];
try {
  const saved = JSON.parse(localStorage.getItem("polysprite.openScreens") || "[]");
  if (Array.isArray(saved)) xsOpenTabs = [...new Set(saved.filter((id) => typeof id === "string"))];
} catch (_) {}

function xsSaveOpenTabs() {
  try {
    localStorage.setItem("polysprite.openScreens", JSON.stringify(xsOpenTabs));
  } catch (_) {}
}

function xsEl(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined && text !== null) el.textContent = String(text);
  return el;
}

function xsHud(label, onClick, cls = "") {
  const b = xsEl("button", `hud-btn ${cls}`.trim(), label);
  b.type = "button";
  if (onClick) b.onclick = onClick;
  return b;
}

function xsStageEl() {
  return $("studio-stage") || document.body;
}

function xsPanel(id) {
  if (!id) return null;
  return document.querySelector(`[data-mode-panel="${CSS.escape(id)}"]`);
}

function xsKind() {
  return (typeof uiState !== "undefined" && uiState.kind) || "";
}

function xsKindMatches(d, kind = xsKind()) {
  if (!kind) return true;
  return !Array.isArray(d.kinds) || !d.kinds.length || d.kinds.includes(kind);
}

function xsIsScreen(mode) {
  return !!(mode && xsDefs.has(mode) && !xsDefs.get(mode).off);
}

function xsActive() {
  return typeof uiState !== "undefined" && xsIsScreen(uiState.activeMode) ? uiState.activeMode : null;
}

function xsDefine(id, def) {
  const d = {
    kinds: [],
    order: 100,
    toggles: [],
    tileWidth: 128,
    what: def.label || id,
    ...def,
    id,
  };
  xsDefs.set(id, d);
  if (!xsStates.has(id)) {
    const view = {};
    (d.toggles || []).forEach((t) => (view[t.id] = t.value));
    xsStates.set(id, { sel: null, undo: [], redo: [], view, project: null });
  }
  return d;
}

function xsUsesSplitRegions(sc, manifest) {
  if (!sc || !sc.id) return false;
  if (sc.layout === "split") return true;
  // If a screen has no schema cards and no screen.workbench/screen.view page, but declares
  // region slots (rail/sidebar/viewport/options), host it cleanly with the 4-region split grid.
  const hasCards = Array.isArray(sc.cards) && sc.cards.length > 0;
  if (hasCards) return false;
  const pages = (manifest && Array.isArray(manifest.pages)) ? manifest.pages : [];
  const hasWorkbenchPage = pages.some((p) => p && p.screen === sc.id && (p.slot === "screen.workbench" || p.slot === "screen.view"));
  if (hasWorkbenchPage) return false;
  const slots = (manifest && Array.isArray(manifest.slots)) ? manifest.slots : [];
  const regions = new Set(["rail", "sidebar", "viewport", "options"]);
  return slots.some((sl) => sl && sl.screen === sc.id && regions.has(sl.region));
}

function xsResultsKey(sc) {
  return `${String(sc.owner || "").startsWith("plugin:") ? sc.owner.slice(7) : "app"}/${sc.results.name}`;
}

function xsResultRecords(sc) {
  if (!sc || !sc.results) return [];
  const all = uiState.lastSnapshot?.project?.data?.results || {};
  const recs = all[xsResultsKey(sc)];
  return Array.isArray(recs) ? recs.filter((r) => r && r.id) : [];
}

function xsResultUrl(sc, r) {
  return `/api/lite/results/${xsResultsKey(sc)}/${encodeURIComponent(r.id)}/image`;
}

function xsLabelOf(name, p) {
  return (p && p.title) || name.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

function xsChoiceLabel(v) {
  const s = String(v);
  return /^[a-z]/.test(s) ? s.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase()) : s;
}

function xsScreenValues(sc) {
  if (!xsCardValues.has(sc.id)) {
    const v = {};
    (sc.cards || []).forEach((c) => {
      Object.entries((c.fields && c.fields.properties) || {}).forEach(([k, p]) => {
        v[k] = p ? p.default : undefined;
      });
    });
    xsCardValues.set(sc.id, v);
  }
  return xsCardValues.get(sc.id);
}

function xsPicturesFor(spec) {
  if (Array.isArray(spec)) return spec.map((p) => ({ value: p.value, label: p.label || String(p.value), src: p.url || "" }));
  if (spec === "variants") {
    const hasCurrentPictures = xsVariantSnapshot?.project?.path === uiState.project?.path && xsVariantPictures.length;
    const variants = hasCurrentPictures ? xsVariantPictures : uiState.variants || [];
    return variants.map(v => ({ value: v.id, label: v.name || v.id, src: v.tpose_url || v.thumb_url || "" }));
  }
  return [];
}

const XS_NEED_LABELS = { base_mesh: "Needs a 3D model" };

function xsScreenLock(sc) {
  const vals = xsScreenValues(sc);
  const variant = vals.variant || uiState.activeVariant;
  const outfit = xsVariantSnapshot?.project?.path === uiState.project?.path && xsVariantPictures.find(v => v.id === variant);
  const artifacts = uiState.lastSnapshot?.artifacts?.artifacts;
  for (const card of sc.cards || []) {
    for (const need of card.needs || []) {
      const artifact = artifacts?.[need];
      const present = need === "base_mesh" && outfit
        ? outfit.has_lp_mesh || outfit.has_final_mesh
        : artifact?.present && (!artifact.scoped_to_variant || variant === uiState.activeVariant);
      if (!present) return XS_NEED_LABELS[need] || `Needs ${artifact?.label || need}`;
    }
  }
  return "";
}

function xsRefreshVariantPictures(sc) {
  const kindInfo = typeof shellKindInfo === "function" ? shellKindInfo(xsKind()) : null;
  if (!kindInfo || !kindInfo.uses_variants) return;
  const stateAction = "character.editor_state";
  if (!sc?.cards?.some(card => Object.values(card.fields?.properties || {}).some(field => field?.["x-pictures"] === "variants"))) return;
  const st = uiState.lastSnapshot;
  if (!st?.project || xsVariantSnapshot === st) return;
  if (xsVariantSnapshot?.project?.path !== st.project.path) xsVariantPictures = [];
  xsVariantSnapshot = st;
  ps.call(stateAction, {}).then(state => {
    if (xsVariantSnapshot !== st) return;
    const variants = state?.variants || [];
    xsVariantPictures = variants.map(v => ({
      ...v,
      name: state.kind === "prop" && variants.length === 1 ? state.project?.title || uiState.project.name || v.name : v.name,
      thumb_url: v.thumb_url || state.concept_url || (v.id === state.active_variant && state.prop_icons?.at(-1)?.url),
    }));
    xsRenderCards(sc.id);
  }).catch(() => {
    if (xsVariantSnapshot === st) xsVariantSnapshot = null;
  });
}

function xsFieldEl(sc, name, p) {
  const vals = xsScreenValues(sc);
  const label = xsLabelOf(name, p);
  const set = (v) => {
    vals[name] = v;
    xsRenderCards(sc.id);
  };
  if (p && p["x-pictures"]) {
    const box = xsEl("div", "field xs-field");
    box.append(xsEl("span", "", label));
    const grid = xsEl("div", "xs-pick");
    grid.setAttribute("role", "listbox");
    grid.setAttribute("aria-label", label);
    box.appendChild(grid);
    box._sync = () => {
      const picks = xsPicturesFor(p["x-pictures"]);
      let cur = vals[name];
      if (!picks.some((k) => k.value === cur)) {
        cur = picks.some((k) => k.value === uiState.activeVariant) ? uiState.activeVariant : picks[0] && picks[0].value;
      }
      if (cur !== undefined) vals[name] = cur;
      const emptyLocked = picks.length === 1 && !picks[0].src && !!xsScreenLock(sc);
      const key = JSON.stringify([picks, cur, emptyLocked]);
      if (grid.dataset.key === key) return;
      grid.dataset.key = key;
      grid.replaceChildren(
        ...picks.map((k) => {
          const active = !emptyLocked && k.value === cur;
          const t = xsEl("div", `xs-pk${active ? " sel" : ""}`);
          t.tabIndex = emptyLocked ? -1 : 0;
          t.title = k.label;
          t.setAttribute("role", "option");
          t.setAttribute("aria-selected", String(active));
          t.dataset.v = String(k.value);
          if (emptyLocked) {
            t.setAttribute("aria-disabled", "true");
            t.style.opacity = "0.55";
          }
          const im = xsEl("span", "xs-pk-im");
          if (k.src) {
            const img = document.createElement("img");
            img.src = k.src;
            img.alt = "";
            img.draggable = false;
            im.appendChild(img);
          }
          t.append(im, xsEl("span", "xs-pk-lb", k.label));
          t.onclick = () => { if (!emptyLocked) set(k.value); };
          t.onkeydown = (e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              t.click();
            }
          };
          return t;
        })
      );
    };
    return box;
  }
  if (p && Array.isArray(p.enum)) {
    const box = xsEl("div", "field xs-field");
    box.append(xsEl("span", "", label));
    const seg = xsEl("span", "xs-seg");
    seg.setAttribute("role", "group");
    seg.setAttribute("aria-label", label);
    p.enum.forEach((v) => {
      const b = xsHud(xsChoiceLabel(v), () => set(v));
      b.dataset.v = String(v);
      seg.appendChild(b);
    });
    box.appendChild(seg);
    box._sync = () => seg.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.v === String(vals[name])));
    return box;
  }
  if (p && p.type === "boolean") {
    const row = xsEl("label", "check-row");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.onchange = () => set(cb.checked);
    row.append(cb, document.createTextNode(` ${label}`));
    row._sync = () => (cb.checked = !!vals[name]);
    return row;
  }
  if (p && (p.type === "number" || p.type === "integer") && p.minimum !== undefined && p.maximum !== undefined) {
    const ends = p["x-ends"];
    const r = document.createElement("input");
    r.type = "range";
    r.min = String(p.minimum);
    r.max = String(p.maximum);
    r.step = p.type === "integer" ? "1" : String((p.maximum - p.minimum) / 100);
    r.setAttribute("aria-label", label);
    r.oninput = () => (vals[name] = p.type === "integer" ? parseInt(r.value, 10) : parseFloat(r.value));
    r.onchange = () => set(vals[name]);
    if (ends) {
      const box = xsEl("div", "xs-slider");
      box.append(xsEl("span", "xs-slider-label", label), xsEl("span", "xs-end", ends[0]), r, xsEl("span", "xs-end", ends[1]));
      box._sync = () => (r.value = String(vals[name] ?? p.minimum));
      return box;
    }
    const box = xsEl("label", "field");
    const head = xsEl("span", "row-between");
    const out = xsEl("span", "val-readout");
    head.append(xsEl("span", "", label), out);
    r.addEventListener("input", () => (out.textContent = r.value));
    box.append(head, r);
    box._sync = () => {
      r.value = String(vals[name] ?? p.minimum);
      out.textContent = r.value;
    };
    return box;
  }
  const box = xsEl("label", "field");
  const inp = document.createElement("input");
  inp.type = p && (p.type === "number" || p.type === "integer") ? "number" : "text";
  inp.autocomplete = "off";
  inp.onchange = () => set(inp.type === "number" ? Number(inp.value) : inp.value);
  box.append(document.createTextNode(label), inp);
  box._sync = () => (inp.value = vals[name] ?? "");
  return box;
}

function xsIsThinWorkbench(sc) {
  return !!(sc && sc.layout === "workbench" && (!Array.isArray(sc.cards) || sc.cards.length === 0));
}

function xsBuildPluginPanel(sc, useSplit) {
  let panel = xsPanel(sc.id);
  if (panel) return panel;
  if (useSplit && typeof shellEnsureSplitScreen === "function") {
    const entry = shellEnsureSplitScreen(sc);
    if (entry && entry.panel) {
      entry.panel._cards = [];
      entry.panel._mainBtn = null;
      entry.panel._splitLayout = true;
      return entry.panel;
    }
  }
  const stage = xsStageEl();
  if (xsIsThinWorkbench(sc)) {
    panel = xsEl("div", "xs-screen is-workbench-screen");
    panel.id = `panel-${sc.id}`;
    panel.dataset.modePanel = sc.id;
    panel.dataset.layout = "workbench";
    panel.dataset.owner = sc.owner || "core";
    panel.hidden = typeof uiState !== "undefined" ? uiState.activeMode !== sc.id : true;
    panel._cards = [];
    panel._mainBtn = null;
    panel._thinWorkbench = true;
    stage.appendChild(panel);
    return panel;
  }
  panel = xsEl("div", "studio-split xs-screen");
  panel.id = `panel-${sc.id}`;
  panel.dataset.modePanel = sc.id;
  panel.dataset.layout = sc.layout || "gallery";
  panel.dataset.owner = sc.owner || "core";
  panel.hidden = typeof uiState !== "undefined" ? uiState.activeMode !== sc.id : true;
  const side = xsEl("aside", "sidebar");
  let mainBtn = null;
  const cards = (sc.cards || []).map((c, i) => {
    const card = xsEl("section", "stage-card xs-card");
    card.id = `card-xs-${sc.id}-${i + 1}`;
    const head = xsEl("div", "stage-head");
    const h2 = xsEl("h2", "stage-title");
    h2.append(xsEl("span", "step-num", String(i + 1)), document.createTextNode(` ${c.card || c.title || ""}`));
    head.appendChild(h2);
    const mainAct = c.main_action || c.mainAction;
    const isMain = !!(mainAct && !mainBtn);
    if (isMain) {
      mainBtn = xsEl("button", "stage-action", c.main_label || c.mainLabel || "Run");
      mainBtn.type = "button";
      mainBtn.id = `btn-xs-${sc.id}-main`;
      mainBtn.dataset.lockBusy = "";
      mainBtn.onclick = () => xsRunMain(sc.id, mainAct, c.main_label || c.mainLabel || "Run");
      head.appendChild(mainBtn);
    }
    card.appendChild(head);
    if (isMain || i === 0) {
      const status = xsEl("div", "step-status");
      status.setAttribute("aria-live", "polite");
      card.append(status);
      if (isMain) panel._mainStatus = status;
    }
    card._fields = Object.entries((c.fields && c.fields.properties) || {}).map(([k, p]) => {
      const el = xsFieldEl(sc, k, p);
      card.appendChild(el);
      return el;
    });
    side.appendChild(card);
    return card;
  });
  panel.append(side, xsEl("main", "xs-main"));
  panel._cards = cards;
  panel._mainBtn = mainBtn;
  stage.appendChild(panel);
  if (window.PolyspriteTheme && typeof window.PolyspriteTheme.attachResizers === "function") {
    window.PolyspriteTheme.attachResizers(panel);
  }
  return panel;
}

function xsBuild(id) {
  const def = xsDefs.get(id);
  if (!def || def.split) return null;
  if (def._dom) return def._dom;
  const panel = xsPanel(id);
  if (!panel) return null;

  const bar = xsEl("div", "edit-bar xs-edit");
  bar.setAttribute("role", "toolbar");
  bar.setAttribute("aria-label", "Edit and view");
  const history = xsEl("span", "edit-history");
  const undo = xsHud("Undo", () => xsUndo(id));
  const redo = xsHud("Redo", () => xsRedo(id));
  history.append(undo, redo);
  const mid = xsEl("div", "xs-edit-controls");
  const toggles = xsEl("span", "xs-toggles");
  mid.appendChild(toggles);
  let toolbar = null;
  let queuePill = null;
  if (def.workbench) {
    toolbar = xsEl("span", "wb-toolbar");
    mid.appendChild(toolbar);
  }
  const commit = xsEl("span", "edit-commit");
  if (def.workbench) {
    queuePill = xsEl("button", "hud-btn wb-queue-pill");
    queuePill.type = "button";
    queuePill.hidden = true;
    queuePill.onclick = async () => {
      if (!window.ps || !window.ps.jobs) return;
      const prefix = def.owner || `${id}.`;
      const list = window.ps.jobs.list(prefix);
      if (!list.length) return;
      if (typeof askChoice === "function") {
        const pick = await askChoice({
          title: "Background queue",
          message: [`Cancel ${list.length} queued ${list.length === 1 ? "job" : "jobs"}?`],
          choices: [CHOICE_CANCEL, { id: "cancel", label: "Cancel jobs", danger: true }],
        });
        if (pick !== "cancel") return;
      }
      window.ps.jobs.cancelAll(prefix);
    };
    commit.appendChild(queuePill);
  }
  let pending = null;
  let discard = null;
  let apply = null;
  if (def.edits || def.pending) {
    pending = xsEl("span", "edit-pending", "No changes");
    discard = xsHud("Discard", () => xsDiscard(id));
    apply = xsHud("Apply", () => xsApply(id));
    apply.classList.add("xs-apply");
    commit.append(pending, discard, apply);
  }
  bar.append(history, xsEl("span", "edit-bar-sep xs-hist-sep"), mid, commit);

  if (def.thinWorkbench) {
    const wbRoot = xsEl("div", "ps-wb-root");
    wbRoot.dataset.workbench = id;
    bar.hidden = def.workbenchToolbar === false;
    panel.replaceChildren(bar, wbRoot);
    def._dom = {
      thin: true,
      main: null,
      bar,
      undo,
      redo,
      toggles,
      toolbar,
      queuePill,
      wbRoot,
      view: wbRoot,
      body: wbRoot,
      gal: null,
      cnt: null,
      tiles: null,
      opts: null,
      pending,
      discard,
      apply,
      tileEls: new Map(),
    };
    xsSyncQueuePill(def);
    return def._dom;
  }

  let main = panel.querySelector(":scope > .xs-main");
  if (!main) {
    main = xsEl("main", "xs-main");
    panel.appendChild(main);
  }
  main.innerHTML = "";
  const view = xsEl("div", "xs-view");
  view.dataset.screen = id;
  const body = xsEl("div", "xs-view-body");
  if (def.workbench) {
    main.classList.add("is-workbench");
    body.classList.add("is-workbench");
  }
  view.appendChild(body);

  const gal = xsEl("div", "xs-gal");
  const galh = xsEl("div", "xs-galh");
  const name = xsEl("b", "", def.what);
  const cnt = xsEl("span", "xs-cnt", "0");
  galh.append(name, cnt, xsEl("span", "edit-bar-spacer"));
  const tiles = xsEl("div", "xs-tiles");
  tiles.id = `${id}-grid`;
  tiles.setAttribute("role", "listbox");
  tiles.setAttribute("aria-label", def.what);
  gal.append(galh, tiles);

  const optsWrap = xsEl("div", "xs-opts-wrap");
  const opts = xsEl("div", "options-row xs-opts");
  optsWrap.appendChild(opts);

  main.append(bar, view, gal, optsWrap);
  def._dom = {
    thin: false,
    main,
    bar,
    undo,
    redo,
    toggles,
    toolbar,
    queuePill,
    wbRoot: body,
    view,
    body,
    gal,
    cnt,
    tiles,
    opts,
    pending,
    discard,
    apply,
    tileEls: new Map(),
  };
  if (def.workbench) {
    gal.hidden = def.hasResults === false;
    main.classList.toggle("no-bottom", def.hasResults === false);
    xsSyncQueuePill(def);
  }
  return def._dom;
}

function xsSyncQueuePill(def) {
  if (!def || !def._dom || !def._dom.queuePill) return;
  const pill = def._dom.queuePill;
  const list = window.ps && window.ps.jobs ? window.ps.jobs.list(def.owner || `${def.id}.`) : [];
  if (list.length > 0) {
    pill.hidden = false;
    pill.textContent = `● ${list.length} in queue`;
    pill.title = "Click to cancel queued jobs";
  } else {
    pill.hidden = true;
    pill.textContent = "";
  }
}

function xsSyncQueuePills() {
  xsDefs.forEach((def) => {
    if (def.workbench) xsSyncQueuePill(def);
  });
}

function xsMenuItems(def, item) {
  const out = [];
  if (def.reuse) out.push({ label: "Use its settings", run: () => def.reuse(item) });
  if (def.download) out.push({ label: "Download PNG", href: def.download(item) });
  if (def.remove) out.push({ label: "Delete", key: "Del", busy: true, run: () => xsDelete(def.id) });
  return out;
}

function xsOpenMenu(def, item, anchor) {
  xsCloseMenu();
  const pop = xsEl("div", "hud-popover xs-tmenu");
  pop.setAttribute("role", "menu");
  pop._for = `${def.id}:${item.id}`;
  xsMenuItems(def, item).forEach((it) => {
    const el = xsEl(it.href ? "a" : "button", "xs-tmenu-item", it.label);
    el.setAttribute("role", "menuitem");
    if (it.href) {
      el.href = it.href;
      el.setAttribute("download", "");
      el.addEventListener("click", () => setTimeout(xsCloseMenu, 0));
    } else {
      el.type = "button";
      el._waitsForJob = !!it.busy;
      el.onclick = () => {
        xsCloseMenu();
        it.run();
      };
    }
    if (it.key) el.appendChild(xsEl("kbd", "", it.key));
    pop.appendChild(el);
  });
  pop.addEventListener("keydown", (e) => {
    if (!["ArrowDown", "ArrowUp"].includes(e.key)) return;
    e.preventDefault();
    e.stopPropagation();
    const list = [...pop.querySelectorAll(".xs-tmenu-item:not([disabled])")];
    const i = list.indexOf(document.activeElement);
    list[(i + (e.key === "ArrowDown" ? 1 : -1) + list.length) % list.length]?.focus();
  });
  document.body.appendChild(pop);
  const r = anchor.getBoundingClientRect();
  const h = pop.offsetHeight;
  pop.style.left = `${Math.round(Math.max(8, Math.min(r.left, window.innerWidth - pop.offsetWidth - 8)))}px`;
  pop.style.top = `${Math.round(r.top - h - 4 > 8 ? r.top - h - 4 : r.bottom + 4)}px`; // above the strip when there's room
  xsMenuEl = pop;
  xsSyncMenu();
  pop.querySelector(".xs-tmenu-item")?.focus({ preventScroll: true });
}

// An entry that waits for a job follows the job: the menu may open while Apply is still finishing.
function xsSyncMenu() {
  xsMenuEl?.querySelectorAll(".xs-tmenu-item").forEach((el) => {
    if (el._waitsForJob) el.disabled = !!uiState.busy;
  });
}

function xsCloseMenu() {
  if (!xsMenuEl) return false;
  xsMenuEl.remove();
  xsMenuEl = null;
  return true;
}

document.addEventListener("mousedown", (e) => {
  if (xsMenuEl && !xsMenuEl.contains(e.target) && !e.target.closest(".xs-tb-menu")) xsCloseMenu();
});

function xsItems(def) {
  try {
    return (def && def.items ? def.items() : []) || [];
  } catch (_) {
    return [];
  }
}

function xsSelected(id) {
  return xsStates.get(id)?.sel ?? null;
}

function xsSelect(id, itemId) {
  const s = xsStates.get(id);
  const def = xsDefs.get(id);
  if (!s || !def) return;
  xsCloseMenu();
  s.sel = itemId || null;
  if (typeof def.onSelectResult === "function") {
    const item = xsItems(def).find((x) => x.id === s.sel) || null;
    try {
      def.onSelectResult(item, { ...s.view });
    } catch (_) {}
  }
  xsRender(id);
}

function xsSelectNewest(id) {
  const def = xsDefs.get(id);
  if (!def) return;
  const items = xsItems(def);
  xsSelect(id, items.length ? items[0].id : null);
}

function xsBrowse(id, delta) {
  const items = xsItems(xsDefs.get(id));
  if (!items.length) return;
  const i = items.findIndex(item => item.id === xsSelected(id));
  const j = i < 0 ? (delta > 0 ? 0 : items.length - 1) : Math.max(0, Math.min(items.length - 1, i + delta));
  xsSelect(id, items[j].id);
}

async function xsDelete(id) {
  const def = xsDefs.get(id);
  if (!def?.remove || uiState.busy) return;
  const items = xsItems(def);
  const i = items.findIndex(item => item.id === xsSelected(id));
  const item = items[i];
  if (!item) return;
  xsCloseMenu();
  xsStates.get(id).sel = null;
  setBusy(true, "Deleting picture…");
  try {
    let token = await def.remove(item);
    xsPushStep(id, {
      what: "Delete",
      async undo() { xsSelect(id, await def.restore(token)); },
      async redo() { token = await def.remove(item); },
    });
    const left = xsItems(def);
    xsSelect(id, left[Math.min(i, left.length - 1)]?.id);
    toast(`Deleted '${item.label || item.id}'.`);
  } catch (err) {
    xsSelect(id, item.id);
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

function xsSetView(id, key, value) {
  const s = xsStates.get(id);
  const def = xsDefs.get(id);
  if (!s) return;
  s.view[key] = value;
  if (def && typeof def.onToggleChange === "function") {
    try {
      def.onToggleChange(key, value, { ...s.view });
    } catch (_) {}
  }
  xsRender(id);
}

function xsPendingKeys(def) {
  if (!def || typeof window.psScreenPending !== "function") return [];
  return window.psScreenPending(def.id);
}

function xsPendingCount(def) {
  if (!def) return 0;
  let n = 0;
  if (def.edits && typeof def.edits.count === "function") n += Math.max(0, def.edits.count() | 0);
  if (def.pending) n += xsPendingKeys(def).length;
  return n;
}

function xsAllPendingCount() {
  let n = 0;
  for (const d of xsDefs.values()) n += xsPendingCount(d);
  return n;
}

function xsPushStep(id, step) {
  const s = xsStates.get(id);
  if (!s) return;
  s.undo.push(step);
  s.redo = [];
  if (typeof shellSyncEditBar === "function") shellSyncEditBar();
}

function xsPushPending(screenId, key, before, after, label) {
  xsPushStep(screenId, {
    what: label || key,
    keys: [key],
    undo: () => window.psPendingRestore?.(key, before),
    redo: () => window.psPendingRestore?.(key, after),
  });
}

async function xsUndo(id) {
  const s = xsStates.get(id);
  if (!s || !s.undo.length || uiState.busy) return;
  const step = s.undo.pop();
  try {
    if (typeof step.undo === "function") await step.undo();
    s.redo.push(step);
  } catch (err) {
    s.undo.push(step);
    toast(err.message, true);
  }
  xsRender(id);
  if (typeof shellSyncEditBar === "function") shellSyncEditBar();
}

async function xsRedo(id) {
  const s = xsStates.get(id);
  if (!s || !s.redo.length || uiState.busy) return;
  const step = s.redo.pop();
  try {
    if (typeof step.redo === "function") await step.redo();
    s.undo.push(step);
  } catch (err) {
    s.redo.push(step);
    toast(err.message, true);
  }
  xsRender(id);
  if (typeof shellSyncEditBar === "function") shellSyncEditBar();
}

async function xsDiscard(id) {
  const def = xsDefs.get(id);
  if (!def || !xsPendingCount(def) || uiState.busy) return;
  if (def.edits && def.edits.count()) {
    const restoreFn = await def.edits.discard();
    if (typeof restoreFn === "function") {
      xsPushStep(id, {
        what: "Discard",
        undo: async () => {
          await restoreFn();
          xsRender(id);
        },
        redo: async () => {
          await def.edits.discard();
          xsRender(id);
        },
      });
    }
  }
  if (def.pending) {
    const keys = xsPendingKeys(def);
    keys.forEach((k) => window.psPendingRestore?.(k, window.psPendingBase?.(k)));
    window.psPendingForget?.(keys);
  }
  xsRender(id);
  if (typeof shellSyncEditBar === "function") shellSyncEditBar();
}

async function xsApply(id) {
  const def = xsDefs.get(id);
  if (!def || !xsPendingCount(def) || uiState.busy) return true;
  try {
    if (def.edits && def.edits.count()) {
      if (await def.edits.apply() === false) return false;
    }
    if (def.pending && xsPendingKeys(def).length && typeof window.psPendingApplyKeys === "function") {
      if (!(await window.psPendingApplyKeys(xsPendingKeys(def)))) return false;
    }
  } catch (err) {
    toast(err.message, true);
  }
  xsRender(id);
  if (typeof shellSyncEditBar === "function") shellSyncEditBar();
  return !xsPendingCount(def);
}

function xsDiscardAllPending() {
  for (const d of xsDefs.values()) {
    if (d.edits && d.edits.count()) d.edits.discard();
    if (d.pending) {
      const keys = xsPendingKeys(d);
      if (keys.length) window.psPendingDrop?.(keys);
    }
    xsRender(d.id);
  }
}

async function xsApplyAllPending() {
  for (const d of xsDefs.values()) {
    if (xsPendingCount(d) && !(await xsApply(d.id))) return false;
  }
  return true;
}

function xsRender(id) {
  const def = xsDefs.get(id);
  if (!def || def.off || def.split) return;
  const dom = xsBuild(id);
  if (!dom) return;
  const s = xsStates.get(id);
  const proj = (uiState.project && uiState.project.path) || "";
  if (s.project !== proj) {
    s.project = proj;
    s.undo = [];
    s.redo = [];
    s.sel = null;
    dom.tileEls.clear();
  }
  const items = xsItems(def);
  if (s.sel && !items.some((x) => x.id === s.sel)) s.sel = null;
  const item = items.find((x) => x.id === s.sel) || null;
  const busy = !!uiState.busy;
  const panel = xsPanel(id);
  if (panel?._mainBtn) {
    const lock = def.mainLock();
    panel._mainBtn.disabled = busy || !!lock;
    panel._mainBtn.classList.toggle("primary", !busy && !lock && !items.length);
    panel._mainStatus.classList.toggle("locked", !!lock);
    panel._mainStatus.textContent = lock;
  }

  dom.undo.disabled = busy || !s.undo.length;
  dom.redo.disabled = busy || !s.redo.length;
  if (dom.pending) {
    const n = xsPendingCount(def);
    const off = !n && def.edits && typeof def.edits.shown === "function" && !def.edits.shown();
    for (const el of [dom.pending, dom.discard, dom.apply]) el.hidden = off;
    dom.pending.textContent = n ? `${n} ${n === 1 ? "change" : "changes"}` : "No changes";
    dom.pending.classList.toggle("has", n > 0);
    dom.discard.disabled = busy || !n;
    dom.apply.disabled = busy || !n;
    dom.apply.classList.toggle("primary", n > 0 && !busy);
  }
  if (!dom.toggleEls) {
    dom.toggleEls = [];
    (def.toggles || []).forEach((t, i) => {
      if (i) dom.toggles.appendChild(xsEl("span", "edit-bar-sep xs-tsep"));
      if (t.choices) {
        const seg = xsEl("span", "xs-seg");
        seg.setAttribute("role", "group");
        t.choices.forEach(([v, label]) => {
          const b = xsHud(label, () => xsSetView(def.id, t.id, v));
          b.dataset.v = String(v);
          seg.appendChild(b);
        });
        dom.toggles.appendChild(seg);
        dom.toggleEls.push({ t, el: seg });
      } else {
        const b = xsHud(t.label, () => xsSetView(def.id, t.id, !xsStates.get(def.id).view[t.id]));
        dom.toggles.appendChild(b);
        dom.toggleEls.push({ t, el: b });
      }
    });
  }
  dom.toggleEls.forEach(({ t, el }) => {
    const v = s.view[t.id];
    if (t.choices) {
      el.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.v === String(v)));
    } else {
      el.classList.toggle("active", !!v);
    }
  });
  if (def.workbench) xsSyncQueuePill(def);

  if (dom.view && !dom.thin) dom.view.classList.toggle("is-empty", !def.workbench && !item);
  try {
    if (def.draw) def.draw(dom.body, item, { ...s.view });
  } catch (err) {
    console.warn("[screens]", err);
  }

  if (dom.tiles && (!def.workbench || def.hasResults !== false)) {
    if (dom.cnt) dom.cnt.textContent = String(items.length);
    xsRenderResultTiles(def, dom, s, items);
  }
}

function xsRenderResultTiles(def, dom, state, items) {
  const wanted = new Set();
  for (const [i, item] of items.entries()) {
    wanted.add(item.id);
    let tile = dom.tileEls.get(item.id);
    if (!tile || tile.dataset.thumb !== (item.thumb || "")) {
      tile = xsEl("div", "xs-tile");
      tile.dataset.id = item.id;
      tile.dataset.thumb = item.thumb || "";
      tile.setAttribute("role", "option");
      tile.style.width = `${item.tileWidth || def.tileWidth}px`;
      const picture = xsEl("span", "xs-ti");
      if (item.thumb) {
        const img = xsEl("img");
        img.src = item.thumb;
        img.alt = "";
        img.draggable = false;
        picture.appendChild(img);
      }
      tile.append(picture, xsEl("span", "xs-tl"));
      tile.onclick = () => xsSelect(def.id, state.sel === item.id ? null : item.id);
      dom.tileEls.set(item.id, tile);
    }
    tile.querySelector(".xs-tl").textContent = item.label || item.id;
    const selected = item.id === state.sel;
    tile.classList.toggle("sel", selected);
    tile.setAttribute("aria-selected", String(selected));
    let menu = tile.querySelector(".xs-tb-menu");
    if (selected && (def.reuse || def.download || def.remove)) {
      if (!menu) {
        menu = xsEl("button", "xs-tb-menu", "···");
        menu.type = "button";
        menu.setAttribute("aria-label", "Result actions");
        menu.setAttribute("aria-haspopup", "menu");
        tile.appendChild(menu);
      }
      menu.onclick = e => {
        e.stopPropagation();
        if (xsMenuEl?._for === `${def.id}:${item.id}`) xsCloseMenu();
        else xsOpenMenu(def, item, menu);
      };
    } else {
      menu?.remove();
    }
    if (dom.tiles.children[i] !== tile) dom.tiles.insertBefore(tile, dom.tiles.children[i] || null);
  }
  for (const id of dom.tileEls.keys()) if (!wanted.has(id)) dom.tileEls.delete(id);
  while (dom.tiles.children.length > items.length) dom.tiles.lastElementChild.remove();
}

function xsRenderCards(id) {
  const panel = xsPanel(id);
  if (!panel || !panel._cards) return;
  panel._cards.forEach((c) => c._fields && c._fields.forEach((f) => f._sync && f._sync()));
  if (xsDefs.has(id)) xsRender(id);
}

function xsTeardownWorkbench(panel, def) {
  if (!panel) return;
  if (typeof Stage3D === "function" && Stage3D.disposeIn) Stage3D.disposeIn(panel);
  if (panel._wbMountedOpts && typeof panel._wbMountedOpts.unmount === "function") {
    try {
      panel._wbMountedOpts.unmount(panel._wbApi);
    } catch (_) {}
  }
  if (def && def._dom) {
    if (def._dom.toolbar) def._dom.toolbar.replaceChildren();
    if (def._dom.wbRoot) def._dom.wbRoot.replaceChildren();
  }
  panel._wbMountedOpts = null;
  panel._wbApi = null;
}

function xsEnsureWorkbenchMounted(sc, def, panel) {
  if (!sc || sc.layout !== "workbench" || !def || !panel || def.split) return;
  const wb = xsWorkbenchMounts.get(sc.id);
  if (!wb) return;
  const dom = xsBuild(sc.id);
  if (!dom) return;
  if (panel._wbMountedOpts === wb && panel._wbApi) return;
  if (panel._wbMountedOpts) xsTeardownWorkbench(panel, def);
  const wbApi = {
    id: sc.id,
    panel,
    toolbar: dom.toolbar,
    root: dom.thin ? dom.wbRoot : dom.body,
    pushUndo(step) {
      xsPushStep(sc.id, step);
      xsRender(sc.id);
    },
    getView: () => ({ ...(xsStates.get(sc.id)?.view || {}) }),
    setView: (k, v) => xsSetView(sc.id, k, v),
    getSelectedResult: () => {
      const items = xsItems(def);
      const sel = xsSelected(sc.id);
      return items.find((x) => x.id === sel) || null;
    },
    selectResult: (itemId) => xsSelect(sc.id, itemId),
    selectNewest: () => xsSelectNewest(sc.id),
    refresh: () => xsRender(sc.id),
  };
  panel._wbApi = wbApi;
  panel._wbMountedOpts = wb;
  try {
    wb.mount(wbApi);
  } catch (err) {
    console.warn("[workbench]", err);
  }
  if (uiState.activeMode === sc.id && typeof wb.onShow === "function") {
    try {
      wb.onShow(wbApi);
    } catch (_) {}
  }
}

function xsPluginDraw(sc) {
  return (el, item, view) => {
    if (sc.layout === "workbench") {
      const wb = xsWorkbenchMounts.get(sc.id);
      const panel = xsPanel(sc.id);
      if (wb && typeof wb.draw === "function") return wb.draw(el, item, view, panel && panel._wbApi);
      return;
    }
    const m = xsViewMounts.get(sc.id);
    if (sc.view === "script") {
      if (!m) return el.replaceChildren();
      return m.draw(el, item, view);
    }
    let img = el.querySelector(":scope > img.xs-result-img");
    if (!item) {
      if (img) img.remove();
      return;
    }
    if (!img) {
      img = document.createElement("img");
      img.className = "xs-result-img";
      img.alt = "";
      el.replaceChildren(img);
    }
    if (img.getAttribute("src") !== item.full) img.src = item.full;
  };
}

function xsDefinePluginScreen(sc, useSplit = false) {
  const panel = xsBuildPluginPanel(sc, useSplit);
  if (useSplit) {
    return xsDefine(sc.id, {
      label: sc.label || sc.id,
      kinds: Array.isArray(sc.kinds) ? sc.kinds : [],
      order: sc.order ?? 100,
      owner: sc.owner || "core",
      plugin: true,
      split: true,
      hasResults: false,
      items: () => [],
      draw: () => {},
      cards: () => panel._cards || [],
      off: false,
    });
  }
  const isWb = sc.layout === "workbench";
  const isThinWb = xsIsThinWorkbench(sc);
  const m = xsViewMounts.get(sc.id);
  const wb = isWb ? xsWorkbenchMounts.get(sc.id) : null;
  const prev = xsDefs.get(sc.id);
  const toggles = (isWb ? wb && wb.toggles : m && m.toggles) || [];
  const def = xsDefine(sc.id, {
    label: sc.label || sc.id,
    kinds: Array.isArray(sc.kinds) ? sc.kinds : [],
    order: sc.order ?? 100,
    owner: sc.owner || "core",
    plugin: true,
    workbench: isWb,
    thinWorkbench: isThinWb,
    workbenchToolbar: wb?.toolbar,
    hasResults: !!sc.results,
    edits: isWb && wb && wb.edits ? wb.edits : undefined,
    onEscape: isWb && wb && typeof wb.onEscape === "function" ? () => wb.onEscape(panel._wbApi) : undefined,
    onShow: isWb ? () => wb && wb.onShow && wb.onShow(panel._wbApi) : undefined,
    onHide: isWb ? () => wb && wb.onHide && wb.onHide(panel._wbApi) : undefined,
    onToggleChange: isWb ? (k, v, view) => wb && wb.onToggle && wb.onToggle(k, v, view, panel._wbApi) : undefined,
    onSelectResult: isWb ? (it, view) => wb && wb.onSelectResult && wb.onSelectResult(it, view, panel._wbApi) : undefined,
    what: sc.results ? sc.results.label : sc.label || sc.id,
    tileWidth: sc.results ? sc.results.tile : 128,
    toggles,
    items: () =>
      xsResultRecords(sc)
        .slice()
        .reverse()
        .map((r) => {
          const full = xsResultUrl(sc, r);
          return { id: r.id, label: r.label, title: r.label, thumb: full, full, rec: r };
        }),
    draw: xsPluginDraw(sc),
    remove: sc.results && (async item => {
      const state = await api(`/results/${xsResultsKey(sc)}/${encodeURIComponent(item.id)}`, { method: "DELETE" });
      await applySessionSnapshot(state);
      return state.undo;
    }),
    restore: sc.results && (async token => {
      const state = await api("/results/restore", { method: "POST", body: JSON.stringify({ key: xsResultsKey(sc), token }) });
      await applySessionSnapshot(state);
      return state.restored;
    }),
    download: sc.results && (item => `${xsResultUrl(sc, item.rec)}?download=1`),
    reuse: sc.cards?.length && (item => {
      const values = xsScreenValues(sc);
      Object.entries(item.rec.settings || {}).forEach(([key, value]) => { if (key in values) values[key] = value; });
      xsRenderCards(sc.id);
      toast("Settings back in the cards.");
    }),
    mainLock: () => xsScreenLock(sc),
    cards: () => panel._cards || [],
    off: false,
  });
  if (prev && prev._dom && !!prev.edits === !!def.edits && !!prev.workbench === !!def.workbench && !!prev.thinWorkbench === !!def.thinWorkbench) {
    def._dom = prev._dom;
    if (isThinWb) def._dom.bar.hidden = def.workbenchToolbar === false;
  } else if (prev && prev.workbench) {
    xsTeardownWorkbench(panel, prev);
  }
  if (def._dom && prev && prev.toggles !== def.toggles) {
    def._dom.toggles.replaceChildren();
    def._dom.toggleEls = null;
  }
  if (isWb) xsEnsureWorkbenchMounted(sc, def, panel);
  xsRenderCards(sc.id);
  return def;
}

async function xsRunMain(id, actionId, verb) {
  const sc = xsManifestScreens.find((s) => s.id === id);
  if (!sc || uiState.busy || xsScreenLock(sc)) return;
  const vals = { ...xsScreenValues(sc) };
  const label = sc.doing || `${verb} ${sc.label}…`;
  const a = typeof psPipe !== "undefined" && psPipe.manifest ? (psPipe.manifest.actions || {})[actionId] : null;
  if (a && (a.long || a.gpu)) {
    try {
      const st = await ps.runJob(label, actionId, vals, {
        actor: sc.owner,
        kind: `screen:${id}`,
        syncState: false,
        rethrow: true,
        toast: false,
      });
      if (!st || st.interrupted) return;
      if (typeof st === "object" && st.project) await applySessionSnapshot(st);
      if (uiState.activeMode === id && st.result?.id) {
        await applySessionSnapshot(await api("/state"));
        if (uiState.activeMode === id) xsSelect(id, st.result.id);
      } else if (uiState.activeMode === id) xsSelectNewest(id);
    } catch (err) {
      if (typeof isAbortError !== "function" || !isAbortError(err)) toast(err.message, true);
    } finally {
      xsRefresh(id);
    }
    return;
  }
  setBusy(true, label, `screen:${id}`);
  try {
    const st = await ps.call(actionId, vals, { actor: sc.owner });
    if (st && typeof st === "object" && st.project) await applySessionSnapshot(st);
    xsSelectNewest(id);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
    xsRefresh(id);
  }
}

function xsSyncManifestScreens(manifest) {
  const screens = (manifest && Array.isArray(manifest.screens) ? manifest.screens : []).filter((s) => s && s.id);
  xsManifestScreens = screens;
  const now = new Set(screens.map((s) => s.id));
  screens.forEach((s) => {
    const useSplit = xsUsesSplitRegions(s, manifest);
    xsDefinePluginScreen(s, useSplit);
  });
  xsDefs.forEach((d) => {
    if (d.plugin && !now.has(d.id)) {
      d.off = true;
      const p = xsPanel(d.id);
      if (p) {
        if (d.workbench) xsTeardownWorkbench(p, d);
        else if (typeof Stage3D === "function" && Stage3D.disposeIn) Stage3D.disposeIn(p);
      }
    }
  });
  xsRefresh();
}

function xsMountView(opts) {
  const id = String((opts && opts.screen) || "");
  if (!id || typeof opts.draw !== "function") throw new Error("ps.mount('screen.view'): { screen, draw(el, item, view) } are required");
  xsViewMounts.set(id, { toggles: Array.isArray(opts.toggles) ? opts.toggles : [], draw: opts.draw });
  const sc = xsManifestScreens.find((s) => s.id === id);
  if (sc) {
    const s = xsStates.get(id);
    (opts.toggles || []).forEach((t) => s && !(t.id in s.view) && (s.view[t.id] = t.value));
    xsDefinePluginScreen(sc, false);
    xsRefresh();
  }
  return {
    el: null,
    unmount: () => {
      const p = xsPanel(id);
      if (p && typeof Stage3D === "function" && Stage3D.disposeIn) Stage3D.disposeIn(p);
      xsViewMounts.delete(id);
      xsRefresh();
    },
  };
}

function xsMountWorkbench(opts) {
  const id = String((opts && opts.screen) || "");
  if (!id || typeof opts.mount !== "function") throw new Error("ps.mount('screen.workbench'): { screen, mount(wb) } are required");
  xsWorkbenchMounts.set(id, opts);
  const sc = xsManifestScreens.find((s) => s.id === id);
  if (sc) {
    const s = xsStates.get(id);
    (opts.toggles || []).forEach((t) => s && !(t.id in s.view) && (s.view[t.id] = t.value));
    xsDefinePluginScreen(sc, false);
    xsRefresh();
  }
  return {
    el: null,
    unmount: () => {
      const p = xsPanel(id);
      const d = xsDefs.get(id);
      if (p) xsTeardownWorkbench(p, d);
      xsWorkbenchMounts.delete(id);
      xsRefresh();
    },
  };
}

/* ---- Extras tabs & More ▾ popover --------------------------------------- */

async function xsCloseTab(id) {
  const primary = shellPrimaryScreenIds(xsKind());
  const fallback = primary[primary.length - 1] || shellKindInfo(xsKind()).default_screen;
  if (uiState.activeMode === id && fallback && fallback !== id && !(await requestStudioMode(fallback))) return;
  xsOpenTabs = xsOpenTabs.filter((open) => open !== id);
  xsSaveOpenTabs();
  xsRenderTabs();
  document.getElementById(`mode-tab-${uiState.activeMode}`)?.focus();
}

function xsRenderTabs() {
  const box = document.querySelector(".mode-tabs-extras");
  if (!box) return;
  const kind = xsKind();
  const isPrimary = (id) => typeof shellIsPrimaryScreen === "function" && shellIsPrimaryScreen(id, kind);
  const list = [...xsDefs.values()]
    .filter((d) => !d.off && d.tab !== false && !isPrimary(d.id) && xsKindMatches(d, kind))
    .sort((a, b) => a.order - b.order);
  if (!list.length) xsMoreOpen = false;
  const cur = uiState.activeMode;
  const tab = (d) => {
    const group = xsEl("span", `mode-tab mode-tab-extra xs-open-tab${d.id === cur ? " active" : ""}`);
    group.dataset.mode = d.id;
    const button = xsEl("button", "xs-screen-tab", d.label);
    button.type = "button";
    button.id = `mode-tab-${d.id}`;
    button.dataset.mode = d.id;
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(d.id === cur));
    button.onclick = () => requestStudioMode(d.id);
    const close = xsEl("button", "xs-tab-close");
    close.type = "button";
    close.title = `Close ${d.label} tab`;
    close.setAttribute("aria-label", close.title);
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("viewBox", "0 0 16 16");
    icon.setAttribute("aria-hidden", "true");
    icon.setAttribute("shape-rendering", "crispEdges");
    const path = document.createElementNS(icon.namespaceURI, "path");
    path.setAttribute("d", "M2 2h2v2h2v2h4V4h2V2h2v2h-2v2h-2v4h2v2h2v2h-2v-2h-2v-2H6v2H4v2H2v-2h2v-2h2V6H4V4H2z");
    icon.appendChild(path);
    close.appendChild(icon);
    close.onclick = () => xsCloseTab(d.id);
    group.append(button, close);
    return group;
  };
  const opened = xsOpenTabs.map((id) => list.find((d) => d.id === id)).filter(Boolean);
  const more = xsEl("button", `mode-tab mode-tab-extra xs-more-btn${xsMoreOpen ? " is-open" : ""}`, "More ▾");
  more.type = "button";
  more.id = "mode-tab-more";
  box.hidden = !list.length;
  more.setAttribute("aria-haspopup", "menu");
  more.setAttribute("aria-expanded", String(xsMoreOpen));
  more.setAttribute("aria-controls", "xs-more-pop");
  more.onclick = () => xsShowMore(!xsMoreOpen);
  more.onkeydown = (e) => {
    if (more.disabled) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      xsShowMore(true, e.key === "ArrowUp" ? -1 : 0);
    }
  };
  box.replaceChildren(...opened.map(tab), more);
  xsRenderMoreMenu(list);
}

function xsRenderMoreMenu(rest) {
  let pop = $("xs-more-pop");
  if (!pop) {
    pop = xsEl("div", "hud-popover header-pop xs-more-pop");
    pop.id = "xs-more-pop";
    pop.setAttribute("role", "menu");
    pop.hidden = true;
    document.body.appendChild(pop);
    document.querySelector(".mode-tabs")?.addEventListener("scroll", () => {
      if (xsMoreOpen) xsPositionMoreMenu();
    });
    document.addEventListener("mousedown", (e) => {
      if (!xsMoreOpen) return;
      if (pop.contains(e.target) || e.target.closest("#mode-tab-more")) return;
      xsShowMore(false);
    });
    pop.addEventListener("keydown", (e) => {
      if (!xsMoreOpen) return;
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        xsShowMore(false);
        $("mode-tab-more")?.focus();
        return;
      }
      const items = Array.from(pop.querySelectorAll("button"));
      if (!items.length) return;
      const idx = items.indexOf(document.activeElement);
      if (e.key === "ArrowDown") {
        e.preventDefault();
        items[(idx + 1) % items.length].focus({ preventScroll: true });
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        items[idx <= 0 ? items.length - 1 : idx - 1].focus({ preventScroll: true });
      } else if (e.key === "Home") {
        e.preventDefault();
        items[0].focus({ preventScroll: true });
      } else if (e.key === "End") {
        e.preventDefault();
        items[items.length - 1].focus({ preventScroll: true });
      }
    });
  }
  pop.replaceChildren(
    ...rest.map((d) => {
      const b = xsEl("button", "small", d.label);
      b.type = "button";
      b.dataset.mode = d.id;
      b.setAttribute("role", "menuitem");
      if (xsOpenTabs.includes(d.id)) {
        const mark = xsEl("span", "xs-tab-open-mark", "✓");
        mark.setAttribute("aria-hidden", "true");
        b.appendChild(mark);
      }
      if (uiState.activeMode === d.id) b.setAttribute("aria-current", "page");
      b.onclick = () => {
        xsShowMore(false);
        requestStudioMode(d.id);
      };
      return b;
    })
  );
  if (!rest.length && xsMoreOpen) xsMoreOpen = false;
  pop.hidden = !xsMoreOpen;
  if (xsMoreOpen) xsPositionMoreMenu();
}

function xsPositionMoreMenu() {
  const button = $("mode-tab-more");
  const pop = $("xs-more-pop");
  if (!button || !pop || pop.hidden) return;
  const rect = button.getBoundingClientRect();
  pop.style.top = `${Math.round(rect.bottom + 6)}px`;
  pop.style.left = "auto";
  pop.style.right = `${Math.max(8, Math.round(window.innerWidth - rect.right))}px`;
}

function xsShowMore(on, focusIndex = 0) {
  xsMoreOpen = !!on;
  if (!xsMoreOpen) {
    $("mode-tab-more")?.classList.remove("is-open");
    $("mode-tab-more")?.setAttribute("aria-expanded", "false");
    if ($("xs-more-pop")) $("xs-more-pop").hidden = true;
    return;
  }
  xsRenderTabs();
  if (xsMoreOpen) {
    $("mode-tab-more").scrollIntoView({ block: "nearest", inline: "nearest" });
    xsPositionMoreMenu();
    const items = Array.from($("xs-more-pop")?.querySelectorAll('button[role="menuitem"]') || []);
    const target = focusIndex < 0 ? items[items.length - 1] : items[focusIndex] || items[0];
    target?.focus({ preventScroll: true });
  }
}

function xsBeforeMode(mode) {
  const prev = uiState.activeMode;
  if (prev && prev !== mode) {
    xsPrevMode = prev;
    if (xsDefs.has(prev)) {
      const def = xsDefs.get(prev);
      if (def && typeof def.onHide === "function") {
        try {
          def.onHide();
        } catch (_) {}
      }
      const panel = xsPanel(prev);
      if (panel && typeof Stage3D === "function" && Stage3D.setSuspendedIn) Stage3D.setSuspendedIn(panel, true);
    }
  }
}

function xsRevealActiveTab() {
  const button = document.getElementById(`mode-tab-${uiState.activeMode}`);
  (button?.closest(".xs-open-tab") || button)?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

function xsOnMode(mode) {
  xsCloseMenu();
  xsRefreshVariantPictures(xsManifestScreens.find(sc => sc.id === mode));
  xsMoreOpen = false;
  const isPrimary = typeof shellIsPrimaryScreen === "function" && shellIsPrimaryScreen(mode, xsKind());
  if (xsIsScreen(mode) && xsDefs.get(mode).tab !== false && !isPrimary && !xsOpenTabs.includes(mode)) {
    xsOpenTabs.push(mode);
    xsSaveOpenTabs();
  }
  xsRenderTabs();
  requestAnimationFrame(() => requestAnimationFrame(xsRevealActiveTab));
  if (xsIsScreen(mode)) {
    xsRender(mode);
    const panel = xsPanel(mode);
    if (panel && typeof Stage3D === "function" && Stage3D.setSuspendedIn) Stage3D.setSuspendedIn(panel, false);
    const def = xsDefs.get(mode);
    if (def && typeof def.onShow === "function") {
      try {
        def.onShow();
      } catch (_) {}
    }
  }
}

function xsLeaveIfGone() {
  const m = uiState.activeMode;
  if (!m || !xsDefs.has(m)) return;
  const d = xsDefs.get(m);
  if (!d.off && xsKindMatches(d, xsKind())) return;
  const defScreen = (typeof shellKindInfo === "function" && shellKindInfo(xsKind()).default_screen) || "";
  const back =
    xsPrevMode && xsPrevMode !== m && xsIsScreen(xsPrevMode) && xsKindMatches(xsDefs.get(xsPrevMode), xsKind())
      ? xsPrevMode
      : defScreen;
  if (back && xsPanel(back)) setStudioMode(back);
}

function xsRefresh(id) {
  if (id) {
    if (xsDefs.has(id)) xsRender(id);
    return;
  }
  xsRenderTabs();
  xsLeaveIfGone();
  const a = xsActive();
  if (a) {
    const p = xsPanel(a);
    if (p && p.hidden) p.hidden = false;
    xsRender(a);
  }
}

function xsSyncPluginCards() {
  xsRefreshVariantPictures(xsManifestScreens.find(sc => sc.id === uiState.activeMode));
  xsManifestScreens.forEach((s) => xsRenderCards(s.id));
  xsWorkbenchMounts.forEach((wb, id) => {
    const p = xsPanel(id);
    if (p && p._wbApi && typeof wb.onState === "function") {
      try {
        wb.onState(uiState.lastSnapshot || null, p._wbApi);
      } catch (_) {}
    }
  });
}

if (window.psKeyDispatch) {
  window.psKeyDispatch.register(
    "xs-more-esc",
    (e) => {
      if (e.key === "Escape" && xsMoreOpen) {
        e.preventDefault();
        e.stopPropagation();
        xsShowMore(false);
        $("mode-tab-more")?.focus();
        return true;
      }
      return false;
    },
    { phase: "capture", priority: 60 }
  );
  window.psKeyDispatch.register(
    "plugin-screens-keys",
    (e) => {
      const id = xsActive();
      if (!id) return false;
      const def = xsDefs.get(id);
      if (e.key === "Escape" && (xsCloseMenu() || (def.workbench && def.onEscape?.()))) {
        e.preventDefault();
        return true;
      }
      if (!def.hasResults || e.altKey || e.ctrlKey || e.metaKey || e.target.closest?.("input, select, textarea, [contenteditable]")) return false;
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        xsBrowse(id, e.key === "ArrowRight" ? 1 : -1);
        return true;
      }
      if (e.key === "Delete" && def.remove) {
        e.preventDefault();
        xsDelete(id);
        return true;
      }
      return false;
    },
    { phase: "bubble", priority: 20 }
  );
}

document.addEventListener("ps:manifest", (e) => xsSyncManifestScreens(e.detail));
document.addEventListener("ps:busy", () => {
  xsSyncMenu();
  xsDefs.forEach((d) => d._dom && xsRender(d.id));
});
document.addEventListener("DOMContentLoaded", () => {
  if (typeof liveSyncOn === "function") liveSyncOn("state", xsSyncPluginCards);
});
window.addEventListener("resize", () => xsMoreOpen && xsShowMore(false));
new ResizeObserver(xsRevealActiveTab).observe(document.querySelector(".mode-tabs"));
/* ==== /PLUGIN-SCREENS ==== */
