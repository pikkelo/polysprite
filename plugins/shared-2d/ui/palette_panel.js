// What the page that loads this panel provides, as globals from its own scripts:
// - PALETTE_ACTIONS: the ids of its palette choices and resolve actions, and the prefix of its My palettes
//   actions ({ choices, resolve, mine }; see paletteMineActions in shared-2d/palette_library.js).
// - xsEl and xsHud (the screen template's DOM helpers), toast, and $.
// - uiState with project.path, character and activeMode.
// - A place to dock: the view paletteHost() returns, the screen template's active view (xsActive and xsDefs), or
//   #panel-3d .viewport-view while uiState.activeMode is "3d". Without one the panel has nowhere to show.
// After a pick it redraws the page's palette buttons through renderConceptPaletteButtons,
// tshRenderPaletteButtons and renderExtraPaletteButtons, whichever the page defines.
/* ==== PER-ASSET PALETTE (palette_panel.js) ====
   Reusable docked palette picker & ramp editor panel scoped to whichever sidebar card's
   Palette / Palette swap button opened it (Concept Generate, Concept Tune, 3D Texture,
   3D Tune, a Sprites group). My palettes live in the app data folder shared across projects. */

const ppal = {
  open: false,
  // { id, title, emptyLabel, allowRamps, get, applied, isPending, onPick, onEdit, onHover, onClose,
  //   inherited() the palette that applies while none is picked: offered first, and marked `inherited` in get and onPick }
  scope: null,
  list: true, // list face (true) or ramps face (false)
  q: "",
  cn: 24, // "From the concept": color count (8..48 step 4)
  choices: null, // GET /palette/choices cache
  loading: null,
  hover: null, // { key, pal } hovered row when scope.onHover is set
  hoverTimer: 0,
  sel: null, // picked tone { r, i }
  ramp: null, // picked ramp index
  ren: null, // My palettes row id being renamed
  renRamp: null, // ramp index being renamed
  naming: false, // Save to My palettes naming prompt
  drop: false, // files dragged over panel
  el: null,
  busy: false,
  project: null,
};
const PPAL_HOVER_MS = 90;
const PPAL_CN = [8, 48, 4];
const PPAL_GENERATION_FIT = "bold";
const PPAL_PICTURE_FIT = "subtle";
const PPAL_FITS = [
  [PPAL_PICTURE_FIT, "Subtle", "Keep original composition and colors close (shift 3)"],
  ["balanced", "Balanced", "Let hues and shading adapt more freely to the palette (shift 5.5)"],
  [PPAL_GENERATION_FIT, "Bold", "Strongly simplify clusters and remap hues onto the palette (shift 8)"],
];

/* ------------------------------------------------------------------ palette helpers */

const ppalKey = (p) => (p?.inherited ? "inherited" : !p || p.source === "none" ? "none" : p.source === "concept" ? "concept" : `${p.origin.kind}:${p.origin.id}`);
const ppalColors = (p) => (p && p.source !== "none" ? (p.ramps || []).flatMap((r) => r.colors) : []);
const ppalFit = (p, fallback = PPAL_GENERATION_FIT) => PPAL_FITS.some(([id]) => id === p?.fit) ? p.fit : fallback;
const ppalScopeDefaultFit = (sc = ppal.scope) => sc?.defaultFit?.() ?? PPAL_GENERATION_FIT;
const ppalSig = (p) => (p ? JSON.stringify([ppalKey(p), p.colors || 0, p.name || "", ppalFit(p, null), (p.ramps || []).map((r) => [r.name, r.colors, r.anchors])]) : "null");
const ppalIsLimited = (p) => !!p && p.source !== "none";
const ppalName = (p, emptyLabel = "No limit") => (!p || p.source === "none" ? emptyLabel : p.name || "Palette");
const ppalScopeId = () => (ppal.open && ppal.scope ? ppal.scope.id : null);
const ppalHovering = () => !!(ppal.open && ppal.hover);

function ppalArgs(p) {
  if (!p || p.source === "none") return { source: "none" };
  const out = p.source === "concept" ? { source: "concept", colors: p.colors } : { source: "saved", origin: p.origin };
  if (p.edited) out.ramps = p.ramps;
  if (ppalFit(p, null)) out.fit = p.fit;
  return out;
}

function ppalCurrent() {
  if (!ppal.scope || typeof ppal.scope.get !== "function") return { source: "none" };
  const v = ppal.scope.get();
  return v && v.source ? v : { source: "none" };
}

function ppalApplied() {
  if (!ppal.scope) return { source: "none" };
  if (typeof ppal.scope.applied === "function") {
    const v = ppal.scope.applied();
    return v && v.source ? v : { source: "none" };
  }
  return ppalCurrent();
}

function ppalNoteSnapshot() {
  const proj = (uiState.project && uiState.project.path) || "";
  if (proj !== ppal.project) {
    ppal.project = proj;
    ppal.choices = null;
    if (ppal.open) ppalClose();
  } else if (ppal.open) {
    ppalLoadChoices();
    ppalRender();
  } else {
    ppal.choices = null;
  }
}

/* ------------------------------------------------------------------ swatches & raised button */

function ppalSwatches(colors, max = 32, h = 14) {
  const box = xsEl("span", "ppal-sws");
  box.setAttribute("aria-hidden", "true");
  if (!colors || !colors.length) {
    box.classList.add("any");
    return box;
  }
  const rows = colors.length > max ? 2 : 1;
  const cap = max * rows;
  const pick = colors.length <= cap ? colors : Array.from({ length: cap }, (_, i) => colors[Math.floor(((i + 0.5) * colors.length) / cap)]);
  box.style.gridTemplateColumns = `repeat(${Math.ceil(pick.length / rows)}, 5px)`;
  box.style.gridAutoRows = `${h / rows}px`;
  pick.forEach((hex) => {
    const i = document.createElement("i");
    i.style.background = hex;
    box.appendChild(i);
  });
  return box;
}

// Render a raised studio palette button inside any sidebar card.
function ppalRenderBtn(btn, pal, opts = {}) {
  if (!btn) return;
  const p = pal && pal.source ? pal : { source: "none" };
  const emptyLabel = opts.emptyLabel || "No limit";
  const limited = ppalIsLimited(p);
  const cols = limited ? ppalColors(p) : [];
  const name = ppalName(p, emptyLabel);
  const active = !!opts.active;
  const pending = !!opts.pending;
  const kids = [];
  if (limited) {
    kids.push(ppalSwatches(cols, 12, 14));
  } else if (emptyLabel !== "None") {
    kids.push(ppalSwatches(null));
  }
  const nm = xsEl("span", `ppal-nm${limited ? "" : " is-none"}`, name);
  kids.push(nm);
  if (cols.length) kids.push(xsEl("span", "ppal-n", cols.length));
  kids.push(xsEl("span", "ppal-v", "▸"));
  if (pending) kids.push(xsEl("i", "ppal-dot"));
  btn.replaceChildren(...kids);
  btn.classList.toggle("active", active);
  btn.classList.toggle("pending", pending);
  btn.setAttribute("aria-expanded", String(active));
  const prefix = opts.labelPrefix || "Palette";
  btn.setAttribute("aria-label", `${prefix}: ${name}${pending ? " (pending)" : ""}`);
  btn.title = opts.title || `${prefix}: ${name}`;
}

/* ------------------------------------------------------------------ open, place, close */

function ppalHost() {
  if (typeof paletteHost === "function") return paletteHost();
  const id = typeof xsActive === "function" ? xsActive() : null;
  if (id) return xsDefs.get(id)._dom?.view || null;
  return uiState.activeMode === "3d" ? document.querySelector("#panel-3d .viewport-view") : null;
}

function ppalSyncTag() {
  document.querySelectorAll(".ppal-tag").forEach((t) => t.remove());
  if (!ppal.hover || !ppal.open) return;
  const host = ppalHost();
  if (!host) return;
  const tag = xsEl("span", "ppal-tag chip");
  const emptyLabel = (ppal.scope && ppal.scope.emptyLabel) || "No limit";
  tag.append(xsEl("span", "ppal-tag-l", "Preview"), xsEl("b", "", ppalName(ppal.hover.pal, emptyLabel)));
  host.appendChild(tag);
}

function ppalNotifyScopeChange() {
  if (typeof renderConceptPaletteButtons === "function") renderConceptPaletteButtons();
  if (typeof tshRenderPaletteButtons === "function") tshRenderPaletteButtons();
  if (typeof renderExtraPaletteButtons === "function") renderExtraPaletteButtons();
}

function ppalOpenFor(scope) {
  if (!scope || !scope.id) return;
  if (ppal.open && ppal.scope && ppal.scope.id === scope.id) {
    ppalClose();
    return;
  }
  if (ppal.open && ppal.scope && ppal.scope.onHover) ppal.scope.onHover(null);
  if (ppal.open && ppal.scope && ppal.scope.onClose) ppal.scope.onClose();
  clearTimeout(ppal.hoverTimer);
  ppal.scope = {
    emptyLabel: "No limit",
    allowRamps: true,
    ...scope,
  };
  ppal.open = true;
  ppal.list = true;
  Object.assign(ppal, { q: "", sel: null, ramp: null, ren: null, renRamp: null, naming: false, hover: null, drop: false });
  const cur = ppalCurrent();
  if (cur.source === "concept" && cur.colors) ppal.cn = cur.colors;
  ppalLoadChoices();
  ppalRender();
  ppalNotifyScopeChange();
}

function ppalOpenRampFor(scope, ri = null) {
  if (!scope || !scope.id) return;
  if (!ppal.open || !ppal.scope || ppal.scope.id !== scope.id) {
    ppalOpenFor(scope);
  }
  const cur = ppalCurrent();
  if (!ppalIsLimited(cur)) return;
  Object.assign(ppal, {
    list: false,
    sel: null,
    ramp: ri !== null && cur.ramps && cur.ramps[ri] ? ri : null,
    ren: null,
    renRamp: null,
    naming: false,
  });
  ppalRender();
  ppal.el?.querySelector(".ppal-ramp.sel")?.scrollIntoView({ block: "nearest" });
}

function ppalClose() {
  if (!ppal.open) return;
  clearTimeout(ppal.hoverTimer);
  const prev = ppal.scope;
  const hadHover = !!ppal.hover;
  Object.assign(ppal, { open: false, scope: null, hover: null, sel: null, ramp: null, ren: null, renRamp: null, naming: false, drop: false });
  if (ppal.el) ppal.el.remove();
  document.querySelectorAll(".ppal-open").forEach((v) => v.classList.remove("ppal-open"));
  ppalSyncTag();
  if (hadHover && prev && typeof prev.onHover === "function") prev.onHover(null);
  if (prev && typeof prev.onClose === "function") prev.onClose();
  ppalNotifyScopeChange();
}

const PALETTE_STRENGTH = 0.40;

function ppalTool({ host, scope, controls, toolOff, switchTry }) {
  let active = false;
  let panelOpen = true;
  let id = null;
  let fields, foot;
  function togglePanel() {
    panelOpen = !panelOpen;
    render();
  }
  const render = () => {
    const box = host();
    if (!box) return;
    box.hidden = !active;
    if (!active) return box.replaceChildren();
    const bar = ps.ui.inpaintBar({
      className: "palette-bar", panelLabel: "Panel", panelTitle: "Show or hide Palette panel",
      onTogglePanel: togglePanel, onSwitchTry: switchTry,
    });
    const { state, changed, keep, buttons, reset, moved, draft } = controls();
    const busy = !!(uiState.busy || state.previewing);
    const resetBtn = xsHud("Reset", reset);
    resetBtn.disabled = busy || !moved;
    const actions = [resetBtn, buttons.auto, buttons.run];
    fields.replaceChildren();
    if (keep) fields.append(keep);
    if (changed) {
      const strength = pictureStrength(state, "denoise", "Strength", [0.15, 0.75], changed);
      fields.append(strength.el);
    }
    fields.hidden = !fields.childElementCount;
    foot.replaceChildren(...actions);
    bar.update({ panelOpen, busy, brush: false, triesCount: draft?.tries.length, tryIdx: draft?.idx });
    if (!panelOpen) bar.el.firstChild.after(...actions);
    box.replaceChildren(bar.el);
    ppal.el.hidden = !panelOpen;
    ppalHost()?.classList.toggle("ppal-open", panelOpen);
  };
  const onClose = () => {
    ppal.el.hidden = false;
    if (!active) return;
    active = false;
    render();
    toolOff();
  };
  return {
    active: () => active,
    render,
    // Opens on the picture scope() gives now; a panel that is open already moves to it.
    open() {
      if (!active) panelOpen = true;
      active = true;
      fields ??= xsEl("div", "ssl palette-fields");
      foot ??= xsEl("div", "ppal-foot style-actions");
      const sc = { ...scope(), onClose, fields, foot, togglePanel };
      id = sc.id;
      if (ppalScopeId() === id) {
        ppal.scope = sc;
        ppalRender();
      } else {
        ppalOpenFor(sc);
      }
      render();
    },
    close() {
      active = false;
      if (ppalScopeId() === id) ppalClose();
      render();
    },
  };
}

function ppalPlace() {
  if (!ppal.open || !ppal.el || ppal.el.hidden) return;
  const host = ppalHost();
  document.querySelectorAll(".ppal-open").forEach((v) => v !== host && v.classList.remove("ppal-open"));
  if (!host) {
    ppal.el.remove();
    return;
  }
  host.classList.add("ppal-open");
  if (ppal.el.parentNode !== host) {
    host.appendChild(ppal.el);
    ppalSyncTag();
  }
}

function ppalEscape() {
  if (!ppal.open) return false;
  if (ppal.ren || ppal.renRamp !== null || ppal.naming) Object.assign(ppal, { ren: null, renRamp: null, naming: false });
  else if (ppal.sel) ppal.sel = null;
  else if (ppal.ramp !== null) ppal.ramp = null;
  else if (typeof xsCompareShown === "function" && xsCompareShown()) {
    xsCompareSet(false);
    return true;
  } else {
    ppalClose();
    return true;
  }
  ppalRender();
  return true;
}

/* ------------------------------------------------------------------ choices */

async function ppalLoadChoices() {
  const n = ppal.cn;
  if (ppal.loading && ppal.loading.n === n) return ppal.loading.p;
  const p = ps.call(PALETTE_ACTIONS.choices, { n })
    .then((c) => {
      if (ppal.cn === n) ppal.choices = c;
      if (ppal.open) ppalRender();
      return c;
    })
    .catch((err) => toast(err.message, true))
    .finally(() => {
      if (ppal.loading && ppal.loading.n === n) ppal.loading = null;
    });
  ppal.loading = { n, p };
  return p;
}

function ppalRows() {
  const c = ppal.choices;
  if (!c) return { top: [], mine: [], classic: [] };
  const emptyLabel = (ppal.scope && ppal.scope.emptyLabel) || "No limit";
  const saved = (kind) => (x) => ({
    key: `${kind}:${x.id}`,
    name: x.name,
    colors: x.colors,
    mine: kind === "mine" ? x.id : null,
    pal: { source: "saved", origin: { kind, id: x.id }, name: x.name, ramps: x.ramps, edited: false },
  });
  const top = [{ key: "none", name: emptyLabel, colors: null, pal: { source: "none" } }];
  if (ppal.scope?.inherited) {
    const pal = { ...ppal.scope.inherited(), inherited: true };
    top.unshift({ key: "inherited", name: "Same as the concept", colors: ppalIsLimited(pal) ? ppalColors(pal) : null, pal });
  }
  if (c.concept) {
    top.push({
      key: "concept",
      name: "From the concept",
      colors: c.concept.colors,
      concept: true,
      pal: { source: "concept", colors: c.concept.n, name: "From the concept", ramps: c.concept.ramps, edited: false, concept_sig: c.concept.concept_sig },
    });
  }
  return { top, mine: (c.mine || []).map(saved("mine")), classic: (c.classic || []).map(saved("classic")) };
}

function ppalApplyPick(pal, what, onChange = ppal.scope?.onPick) {
  if (!onChange) return;
  onChange(pal, what);
  ppalFixPicks();
  ppalRender();
  ppalNotifyScopeChange();
}

function ppalFixPicks() {
  const p = ppalCurrent();
  const ramps = p.source === "none" ? [] : p.ramps || [];
  if (ppal.sel && !(ramps[ppal.sel.r] && ramps[ppal.sel.r].colors[ppal.sel.i])) ppal.sel = null;
  if (ppal.ramp !== null && !ramps[ppal.ramp]) ppal.ramp = null;
  if (p.source === "none") ppal.list = true;
}

function ppalPick(row) {
  clearTimeout(ppal.hoverTimer);
  if (ppal.hover && ppal.scope && typeof ppal.scope.onHover === "function") {
    ppal.hover = null;
    ppal.scope.onHover(null);
    ppalSyncTag();
  }
  ppal.hover = null;
  const shown = ppalCurrent();
  const same = row.key === ppalKey(shown) && (row.key !== "concept" || shown.colors === row.pal.colors);
  if (!same) {
    ppalApplyPick(ppalKeepFit(row.pal), `Palette: ${row.name}`);
  }
  Object.assign(ppal, { q: "", sel: null, ramp: null });
  if (ppal.open) {
    ppalRender();
    ppalNotifyScopeChange();
  }
}

function ppalKeepFit(p) {
  const fit = ppalFit(ppalCurrent(), null);
  return fit && ppalIsLimited(p) && !p.inherited ? { ...p, fit } : p;
}

function ppalFitWith(p, fit) {
  const { inherited, ...palette } = p;
  return { ...palette, fit };
}

function ppalFillFitSeg(seg, pal, onPick, { disabled = false, defaultFit = PPAL_GENERATION_FIT } = {}) {
  if (!seg) return;
  seg.classList.add("tex-seg");
  seg.dataset.n = String(PPAL_FITS.length);
  seg.setAttribute("role", "group");
  seg.setAttribute("aria-label", "Palette fit");
  const curFit = ppalFit(pal, defaultFit);
  const off = disabled || !ppalIsLimited(pal);
  const kids = [];
  for (const [id, label, tip] of PPAL_FITS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "small";
    b.textContent = label;
    b.title = off ? "Pick a palette first" : tip;
    b.dataset.fit = id;
    b.disabled = off;
    const active = !off && curFit === id;
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", String(active));
    b.onclick = () => !off && !active && onPick(id, label);
    kids.push(b);
  }
  seg.replaceChildren(...kids);
}

function ppalRenderFitRow(rowEl, segEl, pal, onPick) {
  if (!rowEl || !segEl) return;
  const show = ppalIsLimited(pal);
  rowEl.hidden = !show;
  if (!show) return segEl.replaceChildren();
  ppalFillFitSeg(segEl, pal, (fit) => onPick(ppalFitWith(pal, fit)));
}

function ppalSetFit(fit, label) {
  if (ppal.busy) return;
  ppalApplyPick(ppalFitWith(ppalCurrent(), fit), `Palette fit: ${label}`, ppal.scope.onEdit);
}

function ppalHoverRow(row) {
  clearTimeout(ppal.hoverTimer);
  if (!ppal.scope || typeof ppal.scope.onHover !== "function") return;
  const shown = ppalCurrent();
  const same = row && row.key === ppalKey(shown) && (row.key !== "concept" || shown.colors === row.pal.colors);
  const next = row && !same ? { key: row.key, pal: row.pal } : null;
  const go = () => {
    if ((ppal.hover && ppal.hover.key) === (next && next.key) && ppalSig(ppal.hover && ppal.hover.pal) === ppalSig(next && next.pal)) return;
    ppal.hover = next;
    if (ppal.el) ppal.el.querySelectorAll(".ppal-li.hov").forEach((r) => r.classList.toggle("hov", !!next && r.dataset.key === next.key));
    if (ppal.scope && typeof ppal.scope.onHover === "function") ppal.scope.onHover(next ? next.pal : null);
    ppalSyncTag();
  };
  if (!next) return go();
  ppal.hoverTimer = setTimeout(go, PPAL_HOVER_MS);
}

async function ppalStepConcept(d) {
  const [lo, hi, step] = PPAL_CN;
  const n = Math.max(lo, Math.min(hi, ppal.cn + d * step));
  if (n === ppal.cn) return;
  ppal.cn = n;
  ppal.choices = ppal.choices ? { ...ppal.choices, concept: ppal.choices.concept && { ...ppal.choices.concept, n } } : null;
  ppalRender();
  const c = await ppalLoadChoices();
  if (!c || !c.concept || ppal.cn !== n) return;
  const row = ppalRows().top.find((r) => r.key === "concept");
  if (ppalCurrent().source === "concept") {
    ppalApplyPick(ppalKeepFit(row.pal), `From the concept: ${n} colors`);
  } else {
    ppal.hover = null;
    ppalHoverRow(row);
  }
}

/* ------------------------------------------------------------------ My palettes */

async function ppalMine(op, body) {
  try {
    const out = await ps.call(PALETTE_ACTIONS.mine + op, body);
    if (ppal.choices) ppal.choices = { ...ppal.choices, mine: out.mine };
    ppalRender();
    return out;
  } catch (err) {
    toast(err.message, true);
    ppalRender();
    return null;
  }
}

async function ppalRename(id, name) {
  if (ppal.ren !== id) return;
  ppal.ren = null;
  const row = ppalRows().mine.find((r) => r.mine === id);
  if (!row || !name.trim() || name.trim() === row.name) return ppalRender();
  await ppalMine("rename", { id, name: name.trim() });
}

async function ppalDeleteMine(row) {
  const out = await ppalMine("delete", { id: row.mine });
  if (!out || !out.undo) return;
  if (ppal.hover && ppal.hover.key === row.key) ppalHoverRow(null);
  ps.toast(`Deleted '${row.name}'.`, false, {
    action: { label: "Undo", onClick: () => ppalMine("restore", { token: out.undo }) },
  });
}

async function ppalImport(files) {
  ppal.drop = false;
  ppal.list = true;
  for (const file of files) {
    try {
      const out = await ps.call(PALETTE_ACTIONS.mine + "import", { filename: file.name, file: await file.arrayBuffer() });
      if (!ppal.choices) await ppalLoadChoices();
      if (ppal.choices) ppal.choices = { ...ppal.choices, mine: out.mine };
      ppal.ren = out.id;
      toast(`Imported ${file.name}.`);
    } catch (err) {
      toast(err.message, true);
    }
  }
  ppalRender();
}

async function ppalSaveMine(name) {
  const p = ppalCurrent();
  if (!ppal.naming) return;
  ppal.naming = false;
  if (!name.trim() || p.source === "none") return ppalRender();
  const out = await ppalMine("save", { name: name.trim(), ramps: p.ramps.map((r) => ({ name: r.name, colors: r.colors })) });
  if (out) toast(`Saved to My palettes as '${(out.mine.find((m) => m.id === out.id) || { name }).name}'.`);
}

function ppalInMine(p) {
  const key = ppalColors(p).slice().sort().join();
  return !!(ppal.choices && (ppal.choices.mine || []).some((m) => m.colors.slice().sort().join() === key));
}

/* ------------------------------------------------------------------ ramp edits */

const ppalHexRgb = (h) => {
  const m = /^#?([0-9a-f]{6})$/i.exec(String(h || "").trim());
  return m ? [0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16)) : null;
};
const ppalRgbHex = (c) => `#${c.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("")}`;

async function ppalEdit(what, fn) {
  const base = ppalCurrent();
  if (base.source === "none" || ppal.busy) return;
  const ramps = base.ramps.map((r) => ({ name: r.name, colors: r.colors.slice(), anchors: (r.anchors || r.colors).slice() }));
  fn(ramps);
  const clean = ramps.filter((r) => r.colors.length);
  if (!clean.length) return toast("A palette needs at least one color.", true);
  ppal.busy = true;
  let next;
  try {
    next = await ps.call(PALETTE_ACTIONS.resolve, { ...ppalArgs(base), ramps: clean });
  } catch (err) {
    return toast(err.message, true);
  } finally {
    ppal.busy = false;
  }
  ppalApplyPick(next, what, ppal.scope?.onEdit);
}

function ppalSetTone(hex) {
  const s = ppal.sel;
  const rgb = ppalHexRgb(hex);
  if (!s || !rgb) return ppalRender();
  const v = ppalRgbHex(rgb);
  const r = ppalCurrent().ramps[s.r];
  if (!r || r.colors[s.i] === v) return;
  ppalEdit(`${r.name || "Ramp"}: tone ${s.i + 1}`, (rs) => (rs[s.r].colors[s.i] = v));
}

function ppalRemoveTone() {
  const s = ppal.sel;
  const r = s && ppalCurrent().ramps[s.r];
  if (!r) return;
  ppal.sel = null;
  ppalEdit(`${r.name || "Ramp"}: tone removed`, (rs) => {
    rs[s.r].colors.splice(s.i, 1);
    rs[s.r].anchors.splice(s.i, 1);
  });
}

function ppalToneLuma(rgb) {
  return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
}

function ppalInsertTone(ri, at) {
  const r = ppalCurrent().ramps[ri];
  if (!r) return;
  const len = r.colors.length;
  const idx = Math.max(0, Math.min(len, at === undefined ? len : at));
  const used = new Set(ppalColors(ppalCurrent()));
  let rgb;
  if (idx > 0 && idx < len) {
    const a = ppalHexRgb(r.colors[idx - 1]) || [128, 128, 128];
    const b = ppalHexRgb(r.colors[idx]) || [128, 128, 128];
    rgb = [0, 1, 2].map((k) => (a[k] + b[k]) / 2);
  } else if (idx === 0) {
    const first = ppalHexRgb(r.colors[0]) || [128, 128, 128];
    const second = len >= 2 ? ppalHexRgb(r.colors[1]) : null;
    const goDarker = second && ppalToneLuma(first) < ppalToneLuma(second);
    rgb = goDarker
      ? first.map((v) => v * 0.7)
      : first.map((v) => v + (255 - v) * 0.3);
  } else {
    const last = ppalHexRgb(r.colors[len - 1]) || [128, 128, 128];
    const prev = len >= 2 ? ppalHexRgb(r.colors[len - 2]) : null;
    const goLighter = prev && ppalToneLuma(last) > ppalToneLuma(prev);
    rgb = goLighter
      ? last.map((v) => v + (255 - v) * 0.3)
      : last.map((v) => v * 0.7);
  }
  const nudge = ppalToneLuma(rgb) > 220 ? -3 : 3;
  for (let k = 0; used.has(ppalRgbHex(rgb)) && k < 8; k++) rgb = rgb.map((v) => v + nudge);
  const hex = ppalRgbHex(rgb);
  ppal.sel = { r: ri, i: idx };
  ppal.ramp = null;
  ppalEdit(`${r.name || "Ramp"}: tone added`, (rs) => {
    rs[ri].colors.splice(idx, 0, hex);
    rs[ri].anchors.splice(idx, 0, hex);
  });
}

function ppalAddRamp() {
  const p = ppalCurrent();
  const used = new Set(ppalColors(p));
  let base = 208;
  while ([0, 64, 128].some((d) => used.has(ppalRgbHex([base - d, base - d, base - d]))) && base > 140) base -= 2;
  const cols = [0, 64, 128].map((d) => ppalRgbHex([base - d, base - d, base - d]));
  ppal.ramp = p.ramps.length;
  ppalEdit("New ramp", (rs) => rs.push({ name: `Ramp ${rs.length + 1}`, colors: cols, anchors: cols.slice() }));
}

function ppalMoveRamp(d) {
  const ri = ppal.ramp;
  const rs0 = ppalCurrent().ramps;
  if (ri === null || !rs0[ri + d]) return;
  ppal.ramp = ri + d;
  ppalEdit(`${rs0[ri].name || "Ramp"} moved ${d < 0 ? "up" : "down"}`, (rs) => ([rs[ri], rs[ri + d]] = [rs[ri + d], rs[ri]]));
}

function ppalDeleteRamp() {
  const ri = ppal.ramp;
  const r = ri !== null && ppalCurrent().ramps[ri];
  if (!r) return;
  ppal.ramp = null;
  ppalEdit(`${r.name || "Ramp"} removed`, (rs) => rs.splice(ri, 1));
}

function ppalRenameRamp(ri, name) {
  if (ppal.renRamp !== ri) return;
  ppal.renRamp = null;
  const r = ppalCurrent().ramps[ri];
  if (!r || !name.trim() || name.trim() === r.name) return ppalRender();
  ppalEdit("Ramp renamed", (rs) => (rs[ri].name = name.trim()));
}

/* ------------------------------------------------------------------ drawing */

function ppalIb(label, title, fn, disabled = false) {
  const b = xsHud(label, fn, "ppal-ib");
  b.title = title;
  b.setAttribute("aria-label", title);
  b.disabled = disabled;
  return b;
}

function ppalInput(cls, value, onDone, onCancel) {
  const inp = document.createElement("input");
  inp.type = "text";
  inp.className = cls;
  inp.value = value;
  inp.spellcheck = false;
  let done = false;
  const finish = (ok) => {
    if (done) return;
    done = true;
    ok ? onDone(inp.value) : onCancel();
  };
  inp.onkeydown = (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      finish(true);
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      ev.stopPropagation();
      finish(false);
    }
  };
  inp.onblur = () => finish(true);
  return inp;
}

function ppalRender() {
  if (!ppal.open || !ppal.scope) return;
  if (!ppal.el) {
    const el = xsEl("div", "ppal xs-keep");
    el.setAttribute("role", "dialog");
    el.setAttribute("aria-label", "Palette");
    el.addEventListener("click", (ev) => ev.stopPropagation());
    el.addEventListener("dragenter", ppalDragOver);
    el.addEventListener("dragover", ppalDragOver);
    el.addEventListener("dragleave", (ev) => {
      if (!el.contains(ev.relatedTarget) && ppal.drop) {
        ppal.drop = false;
        ppalRender();
      }
    });
    el.addEventListener("drop", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      const files = [...((ev.dataTransfer && ev.dataTransfer.files) || [])];
      if (files.length) ppalImport(files);
      else if (ppal.drop) {
        ppal.drop = false;
        ppalRender();
      }
    });
    ppal.el = el;
  }
  ppalPlace();
  const el = ppal.el;
  const p = ppalCurrent();
  const sc = ppal.scope;
  const limited = ppalIsLimited(p);
  const canRamps = sc.allowRamps !== false && limited;
  const listing = ppal.list || !canRamps;
  const focusKey = document.activeElement && el.contains(document.activeElement) ? document.activeElement.dataset.ppal : null;
  const old = el.querySelector(".ppal-body");
  const keep = old && old.dataset.list === String(listing) ? old.scrollTop : 0;

  const head = xsEl("div", "ppal-head");
  const scopeBox = xsEl("div", "ppal-scope");
  scopeBox.append(xsEl("span", "ppal-scope-kicker", sc.title || "Palette"));
  const curRow = xsEl("div", "ppal-scope-cur");
  const cols = limited ? ppalColors(p) : [];
  curRow.append(xsEl("span", "ppal-nm", ppalName(p, sc.emptyLabel || "No limit")));
  if (cols.length) curRow.append(xsEl("span", "ppal-n", `· ${cols.length}`));
  if (p.edited) {
    const d = xsEl("i", "ppal-edot");
    d.title = "Edited";
    curRow.append(d);
  }
  scopeBox.append(curRow);
  head.append(scopeBox);
  if (canRamps) {
    const modeBtn = xsHud(listing ? "Ramps" : "Palettes", () => {
      ppal.list = !ppal.list;
      Object.assign(ppal, { q: "", sel: null, ramp: null, naming: false });
      ppalHoverRow(null);
      if (ppal.list) ppalLoadChoices();
      ppalRender();
    }, "ppal-mode-btn");
    head.append(modeBtn);
  }
  head.append(ppalIb("✕", sc.togglePanel ? "Hide panel" : "Close (Esc)", sc.togglePanel || ppalClose));

  const body = xsEl("div", "ppal-body");
  body.dataset.list = String(listing);
  const kids = [head];
  if (listing) {
    const sr = xsEl("div", "ppal-search");
    const q = document.createElement("input");
    q.type = "search";
    q.dataset.ppal = "q";
    const nAll = ppal.choices ? (ppal.choices.mine || []).length + (ppal.choices.classic || []).length : 0;
    q.placeholder = `Search ${nAll} palettes`;
    q.setAttribute("aria-label", "Search palettes");
    q.value = ppal.q;
    q.oninput = () => {
      ppal.q = q.value;
      ppalRender();
    };
    q.onkeydown = (ev) => {
      if (ev.key !== "Escape") return;
      ev.preventDefault();
      ev.stopPropagation();
      if (ppal.q) {
        ppal.q = "";
        ppalRender();
      } else ppalEscape();
    };
    sr.append(q);
    kids.push(sr);
    ppalDrawList(body);
    kids.push(body);
  } else {
    const foot = xsEl("div", "ppal-foot");
    ppalDrawRamps(body, foot);
    kids.push(body, foot);
  }
  if (sc.allowFit !== false) {
    const fitRow = xsEl("div", `ppal-fit${limited ? "" : " is-off"}`);
    fitRow.title = "How freely the generator reworks hues and shading to match the palette (higher simplifies details more)";
    fitRow.append(xsEl("span", "ppal-fit-l", "Palette fit"));
    const seg = xsEl("div", "tex-seg");
    ppalFillFitSeg(seg, p, ppalSetFit, { disabled: ppal.busy, defaultFit: ppalScopeDefaultFit(sc) });
    fitRow.append(seg);
    kids.push(fitRow);
  }
  if (sc.fields) kids.push(sc.fields, sc.foot);
  el.replaceChildren(...kids);
  body.scrollTop = keep;
  const again = focusKey && el.querySelector(`[data-ppal="${focusKey}"]`);
  if (again) {
    again.focus();
    if (typeof again.setSelectionRange === "function" && again.type !== "color") again.setSelectionRange(again.value.length, again.value.length);
  }
  const ren = el.querySelector(".ppal-ren-in");
  if (ren && document.activeElement !== ren) {
    ren.focus();
    ren.select();
  }
}

function ppalDragOver(ev) {
  const types = (ev.dataTransfer && ev.dataTransfer.types) || [];
  if (![...types].includes("Files")) return;
  ev.preventDefault();
  ev.stopPropagation();
  if (ev.dataTransfer) ev.dataTransfer.dropEffect = "copy";
  if (!ppal.drop || !ppal.list) {
    ppal.drop = true;
    if (!ppal.list) {
      ppal.list = true;
      ppalLoadChoices();
    }
    ppalRender();
  }
}

function ppalDrawList(body) {
  if (!ppal.choices) {
    if (!ppal.loading) ppalLoadChoices();
    body.append(xsEl("div", "ppal-wait", "…"));
    return;
  }
  const shown = ppalCurrent();
  const applied = ppalApplied();
  const isPend = !!(ppal.scope && typeof ppal.scope.isPending === "function" && ppal.scope.isPending());
  const q = ppal.q.trim().toLowerCase();
  const match = (r) => !q || r.name.toLowerCase().includes(q);
  const { top, mine, classic } = ppalRows();
  const list = xsEl("div", "ppal-list");
  list.setAttribute("role", "listbox");
  list.setAttribute("aria-label", "Palettes");
  list.onpointerleave = () => ppalHoverRow(null);
  const row = (r) => {
    const li = xsEl("div", "ppal-li");
    li.dataset.key = r.key;
    li.setAttribute("role", "option");
    const isShown = r.key === ppalKey(shown) && (!r.concept || shown.colors === ppal.cn);
    const isApplied = r.key === ppalKey(applied) && (!r.concept || applied.colors === ppal.cn);
    li.setAttribute("aria-selected", String(isShown));
    li.classList.toggle("on", isApplied && (!isPend || isShown));
    li.classList.toggle("pending", isPend && isShown);
    li.classList.toggle("hov", !!ppal.hover && ppal.hover.key === r.key);
    const l1 = xsEl("div", "ppal-l1");
    if (r.mine && ppal.ren === r.mine) {
      l1.append(ppalInput("ppal-ren-in", r.name, (v) => ppalRename(r.mine, v), () => {
        ppal.ren = null;
        ppalRender();
      }));
    } else {
      l1.append(xsEl("span", "ppal-li-n", r.name));
      if (r.mine) {
        l1.append(ppalIb("✎", "Rename", () => {
          ppal.ren = r.mine;
          ppalRender();
        }), ppalIb("✕", "Delete", () => ppalDeleteMine(r)));
        li.ondblclick = () => {
          ppal.ren = r.mine;
          ppalRender();
        };
      }
      if (r.concept) {
        const st = xsEl("span", "xs-step ppal-cn");
        st.setAttribute("role", "group");
        st.setAttribute("aria-label", "Colors");
        const less = ppalIb("−", "Fewer colors", () => ppalStepConcept(-1), ppal.cn <= PPAL_CN[0]);
        const more = ppalIb("+", "More colors", () => ppalStepConcept(1), ppal.cn >= PPAL_CN[1]);
        st.append(less, xsEl("span", "ppal-cn-n", ppal.cn), more);
        st.onclick = (ev) => ev.stopPropagation();
        l1.append(st);
      } else if (r.colors) l1.append(xsEl("span", "ppal-li-c", r.colors.length));
    }
    const strip = xsEl("span", "ppal-li-strip");
    if (r.colors) {
      r.colors.forEach((hex) => {
        const i = document.createElement("i");
        i.style.background = hex;
        strip.append(i);
      });
    } else {
      strip.classList.add("any");
    }
    li.append(l1, strip);
    li.onclick = (ev) => {
      if (ev.target.closest("input, button")) return;
      ppalPick(r);
    };
    li.onpointerenter = () => ppalHoverRow(r);
    return li;
  };
  top.filter(match).forEach((r) => list.append(row(r)));
  const myHead = xsEl("div", "ppal-lg", "My palettes");
  const imp = xsHud("Import…", () => {
    let f = $("ppal-file");
    if (!f) {
      f = document.createElement("input");
      f.type = "file";
      f.id = "ppal-file";
      f.accept = ".gpl,.pal,.hex,.png";
      f.multiple = true;
      f.hidden = true;
      f.onchange = () => {
        const files = [...f.files];
        f.value = "";
        if (files.length) ppalImport(files);
      };
      document.body.append(f);
    }
    f.click();
  });
  myHead.append(imp);
  list.append(myHead);
  const grp = xsEl("div", "ppal-mine");
  grp.classList.toggle("drop", ppal.drop);
  mine.filter(match).forEach((r) => grp.append(row(r)));
  if (ppal.drop) grp.append(xsEl("div", "ppal-dropz", "Drop to import"));
  list.append(grp);
  const cls = classic.filter(match);
  list.append(xsEl("div", "ppal-lg", `Classic · ${cls.length}`));
  cls.forEach((r) => list.append(row(r)));
  body.append(list);
}

function ppalBase(p) {
  const key = ppalKey(p);
  const applied = ppalApplied();
  if (ppalKey(applied) === key && applied.source !== "none") return applied;
  if (!p.edited) return null;
  const rows = ppalRows();
  const row = [...rows.top, ...rows.mine, ...rows.classic].find((r) => r.key === key);
  return row && row.pal.ramps ? row.pal : null;
}

function ppalDrawRamps(body, foot) {
  const p = ppalCurrent();
  const base = ppalBase(p);
  (p.ramps || []).forEach((ramp, ri) => {
    const row = xsEl("div", "ppal-ramp");
    row.classList.toggle("sel", ppal.ramp === ri);
    let name;
    if (ppal.renRamp === ri) {
      name = ppalInput("ppal-ren-in ppal-rn-in", ramp.name, (v) => ppalRenameRamp(ri, v), () => {
        ppal.renRamp = null;
        ppalRender();
      });
    } else {
      name = xsEl("span", "ppal-rn", ramp.name || "Ramp");
      name.setAttribute("role", "button");
      name.tabIndex = 0;
      name.title = "Double-click to rename";
      name.onclick = () => {
        ppal.ramp = ppal.ramp === ri ? null : ri;
        ppal.sel = null;
        ppalRender();
      };
      name.ondblclick = () => {
        ppal.renRamp = ri;
        ppal.ramp = ri;
        ppalRender();
      };
      name.onkeydown = (ev) => (ev.key === "Enter" || ev.key === " ") && (ev.preventDefault(), name.onclick());
    }
    const tones = xsEl("span", "ppal-tones");
    const ar = base ? base.ramps[ri] : null;
    const makeIns = (pos) => {
      const ins = xsEl("span", "ppal-ins", "+");
      ins.setAttribute("role", "button");
      ins.tabIndex = 0;
      ins.dataset.insert = String(pos);
      const lbl = pos === 0 ? "Insert tone at start" : `Insert tone at position ${pos + 1}`;
      ins.title = lbl;
      ins.setAttribute("aria-label", lbl);
      ins.onclick = () => ppalInsertTone(ri, pos);
      ins.onkeydown = (ev) => (ev.key === "Enter" || ev.key === " ") && (ev.preventDefault(), ins.onclick());
      return ins;
    };
    ramp.colors.forEach((hex, ti) => {
      tones.append(makeIns(ti));
      const t = xsEl("span", "ppal-tone");
      t.style.background = hex;
      t.title = hex;
      t.setAttribute("role", "button");
      t.tabIndex = 0;
      t.setAttribute("aria-label", hex);
      const on = !!ppal.sel && ppal.sel.r === ri && ppal.sel.i === ti;
      t.classList.toggle("on", on);
      t.classList.toggle("chg", !!ar && ar.colors[ti] !== undefined && ar.colors[ti] !== hex);
      t.onclick = () => {
        ppal.sel = on ? null : { r: ri, i: ti };
        ppal.ramp = null;
        ppalRender();
      };
      t.onkeydown = (ev) => (ev.key === "Enter" || ev.key === " ") && (ev.preventDefault(), t.onclick());
      tones.append(t);
    });
    const add = xsEl("span", "ppal-add", "+");
    add.setAttribute("role", "button");
    add.tabIndex = 0;
    add.dataset.insert = String(ramp.colors.length);
    add.title = "Add a tone at end";
    add.setAttribute("aria-label", "Add a tone at end");
    add.onclick = () => ppalInsertTone(ri, ramp.colors.length);
    add.onkeydown = (ev) => (ev.key === "Enter" || ev.key === " ") && (ev.preventDefault(), add.onclick());
    tones.append(add);
    row.append(name, tones);
    body.append(row);
  });
  const sel = ppal.sel && p.ramps[ppal.sel.r] ? p.ramps[ppal.sel.r].colors[ppal.sel.i] : null;
  if (sel) {
    const col = document.createElement("input");
    col.type = "color";
    col.value = sel;
    col.dataset.ppal = "col";
    col.setAttribute("aria-label", "Tone color");
    col.onchange = () => ppalSetTone(col.value);
    const hex = document.createElement("input");
    hex.type = "text";
    hex.className = "ppal-hex";
    hex.dataset.ppal = "hex";
    hex.maxLength = 7;
    hex.spellcheck = false;
    hex.value = sel;
    hex.setAttribute("aria-label", "Tone hex");
    hex.onchange = () => ppalSetTone(hex.value);
    hex.onkeydown = (ev) => {
      if (ev.key === "Enter") hex.blur();
      else if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        hex.value = sel;
        ppalEscape();
      }
    };
    const insBefore = ppalIb("+◀", "Insert tone before", () => ppalInsertTone(ppal.sel.r, ppal.sel.i));
    insBefore.dataset.ppal = "ins-before";
    const insAfter = ppalIb("+▶", "Insert tone after", () => ppalInsertTone(ppal.sel.r, ppal.sel.i + 1));
    insAfter.dataset.ppal = "ins-after";
    const rm = xsHud("Remove", ppalRemoveTone);
    rm.disabled = ppalColors(p).length <= 1;
    foot.append(col, hex, insBefore, insAfter, rm, xsEl("span", "edit-bar-spacer"), ppalIb("✕", "Done (Esc)", () => {
      ppal.sel = null;
      ppalRender();
    }));
    return;
  }
  if (ppal.ramp !== null && p.ramps[ppal.ramp]) {
    const ri = ppal.ramp;
    const del = xsHud("Delete Ramp", ppalDeleteRamp);
    del.disabled = p.ramps.length <= 1;
    foot.append(
      ppalIb("↑", "Move up", () => ppalMoveRamp(-1), ri === 0),
      ppalIb("↓", "Move down", () => ppalMoveRamp(1), ri === p.ramps.length - 1),
      xsHud("Rename", () => {
        ppal.renRamp = ri;
        ppalRender();
      }),
      del,
      xsEl("span", "edit-bar-spacer"),
      ppalIb("✕", "Done (Esc)", () => {
        ppal.ramp = null;
        ppalRender();
      })
    );
    return;
  }
  if (ppal.naming) {
    const who = (uiState.character && uiState.character.character_name) || "";
    const def = p.source === "concept" ? `${who || "Concept"} colors` : p.name;
    const inp = ppalInput("ppal-ren-in ppal-name-in", def, (v) => ppalSaveMine(v), () => {
      ppal.naming = false;
      ppalRender();
    });
    inp.setAttribute("aria-label", "Name");
    const go = xsHud("Save", () => inp.blur());
    go.onpointerdown = (ev) => ev.preventDefault();
    go.onclick = () => ppalSaveMine(inp.value);
    foot.append(inp, go, ppalIb("✕", "Cancel (Esc)", () => {
      ppal.naming = false;
      ppalRender();
    }));
    return;
  }
  const inMine = ppalInMine(p);
  const save = xsHud(inMine ? "In My palettes" : "Save to My palettes", () => {
    ppal.naming = true;
    ppalRender();
  });
  save.disabled = inMine;
  if (!ppal.choices) ppalLoadChoices();
  foot.append(xsHud("+ Ramp", ppalAddRamp), save);
}

/* ------------------------------------------------------------------ start */

window.addEventListener("DOMContentLoaded", () => {
  document.addEventListener("keydown", (ev) => {
    if (ev.key !== "Escape" || !ppal.open || uiState.activeMode !== "3d" || ev.defaultPrevented) return;
    if (typeof xsAnyDialog === "function" && xsAnyDialog()) return;
    if (typeof xsFormTarget === "function" && xsFormTarget(ev.target) && !(ppal.el && ppal.el.contains(ev.target))) return;
    if (ppalEscape()) {
      ev.preventDefault();
      ev.stopPropagation();
    }
  }, true);
});
/* ==== /PER-ASSET PALETTE ==== */
