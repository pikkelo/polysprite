/* ==== EXTRA-SCREENS ====
   What the page that loads this file provides, as globals from its own scripts: $, toast, setBusy(on, label, kind),
   refreshImageState(), shared-2d/card_rows.js, shared-2d/palette_panel.js and uiState with project, busy, busyKind and activeMode.

   The parts of a 2D screen: xsSteps (the undo list), xsEditBar, xsToolRail, xsOptionsRow, xsStrip, xsBindKeys and
   xsDeleteItem. Each takes data and callbacks and shows the state its sync gets; none knows which screen it is on. A page
   with its own state composes them itself (Sprites), one whose results are a plain list declares it with xsDefine.

   The screen template. Step cards on the left; on the right the edit bar (Undo, Redo, the view toggles, pending count,
   Discard, Apply), the view with its tool rail, the results strip with its count, and the options row. The job slot is
   the header's.

   xsDefine(id, def) declares a screen. The template draws everything but the cards and what is inside the view:
     label, what     the screen's name, and the strip's ("Concepts")
     busyKind        the setBusy() kind of the job that makes this screen's results
     items()         -> [{ id, label, tileLabel, thumb, title, seed, palette }], newest first
     toggles         [{ id, choices: [[value, label]], value } | { id, label, value: true|false }]
     view            the element in the view ; draw(el, item, view) draws the selection
     before(item)    -> the applied picture's URL, for Compare
     remove(item)    -> Promise of an undo token ; restore(token) -> Promise of the restored id
     download(item)  -> url ; reuse(item) ; reseed(item) ; stripActions(items) -> [elements]
                     Download, Use its settings, Reuse Its Seed and Delete are in the picked tile's ··· menu
     corner          the picked tile's button, as xsStrip takes it
     tools           [{ id, label, key, icon }]: the tool rail right of the view, for the picked result.
                     toolEls(toolId, item) -> the options row while that tool is on; onTool(toolId|null,
                     item) when it turns on, off, or the picked result changes under it
     The results' edits are page-API pending edits (ps.pending.add with `screen`): the edit bar counts them, Discard puts
     them back, Apply sends them to edits.apply_results; onApplied(keys) after; onProjectChange() when the project changes
     editStep(edit)  -> the edits [{ key, before, after }] of a pending edit's undo step, when it takes others with it
     commitExtras()  -> [buttons] between Discard and Apply
     edits           { count(), discard(), apply(), pending(item), snapshot(), restore(snapshot) }: changes of its own that
                     wait for Apply beside the pending edits
     makingLabel()   the name on the tile of the result being made

   Selection: click a result to show it, click it again, click empty space or press Esc to clear;
   ← → browse; a tool's key turns it on and off; Esc closes the menu, then the tool, then the selection;
   Del deletes at once and Undo (Ctrl+Z) brings it back. With nothing selected the view is
   empty and its toggles are off. xsPushStep(id, { what, undo(), redo() }) puts any other change on the
   screen's undo list. */

// Start tracking before the state read, including while a workbench is still mounting.
let xsSnapshotSeq = 0;
async function xsLoadSnapshot(st, read, apply) {
  const project = ps.state.get()?.project?.path;
  const belongs = () => !st?.project || st.project.path === project;
  if (!belongs()) return;
  const seq = ++xsSnapshotSeq;
  const current = () => seq === xsSnapshotSeq && project === ps.state.get()?.project?.path;
  try {
    st ??= await read();
    if (current() && belongs()) await apply(st, current);
  } catch (err) {
    if (current()) throw err;
  }
}

const xsDefs = new Map(); // id -> def
const xsStates = new Map(); // id -> { sel, steps, view, project, tool }
function xsDefine(id, def) {
  xsDefs.set(id, { ...def, id });
  const view = Object.fromEntries(def.toggles.map((t) => [t.id, t.value]));
  xsStates.set(id, { sel: null, steps: xsSteps(xsProjectStep), view, project: null, tool: null });
}

const xsActive = () => (xsDefs.has(uiState.activeMode) ? uiState.activeMode : null);
function xsPanel(id) {
  return document.querySelector(`[data-mode-panel="${CSS.escape(id)}"]`);
}

/* ------------------------------------------------------------------ the parts: each shows the state its sync gets */

// The view toggle every picture has: Fit, the picture's own pixels, or twice that.
const XS_ZOOM = { id: "zoom", choices: [["fit", "Fit"], ["1x", "1:1"], ["2x", "2×"]], value: "fit" };

const PAINT_TOOL = { id: "paint", label: "Paint", key: "B", icon: "paint" };
const CUT_TOOL = { id: "cut", label: "Cut Out", key: "C", icon: "erase" };
const INPAINT_TOOL = { id: "inpaint", label: "Inpaint", key: "I", icon: "inpaint" };
const STYLE_TOOL = { id: "style", label: "Style", key: "S", icon: "sliders" };
const PALETTE_TOOL = { id: "palette", label: "Palette", key: "A", icon: "palette" };
const OUTLINE_TOOL = { id: "outline", label: "Outline", key: "O", icon: "outline" };

// An undo list. A step is { what, undo(), redo(), keys }, keys the pending edits it changes.
function xsSteps(moveProject) {
  const steps = {
    undo: [],
    redo: [],
    push(step) {
      steps.undo.push(step);
      steps.redo = [];
    },
    project(keys = []) {
      steps.drop((st) => st.keys?.length && st.keys.every((k) => keys.includes(k)));
      if (steps.undo.length || steps.redo.length) {
        steps.push({ keys: [], undo: () => moveProject("undo"), redo: () => moveProject("redo") });
      }
    },
    next(dir) {
      return steps[dir].at(-1) || ps.state.get()?.undo?.[`can_${dir}`];
    },
    async move(dir) {
      const step = steps[dir].pop();
      if (!step) return steps.next(dir) && moveProject(dir);
      try {
        await step[dir]();
      } catch (err) {
        steps[dir].push(step);
        throw err;
      }
      steps[dir === "undo" ? "redo" : "undo"].push(step);
      return step;
    },
    drop(gone) {
      steps.undo = steps.undo.filter((st) => !gone(st));
      steps.redo = steps.redo.filter((st) => !gone(st));
    },
    clear: () => steps.drop(() => true),
  };
  return steps;
}

// The step of a "pending.edit", whose value is in already: `edits` [{ key, before, after }] are all it changes.
function xsEditStep(edit, edits) {
  const go = (side, list = edits) => Promise.all(list.map((e) => ps.pending.restore(e.key, e[side])));
  go("after", edits.slice(1));
  return { what: edit.label || "Change", keys: edits.map((e) => e.key), undo: () => go("before"), redo: () => go("after") };
}

// Puts pending edits back to what is saved; the step that undoes it.
async function xsDiscardEdits(keys) {
  const values = keys.map((k) => ps.pending.value(k));
  const toBase = () => Promise.all(keys.map((k) => ps.pending.reset(k)));
  await toBase();
  return { what: "Discard", keys, undo: () => Promise.all(keys.map((k, i) => ps.pending.restore(k, values[i]))), redo: toBase };
}

// One request to the app's Apply coordinator; then after(keys), and the edits' steps leave the undo list. When it fails
// they stay, to retry or Discard.
async function xsApplyEdits(keys, steps, after) {
  setBusy(true, "Applying changes…");
  try {
    if (!(await ps.pending.apply(keys))) return false;
    await after(keys);
    steps.drop((st) => st.keys?.every((k) => keys.includes(k)));
    return true;
  } finally {
    setBusy(false);
  }
}

// The edit bar. `toggles` are xsDefine's and onToggle(id, value) sets one; `extras` are buttons before Apply.
//   sync: busy ; view { toggle id: value } ; off: nothing shows, so its toggles are off ; undo, redo: the step each
//   takes, if any ; count: the changes that wait for Apply
function xsEditBar({ toggles, onToggle, onUndo, onRedo, onDiscard, onApply, extras }) {
  const el = xsEl("div", "edit-bar xs-edit");
  el.setAttribute("role", "toolbar");
  el.setAttribute("aria-label", "Edit and view");
  const history = xsEl("span", "edit-history");
  const undoBtn = xsHud("Undo", onUndo);
  const redoBtn = xsHud("Redo", onRedo);
  history.append(undoBtn, redoBtn);
  const mid = xsEl("div", "xs-edit-controls");
  mid.setAttribute("aria-label", "Screen view controls");
  const box = xsEl("span", "xs-toggles");
  mid.append(box);
  let shown = {};
  const views = toggles.flatMap((t, i) => {
    if (i) box.append(xsEl("span", "edit-bar-sep xs-tsep"));
    const own = (t.choices || [[true, t.label]]).map(([value, label]) => {
      const b = xsHud(label, () => onToggle(t.id, t.choices ? value : !shown[t.id]));
      b.dataset.v = String(value);
      return { b, id: t.id, value };
    });
    const at = t.choices ? box.appendChild(xsEl("span", "xs-seg")) : box;
    if (t.choices) at.setAttribute("role", "group");
    at.append(...own.map(({ b }) => b));
    return own;
  });
  const compare = xsCompareButton();
  box.append(compare);
  const commit = xsEl("span", "edit-commit");
  const pending = xsEl("span", "edit-pending");
  const discard = xsHud("Discard", onDiscard);
  const apply = xsHud("Apply", onApply, "xs-apply");
  commit.append(pending, discard, ...extras, apply);
  el.append(history, xsEl("span", "edit-bar-sep xs-hist-sep"), mid, commit);
  attachToolbarScroll(mid);
  const layout = () => {
    const w = el.clientWidth;
    if (!w) return;
    const hw = history.getBoundingClientRect().width;
    const cw = commit.getBoundingClientRect().width;
    const bs = getComputedStyle(el);
    const spacing = 2 * parseFloat(bs.columnGap || "5") + parseFloat(bs.paddingLeft || "10") + parseFloat(bs.paddingRight || "10");
    el.classList.toggle("is-narrow", w < Math.max(720, hw + cw + 160 + spacing));
  };
  new ResizeObserver(layout).observe(el);
  requestAnimationFrame(layout);

  function sync({ busy, view, off, undo, redo, count }) {
    shown = view;
    undoBtn.disabled = busy || !undo;
    redoBtn.disabled = busy || !redo;
    undoBtn.title = undo?.what ? `Undo ${undo.what} · Ctrl+Z` : "Ctrl+Z";
    redoBtn.title = redo?.what ? `Redo ${redo.what} · Ctrl+Y` : "Ctrl+Y";
    box.classList.toggle("disabled", off);
    box.setAttribute("aria-disabled", String(off));
    box.style.opacity = off ? "0.45" : "";
    box.style.pointerEvents = off ? "none" : "";
    views.forEach(({ b, id, value }) => {
      const on = !off && view[id] === value;
      b.disabled = off;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    });
    pending.textContent = count ? `${count} ${count === 1 ? "change" : "changes"}` : "No changes";
    pending.classList.toggle("has", count > 0);
    discard.disabled = apply.disabled = busy || !count;
    apply.classList.toggle("primary", count > 0 && !busy);
  }
  return { el, compare, sync };
}

// The tool rail, right of the view as in 3D. `tools` are xsDefine's; onTool(id) turns one on, or off when it is on.
//   sync: tool: the one that is on ; busy ; can(id): that tool has a picture to work on
function xsToolRail({ tools, onTool }) {
  const el = xsEl("div", "tool-rail xs-rail");
  el.setAttribute("role", "toolbar");
  el.setAttribute("aria-orientation", "vertical");
  el.setAttribute("aria-label", "Tools");
  const group = el.appendChild(xsEl("span", "tool-group"));
  const buttons = tools.map((t) => {
    const b = xsHud("", () => onTool(t.id), "xs-tool"); // not .touchup-tool: the 3D dock takes over those buttons
    b.dataset.tool = t.id;
    b.title = `${t.label} (${t.key})`;
    b.setAttribute("aria-label", t.label);
    b.append(xsIcon(t.icon), xsEl("kbd", "", t.key));
    return group.appendChild(b);
  });
  function sync({ tool, busy, can }) {
    buttons.forEach((b) => {
      const on = tool === b.dataset.tool;
      b.disabled = !can(b.dataset.tool) || (busy && !on);
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    });
  }
  return { el, sync };
}

// The options row: the settings of the tool that is on, else the picked result and the keys. Controls with an id wait in
// `holder` while they don't show, so lookups by id work.
//   sync: tool: the id of the one that is on ; can(id): the tool has a picture to work on ; name ; picked: name is a
//   result's ; els: the tool's settings, or the result's own controls ; caption ; changed: the result has a change waiting
function xsOptionsRow({ tools, holder }) {
  const el = xsEl("div", "xs-opts-wrap");
  const row = el.appendChild(xsEl("div", "options-row xs-opts"));
  const kb = (k) => xsEl("kbd", "", k);
  function sync({ tool, can, name, picked, els, caption, changed }) {
    holder?.append(...[...row.children].filter((ch) => ch.id));
    const on = tools.find((t) => t.id === tool);
    const nm = xsEl("span", `xs-nm${on || picked ? "" : " dim"}`, on ? on.label : name);
    const cap = !on && caption && caption !== name ? [xsEl("span", "xs-caption mono-dim", caption)] : [];
    const keys = xsEl("span", "options-hint xs-keys");
    if (on) {
      keys.append(kb("Esc")); // the key alone: the row is full
      keys.title = "Back";
    } else {
      nm.title = name;
      cap.forEach((c) => { c.title = caption; });
      keys.append(kb("←"), kb("→"), " Browse");
      tools.filter((t) => can(t.id)).forEach((t) => keys.append(" · ", kb(t.key), ` ${t.label}`));
      if (picked) keys.append(" · ", kb("Del"), " Delete", " · ", kb("Esc"), " Clear");
      if (changed) keys.append(" · ", kb("Space"), " Hold for before");
    }
    row.replaceChildren(nm, ...els, ...cap, keys);
  }
  return { el, sync };
}

// A loaded picture's pixels, RGBA.
function xsPixels(img) {
  const canvas = document.createElement("canvas");
  Object.assign(canvas, { width: img.naturalWidth, height: img.naturalHeight });
  const cx = canvas.getContext("2d", { willReadFrequently: true });
  cx.drawImage(img, 0, 0);
  return cx.getImageData(0, 0, canvas.width, canvas.height).data;
}

const xsHasClearPixels = (img) => xsPixels(img).some((v, i) => i % 4 === 3 && v < 255);

// Shows only what is drawn in a picture, without the empty edges around it: small things fill their tile.
function xsTrimPicture(img) {
  const { naturalWidth: w, naturalHeight: h } = img;
  const data = xsPixels(img);
  let [left, top, right, bottom] = [w, h, -1, -1];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!data[(y * w + x) * 4 + 3]) continue;
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = y;
    }
  }
  if (right >= 0) img.style.objectViewBox = `inset(${top}px ${w - 1 - right}px ${h - 1 - bottom}px ${left}px)`;
}

function xsThumb(url) {
  const img = xsEl("img");
  img.onload = () => xsTrimPicture(img);
  if (url) img.src = url;
  img.alt = "";
  img.draggable = false;
  return img;
}

function xsTile(cls, thumb, label) {
  const tile = xsEl("div", `xs-tile${cls}`);
  tile.style.width = "96px"; // a result is drawn whole in its tile
  const picture = xsEl("span", "xs-ti");
  if (thumb) picture.appendChild(xsThumb(thumb));
  tile.append(picture, xsEl("span", "xs-tl", label));
  return tile;
}

// A box to type a name in, in the place of the name: Enter or leaving it calls done(name), Esc or no change done(null).
function xsNameInput(value, done) {
  const input = xsEl("input", "xs-name");
  input.type = "text";
  input.value = value;
  input.setAttribute("aria-label", "Name");
  let open = true;
  const finish = (name) => {
    if (!open) return;
    open = false;
    done(name && name !== value ? name : null);
  };
  input.onkeydown = (e) => {
    if (e.key === "Enter") finish(input.value.trim());
    if (e.key === "Escape") finish(null);
    e.stopPropagation();
  };
  input.onblur = () => finish(input.value.trim());
  input.onclick = (e) => e.stopPropagation();
  requestAnimationFrame(() => input.select());
  return input;
}

// The results strip. onSelect(id) picks a result, null clears. A first item with the id null is the one that makes a new
// result.
//   corner: the picked tile's button over its top right corner: { icon(item), title(item), active(item): it is pressed,
//   faint(item), toggle(item) }. marked(item): another tile shows it too, as a mark, or as the same button when it is quick(item)
//   menu(item)  the entries of the picked tile's ··· menu, as xsOpenMenu takes them
//   sync: name ; items [{ id, label, tileLabel, thumb, title, palette, pending, off, group }], a gap between two groups ; sel ;
//   making: the name of the result that is being made, or null ; actions: the elements at its right
function xsStrip({ id, corner, menu, onSelect }) {
  const el = xsEl("div", "xs-gal");
  const head = el.appendChild(xsEl("div", "xs-galh"));
  const nameEl = xsEl("b");
  const count = xsEl("span", "xs-cnt");
  const acts = xsEl("span", "xs-galacts");
  head.append(nameEl, count, xsEl("span", "edit-bar-spacer"), acts);
  const box = el.appendChild(xsEl("div", "xs-tiles"));
  box.id = id;
  box.setAttribute("role", "listbox");
  box.addEventListener("click", (e) => {
    if (e.target === box) onSelect(null);
  });
  const tiles = new Map(); // id -> its tile
  const empty = xsEl("span", "xs-empty");
  empty.style.width = "96px";
  let makingTile = null;
  let shown = null;
  let naming = null; // the id of the tile whose name is being typed

  function tileOf(item) {
    const old = tiles.get(item.id);
    if (old && old.dataset.thumb === (item.thumb || "")) return old;
    const tile = xsTile(item.id === null ? " is-new" : "", item.thumb, "");
    tile.dataset.id = item.id ?? "";
    tile.dataset.thumb = item.thumb || "";
    tile.setAttribute("role", "option");
    tile.onclick = () => onSelect(shown === item.id ? null : item.id);
    tiles.set(item.id, tile);
    return tile;
  }

  function sync({ name, items, sel, making, actions }) {
    nameEl.textContent = name;
    box.setAttribute("aria-label", name);
    count.textContent = String(items.length);
    acts.replaceChildren(...actions);
    if (making === null) makingTile = null;
    else if (!makingTile) {
      makingTile = xsTile(" making", null, making);
      makingTile.appendChild(xsEl("span", "xs-jbar indet")).appendChild(xsEl("i"));
    }
    const want = makingTile ? [makingTile] : [];
    items.forEach((item, i) => {
      const tile = tileOf(item);
      const on = item.id === sel;
      if (naming !== item.id || naming === null) tile.querySelector(".xs-tl").textContent = item.tileLabel ?? item.label;
      tile.title = item.title || "";
      tile.classList.toggle("sel", on);
      tile.classList.toggle("pending", !!item.pending);
      tile.classList.toggle("off", !!item.off);
      tile.setAttribute("aria-selected", String(on));
      if (item.id !== null) xsTileMarks(tile, item, on, corner, menu);
      xsTilePaletteBar(tile, item.palette);
      if (i && item.group !== items[i - 1].group) want.push(tile._gap ||= xsEl("span", "xs-tile-gap"));
      want.push(tile);
    });
    const ids = new Set(items.map((item) => item.id));
    [...tiles.keys()].filter((key) => !ids.has(key)).forEach((key) => tiles.delete(key));
    if (!want.length) want.push(empty);
    // keep the nodes that stay (no image reloads); only move what changed
    want.forEach((node, i) => {
      if (box.children[i] !== node) box.insertBefore(node, box.children[i] || null);
    });
    while (box.children.length > want.length) box.lastElementChild.remove();
    if (sel !== shown) tiles.get(sel)?.scrollIntoView({ block: "nearest", inline: "nearest" });
    shown = sel;
  }

  // The running job's preview, in the tile of the result it makes.
  function live(url) {
    if (!makingTile) return;
    const picture = makingTile.querySelector(".xs-ti");
    const img = picture.querySelector("img") || picture.appendChild(xsEl("img"));
    img.alt = "";
    img.src = url;
  }

  // Types a tile's name in its place. save(name) gets the new one.
  function rename({ id, label }, save) {
    const name = tiles.get(id).querySelector(".xs-tl");
    naming = id;
    name.replaceChildren(xsNameInput(label, (next) => {
      naming = null;
      name.textContent = next || label;
      if (next) save(next);
    }));
  }

  return { el, sync, live, rename };
}

// Deletes a result at once. remove(item) does it, then pick(id) gets the result that takes its place, or null.
async function xsDeleteItem({ screen, items, item, remove, pick }) {
  if (!item || uiState.busy) return;
  const at = items.findIndex((x) => x.id === item.id);
  xsCloseMenu();
  // Busy until it is done: an Undo pressed in between would find nothing to undo.
  setBusy(true, "Deleting picture…");
  try {
    await remove(item);
    await ps.pending.drop(ps.pending.keys(screen, item.id));
    await pick((items[at + 1] || items[at - 1])?.id ?? null);
    toast(`Deleted '${item.label}'.`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

// The screen's keys. tools, can(id) and onTool(id) are the rail's, onSelect(id) the strip's; onMove("undo" or "redo"),
// onDelete(). items(), sel() and tool() are the state, frame() the picture's frame.
function xsBindKeys({ tools, can, items, sel, tool, frame, onTool, onSelect, onMove, onDelete, onEscape = () => false }) {
  function browse(delta) {
    const list = items();
    const at = list.findIndex((x) => x.id === sel());
    const next = at < 0 && delta < 0 ? list.length - 1 : Math.max(0, Math.min(list.length - 1, at + delta));
    if (list.length) onSelect(list[next].id);
  }

  // Esc closes one thing: the menu, the palette panel, what the page has open (onEscape closed it: true), the More
  // popover, the tool, then the selection.
  function escape() {
    if (xsCloseMenu() || ppalEscape() || onEscape()) return true;
    const more = document.querySelector(".xs-opts details[open]");
    if (more) more.open = false;
    else if (tool()) onTool(tool());
    else if (sel()) onSelect(null);
    else return false;
    return true;
  }

  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || xsAnyDialog()) return;
    const mod = e.ctrlKey || e.metaKey;
    const key = String(e.key || "").toLowerCase();
    if (mod && !e.altKey && (key === "z" || key === "y")) {
      if (xsFormTarget(e.target)) return; // undo typing
      e.preventDefault();
      onMove(key === "y" || e.shiftKey ? "redo" : "undo");
      return;
    }
    if (mod || e.altKey) return;
    if (xsFormTarget(e.target) && !(e.key === "Escape" && e.target.closest(".xs-opts"))) return;
    if (e.code === "Space" && !e.target.closest?.("button, a, summary, [role=button], [role=option]")) {
      if (xsCompare.hold || xsCompareHold(true)) e.preventDefault();
    } else if (e.key === "Escape") {
      if (escape()) e.preventDefault();
    } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      browse(e.key === "ArrowRight" ? 1 : -1);
    } else if (e.key === "Delete") {
      e.preventDefault();
      onDelete();
    } else if (!e.shiftKey) {
      // E and G open a tool on its eraser or fill; a tool's own key turns it on and off
      const way = { e: "cut", g: "paint" }[key];
      const next = way || tools.find((t) => t.key.toLowerCase() === key)?.id;
      if (!next || !can(next) || (uiState.busy && tool() !== next)) return;
      e.preventDefault();
      if (key === "e") frame()._setCutoutTool("erase");
      if (key === "g") Object.assign(paintState, { mode: "fill", picking: false });
      if (!way || tool() !== next) onTool(next);
    }
  });
}

/* ------------------------------------------------------------------ the frame */

function xsBuild(id) {
  const def = xsDefs.get(id);
  if (def._dom) return def._dom;
  const panel = xsPanel(id);
  if (!panel) return null;

  const bar = xsEditBar({
    toggles: def.toggles,
    onToggle: (key, value) => xsSetView(id, key, value),
    onUndo: () => xsMove(id, "undo"),
    onRedo: () => xsMove(id, "redo"),
    onDiscard: () => xsDiscard(id),
    onApply: () => xsApply(id),
    extras: def.commitExtras(),
  });

  const main = panel.querySelector(":scope > .xs-main");

  const view = xsEl("div", "xs-view");
  view.dataset.screen = id;
  const body = def.view;
  view.appendChild(body);
  // Do not deselect the viewed concept/image when clicking inside the viewport backdrop (or releasing the Compare slider).

  const strip = xsStrip({
    id: `${id}-grid`,
    corner: def.corner,
    menu: (item) => [
      ...(item.seed !== undefined && item.seed !== null ? [{ label: "Reuse Its Seed", run: () => def.reseed(item) }] : []),
      { label: "Use its settings", run: () => def.reuse(item) },
      { label: "Download PNG", href: def.download(item) },
      { label: "Delete", key: "Del", busy: true, run: () => xsDelete(id) },
    ],
    onSelect: (itemId) => xsSelect(id, itemId),
  });

  const opts = xsOptionsRow({ tools: def.tools, holder: panel.querySelector(":scope > .xs-holder") });

  const stage = xsEl("div", "xs-stage");
  const rail = xsToolRail({ tools: def.tools, onTool: (tool) => xsToggleTool(id, tool) });
  stage.append(view, rail.el);

  main.append(bar.el, stage, strip.el, opts.el);
  const s = xsStates.get(id);
  xsBindKeys({
    tools: def.tools,
    can: () => !!s.sel,
    items: () => xsItems(def),
    sel: () => s.sel,
    tool: () => s.tool,
    frame: () => body,
    onTool: (tool) => xsToggleTool(id, tool),
    onSelect: (itemId) => xsSelect(id, itemId),
    onMove: (dir) => xsMove(id, dir),
    onDelete: () => xsDelete(id),
  });
  def._dom = { bar, compare: { button: bar.compare, view, body }, view, body, strip, opts, rail };
  return def._dom;
}

function xsItems(def) {
  try {
    return def.items() || [];
  } catch (err) {
    console.warn("[screens]", err);
    return [];
  }
}

function xsRender(id) {
  const def = xsDefs.get(id);
  if (!def) return;
  const dom = xsBuild(id);
  if (!dom) return;
  const s = xsStates.get(id);
  const proj = (uiState.project && uiState.project.path) || "";
  if (s.project !== proj) {
    // another project: its own results, nothing to undo
    const first = s.project === null;
    s.project = proj;
    s.steps.clear();
    s.sel = null;
    s.synced = undefined; // the selection the project's state asks for (Concept) comes again
    if (s.tool) xsToolOff(def, s);
    ps.pending.drop(xsPendingKeys(def));
    if (!first) def.onProjectChange();
  }
  const items = xsItems(def);
  if (s.sel && !items.some((x) => x.id === s.sel)) s.sel = null;
  const item = items.find((x) => x.id === s.sel) || null;
  if (!item && s.tool) xsToolOff(def, s);
  xsSyncSeed(id); // the lock keeps the picked result's seed
  const busy = !!uiState.busy;
  const making = busy && uiState.busyKind === def.busyKind;

  dom.bar.sync({
    busy, view: s.view, off: !item && !making, count: xsPendingCount(def),
    undo: s.steps.next("undo"), redo: s.steps.next("redo"),
  });
  const can = () => !!item;
  dom.rail.sync({ tool: s.tool, busy, can });

  // options row (before the view: the view's draw may update the controls placed there)
  dom.opts.sync({
    tool: s.tool, can, name: item ? item.label : def.label, picked: !!item, els: s.tool ? def.toolEls(s.tool, item) : [],
    changed: !!item && xsIsPending(def, item),
  });

  // the view
  dom.view.classList.toggle("is-empty", !item);
  try {
    def.draw(dom.body, item, { ...s.view });
  } catch (err) {
    console.warn("[screens]", err);
  }
  xsSyncCompare({
    dom: dom.compare, tool: s.tool, before: item && def.before(item),
    keys: item ? xsPendingKeys(def, item) : [], restyled: !!item && def.edits.pending(item),
  });
  ppalPlace(); // the palette panel beside the picture

  // results
  dom.strip.sync({
    name: def.what, sel: s.sel, making: making ? def.makingLabel() : null, actions: def.stripActions(items),
    items: items.map((it) => ({ ...it, pending: xsIsPending(def, it) })),
  });
}

function xsSetView(id, key, value) {
  xsStates.get(id).view[key] = value;
  xsRender(id);
}

/* ------------------------------------------------------------------ the picked tile: its corner and ··· menu */

let xsMenuEl = null; // the open ··· menu

function xsIcon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "ps-ico");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", `#ps-icon-${name}`);
  svg.appendChild(use);
  return svg;
}

function xsTilePaletteBar(tile, pal) {
  const cols = pal && Array.isArray(pal.colors) && pal.colors.length ? pal.colors : null;
  const sig = cols ? cols.join(",") : "";
  const existing = tile.querySelector(":scope > .xs-tile-pal");
  if (!cols) {
    if (existing) existing.remove();
    return;
  }
  if (existing && existing.dataset.sig === sig) return;
  if (existing) existing.remove();
  const bar = xsEl("span", "xs-tile-pal");
  bar.dataset.sig = sig;
  bar.setAttribute("aria-hidden", "true");
  const pick = cols.length <= 16 ? cols : Array.from({ length: 16 }, (_, idx) => cols[Math.floor(((idx + 0.5) * cols.length) / 16)]);
  pick.forEach((hex) => {
    const sw = document.createElement("i");
    sw.style.background = hex;
    bar.appendChild(sw);
  });
  tile.appendChild(bar);
}

function xsTileMarks(tile, item, on, corner, menu) {
  tile.querySelectorAll(":scope > .xs-tb, :scope > .xs-corner-mark").forEach((el) => el.remove());
  const marked = corner.marked(item);
  const look = `is-${corner.icon(item)}${corner.faint?.(item) ? " is-faint" : ""}`;
  if (on || (marked && corner.quick?.(item))) {
    const active = corner.active(item);
    const b = xsEl("button", `hud-btn xs-tb xs-tb-corner ${look}${active ? " active" : ""}`);
    b.type = "button";
    b.title = corner.title(item);
    b.setAttribute("aria-label", b.title);
    b.setAttribute("aria-pressed", String(active));
    b.appendChild(xsIcon(corner.icon(item)));
    b.disabled = !!uiState.busy && !marked;
    b.onclick = (e) => {
      e.stopPropagation();
      if (!uiState.busy) corner.toggle(item);
    };
    tile.appendChild(b);
  } else if (marked) {
    const mark = xsEl("span", `xs-corner-mark ${look}`);
    mark.title = corner.title(item);
    mark.appendChild(xsIcon(corner.icon(item)));
    tile.appendChild(mark);
  }
  if (on) {
    const m = xsMenuButton(item, () => menu(item));
    m.classList.add("xs-tb", "xs-tb-menu");
    tile.appendChild(m);
  }
}

// The ··· button of `item` { id, label }, with the entries its menu gets.
function xsMenuButton(item, entries) {
  const m = xsHud("···", (e) => {
    e.stopPropagation();
    if (xsMenuEl?._for === item.id) xsCloseMenu();
    else xsOpenMenu(item, entries(), m);
  });
  m.title = "More for this one";
  m.setAttribute("aria-label", m.title);
  m.setAttribute("aria-haspopup", "menu");
  return m;
}

// entries: [{ label, run(anchor) or href, key, busy: it waits for a running job, off: it can't be used now }]
function xsOpenMenu(item, entries, anchor) {
  xsCloseMenu();
  const pop = xsEl("div", "hud-popover xs-tmenu");
  pop.setAttribute("role", "menu");
  pop._for = item.id;
  const waiting = [];
  entries.forEach((it) => {
    const el = xsEl(it.href ? "a" : "button", "xs-tmenu-item", it.label);
    el.setAttribute("role", "menuitem");
    if (it.href) {
      el.href = it.href;
      el.setAttribute("download", "");
      el.addEventListener("click", (event) => {
        event.preventDefault();
        ps.assets.download(it.href, item.label + ".png").catch(err => ps.toast(err.message, true));
        setTimeout(xsCloseMenu, 0);
      });
    } else {
      el.type = "button";
      waiting.push([el, it]);
      el.onclick = () => {
        xsCloseMenu();
        it.run(anchor);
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
  pop._waiting = waiting;
  xsSyncMenu();
  pop.querySelector(".xs-tmenu-item")?.focus({ preventScroll: true });
}

// An entry that waits for a job follows uiState.busy: the menu may open while a step is still finishing.
// Each page calls this where it recomputes uiState.busy, so a page's own busy flag is covered too.
function xsSyncMenu() {
  xsMenuEl?._waiting.forEach(([el, it]) => { el.disabled = !!it.off || (!!it.busy && !!uiState.busy); });
}

function xsCloseMenu() {
  if (!xsMenuEl) return false;
  xsMenuEl.remove();
  xsMenuEl = null;
  return true;
}

document.addEventListener("mousedown", (e) => {
  if (xsMenuEl && !xsMenuEl.contains(e.target) && !e.target.closest("[aria-haspopup=menu]")) xsCloseMenu();
});

/* ------------------------------------------------------------------ tools and pending edits */

// A tool on (toolId) or off (null) for the picked result.
function xsTool(id, toolId) {
  const def = xsDefs.get(id);
  const s = xsStates.get(id);
  const item = xsItems(def).find((x) => x.id === s.sel) || null;
  const next = item ? toolId : null;
  if (next === s.tool) return;
  s.tool = next;
  if (next) xsCompare.cutOn = false;
  xsCloseMenu();
  def.onTool(next, item);
  xsRender(id);
}

const xsToggleTool = (id, toolId) => xsTool(id, xsStates.get(id).tool === toolId ? null : toolId);

function xsToolOff(def, s) {
  s.tool = null;
  def.onTool(null, null);
}

// Page-API pending edits of this screen (all, or one result's).
const xsPendingKeys = (def, item) => ps.pending.keys(def.id, item ? item.id : undefined);

const xsPendingCount = (def) => xsPendingKeys(def).length + def.edits.count();

const xsIsPending = (def, item) => xsPendingKeys(def, item).length > 0 || def.edits.pending(item);

// The job's live preview, in the making tile.
const xsLivePreview = (id, url) => xsDefs.get(id)._dom?.strip.live(url);

/* ------------------------------------------------------------------ before and after */

function xsCompareButton() {
  const compare = xsHud("", () => xsCompareSet(!xsCompareOn()));
  compare.classList.add("xs-cmp-btn");
  compare.title = "Before and after (hold Space for before)";
  compare.hidden = true;
  compare.append(xsEl("i", "xs-cmp-ico"), "Compare");
  return compare;
}

// While the picked result has a change pending, Compare (on until turned
// off) shows the picture as applied left of a line you drag and as it will be right of it; holding Space
// shows it as applied. def.before(item) is the applied picture's URL.
const xsCompare = { on: true, cutOn: false, hold: false, split: 0.5, at: null }; // at: what xsSyncCompare got last

// Drawn on: a tool is open, or only strokes and outlines wait. Compare has its own switch for these, off when a tool opens.
function xsCompareDrawn() {
  const { dom, tool, keys, restyled } = xsCompare.at;
  if (tool || dom.body.querySelector("canvas.cutout-edit-canvas, canvas.pixel-paint-canvas, .picture-mask")) return true;
  return keys.length > 0 && !restyled && keys.every((k) => /^([^/]*\/)?(cut|paint|inpaint|outline):/.test(k));
}

const xsCompareOn = () => (xsCompareDrawn() ? xsCompare.cutOn : xsCompare.on);

function xsCompareSet(on) {
  xsCompare[xsCompareDrawn() ? "cutOn" : "on"] = on;
  xsSyncCompare(xsCompare.at);
}

// The split is on screen (Esc turns it off before it closes the palette panel).
function xsCompareShown() {
  const c = xsCompare.at?.dom.cmpEls;
  return !!c && !c.box.hidden && xsCompareOn() && !xsCompare.hold;
}

function xsCompareHold(on) {
  if (xsCompare.hold === on || (on && (!xsCompare.at || xsCompare.at.dom.button.disabled))) return false;
  xsCompare.hold = on;
  xsSyncCompare(xsCompare.at);
  return true;
}

function xsClearCompareMask(el) {
  if (!el) return;
  el.style.clipPath = "";
  el.style.maskImage = "";
  el.style.webkitMaskImage = "";
}

function xsSetCompareMask(el, mask) {
  if (!el) return;
  el.style.clipPath = "";
  el.style.maskImage = mask;
  el.style.webkitMaskImage = mask;
}

// dom: the bar's Compare button, the view and the element in it that holds the picture. tool: the one that is on.
// keys: the picture's pending edits. restyled: it has another change waiting. before: the applied picture's URL.
function xsSyncCompare(at) {
  xsCompare.at = at;
  const { dom, keys, restyled, before } = at;
  const img = dom.body.querySelector("img:not(.xs-cmp-img)");
  const cutCanvas = dom.body.querySelector("canvas.cutout-edit-canvas, canvas.pixel-paint-canvas");
  const surface = cutCanvas || img;
  const hasBefore = before && (cutCanvas || (img && !img.hidden && img.getAttribute("src") && img.getAttribute("src") !== before));
  const able = !!hasBefore && (keys.length > 0 || !!restyled) && !ppalHovering();
  const cmpOn = xsCompareOn();
  dom.button.hidden = !able;
  dom.button.disabled = !able || uiState.busy;
  dom.button.classList.toggle("active", able && cmpOn);
  dom.button.setAttribute("aria-pressed", String(able && cmpOn));
  if (!able) xsCompare.hold = false;
  let c = dom.cmpEls;
  if (!able || !(cmpOn || xsCompare.hold)) {
    if (c) {
      c.box.hidden = c.bimg.hidden = true;
      xsClearCompareMask(c.bimg);
      if (c.surface) {
        xsClearCompareMask(c.surface);
        c.surface.classList.remove("xs-cmp-after");
      }
    }
    if (img) {
      xsClearCompareMask(img);
      img.classList.remove("xs-cmp-after");
    }
    if (cutCanvas) {
      xsClearCompareMask(cutCanvas);
      cutCanvas.classList.remove("xs-cmp-after");
    }
    return;
  }
  if (!c) c = dom.cmpEls = xsMakeCompare(dom);
  if (c.bimg.getAttribute("src") !== before) c.bimg.src = before;
  if (c.surface && c.surface !== surface) {
    xsClearCompareMask(c.surface);
    c.surface.classList.remove("xs-cmp-after");
  }
  if (c.surface !== surface) {
    c.obs.disconnect();
    c.obs.observe(surface, { attributes: true, attributeFilter: ["style", "src", "class"] });
    if (surface.tagName === "IMG") surface.addEventListener("load", () => xsLayoutCompare(dom));
    c.surface = surface;
    c.img = img;
  }
  // Place "before" underneath the active "after" surface (either #concept-img or canvas.cutout-edit-canvas).
  if (c.bimg.nextElementSibling !== surface) surface.before(c.bimg);
  surface.classList.add("xs-cmp-after");
  c.box.hidden = c.bimg.hidden = false;
  xsLayoutCompare(dom);
}

function xsMakeCompare(dom) {
  const box = xsEl("div", "xs-cmp");
  const line = xsEl("div", "xs-cmp-line");
  const knob = xsEl("span", "xs-cmp-knob");
  knob.title = "Drag to compare";
  line.title = "Drag to compare";
  line.append(knob);
  const tb = xsEl("span", "xs-cmp-tag chip", "Before");
  const ta = xsEl("span", "xs-cmp-tag chip", "After");
  tb.title = "Click to show full Before (click again for split)";
  ta.title = "Click to show full After (click again for split)";
  const bindChip = (el, onActivate) => {
    el.setAttribute("role", "button");
    el.tabIndex = 0;
    el.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    el.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      onActivate();
    });
    el.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        ev.stopPropagation();
        onActivate();
      }
    });
  };
  bindChip(tb, () => {
    xsCompare.split = xsCompare.split >= 0.99 ? 0.5 : 1;
    xsLayoutCompare(dom);
  });
  bindChip(ta, () => {
    xsCompare.split = xsCompare.split <= 0.01 ? 0.5 : 0;
    xsLayoutCompare(dom);
  });
  box.append(line, tb, ta);
  dom.view.appendChild(box);
  const bimg = xsEl("img", "xs-cmp-img");
  bimg.alt = "";
  bimg.draggable = false;
  bimg.addEventListener("load", () => xsLayoutCompare(dom));
  const c = {
    box, line, knob, tb, ta, bimg, img: null, surface: null, inLayout: false,
    obs: new MutationObserver(() => {
      if (!c.inLayout) xsLayoutCompare(dom);
    }),
  };
  const startDrag = (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    line.setPointerCapture(ev.pointerId);
    const updateAt = (clientX) => {
      const r = xsComparePic(c.surface || c.img);
      if (!r) return;
      xsCompare.split = Math.max(0, Math.min(1, (clientX - r.left) / r.width));
      xsLayoutCompare(dom);
    };
    updateAt(ev.clientX);
    line.onpointermove = (e) => updateAt(e.clientX);
    line.onpointerup = line.onpointercancel = () => {
      line.onpointermove = null;
    };
  };
  line.addEventListener("pointerdown", startDrag);
  line.addEventListener("click", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
  });
  new ResizeObserver(() => xsLayoutCompare(dom)).observe(dom.view);
  return c;
}

// Where the picture is drawn in an <img> (object-fit: contain) or <canvas class="cutout-edit-canvas"> (exact box).
function xsComparePic(el) {
  if (!el) return null;
  if (el.tagName === "CANVAS") {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) return null;
    return { left: r.left, top: r.top, width: r.width, height: r.height, box: r };
  }
  if (!el.naturalWidth) return null;
  const r = el.getBoundingClientRect();
  if (!r.width || !r.height) return null;
  const k = Math.min(r.width / el.naturalWidth, r.height / el.naturalHeight);
  const w = el.naturalWidth * k;
  const h = el.naturalHeight * k;
  return { left: r.left + (r.width - w) / 2, top: r.top + (r.height - h) / 2, width: w, height: h, box: r };
}

function xsLayoutCompare(dom) {
  const c = dom.cmpEls;
  const surface = c && (c.surface || c.img);
  if (!c || c.box.hidden || !surface || c.inLayout) return;
  c.inLayout = true;
  try {
    const b = c.bimg;
    const isCanvas = surface.tagName === "CANVAS";
    if (isCanvas) {
      // Match the cutout canvas's exact fitted box, transformOrigin (0 0), zoom and pan.
      b.className = "xs-cmp-img" + (surface.classList.contains("zoom-pixel") ? " zoom-pixel" : "");
      Object.assign(b.style, {
        left: surface.style.left,
        top: surface.style.top,
        width: surface.style.width,
        height: surface.style.height,
        objectFit: "fill",
        transform: surface.style.transform,
        transformOrigin: getComputedStyle(surface).transformOrigin,
      });
    } else {
      // "before" underneath "after": exact same CSS box (no integer offsetLeft/offsetWidth rounding), zoom and pan
      b.className = `${surface.className.replace(/\bxs-cmp-after\b/g, "").trim()} xs-cmp-img`;
      Object.assign(b.style, {
        left: surface.style.left,
        top: surface.style.top,
        width: surface.style.width,
        height: surface.style.height,
        objectFit: "",
        transform: surface.style.transform,
        transformOrigin: getComputedStyle(surface).transformOrigin,
      });
    }
    const pic = xsComparePic(surface);
    const vr = dom.view.getBoundingClientRect();
    if (!pic) {
      c.line.hidden = c.tb.hidden = c.ta.hidden = true;
      xsClearCompareMask(b);
      xsClearCompareMask(surface);
      return;
    }
    const top = Math.max(pic.top, vr.top);
    const bottom = Math.min(pic.top + pic.height, vr.bottom);
    if (xsCompare.hold) {
      xsClearCompareMask(b);
      xsSetCompareMask(surface, "linear-gradient(to right, transparent 0%, transparent 100%)");
      c.line.hidden = c.ta.hidden = true;
      c.tb.hidden = false;
      c.tb.style.left = `${Math.max(pic.left, vr.left) - vr.left + 8}px`;
      c.tb.style.top = `${top - vr.top + 8}px`;
      return;
    }
    const dpr = window.devicePixelRatio || 1;
    const rawX = pic.left + xsCompare.split * pic.width;
    const elemW = (isCanvas ? parseFloat(surface.style.width) : 0) || surface.offsetWidth || 1;
    const local = ((rawX - pic.box.left) / pic.box.width) * elemW;
    const cut = Math.round(Math.max(0, Math.min(elemW, local)) * dpr) / dpr;
    // Alpha mask instead of clip-path: Blink paints the full quad once without subpixel UV resampling.
    xsSetCompareMask(b, `linear-gradient(to right, #000 0px, #000 ${cut}px, transparent ${cut}px, transparent 100%)`);
    xsSetCompareMask(surface, `linear-gradient(to right, transparent 0px, transparent ${cut}px, #000 ${cut}px, #000 100%)`);
    const snappedScreenX = pic.box.left + (cut / elemW) * pic.box.width;
    const lineX = snappedScreenX - vr.left;
    c.line.hidden = c.tb.hidden = c.ta.hidden = false;
    Object.assign(c.line.style, { left: `${lineX}px`, top: `${top - vr.top}px`, height: `${Math.max(0, bottom - top)}px` });
    const pad = 8;
    const gap = 6;
    const wb = c.tb.offsetWidth || 48;
    const wa = c.ta.offsetWidth || 42;
    const viewMin = pad;
    const viewMax = Math.max(pad, vr.width - pad);
    let minL = Math.max(viewMin, Math.max(pic.left, vr.left) - vr.left + pad);
    let maxR = Math.min(viewMax, Math.min(pic.left + pic.width, vr.right) - vr.left - pad);
    if (maxR - minL < wb + wa + gap) {
      minL = viewMin;
      maxR = viewMax;
    }
    let bLeft = lineX - wb - 10;
    let aLeft = lineX + 10;
    if (xsCompare.split <= 0.02 || bLeft < minL) {
      bLeft = minL;
      aLeft = Math.max(aLeft, bLeft + wb + gap);
    }
    if (xsCompare.split >= 0.98 || aLeft + wa > maxR) {
      aLeft = Math.max(minL, maxR - wa);
      bLeft = Math.min(bLeft, aLeft - wb - gap);
    }
    bLeft = Math.max(viewMin, Math.min(viewMax - wb, bLeft));
    aLeft = Math.max(viewMin, Math.min(viewMax - wa, aLeft));
    c.tb.style.left = `${Math.round(bLeft)}px`;
    c.ta.style.left = `${Math.round(aLeft)}px`;
    c.tb.style.top = c.ta.style.top = `${top - vr.top + 8}px`;
    c.tb.classList.toggle("active", xsCompare.split >= 0.99);
    c.ta.classList.toggle("active", xsCompare.split <= 0.01);
  } finally {
    c.inLayout = false;
  }
}

document.addEventListener("keyup", (e) => {
  if (e.code === "Space" && xsCompare.hold) xsCompareHold(false);
});
window.addEventListener("blur", () => xsCompare.hold && xsCompareHold(false));

/* ------------------------------------------------------------------ selection, browse, delete, undo */

function xsSelect(id, itemId) {
  const s = xsStates.get(id);
  const def = xsDefs.get(id);
  const prev = s.sel;
  s.sel = itemId || null;
  xsCloseMenu();
  if (s.tool && prev !== s.sel) {
    // the tool stays on for the next result (none: off)
    const next = xsItems(def).find((x) => x.id === s.sel) || null;
    if (!next) xsToolOff(def, s);
    else def.onTool(s.tool, next);
  }
  def.onSelectResult(xsItems(def).find((x) => x.id === s.sel) || null);
  xsRender(id);
}

function xsSelected(id) {
  const s = xsStates.get(id);
  return s ? s.sel : null;
}

function xsDelete(id) {
  const def = xsDefs.get(id);
  const s = xsStates.get(id);
  const items = xsItems(def);
  return xsDeleteItem({
    screen: id,
    items,
    item: items.find((x) => x.id === s.sel),
    remove: async (item) => {
      let token = await def.remove(item);
      xsPushStep(id, {
        what: "Delete",
        undo: async () => {
          s.sel = await def.restore(token);
          toast(`'${item.label}' is back.`);
        },
        redo: async () => {
          token = await def.remove(item);
          if (s.sel === item.id) s.sel = null;
          toast(`Deleted '${item.label}'.`);
        },
      });
    },
    pick: (itemId) => {
      s.sel = itemId;
      xsRender(id);
    },
  });
}

// A change on the screen's undo list.
const xsPushStep = (id, step) => xsStates.get(id).steps.push(step);

async function xsDiscard(id) {
  const def = xsDefs.get(id);
  if (!xsPendingCount(def) || uiState.busy) return;
  if (def.edits.count()) {
    const snap = def.edits.snapshot();
    def.edits.discard();
    const cleared = def.edits.snapshot();
    xsPushStep(id, {
      what: "Discard",
      styleEdit: true,
      undo: () => def.edits.restore(snap),
      redo: () => def.edits.restore(cleared),
    });
  }
  const keys = xsPendingKeys(def);
  if (keys.length) xsPushStep(id, await xsDiscardEdits(keys));
  xsRender(id);
}

async function xsApply(id) {
  const def = xsDefs.get(id);
  if (!xsPendingCount(def) || uiState.busy) return;
  const s = xsStates.get(id);
  try {
    let appliedTotal = 0;
    const keys = xsPendingKeys(def);
    if (keys.length) {
      const applied = await xsApplyEdits(keys, s.steps, (done) => {
        def.onApplied(done);
        return refreshImageState();
      });
      if (!applied) return;
      appliedTotal += keys.length;
    }
    if (def.edits.count()) {
      const n = def.edits.count();
      await def.edits.apply();
      if (!def.edits.count()) {
        s.steps.drop((st) => st.styleEdit);
        appliedTotal += n;
      }
    }
    if (appliedTotal) {
      xsPushStep(id, xsAppliedStep(appliedTotal));
      if (!xsPendingCount(def) && s.tool) xsToolOff(def, s);
    }
  } catch (err) {
    toast(err.message, true);
  }
  xsRender(id);
}

// An Apply on the screen's undo list: the engine keeps the pictures from before and after it.
function xsAppliedStep(n) {
  return { what: n === 1 ? "Apply" : `Apply (${n} changes)`, undo: () => xsProjectStep("undo"), redo: () => xsProjectStep("redo") };
}

async function xsProjectStep(what) {
  setBusy(true, what === "undo" ? "Undoing changes…" : "Redoing changes…");
  try {
    await ps.history[what]();
    await refreshImageState();
  } finally {
    setBusy(false);
  }
}

async function xsMove(id, dir) {
  if (uiState.busy) return;
  try {
    await xsStates.get(id).steps.move(dir);
  } catch (err) {
    toast(err.message, true);
  }
  xsRender(id);
}

function xsRefresh(id) {
  if (xsDefs.has(id)) xsRender(id);
}

ps.on("pending.edit", edit => {
  const def = xsDefs.get(edit.screen);
  if (!def) return;
  xsPushStep(edit.screen, xsEditStep(edit, def.editStep(edit)));
  xsRender(edit.screen);
});
