// PROJECTS: the Projects dialog, the project and folder menus, the folder picker and New ▾.
// A project is known by its path in the projects folder (Enemies/Knight); folders are named the same way.
// Once a folder exists the dialog shows the folder list on the left (a tree with ▶/▼ arrows, project counts,
// the open project's picture on its folder, ··· on the picked row). The grid shows the picked folder's folders
// as cards, then the New tiles and its projects. Click picks (Ctrl/Shift+click picks several projects),
// double-click or Open opens (a folder: goes in). Tiles and cards drag onto a folder row or card.
// The project menu (··· on the picked tile, or the header's name chip for the open project) has Open or Keep
// a Version…, Rename, Move to…, Duplicate, Versions…, Show in Folder, Export as .zip… and Delete (with Undo in
// the toast); the folder menu has Open, Rename, Move to…, Show in Folder and Delete. Move to… and New ▾'s
// folder row open the folder picker. More ▾ has Import Project… (into the folder shown), Projects Folder… and
// Show Projects Folder. Projects save as they change, so opening one never asks to save the other; only edits
// waiting for Apply are asked about (confirmLeaveProject, project.js).
// The folder shown and the open folders are remembered while the window lives: Projects comes back to them,
// unless another project was opened meanwhile (then it opens on that project's folder).

const projectsDlg = {
  list: [], folders: [], root: "", cur: "", sel: [], anchor: null, exp: new Set(), view: "grid", versions: null,
  filter: "all", sort: "recent", q: "", renaming: null, shownFor: null, initDone: false, loaded: false, loadError: "",
};

/* ---- paths and lookups ----------------------------------------------------------------------------- */

const pfKey = (t, path) => `${t}:${path}`;
const pfSplit = (key) => ({ t: key.slice(0, 1), path: key.slice(2) });
const pfParent = (path) => (path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "");
const pfName = (path) => (path ? path.slice(path.lastIndexOf("/") + 1) : "Projects");
const pfPathText = (path) => (path ? path.split("/").join(" › ") : "Projects");
const pfByName = (a, b) => a.localeCompare(b, undefined, { sensitivity: "base", numeric: true });
const pfPlural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
// Is `path` the folder `folder` or inside it ("" holds everything)?
const pfUnder = (folder, path) => !folder || path === folder || path.startsWith(folder + "/");
const pfRemapPath = (p, from, to) => (p === from ? to : p.startsWith(from + "/") ? to + p.slice(from.length) : p);

function pfShortPath(path) {
  if (!path) return "Projects";
  const c = path.split("/");
  return (c.length > 2 ? "… › " : "") + c.slice(-2).join(" › ");
}

function pfHasFolders() {
  return projectsDlg.folders.length > 0;
}

function pfFolder(path) {
  return projectsDlg.folders.find((f) => f.path === path) || null;
}

function pfProject(path) {
  return projectsDlg.list.find((p) => p.path === path) || null;
}

function pfKids(path) {
  return projectsDlg.folders.filter((f) => f.folder === path).sort((a, b) => pfByName(a.name, b.name));
}

// Every project in the folder and the folders inside it.
function pfInside(path) {
  return projectsDlg.list.filter((p) => pfUnder(path, p.folder));
}

function pfOpenPath() {
  return (uiState.project && uiState.project.path) || "";
}

function pfOpenFolder() {
  return (uiState.project && uiState.project.folder) || "";
}

function pfExists(key) {
  const { t, path } = pfSplit(key);
  return t === "p" ? !!pfProject(path) : !!pfFolder(path);
}

// Open a folder and the folders it's in (in the dialog's list).
function pfExpandTo(path) {
  let p = path;
  while (p) {
    projectsDlg.exp.add(p);
    p = pfParent(p);
  }
}

// A folder (or project) moved or was renamed: what the dialog remembers by path follows it.
function pfRemap(from, to) {
  const d = projectsDlg;
  if (!from || from === to) return;
  d.cur = pfRemapPath(d.cur, from, to);
  d.exp = new Set([...d.exp].map((p) => pfRemapPath(p, from, to)));
  d.sel = d.sel.map((k) => {
    const { t, path } = pfSplit(k);
    return pfKey(t, pfRemapPath(path, from, to));
  });
}

/* ---- small DOM helpers ------------------------------------------------------------------------------ */

function pfEl(tag, cls = "", text = null) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== null) el.textContent = text;
  return el;
}

function pfIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "ps-ico");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#ps-icon-folder");
  svg.append(use);
  return svg;
}

function pfImg(url) {
  const img = document.createElement("img");
  img.alt = "";
  img.loading = "lazy";
  img.draggable = false;
  img.src = url;
  return img;
}

// A small picture of the open project, on the folder that holds it.
function pfMini(project) {
  const pic = project && project.thumb_url;
  const m = pfEl("span", "pf-mini" + (pic ? "" : " blank"));  // no picture yet: a dot marks where it is
  if (pic) m.append(pfImg(project.thumb_url));
  return m;
}

// The folder link under a search result, in a folder card's search line and in the footer: clicking it goes there.
function pfLocLink(folder, text, onGo) {
  const b = pfEl("button", "pf-link");
  b.type = "button";
  b.append(pfIcon(), pfEl("span", "", text));
  b.dataset.loc = folder;
  b.addEventListener("click", (e) => {
    e.stopPropagation();
    onGo();
  });
  b.addEventListener("dblclick", (e) => e.stopPropagation());
  return b;
}

function projectsAgo(iso) {
  const t = Date.parse(iso || "");
  if (!t) return "";
  const min = Math.round((Date.now() - t) / 60000);
  if (min < 1) return "just now";
  if (min < 60) return `${min} min ago`;
  const h = Math.round(min / 60);
  if (h < 24) return `${h} h ago`;
  const d = Math.round(h / 24);
  if (d < 7) return d === 1 ? "yesterday" : `${d} days ago`;
  return new Date(t).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

function projectsModalOpen() {
  return !!$("projects-modal-overlay") && !$("projects-modal-overlay").hidden;
}

/* ---- what the grid shows ---------------------------------------------------------------------------- */

function projectsSearching() {
  return !!projectsDlg.q.trim();
}

function projectsMatch(name) {
  return String(name || "").toLowerCase().includes(projectsDlg.q.trim().toLowerCase());
}

// The projects in the folder shown, or every match when searching (before the kind filter).
function projectsHere() {
  const d = projectsDlg;
  return projectsSearching() ? d.list.filter((p) => projectsMatch(p.name)) : d.list.filter((p) => p.folder === d.cur);
}

function pfByRecent(a, b) {
  return String(b.modified || "").localeCompare(String(a.modified || "")) || pfByName(a.name, b.name);
}

function projectsShown() {
  const rows = projectsHere().filter((p) => projectsDlg.filter === "all" || p.kind === projectsDlg.filter);
  if (projectsDlg.sort === "name") rows.sort((a, b) => pfByName(a.name, b.name));
  else rows.sort(pfByRecent);
  return rows;
}

function pfFoldersShown() {
  const d = projectsDlg;
  const rows = projectsSearching() ? d.folders.filter((f) => projectsMatch(f.name)) : pfKids(d.cur);
  if (d.sort === "name") return rows.sort((a, b) => pfByName(a.name, b.name));
  return rows.sort(pfByRecent);
}

/* ---- tiles and folder cards ------------------------------------------------------------------------- */

function projectsNewTile(kind, label) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "project-tile new";
  b.dataset.newKind = kind;
  const plus = document.createElement("b");
  plus.textContent = "+";
  const span = document.createElement("span");
  span.textContent = label;
  b.append(plus, span);
  b.addEventListener("click", async () => {
    const folder = projectsDlg.cur;
    if (!(await confirmLeaveProject("A new project"))) return;
    closeProjectsModal();
    await startNewProject(kind, folder);
  });
  return b;
}

// The rename field of a tile, card or folder row: Enter or leaving it renames, Esc ends it.
function pfRenameField(key, value, commit) {
  const d = projectsDlg;
  const input = document.createElement("input");
  input.type = "text";
  input.className = "project-tile-rename" + (d.renaming && d.renaming.bad ? " pf-bad" : "");
  input.value = d.renaming && d.renaming.value != null ? d.renaming.value : value;
  input.setAttribute("aria-label", key.startsWith("f:") ? "Folder name" : "Project name");
  input.autocomplete = "off";
  input.spellcheck = false;
  input.addEventListener("click", (e) => e.stopPropagation());
  input.addEventListener("dblclick", (e) => e.stopPropagation());
  input.addEventListener("mousedown", (e) => e.stopPropagation());
  input.addEventListener("input", () => {
    if (d.renaming) d.renaming.bad = false;
    input.classList.remove("pf-bad");
  });
  input.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Enter") {
      e.preventDefault();
      commit(input.value);
    } else if (e.key === "Escape") {
      e.preventDefault();
      d.renaming = null;
      renderProjectsDialog();
    }
  });
  input.addEventListener("blur", () => {
    if (d.renaming && d.renaming.key === key && !d.renaming.busy) commit(input.value);
  });
  return input;
}

function projectsTile(p) {
  const d = projectsDlg;
  const key = pfKey("p", p.path);
  const tile = document.createElement("div");
  tile.className = "project-tile";
  tile.setAttribute("role", "option");
  tile.tabIndex = 0;
  tile.dataset.name = p.name;
  tile.dataset.path = p.path;
  tile.dataset.key = key;
  const sel = d.sel.includes(key);
  tile.classList.toggle("sel", sel);
  tile.setAttribute("aria-selected", String(sel));
  const th = document.createElement("div");
  th.className = "project-tile-thumb";
  if (p.thumb_url) th.append(pfImg(p.thumb_url));
  else th.classList.add("blank");
  let name;
  if (d.renaming && d.renaming.key === key) {
    name = pfRenameField(key, p.name, (v) => commitProjectRename(p.path, v));
  } else {
    name = document.createElement("div");
    name.className = "project-tile-name" + (p.untitled ? " untitled" : "");
    name.textContent = p.name;
  }
  const meta = document.createElement("div");
  meta.className = "project-tile-meta";
  const stage = document.createElement("b");
  stage.textContent = p.stage || "";
  const ago = p.open ? "" : projectsAgo(p.modified);
  meta.append(stage, ...(ago ? [` · ${ago}`] : []));
  const defaultKind = typeof shellKinds === "function" ? (shellKinds()[0]?.id || "") : "";
  const kindTag = p.kind && p.kind !== defaultKind ? (typeof shellKindLabel === "function" ? shellKindLabel(p.kind) : p.kind) : "";
  th.append(...(p.open ? [projectsBadge("project-tile-open", "OPEN")] : []), ...(kindTag ? [projectsBadge("project-tile-kind", kindTag)] : []));
  tile.append(th, name, meta);
  if (projectsSearching() && pfHasFolders()) {
    tile.classList.add("with-loc");
    tile.append(pfLocLink(p.folder, pfShortPath(p.folder), () => pfGo(p.folder, key)));
  }
  if (sel && d.sel.length === 1 && !d.renaming) {
    const more = pfMoreButton("Project menu", (btn) => toggleProjectMenu(btn, p.path));
    more.classList.add("project-tile-more");
    tile.append(more);
  }
  tile.addEventListener("click", (e) => pfPick(key, e));
  tile.addEventListener("keydown", (e) => {
    if (e.target !== tile) return;
    if (e.key === "Enter") {
      e.preventDefault();
      openSelectedProject(p.path);
    } else if (e.key === "F2") {
      e.preventDefault();
      startProjectRename(p.path);
    }
  });
  return tile;
}

function pfMoreButton(title, onClick) {
  const more = document.createElement("button");
  more.type = "button";
  more.className = "small pf-more";
  more.textContent = "···";
  more.title = title;
  more.setAttribute("aria-haspopup", "menu");
  more.addEventListener("click", (e) => {
    e.stopPropagation();
    onClick(more);
  });
  more.addEventListener("dblclick", (e) => e.stopPropagation());
  more.addEventListener("mousedown", (e) => e.stopPropagation());
  return more;
}

function projectsBadge(cls, text) {
  const b = document.createElement("span");
  b.className = cls;
  b.textContent = text;
  return b;
}

function projectsFolderCard(f) {
  const d = projectsDlg;
  const key = pfKey("f", f.path);
  const card = pfEl("div", "pf-card");
  card.setAttribute("role", "option");
  card.tabIndex = 0;
  card.dataset.key = key;
  card.dataset.folder = f.path;
  card.dataset.drop = f.path;
  const sel = d.sel.includes(key);
  card.classList.toggle("sel", sel);
  card.setAttribute("aria-selected", String(sel));
  const open = pfOpenPath();
  const inside = pfInside(f.path).sort((a, b) => (b.path === open) - (a.path === open));
  const pics = inside.filter((p) => p.thumb_url).slice(0, 3);
  const mos = pfEl("span", "pf-mosaic" + (pics.length ? "" : " empty"));
  if (pics.length) {
    pics.forEach((p) => {
      const s = pfEl("span", p.path === open ? "open" : "");
      s.append(pfImg(p.thumb_url));
      mos.append(s);
    });
  } else {
    mos.append(pfIcon());
  }
  const body = pfEl("span", "pf-card-body");
  if (d.renaming && d.renaming.key === key && d.renaming.where === "card") {
    body.append(pfRenameField(key, f.name, (v) => commitFolderRename(f.path, v)));
  } else {
    const name = pfEl("span", "pf-card-name");
    name.append(pfIcon(), pfEl("span", "", f.name));
    body.append(name);
  }
  if (projectsSearching()) {
    body.append(pfLocLink(f.folder, pfShortPath(f.folder), () => pfGo(f.folder, key)));
  } else {
    const sub = pfKids(f.path).length;
    body.append(pfEl("span", "pf-card-meta", inside.length ? pfPlural(inside.length, "project") : sub ? pfPlural(sub, "folder") : "Empty"));
  }
  card.append(mos, body);
  if (sel && d.sel.length === 1 && !d.renaming) card.append(pfMoreButton("Folder menu", (btn) => toggleFolderMenu(btn, f.path)));
  card.addEventListener("click", (e) => pfPick(key, e));
  card.addEventListener("dblclick", () => pfGo(f.path));
  card.addEventListener("keydown", (e) => {
    if (e.target !== card) return;
    if (e.key === "Enter") {
      e.preventDefault();
      pfGo(f.path);
    } else if (e.key === "F2") {
      e.preventDefault();
      startFolderRename(f.path, "card");
    }
  });
  return card;
}

/* ---- picking ------------------------------------------------------------------------------------------ */

// Click picks one item; Ctrl+click adds or takes away a project, Shift+click picks the projects in between.
function pfPick(key, e) {
  const d = projectsDlg;
  if (pfDrag.justEnded) return;
  const projectsOnly = key.startsWith("p:") && d.sel.every((k) => k.startsWith("p:"));
  if ((e.ctrlKey || e.metaKey) && projectsOnly) {
    d.sel = d.sel.includes(key) ? d.sel.filter((k) => k !== key) : [...d.sel, key];
    d.anchor = key;
  } else if (e.shiftKey && projectsOnly && d.sel.length) {
    const keys = projectsShown().map((p) => pfKey("p", p.path));
    const a = keys.indexOf(d.anchor || d.sel[0]);
    const b = keys.indexOf(key);
    d.sel = a >= 0 && b >= 0 ? keys.slice(Math.min(a, b), Math.max(a, b) + 1) : [key];
  } else {
    if (e && e.detail >= 2 && key.startsWith("p:")) {
      openSelectedProject(pfSplit(key).path);
      return;
    }
    if (d.sel.length === 1 && d.sel[0] === key && $("project-menu").hidden) return;
    d.sel = [key];
    d.anchor = key;
  }
  closeProjectMenu();
  renderProjectsGrid();
  renderProjectsFoot();
  document.querySelector(`#projects-grid [data-key="${CSS.escape(key)}"]`)?.focus();
}

// Show a folder (and pick `selKey` in it).
function pfGo(path, selKey = null) {
  const d = projectsDlg;
  d.cur = path;
  d.sel = selKey ? [selKey] : [];
  d.anchor = selKey;
  d.q = "";
  d.renaming = null;
  if ($("projects-search")) $("projects-search").value = "";
  closeProjectMenu();
  pfExpandTo(path);
  renderProjectsDialog();
  if (selKey) document.querySelector(`#projects-grid [data-key="${CSS.escape(selKey)}"]`)?.focus();
}

/* ---- the folder list ---------------------------------------------------------------------------------- */

function renderProjectsTree() {
  const d = projectsDlg;
  const tree = $("projects-tree");
  const show = pfHasFolders() && d.view === "grid";
  tree.hidden = !show;
  if (!show) {
    tree.replaceChildren();
    return;
  }
  const q = projectsSearching();
  const openRow = pfProject(pfOpenPath());
  const openF = openRow ? openRow.folder : null;
  const rows = [];
  const walk = (path, depth) => {
    const kids = pfKids(path);
    const expanded = path === "" || d.exp.has(path);
    const inside = pfInside(path);
    const hits = q ? inside.filter((p) => projectsMatch(p.name)).length + d.folders.filter((g) => g.path !== path && pfUnder(path, g.path) && projectsMatch(g.name)).length : 0;
    const here = !q && d.cur === path;
    const row = pfEl("div", "pf-row" + (path ? "" : " root") + (here ? " sel" : "") + (q && !hits ? " dim" : ""));
    row.setAttribute("role", "treeitem");
    row.setAttribute("aria-level", String(depth + 1));
    row.setAttribute("aria-selected", String(here));
    if (kids.length) row.setAttribute("aria-expanded", String(expanded));
    row.dataset.folder = path;
    row.dataset.drop = path;
    row.style.paddingLeft = `${2 + depth * 14}px`;
    const tri = pfEl("span", "pf-tri" + (path && kids.length ? " on" : ""), kids.length ? (expanded ? "▼" : "▶") : "");
    if (path && kids.length) {
      tri.addEventListener("click", (e) => {
        e.stopPropagation();
        if (d.exp.has(path)) d.exp.delete(path);
        else d.exp.add(path);
        renderProjectsTree();
      });
    }
    const key = pfKey("f", path);
    const name = d.renaming && d.renaming.key === key && d.renaming.where === "tree" ? pfRenameField(key, pfName(path), (v) => commitFolderRename(path, v)) : pfEl("span", "pf-name", pfName(path));
    row.append(tri, pfIcon(), name);
    if (openF !== null && (openF === path || (!expanded && path && pfUnder(path, openF)))) row.append(pfMini(openRow));
    if (here && path && !d.renaming) row.append(pfMoreButton("Folder menu", (btn) => toggleFolderMenu(btn, path)));
    else row.append(pfEl("span", "pf-count" + (q && hits ? " hit" : ""), q ? String(hits || "") : String(inside.length || "")));
    row.addEventListener("click", () => {
      if (pfDrag.justEnded) return;
      if (q || d.cur !== path) pfGo(path);
    });
    rows.push(row);
    if (expanded) kids.forEach((g) => walk(g.path, depth + 1));
  };
  walk("", 0);
  tree.replaceChildren(...rows);
  const ren = tree.querySelector(".project-tile-rename");
  if (ren && document.activeElement !== ren) {
    ren.focus();
    ren.select();
  }
}

/* ---- the grid, header and footer ---------------------------------------------------------------------- */

function renderProjectsGrid() {
  const d = projectsDlg;
  const grid = $("projects-grid");
  if (!d.loaded) {
    grid.replaceChildren(pfEl("div", "projects-none", d.loadError || "Loading…"));
    return;
  }
  const searching = projectsSearching();
  const folders = pfFoldersShown();
  const rows = projectsShown();
  const parts = [];
  if (folders.length) {
    const fg = pfEl("div", "projects-fgrid");
    fg.append(...folders.map(projectsFolderCard));
    parts.push(fg);
  }
  const kinds = typeof shellKinds === "function" ? shellKinds() : [];
  const news = searching ? [] : kinds
    .filter((k) => d.filter === "all" || d.filter === k.id)
    .map((k) => projectsNewTile(k.id, k.new_label || `New ${k.label || k.id}`));
  const extra = [];
  if (searching && !rows.length && !folders.length) {
    extra.push(pfEl("div", "projects-none", `Nothing called "${d.q.trim()}"`));
  } else if (!searching && !kinds.length && !rows.length && !folders.length) {
    extra.push(pfEl("div", "projects-none", "Turn on a workflow in Plugins to start a project."));
  } else if (!searching && d.cur && !projectsHere().length && !folders.length) {
    extra.push(pfEl("div", "projects-drag-here", "Drag projects here"));
  }
  const pg = pfEl("div", "projects-pgrid");
  pg.append(...news, ...rows.map(projectsTile), ...extra);
  parts.push(pg);
  grid.replaceChildren(...parts);
  const ren = grid.querySelector(".project-tile-rename");
  if (ren && document.activeElement !== ren) {
    ren.focus();
    ren.select();
  }
}

function renderProjectsHead() {
  const here = projectsHere();
  const counts = { all: here.length };
  for (const p of here) {
    if (p.kind) counts[p.kind] = (counts[p.kind] || 0) + 1;
  }
  document.querySelectorAll("#projects-filter [data-filter]").forEach((b) => {
    const on = b.dataset.filter === projectsDlg.filter;
    b.classList.toggle("active", on);
    b.setAttribute("aria-pressed", String(on));
    const cnt = b.querySelector(".projects-count");
    if (cnt) cnt.textContent = projectsDlg.loaded ? String(counts[b.dataset.filter] || 0) : "";
  });
  document.querySelectorAll("#projects-sort [data-sort]").forEach((b) => {
    const on = b.dataset.sort === projectsDlg.sort;
    b.classList.toggle("active", on);
    b.setAttribute("aria-pressed", String(on));
  });
}

function pfFootLoc(folder) {
  const loc = $("projects-foot-loc");
  loc.hidden = !pfHasFolders();
  loc.dataset.loc = folder;
  loc.title = pfPathText(folder);
  loc.querySelector("span").textContent = pfPathText(folder);
}

// The picked item's name, what it is, its folder (click to go there) and Open; Move to… and Delete for several.
function renderProjectsFoot() {
  const d = projectsDlg;
  const name = $("projects-foot-name");
  const meta = $("projects-foot-meta");
  const open = $("btn-projects-open");
  ["projects-foot-loc", "btn-projects-copy-path", "btn-projects-move", "btn-projects-delete"].forEach((id) => {
    if ($(id)) $(id).hidden = true;
  });
  name.textContent = "";
  meta.textContent = "";
  open.hidden = true;
  open.classList.remove("primary");
  if (d.view !== "grid") return;
  if (d.sel.length > 1) {
    name.textContent = pfPlural(d.sel.length, "project");
    $("btn-projects-move").hidden = false;
    $("btn-projects-delete").hidden = false;
    $("btn-projects-delete").disabled = !!uiState.busy && d.sel.includes(pfKey("p", pfOpenPath()));
    return;
  }
  if (!d.sel.length) return;
  const { t, path } = pfSplit(d.sel[0]);
  if (t === "f") {
    const f = pfFolder(path);
    if (!f) return;
    const n = pfInside(path).length;
    const sub = pfKids(path).length;
    name.textContent = f.name;
    meta.textContent = [n ? pfPlural(n, "project") : "", sub ? pfPlural(sub, "folder") : ""].filter(Boolean).join(" · ") || "Empty";
    pfFootLoc(f.folder);
    if ($("btn-projects-copy-path")) {
      $("btn-projects-copy-path").hidden = false;
      $("btn-projects-copy-path").title = pfFullPath(f.path);
    }
    open.hidden = false;
    open.disabled = false;
    open.classList.add("primary");
    open.title = "";
    return;
  }
  const p = pfProject(path);
  if (!p) return;
  name.textContent = p.name;
  const kLabel = p.kind ? (typeof shellKindLabel === "function" ? shellKindLabel(p.kind) : p.kind) : "Project";
  meta.textContent = p.stage ? `${kLabel} · ${p.stage}` : kLabel;
  pfFootLoc(p.folder);
  if ($("btn-projects-copy-path")) {
    $("btn-projects-copy-path").hidden = !p.exists;
    $("btn-projects-copy-path").title = pfFullPath(p.path);
  }
  open.hidden = false;
  open.disabled = p.open || !!uiState.busy;
  open.classList.toggle("primary", !p.open);
  open.title = p.open ? "Already open" : "";
}

function renderProjectsDialog() {
  const versions = projectsDlg.view === "versions";
  $("projects-body").hidden = versions;
  $("projects-versions").hidden = !versions;
  $("btn-projects-back").hidden = !versions;
  $("projects-grid-tools").hidden = versions;
  $("projects-head-spacer").hidden = !versions;
  $("btn-projects-keep").hidden = !(versions && projectsDlg.versions && projectsDlg.versions.open);
  if (versions) {
    renderProjectsFoot();
    renderProjectVersions();
    renderProjectsTree();
    return;
  }
  $("projects-modal-title").textContent = "Projects";
  renderProjectsHead();
  renderProjectsTree();
  renderProjectsGrid();
  renderProjectsFoot();
}

/* ---- menus: ··· on a tile, card or folder row, and the header's name chip ------------------------------- */

const projectMenu = { path: null, anchor: null };

// The menu's project (by path): a row of the list, or the open project from the header (not listed until
// written).
function projectMenuTarget(path) {
  const row = pfProject(path);
  if (row) return row;
  const p = uiState.project || {};
  return { name: p.name, path: p.path, folder: p.folder || "", open: true, exists: !!p.exists };
}

function closeProjectMenu() {
  const menu = $("project-menu");
  if (!menu || menu.hidden) return;
  menu.hidden = true;
  projectMenu.anchor?.classList.remove("is-open");
  projectMenu.anchor?.setAttribute("aria-expanded", "false");
  projectMenu.path = projectMenu.anchor = null;
}

function pfMenuItem(label, act, run, { danger = false, disabled = false } = {}) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "small" + (danger ? " danger" : "");
  b.setAttribute("role", "menuitem");
  b.dataset.act = act;
  b.textContent = label;
  b.disabled = disabled;
  b.addEventListener("click", (e) => {
    e.stopPropagation();
    const anchor = projectMenu.anchor;
    closeProjectMenu();
    run(anchor);
  });
  return b;
}

function pfMenuSep() {
  return pfEl("span", "project-menu-sep");
}

function showProjectMenu(anchor, key, items) {
  const menu = $("project-menu");
  if (!menu.hidden && projectMenu.anchor === anchor) {
    closeProjectMenu();
    return;
  }
  closeProjectMenu();
  closeProjectsMore();
  closeFolderPicker();
  menu.replaceChildren(...items);
  menu.hidden = false;
  projectMenu.path = key;
  projectMenu.anchor = anchor;
  anchor.classList.add("is-open");
  anchor.setAttribute("aria-expanded", "true");
  placeMenu(menu, anchor);
  menu.querySelector("button[role=menuitem]:not(:disabled)")?.focus();
}

function pfFullPath(relPath) {
  const root = String(projectsDlg.root || "").replace(/[\\/]+$/, "");
  const rel = String(relPath || "").replace(/^[\\/]+/, "");
  if (!root) return rel;
  if (!rel) return root;
  const sep = root.includes("\\") ? "\\" : "/";
  return `${root}${sep}${rel.split("/").join(sep)}`;
}

async function copyProjectPath(relPath) {
  const full = pfFullPath(relPath);
  if (!full) return false;
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(full);
    } else {
      const ta = document.createElement("textarea");
      ta.value = full;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    toast("Copied path");
    return true;
  } catch (_) {
    toast("Could not copy path.", true);
    return false;
  }
}

function toggleProjectMenu(anchor, path) {
  const p = projectMenuTarget(path);
  const written = p.exists !== false;
  const busyOpen = !!uiState.busy && !!p.open;
  const fromChip = anchor.id === "project-chip";
  const items = [];
  if (fromChip && (p.folder || pfHasFolders())) {
    const loc = pfEl("button", "pf-link pf-menu-loc");
    loc.type = "button";
    loc.title = "Show in Projects";
    loc.append(pfIcon(), pfEl("span", "", pfPathText(p.folder || "")));
    loc.addEventListener("click", (e) => {
      e.stopPropagation();
      closeProjectMenu();
      openProjectsModal(written ? p.path : null, p.folder || "");
    });
    items.push(loc);
  }
  if (fromChip) {
    items.push(
      ...(p.open
        ? [pfMenuItem("Keep a Version…", "keep", () => keepVersionFromDialog(), { disabled: !written || busyOpen }), pfMenuSep()]
        : [pfMenuItem("Open", "open", () => openSelectedProject(p.path), { disabled: !!uiState.busy })]),
      pfMenuItem("Rename", "rename", () => startProjectRename(p.path), { disabled: busyOpen }),
      pfMenuItem("Move to…", "move", (a) => openFolderPicker({ mode: "move", keys: [pfKey("p", p.path)], anchor: a }), { disabled: !written || busyOpen }),
      pfMenuItem("Duplicate", "duplicate", () => duplicateProject(p.path), { disabled: !written }),
      pfMenuItem("Versions…", "versions", async () => {
        if (!projectsModalOpen()) await openProjectsModal(p.path);
        showProjectVersions(p.path);
      }, { disabled: !written }),
      pfMenuItem("Show in Folder", "show", () => openAppFolder("project", null, p.path), { disabled: !written }),
      pfMenuItem("Export as .zip…", "export", () => exportProject(p.path), { disabled: !written }),
      pfMenuSep(),
      pfMenuItem("Delete", "delete", () => deleteProject(p.path, p.name, !!p.open), { danger: true, disabled: !written || busyOpen })
    );
  } else {
    // Decluttered tile ··· menu: essential project actions + Copy Path.
    items.push(
      ...(p.open
        ? [pfMenuItem("Keep a Version…", "keep", () => keepVersionFromDialog(), { disabled: !written || busyOpen })]
        : [pfMenuItem("Open", "open", () => openSelectedProject(p.path), { disabled: !!uiState.busy })]),
      pfMenuItem("Rename", "rename", () => startProjectRename(p.path), { disabled: busyOpen }),
      pfMenuItem("Move to…", "move", (a) => openFolderPicker({ mode: "move", keys: [pfKey("p", p.path)], anchor: a }), { disabled: !written || busyOpen }),
      pfMenuItem("Duplicate", "duplicate", () => duplicateProject(p.path), { disabled: !written }),
      pfMenuItem("Versions…", "versions", async () => {
        if (!projectsModalOpen()) await openProjectsModal(p.path);
        showProjectVersions(p.path);
      }, { disabled: !written }),
      pfMenuItem("Copy Path", "copy-path", () => copyProjectPath(p.path), { disabled: !written }),
      pfMenuSep(),
      pfMenuItem("Delete", "delete", () => deleteProject(p.path, p.name, !!p.open), { danger: true, disabled: !written || busyOpen })
    );
  }
  showProjectMenu(anchor, pfKey("p", p.path), items);
}

function toggleFolderMenu(anchor, path) {
  const holdsOpen = !!uiState.busy && pfUnder(path, pfOpenFolder()) && !!pfOpenPath();
  const items = [];
  if (projectsDlg.cur !== path) items.push(pfMenuItem("Open", "open", () => pfGo(path)));
  items.push(
    pfMenuItem("Rename", "rename", () => startFolderRename(path, anchor.closest(".pf-row") ? "tree" : "card"), { disabled: holdsOpen }),
    pfMenuItem("Move to…", "move", (a) => openFolderPicker({ mode: "move", keys: [pfKey("f", path)], anchor: a }), { disabled: holdsOpen }),
    pfMenuItem("Show in Folder", "show", () => openAppFolder("project-folder", null, path)),
    pfMenuSep(),
    pfMenuItem("Delete", "delete", () => deleteFolder(path), { danger: true, disabled: holdsOpen })
  );
  showProjectMenu(anchor, pfKey("f", path), items);
}

// Under its button (above it when there's no room below), inside the window.
function placeMenu(menu, anchor) {
  const r = anchor.getBoundingClientRect();
  const w = menu.offsetWidth;
  const h = menu.offsetHeight;
  menu.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - w - 8))}px`;
  menu.style.top = `${r.bottom + 6 + h > window.innerHeight - 8 ? Math.max(8, r.top - h - 6) : r.bottom + 6}px`;
}

async function pfPost(path, body) {
  try {
    return await api(path, { method: "POST", body: JSON.stringify(body) });
  } catch (err) {
    toast(err.message, true);
    return null;
  }
}

async function openSelectedProject(path) {
  const p = pfProject(path);
  if (!p || uiState.busy) return;
  if (p.open) {
    closeProjectsModal();
    return;
  }
  if (!(await confirmLeaveProject(`Opening ${p.name}`))) return;
  closeProjectsModal();
  await openProjectByPath(p.path);
}

/* ---- rename, duplicate, delete, export ----------------------------------------------------------- */

// In the dialog the tile's name becomes a field (Enter or Esc ends it); from the header, a small question.
async function startProjectRename(path) {
  const d = projectsDlg;
  if (projectsModalOpen() && d.view === "grid" && pfProject(path)) {
    if (!projectsShown().some((p) => p.path === path)) pfGo(pfParent(path));
    d.sel = [pfKey("p", path)];
    d.renaming = { key: pfKey("p", path) };
    renderProjectsGrid();
    renderProjectsFoot();
    return;
  }
  const pick = await askChoice({
    title: "Rename project",
    choices: [CHOICE_CANCEL, { id: "rename", label: "Rename", primary: true }],
    input: { value: projectMenuTarget(path).name || "", placeholder: "Project name" },
  });
  if (!pick || pick.id !== "rename") return;
  await commitProjectRename(path, pick.value);
}

async function commitProjectRename(path, value) {
  projectsDlg.renaming = null;
  const wanted = String(value || "").trim();
  if (!wanted || wanted === pfName(path)) {
    if (projectsModalOpen()) renderProjectsDialog();
    return;
  }
  const wasOpen = path === pfOpenPath();
  try {
    const out = await api("/projects/rename", { method: "POST", body: JSON.stringify({ path, name: wanted }) });
    const newPath = out.new_path || out.path || path;
    const newName = out.name || pfName(newPath);
    toast(out.taken ? `Renamed to ${newName}: the name was taken` : `Renamed to ${newName}`);
    pfRemap(path, newPath);
    if (wasOpen || out.open) {
      const st = await api("/state");
      if (typeof applySessionSnapshot === "function") await applySessionSnapshot(st);
    }
    projectsDlg.sel = [pfKey("p", newPath)];
  } catch (err) {
    toast(err.message, true);
  }
  if (projectsModalOpen()) await refreshProjectsDialog();
}

// The copy is picked with its name ready to change, as in a file manager.
async function duplicateProject(path) {
  if (uiState.busy) return;
  setBusy(true, "Duplicating project…", "project_open");
  let out;
  try {
    out = await api("/projects/duplicate", { method: "POST", body: JSON.stringify({ path }) });
  } catch (err) {
    toast(err.message, true);
    return;
  } finally {
    setBusy(false);
  }
  if (!projectsModalOpen()) await openProjectsModal(out.path);
  projectsDlg.filter = "all";
  pfGo(pfParent(out.path), pfKey("p", out.path));
  await refreshProjectsDialog();
  startProjectRename(out.path);
}

// Delete at once, with Undo in the toast. Deleting the open project opens the newest other one.
async function deleteProject(path, name, isOpen) {
  if (uiState.busy) return;
  if (isOpen && !(await confirmLeaveProject(`Deleting ${name}`))) return;
  setBusy(true, `Deleting ${name || pfName(path)}…`, "project_open");
  let out;
  let opened = null;
  try {
    out = await api("/projects/delete", { method: "POST", body: JSON.stringify({ path }) });
    if (out.state) {
      await showOpenedProject(out.state);
      opened = out.state.project ? (out.state.project.name || out.state.project.title) : null;
    } else if (isOpen) {
      const st = await api("/state");
      await showOpenedProject(st);
      opened = st && st.project ? (st.project.name || st.project.title) : null;
    }
  } catch (err) {
    toast(err.message, true);
    return;
  } finally {
    setBusy(false);
  }
  const deletedName = out.name || name || pfName(out.path || path);
  toast(opened ? `Deleted ${deletedName}. Opened ${opened}` : `Deleted ${deletedName}`, false, {
    duration: 8000,
    action: { label: "Undo", onClick: () => undeleteProject(out.token, isOpen) },
  });
  if (projectsModalOpen()) {
    projectsDlg.sel = [];
    await refreshProjectsDialog();
  }
}

async function undeleteProject(token, reopen) {
  try {
    const out = await api("/projects/undelete", { method: "POST", body: JSON.stringify({ token }) });
    const restoredName = out.name || pfName(out.path);
    if (reopen && (await confirmLeaveProject(`Opening ${restoredName}`))) await openProjectByPath(out.path);
    else toast(`${restoredName} is back`);
    projectsDlg.cur = pfParent(out.path);
    projectsDlg.sel = [pfKey("p", out.path)];
    if (projectsModalOpen()) await refreshProjectsDialog();
  } catch (err) {
    toast(err.message, true);
  }
}

// The footer's Delete with several projects picked: all at once, one Undo.
async function deleteSelectedProjects() {
  if (uiState.busy) return;
  const d = projectsDlg;
  const paths = d.sel.filter((k) => k.startsWith("p:")).map((k) => pfSplit(k).path);
  if (!paths.length) return;
  const openPath = pfOpenPath();
  const withOpen = paths.includes(openPath);
  if (withOpen && !(await confirmLeaveProject(`Deleting ${pfPlural(paths.length, "project")}`))) return;
  setBusy(true, "Deleting projects…", "project_open");
  const tokens = [];
  let opened = null;
  try {
    for (const path of paths) {
      const out = await api("/projects/delete", { method: "POST", body: JSON.stringify({ path }) });
      tokens.push({ token: out.token, open: path === openPath });
      if (out.state) {
        await showOpenedProject(out.state);
        opened = out.state.project ? (out.state.project.name || out.state.project.title) : null;
      }
    }
    if (withOpen && !opened) {
      const st = await api("/state");
      await showOpenedProject(st);
      opened = st && st.project ? (st.project.name || st.project.title) : null;
    }
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
  if (tokens.length) {
    toast(`Deleted ${pfPlural(tokens.length, "project")}${opened ? `. Opened ${opened}` : ""}`, false, {
      duration: 8000,
      action: {
        label: "Undo",
        onClick: async () => {
          let reopen = null;
          for (const t of tokens) {
            try {
              const out = await api("/projects/undelete", { method: "POST", body: JSON.stringify({ token: t.token }) });
              if (t.open) reopen = out.path;
            } catch (err) {
              toast(err.message, true);
            }
          }
          if (reopen && (await confirmLeaveProject("Opening it again"))) await openProjectByPath(reopen);
          if (projectsModalOpen()) await refreshProjectsDialog();
        },
      },
    });
  }
  d.sel = [];
  if (projectsModalOpen()) await refreshProjectsDialog();
}

async function exportProject(path) {
  if (uiState.busy) return;
  setBusy(true, "Exporting project…", "project_open");
  try {
    const out = await api("/projects/export/pick", { method: "POST", body: JSON.stringify({ project: path }) });
    if (!out.cancelled) {
      const name = String(out.path).split(/[\\/]/).pop();
      toast(`Saved ${name}`);
      window.PolyspriteTheme.showBoxed({ name });
    }
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

/* ---- folders: new, rename, move, delete ------------------------------------------------------------ */

// + New Folder: a folder in the folder shown, its name ready to type.
async function newFolderHere() {
  const d = projectsDlg;
  if (projectsSearching()) {
    d.q = "";
    $("projects-search").value = "";
  }
  const out = await pfPost("/folders/create", { name: "New folder", parent: d.cur });
  if (!out) return;
  pfExpandTo(d.cur);
  d.sel = [pfKey("f", out.path)];
  d.renaming = { key: pfKey("f", out.path), where: "card" };
  await refreshProjectsDialog();
}

function startFolderRename(path, where) {
  const d = projectsDlg;
  if (where === "card" && !pfFoldersShown().some((f) => f.path === path)) where = "tree";
  if (where === "card") d.sel = [pfKey("f", path)];
  else pfExpandTo(pfParent(path));
  d.renaming = { key: pfKey("f", path), where };
  renderProjectsTree();
  renderProjectsGrid();
  renderProjectsFoot();
}

// Renaming a folder says nothing unless the name was taken. A refusal (too deep) keeps the field open.
async function commitFolderRename(path, value) {
  const d = projectsDlg;
  const ren = d.renaming;
  const wanted = String(value || "").trim();
  if (!wanted || wanted === pfName(path)) {
    d.renaming = null;
    renderProjectsDialog();
    return;
  }
  const holdsOpen = !!pfOpenPath() && pfUnder(path, pfOpenFolder());
  if (ren) ren.busy = true;
  try {
    const out = await api("/folders/rename", { method: "POST", body: JSON.stringify({ path, name: wanted }) });
    d.renaming = null;
    const newPath = out.new_path || out.path || path;
    const newName = out.name || pfName(newPath);
    if (out.taken) toast(`Renamed to ${newName}: the name was taken`);
    pfRemap(path, newPath);
    if (out.state_changed || holdsOpen) {
      const st = await api("/state");
      if (typeof applySessionSnapshot === "function") await applySessionSnapshot(st);
    }
  } catch (err) {
    toast(err.message, true);
    d.renaming = ren ? { key: ren.key, where: ren.where, value: wanted, bad: true } : null;
  }
  await refreshProjectsDialog();
}

// Move projects or a folder into the folder `to`, with Undo in the toast.
async function moveItems(keys, to) {
  const moving = keys.filter((k) => pfParent(pfSplit(k).path) !== to);
  if (!moving.length) return;
  const done = [];
  let renamed = null;
  let stateChanged = false;
  const openPath = pfOpenPath();
  for (const k of moving) {
    const { t, path } = pfSplit(k);
    try {
      const out = t === "p"
        ? await api("/projects/move", { method: "POST", body: JSON.stringify({ path, dest: to }) })
        : await api("/folders/move", { method: "POST", body: JSON.stringify({ path, dest: to }) });
      const newPath = out.new_path || out.path || path;
      done.push({ t, from: pfParent(path), path: newPath, name: pfName(path) });
      if (out.taken && !renamed) renamed = out.name;
      if (out.state_changed || (openPath && (t === "p" ? path === openPath : pfUnder(path, pfOpenFolder())))) {
        stateChanged = true;
      }
      pfRemap(path, newPath);
    } catch (err) {
      toast(err.message, true);
      break;
    }
  }
  if (stateChanged) {
    const st = await api("/state");
    if (typeof applySessionSnapshot === "function") await applySessionSnapshot(st);
  }
  if (done.length) {
    const what = done.length === 1 ? done[0].name : pfPlural(done.length, "project");
    toast(renamed ? `Moved to ${pfName(to)} as ${renamed}: the name was taken` : `Moved ${what} to ${pfName(to)}`, false, {
      duration: 8000,
      action: { label: "Undo", onClick: () => undoMoves(done) },
    });
  }
  if (projectsModalOpen()) await refreshProjectsDialog();
}

async function undoMoves(done) {
  let stateChanged = false;
  const openPath = pfOpenPath();
  for (const m of done.slice().reverse()) {
    try {
      const out = m.t === "p"
        ? await api("/projects/move", { method: "POST", body: JSON.stringify({ path: m.path, dest: m.from }) })
        : await api("/folders/move", { method: "POST", body: JSON.stringify({ path: m.path, dest: m.from }) });
      const newPath = out.new_path || out.path || m.path;
      if (out.state_changed || (openPath && (m.t === "p" ? m.path === openPath : pfUnder(m.path, pfOpenFolder())))) {
        stateChanged = true;
      }
      pfRemap(m.path, newPath);
    } catch (err) {
      toast(err.message, true);
      break;
    }
  }
  if (stateChanged) {
    const st = await api("/state");
    if (typeof applySessionSnapshot === "function") await applySessionSnapshot(st);
  }
  if (projectsModalOpen()) await refreshProjectsDialog();
}

// Delete a folder and everything in it, with Undo. The open project inside it: the newest one outside opens.
async function deleteFolder(path) {
  const d = projectsDlg;
  const name = pfName(path);
  const openPath = pfOpenPath();
  const holdsOpen = !!openPath && pfUnder(path, pfOpenFolder());
  if (holdsOpen && !(await confirmLeaveProject(`Deleting ${name}`))) return;
  if (holdsOpen) setBusy(true, `Deleting ${name}…`, "project_open");
  let out;
  let opened = null;
  try {
    out = await api("/folders/delete", { method: "POST", body: JSON.stringify({ path }) });
    if (out.state) {
      await showOpenedProject(out.state);
      opened = out.state.project ? (out.state.project.name || out.state.project.title) : null;
    } else if (holdsOpen) {
      const st = await api("/state");
      await showOpenedProject(st);
      opened = st && st.project ? (st.project.name || st.project.title) : null;
    }
  } catch (err) {
    toast(err.message, true);
    return;
  } finally {
    if (holdsOpen) setBusy(false);
  }
  const projCount = out.projects ?? out.projects_count ?? 0;
  const what = projCount ? `${name} and ${pfPlural(projCount, "project")}` : name;
  const openRest = holdsOpen && uiState.project && uiState.project.path !== openPath ? openPath.slice(path.length + 1) : null;
  toast(opened ? `Deleted ${what}. Opened ${opened}` : `Deleted ${what}`, false, {
    duration: 8000,
    action: { label: "Undo", onClick: () => undeleteFolder(out.token, openRest) },
  });
  if (pfUnder(path, d.cur)) d.cur = pfParent(path);
  d.sel = [];
  if (projectsModalOpen()) await refreshProjectsDialog();
}

async function undeleteFolder(token, openRest) {
  try {
    const out = await api("/projects/undelete", { method: "POST", body: JSON.stringify({ token }) });
    const restoredName = out.name || pfName(out.path);
    if (openRest && (await confirmLeaveProject(`Opening ${pfName(openRest)}`))) await openProjectByPath(`${out.path}/${openRest}`);
    else toast(`${restoredName} is back`);
    projectsDlg.cur = pfParent(out.path);
    projectsDlg.sel = [pfKey("f", out.path)];
    if (projectsModalOpen()) await refreshProjectsDialog();
  } catch (err) {
    toast(err.message, true);
  }
}

/* ---- the folder picker: Move to… and New ▾'s folder ---------------------------------------------------- */
// The same tree as the folder list: only the path to the current folder is open at first; the arrow opens or
// closes a folder, a click picks it, double-click or Enter chooses. ← → close and open, ↑ ↓ move. A folder
// being moved, the folders inside it and the folder things already are in can't be picked.

const folderPicker = { mode: null, keys: [], anchor: null, pick: undefined, exp: new Set(), here: undefined, naming: null };

function folderPickerOpen() {
  return !!$("folder-picker") && !$("folder-picker").hidden;
}

function closeFolderPicker() {
  const el = $("folder-picker");
  if (!el || el.hidden) return;
  el.hidden = true;
  folderPicker.mode = null;
  folderPicker.naming = null;
}

function openFolderPicker({ mode, keys = [], anchor }) {
  closeProjectMenu();
  closeProjectsMore();
  const fp = folderPicker;
  const parents = new Set(keys.map((k) => pfParent(pfSplit(k).path)));
  fp.mode = mode;
  fp.keys = keys;
  fp.anchor = anchor;
  fp.here = mode === "move" && parents.size === 1 ? [...parents][0] : undefined;
  const at = mode === "new" ? newMenu.folder : fp.here || "";
  fp.exp = new Set();
  for (let p = pfParent(at); p; p = pfParent(p)) fp.exp.add(p);
  fp.pick = mode === "new" ? at : undefined;
  fp.naming = null;
  const one = keys.length === 1 ? pfSplit(keys[0]) : null;
  $("folder-picker-title").textContent = mode === "new"
    ? "New project in"
    : `Move ${one ? (one.t === "p" ? projectMenuTarget(one.path).name : pfName(one.path)) : pfPlural(keys.length, "project")} to`;
  $("btn-folder-picker-go").textContent = mode === "new" ? "Choose" : "Move";
  $("folder-picker").hidden = false;
  renderFolderPicker(true);
  placeMenu($("folder-picker"), anchor);
  $("folder-picker-list").focus();
}

function pfPickerOff(path) {
  const fp = folderPicker;
  return path === fp.here || fp.keys.some((k) => k.startsWith("f:") && pfUnder(pfSplit(k).path, path));
}

function pfPickerRows() {
  const fp = folderPicker;
  const out = [];
  const walk = (path, depth) => {
    const kids = pfKids(path);
    const open = path === "" || fp.exp.has(path);
    out.push({ path, depth, open, hasKids: kids.length > 0, off: pfPickerOff(path) });
    if (open) kids.forEach((g) => walk(g.path, depth + 1));
  };
  walk("", 0);
  return out;
}

function renderFolderPicker(scroll = false) {
  const fp = folderPicker;
  const list = $("folder-picker-list");
  const top = list.scrollTop;
  const one = fp.keys.length === 1 ? pfSplit(fp.keys[0]) : null;
  const els = [];
  for (const r of pfPickerRows()) {
    const row = pfEl("div", "pf-row" + (fp.pick === r.path ? " sel" : "") + (r.off ? " off" : ""));
    row.setAttribute("role", "treeitem");
    row.setAttribute("aria-disabled", String(r.off));
    row.setAttribute("aria-selected", String(fp.pick === r.path));
    if (r.hasKids) row.setAttribute("aria-expanded", String(r.open));
    row.dataset.folder = r.path;
    row.style.paddingLeft = `${2 + r.depth * 14}px`;
    const tri = pfEl("span", "pf-tri" + (r.path && r.hasKids ? " on" : ""), r.hasKids ? (r.open ? "▼" : "▶") : "");
    if (r.path && r.hasKids) {
      tri.addEventListener("click", (e) => {
        e.stopPropagation();
        if (fp.exp.has(r.path)) {
          fp.exp.delete(r.path);
          if (fp.pick && fp.pick !== r.path && pfUnder(r.path, fp.pick)) fp.pick = undefined;
        } else {
          fp.exp.add(r.path);
        }
        renderFolderPicker();
      });
    }
    row.append(tri, pfIcon(), pfEl("span", "pf-name", pfName(r.path)));
    if (r.path === fp.here && one && one.t === "p" && pfProject(one.path)) row.append(pfMini(pfProject(one.path)));
    row.addEventListener("click", (e) => {
      e.stopPropagation();
      if (r.off) return;
      fp.pick = r.path;
      renderFolderPicker();
    });
    row.addEventListener("dblclick", (e) => {
      e.stopPropagation();
      if (!r.off && !e.target.classList.contains("pf-tri")) chooseFolderPicker(r.path);
    });
    els.push(row);
    if (fp.naming && fp.naming.parent === r.path) els.push(pfPickerNameRow(r.depth + 1));
  }
  list.replaceChildren(...els);
  list.scrollTop = top;
  const go = $("btn-folder-picker-go");
  go.disabled = fp.pick === undefined || pfPickerOff(fp.pick);
  const input = list.querySelector("input");
  if (input && document.activeElement !== input) {
    input.focus();
    input.select();
  }
  if (scroll) {
    const row = list.querySelector(".pf-row.sel") || [...list.querySelectorAll(".pf-row")].find((r) => r.dataset.folder === fp.here);
    if (row) list.scrollTop = Math.max(0, row.offsetTop - list.clientHeight / 2 + 14);
  }
}

// + New Folder in the picker: a name field under the picked folder; Enter makes it and picks it.
function pfPickerNameRow(depth) {
  const fp = folderPicker;
  const row = pfEl("div", "pf-row");
  row.style.paddingLeft = `${2 + depth * 14}px`;
  const input = document.createElement("input");
  input.type = "text";
  input.className = fp.naming.bad ? "pf-bad" : "";
  input.value = fp.naming.value;
  input.spellcheck = false;
  input.setAttribute("aria-label", "Folder name");
  input.addEventListener("click", (e) => e.stopPropagation());
  input.addEventListener("input", () => {
    fp.naming.value = input.value;
    fp.naming.bad = false;
    input.classList.remove("pf-bad");
  });
  input.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Enter") {
      e.preventDefault();
      commitPickerFolder();
    } else if (e.key === "Escape") {
      e.preventDefault();
      fp.naming = null;
      renderFolderPicker();
      $("folder-picker-list").focus();
    }
  });
  row.append(pfEl("span", "pf-tri"), pfIcon(), input);
  return row;
}

function startPickerFolder() {
  const fp = folderPicker;
  const parent = fp.pick !== undefined && !pfPickerOff(fp.pick) ? fp.pick : fp.mode === "move" || !projectsModalOpen() ? "" : projectsDlg.cur;
  fp.naming = { parent, value: "New folder", bad: false };
  if (parent) fp.exp.add(parent);
  renderFolderPicker();
}

async function commitPickerFolder() {
  const fp = folderPicker;
  const n = fp.naming;
  if (!n || n.busy) return;
  n.busy = true;
  try {
    const out = await api("/folders/create", { method: "POST", body: JSON.stringify({ name: n.value.trim() || "New folder", parent: n.parent }) });
    fp.naming = null;
    await pfLoad();
    fp.pick = out.path;
    if (projectsModalOpen()) renderProjectsDialog();
  } catch (err) {
    n.busy = false;
    n.bad = true;
    toast(err.message, true);
  }
  if (folderPickerOpen()) renderFolderPicker();
}

function chooseFolderPicker(path) {
  const fp = folderPicker;
  if (path === undefined || pfPickerOff(path)) return;
  const { mode, keys } = fp;
  closeFolderPicker();
  if (mode === "new") {
    newMenu.folder = path;
    renderNewMenu();
    setNewMenu(true);
    return;
  }
  moveItems(keys, path);
}

function folderPickerKey(e) {
  const fp = folderPicker;
  const rows = pfPickerRows();
  const i = rows.findIndex((r) => r.path === fp.pick);
  const r = rows[i];
  const step = (dir) => {
    let j = i < 0 ? (dir > 0 ? -1 : rows.length) : i;
    do j += dir;
    while (rows[j] && rows[j].off);
    if (rows[j]) fp.pick = rows[j].path;
  };
  if (e.key === "ArrowDown") step(1);
  else if (e.key === "ArrowUp") step(-1);
  else if (e.key === "ArrowRight" && r) {
    if (r.hasKids && !r.open) fp.exp.add(r.path);
    else if (r.open && rows[i + 1] && rows[i + 1].depth > r.depth) step(1);
  } else if (e.key === "ArrowLeft" && r) {
    if (r.path && r.open && r.hasKids) fp.exp.delete(r.path);
    else if (r.path && !pfPickerOff(pfParent(r.path))) fp.pick = pfParent(r.path);
  } else if (e.key === "Enter") {
    e.preventDefault();
    chooseFolderPicker(fp.pick);
    return;
  } else {
    return;
  }
  e.preventDefault();
  renderFolderPicker(true);
}

/* ---- New ▾ in the header: a character or a prop, in a folder (the open project's, or another) ---------- */

const newMenu = { folder: "" };

function setNewMenu(open) {
  const menu = $("new-proj-menu");
  menu.hidden = !open;
  $("btn-new-proj").setAttribute("aria-expanded", String(open));
  $("btn-new-proj").classList.toggle("is-open", open);
}

function renderNewMenu() {
  const show = pfHasFolders() || !!newMenu.folder;
  $("new-proj-in").hidden = !show;
  $("new-proj-in-sep").hidden = !show;
  $("new-proj-in-name").textContent = pfName(newMenu.folder);
  $("new-proj-in").title = pfPathText(newMenu.folder);
}

function initNewMenu() {
  const menu = $("new-proj-menu");
  $("btn-new-proj").addEventListener("click", async (e) => {
    e.stopPropagation();
    if (!menu.hidden || (folderPickerOpen() && folderPicker.mode === "new")) {
      setNewMenu(false);
      closeFolderPicker();
      return;
    }
    closeFolderPicker();
    closeProjectMenu();
    newMenu.folder = pfOpenFolder();
    renderNewMenu();
    setNewMenu(true);
    if (await pfLoad()) {
      if (!pfFolder(newMenu.folder)) newMenu.folder = "";
      renderNewMenu();
    }
  });
  $("new-proj-in").addEventListener("click", (e) => {
    e.stopPropagation();
    setNewMenu(false);
    openFolderPicker({ mode: "new", anchor: $("btn-new-proj") });
  });
  menu.querySelectorAll("[data-new-kind]").forEach((b) => {
    b.addEventListener("click", async () => {
      setNewMenu(false);
      const folder = newMenu.folder;
      if (!(await confirmLeaveProject("A new project"))) return;
      closeProjectsModal();
      await startNewProject(b.dataset.newKind, folder);
    });
  });
}

/* ---- dragging tiles and folder cards onto folders ------------------------------------------------------ */

const pfDrag = { press: null, keys: null, over: null, ok: false, justEnded: false };

function pfDropOk(keys, to) {
  return !keys.some((k) => {
    const { t, path } = pfSplit(k);
    return t === "f" && pfUnder(path, to);
  }) && !keys.every((k) => pfParent(pfSplit(k).path) === to);
}

function pfDragStart(e) {
  const d = projectsDlg;
  const { key } = pfDrag.press;
  pfDrag.keys = d.sel.includes(key) && key.startsWith("p:") ? d.sel.filter((k) => k.startsWith("p:")) : [key];
  closeProjectMenu();
  const ghost = $("projects-ghost");
  const { t, path } = pfSplit(pfDrag.keys[0]);
  const p = t === "p" ? pfProject(path) : null;
  const th = pfEl("div", "project-tile-thumb" + (p && p.thumb_url ? "" : " blank"));
  if (p && p.thumb_url) th.append(pfImg(p.thumb_url));
  else if (t === "f") {
    th.className = "pf-mosaic empty";
    th.append(pfIcon());
  }
  ghost.replaceChildren(th, pfEl("span", "project-tile-name", t === "p" ? (p ? p.name : pfName(path)) : pfName(path)));
  if (pfDrag.keys.length > 1) ghost.append(pfEl("span", "pf-ghost-n", String(pfDrag.keys.length)));
  ghost.hidden = false;
  pfDrag.keys.forEach((k) => document.querySelector(`#projects-grid [data-key="${CSS.escape(k)}"]`)?.classList.add("dragging"));
  document.body.classList.add("pf-dragging");
}

function pfDragMove(e) {
  const p = pfDrag.press;
  if (!p) return;
  if (!pfDrag.keys) {
    if (Math.hypot(e.clientX - p.x, e.clientY - p.y) <= 6) return;
    pfDragStart(e);
  }
  e.preventDefault();
  const ghost = $("projects-ghost");
  ghost.style.left = `${e.clientX + 10}px`;
  ghost.style.top = `${e.clientY + 8}px`;
  const hit = document.elementFromPoint(e.clientX, e.clientY);
  const target = hit && hit.closest("#projects-modal-overlay [data-drop]");
  if (pfDrag.over && pfDrag.over !== target) pfDrag.over.classList.remove("pf-drop-ok");
  pfDrag.over = target;
  pfDrag.ok = !!target && pfDropOk(pfDrag.keys, target.dataset.drop);
  if (target) target.classList.toggle("pf-drop-ok", pfDrag.ok);
}

function pfDragEnd() {
  window.removeEventListener("mousemove", pfDragMove, true);
  window.removeEventListener("mouseup", pfDragEnd, true);
  const keys = pfDrag.keys;
  const target = pfDrag.over;
  const ok = pfDrag.ok;
  pfDrag.press = pfDrag.keys = pfDrag.over = null;
  pfDrag.ok = false;
  if (!keys) return;
  pfDrag.justEnded = true;
  setTimeout(() => (pfDrag.justEnded = false), 0);
  $("projects-ghost").hidden = true;
  document.body.classList.remove("pf-dragging");
  document.querySelectorAll("#projects-modal-overlay .dragging").forEach((el) => el.classList.remove("dragging"));
  if (target) target.classList.remove("pf-drop-ok");
  if (target && ok) moveItems(keys, target.dataset.drop);
}

function pfDragPress(e) {
  if (e.button !== 0 || e.target.closest("button, input") || projectsDlg.renaming) return;
  const el = e.target.closest(".project-tile[data-key], .pf-card[data-key]");
  if (!el) return;
  pfDrag.press = { key: el.dataset.key, x: e.clientX, y: e.clientY };
  pfDrag.keys = null;
  window.addEventListener("mousemove", pfDragMove, true);
  window.addEventListener("mouseup", pfDragEnd, true);
}

/* ---- long names: the whole name on hover ---------------------------------------------------------------- */

function pfTipOver(e) {
  const tip = $("projects-tip");
  const t = e.target.closest && e.target.closest(".pf-name, .pf-card-name > span, .project-tile-name, #new-proj-in-name, .pf-link > span");
  if (!t || pfDrag.keys || t.scrollWidth <= t.clientWidth) {
    tip.hidden = true;
    return;
  }
  const box = (t.closest(".pf-row, .pf-card, .project-tile, #new-proj-in, .pf-link") || t).getBoundingClientRect();
  tip.textContent = t.textContent;
  tip.hidden = false;
  tip.style.left = `${Math.max(4, Math.min(box.left, window.innerWidth - tip.offsetWidth - 4))}px`;
  tip.style.top = `${Math.min(box.bottom + 4, window.innerHeight - tip.offsetHeight - 4)}px`;
}

/* ---- More ▾: import, projects folder ------------------------------------------------------------- */

function closeProjectsMore() {
  const menu = $("projects-more-menu");
  if (!menu || menu.hidden) return;
  menu.hidden = true;
  $("btn-projects-more").classList.remove("is-open");
  $("btn-projects-more").setAttribute("aria-expanded", "false");
}

function toggleProjectsMore() {
  const menu = $("projects-more-menu");
  if (!menu.hidden) {
    closeProjectsMore();
    return;
  }
  closeProjectMenu();
  closeFolderPicker();
  menu.hidden = false;
  $("btn-projects-more").classList.add("is-open");
  $("btn-projects-more").setAttribute("aria-expanded", "true");
  $("btn-projects-pick-folder").disabled = !!uiState.busy;
  placeMenu(menu, $("btn-projects-more"));
}

// Into the folder shown.
async function importProjectZip(file) {
  if (!file || uiState.busy) return;
  if (!/\.zip$/i.test(file.name || "")) {
    toast("Pick a project .zip file.", true);
    return;
  }
  setBusy(true, `Importing ${file.name}…`, "project_open");
  let out;
  try {
    const query = new URLSearchParams({ file: file.name, folder: projectsDlg.cur });
    out = await api(`/projects/import/upload?${query}`, {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body: file,
    });
  } catch (err) {
    toast(err.message, true);
    return;
  } finally {
    setBusy(false);
  }
  projectsDlg.sel = [pfKey("p", out.path)];
  await refreshProjectsDialog();
  toast(`Imported ${out.name}`);
}

async function pickProjectsFolder() {
  closeProjectsMore();
  let path;
  try {
    const data = await api("/projects/folder/pick", { method: "POST", body: "{}" });
    path = data.path;
  } catch (err) {
    toast(err.message, true);
    return;
  }
  if (!path) return;
  if (!(await confirmLeaveProject("Another projects folder"))) return;
  setBusy(true, "Updating projects folder…", "project_open");
  try {
    const out = await api("/projects/folder", { method: "POST", body: JSON.stringify({ path }) });
    await applySessionSnapshot(out.state);
    settingsSyncGeneral(); // the Settings row shows the folder that is now in use
    toast(`Projects folder set to ${path}`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
  projectsDlg.cur = "";
  projectsDlg.exp.clear();
  projectsDlg.sel = [];
  await refreshProjectsDialog();
}

/* ---- versions ------------------------------------------------------------------------------------- */

function versionThumb(url) {
  const th = document.createElement("span");
  th.className = "version-thumb";
  if (url) th.append(pfImg(url));
  return th;
}

function versionRow(v, now) {
  const row = document.createElement("div");
  row.className = "version-row";
  if (!now) row.dataset.id = v.id;
  const label = document.createElement("span");
  label.className = "version-label";
  label.textContent = now ? "Now" : v.label;
  label.title = label.textContent;
  const when = document.createElement("span");
  when.className = "version-when";
  when.textContent = now ? "" : projectsAgo(v.time);
  row.append(versionThumb(now ? now.thumb_url : v.thumb_url), label, when);
  if (!now) {
    const mk = (text, act) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "small";
      b.dataset.act = act;
      b.textContent = text;
      b.addEventListener("click", () => versionAction(act, v));
      return b;
    };
    row.append(mk("Open as Copy", "copy"), mk("Restore", "restore"), mk("Delete", "delete"));
  }
  return row;
}

function renderProjectVersions() {
  const d = projectsDlg.versions;
  $("projects-modal-title").textContent = d ? `${d.name} · Versions` : "Versions";
  const rows = d ? d.versions : [];
  const proj = (d && pfProject(d.path)) || {};
  $("projects-versions").replaceChildren(versionRow(null, proj), ...rows.map((v) => versionRow(v, null)));
  $("projects-foot-name").textContent = "";
  $("projects-foot-meta").textContent = `${rows.length} version${rows.length === 1 ? "" : "s"}`;
}

async function showProjectVersions(path) {
  const targetPath = path || pfOpenPath();
  if (!targetPath) return;
  closeProjectMenu();
  try {
    const res = await api(`/versions?project=${encodeURIComponent(targetPath)}`);
    const target = projectMenuTarget(targetPath);
    const isOpen = targetPath === pfOpenPath();
    projectsDlg.versions = {
      path: res.path || targetPath,
      name: res.name || (target && target.name) || pfName(targetPath),
      open: typeof res.open === "boolean" ? res.open : isOpen,
      versions: Array.isArray(res.versions) ? res.versions : [],
    };
  } catch (err) {
    toast(err.message, true);
    return;
  }
  projectsDlg.view = "versions";
  renderProjectsDialog();
}

function showProjectGrid() {
  projectsDlg.view = "grid";
  projectsDlg.versions = null;
  renderProjectsDialog();
}

async function versionAction(act, v) {
  const d = projectsDlg.versions;
  if (!d || uiState.busy) return;
  const body = JSON.stringify({ id: v.id, project: d.path });
  if (act === "delete") {
    if (!(await confirmDelete({ title: "Delete this version?", lines: [v.label] }))) return;
    try {
      await api("/versions/delete", { method: "POST", body });
    } catch (err) {
      toast(err.message, true);
    }
    await showProjectVersions(d.path);
    return;
  }
  if (act === "copy") {
    setBusy(true, `Copying "${v.label}"…`, "project_open");
    let out;
    try {
      out = await api("/versions/copy", { method: "POST", body });
    } catch (err) {
      toast(err.message, true);
      return;
    } finally {
      setBusy(false);
    }
    toast(`Made ${out.name}`);
    showProjectGrid();
    pfGo(pfParent(out.path), pfKey("p", out.path));
    await refreshProjectsDialog();
    return;
  }
  // restore: what the project has now is kept as a version first, so this can be undone
  if (d.open && !(await confirmLeaveProject(`Restoring "${v.label}"`))) return;
  setBusy(true, `Restoring "${v.label}"…`, "project_open");
  let path = d.path;
  try {
    await api("/versions/restore", { method: "POST", body });
    if (d.open) {
      const st = await api("/state");
      await applySessionSnapshot(st, true);
      path = (st.project && st.project.path) || path;
    }
    toast(`Restored "${v.label}". What you had is a version now`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
  await refreshProjectsDialog();
  await showProjectVersions(path);
}

async function keepVersionFromDialog() {
  const pick = await askChoice({
    title: "Keep a version",
    choices: [CHOICE_CANCEL, { id: "keep", label: "Keep", primary: true }],
    input: { value: "", placeholder: "Name, e.g. Before the new hair" },
  });
  if (!pick || pick.id !== "keep") return;
  const label = String(pick.value || "").trim();
  if (typeof keepProjectVersion === "function") {
    await keepProjectVersion(label);
  } else {
    try {
      await api("/versions/keep", { method: "POST", body: JSON.stringify({ label }) });
      toast(label ? `Kept "${label}"` : "Kept a version");
    } catch (err) {
      toast(err.message, true);
    }
  }
  if (projectsDlg.view === "versions" && projectsDlg.versions) await showProjectVersions(projectsDlg.versions.path);
}

/* ---- the dialog ------------------------------------------------------------------------------------ */

// Listing keeps folders and projects whose manifests need repair. The library supplies previews.
async function pfLoad({ light = false } = {}) {
  try {
    const [out, library] = await Promise.all([
      api("/projects"),
      light ? Promise.resolve({ projects: [] }) : api("/library/projects").catch(() => ({ projects: [] })),
    ]);
    const prevByPath = light ? new Map(projectsDlg.list.map((p) => [p.path, p])) : null;
    const summaries = new Map(library.projects.map((project) => [project.path, project]));
    const folders = [];
    const projects = [];
    for (const entry of out.entries) {
      const path = entry.path;
      const folder = pfParent(path);
      if (entry.kind === "folder") {
        folders.push({ path, folder, name: pfName(path), modified: entry.modified || "" });
        continue;
      }
      const summary = summaries.get(path);
      const prev = prevByPath ? prevByPath.get(path) : null;
      projects.push({
        path,
        folder,
        name: pfName(path),
        kind: entry.project_kind || "",
        stage: summary?.stage || prev?.stage || "",
        open: entry.is_open,
        modified: entry.modified || "",
        thumb_url: summary?.thumb_url || prev?.thumb_url || "",
        untitled: !!entry.untitled,
        exists: true,
      });
    }
    projectsDlg.list = projects;
    projectsDlg.folders = folders.sort((a, b) => pfByName(a.path, b.path));
    projectsDlg.root = out.folder;
    projectsDlg.loaded = true;
    return true;
  } catch (err) {
    if (!projectsDlg.loaded && projectsModalOpen()) projectsDlg.loadError = err.message;
    else toast(err.message, true);
    return false;
  }
}

// A redraw between a press and its release would take the pressed row away, and the click with it.
let pfReleased = Promise.resolve();
function pfHold() {
  pfReleased = new Promise((done) => {
    window.addEventListener("mouseup", () => setTimeout(done, 0), { once: true, capture: true });
  });
}

async function refreshProjectsDialog() {
  const d = projectsDlg;
  const beforeData = JSON.stringify([d.list, d.folders]);
  const beforeCur = d.cur;
  const wasLoaded = d.loaded;
  await pfLoad();
  await pfReleased;
  while (d.cur && !pfFolder(d.cur)) d.cur = pfParent(d.cur); // gone (deleted or moved elsewhere): its folder
  const prevSelLen = d.sel.length;
  d.sel = d.sel.filter(pfExists);
  const hadRenaming = !!d.renaming;
  if (d.renaming && !pfExists(d.renaming.key)) d.renaming = null;
  if (d.view === "grid" && projectsModalOpen()) {
    const changed = !wasLoaded || JSON.stringify([d.list, d.folders]) !== beforeData
      || d.cur !== beforeCur || d.sel.length !== prevSelLen || (hadRenaming && !d.renaming);
    if (changed) renderProjectsDialog();
  }
}

// Opens on the open project's folder with its tile picked; back on the folder last shown when the same project
// is still open. `select`: a project to show and pick; `folder`: a folder to show.
async function openProjectsModal(select = null, folder = null) {
  const d = projectsDlg;
  if (typeof positionTopOverlays === "function") positionTopOverlays();
  ["models-modal-overlay", "plugins-modal-overlay", "guide-overlay"].forEach((id) => {
    if ($(id)) $(id).hidden = true;
  });
  closeProjectMenu();
  closeFolderPicker();
  setNewMenu(false);
  $("projects-modal-overlay").hidden = false;
  $("btn-open-projects").classList.add("active");
  d.view = "grid";
  d.renaming = null;
  d.q = "";
  $("projects-search").value = "";
  const open = pfOpenPath();
  if (select) {
    d.cur = pfParent(select);
    d.sel = [pfKey("p", select)];
  } else if (folder !== null) {
    d.cur = folder;
    d.sel = [];
  } else if (d.shownFor !== open) {
    d.cur = pfOpenFolder();
    d.sel = open ? [pfKey("p", open)] : [];
  }
  d.anchor = d.sel[0] || null;
  d.shownFor = open;
  d.loadError = "";
  pfExpandTo(d.cur);
  // the last list shows until the new one comes: its OPEN mark follows the project open now, or a quick
  // double-click on the project opened before this one would only close the dialog
  d.list = d.list.map((p) => ({ ...p, open: p.path === open }));
  renderProjectsDialog();
  await refreshProjectsDialog();
}

function closeProjectsModal() {
  const ov = $("projects-modal-overlay");
  if (ov) ov.hidden = true;
  closeProjectMenu();
  closeProjectsMore();
  closeFolderPicker();
  projectsDlg.renaming = null;
  $("projects-tip") && ($("projects-tip").hidden = true);
  $("btn-open-projects")?.classList.remove("active");
}

function initProjectsDialog() {
  if (projectsDlg.initDone) return;
  projectsDlg.initDone = true;
  const ov = $("projects-modal-overlay");
  if (!ov) return;
  initNewMenu();
  $("btn-open-projects")?.addEventListener("click", () => (ov.hidden ? openProjectsModal() : closeProjectsModal()));
  $("project-chip")?.addEventListener("click", (e) => {
    e.stopPropagation();
    const chip = $("project-chip");
    if (!$("project-menu").hidden && projectMenu.anchor === chip) {
      closeProjectMenu();
      return;
    }
    setNewMenu(false);
    const hadFolders = pfHasFolders();
    toggleProjectMenu(chip, (uiState.project || {}).path);
    pfLoad({ light: true }).then((ok) => {
      if (!ok || $("project-menu").hidden || projectMenu.anchor !== chip) return;
      if (pfHasFolders() !== hadFolders) {
        closeProjectMenu();
        toggleProjectMenu(chip, (uiState.project || {}).path);
      }
    }).catch(() => {});
  });
  ["btn-open-models", "btn-open-plugins", "btn-open-guide", "btn-open-about"].forEach((id) => {
    $(id)?.addEventListener("click", () => {
      if (!ov.hidden) closeProjectsModal();
    });
  });
  $("btn-projects-close")?.addEventListener("click", closeProjectsModal);
  $("btn-projects-open")?.addEventListener("click", () => {
    const k = projectsDlg.sel[0];
    if (!k) return;
    const { t, path } = pfSplit(k);
    if (t === "f") pfGo(path);
    else openSelectedProject(path);
  });
  $("projects-foot-loc")?.addEventListener("click", () => {
    const k = projectsDlg.sel[0];
    pfGo($("projects-foot-loc").dataset.loc || "", projectsDlg.sel.length === 1 ? k : null);
  });
  $("btn-projects-copy-path")?.addEventListener("click", () => {
    const k = projectsDlg.sel[0];
    if (!k) return;
    const { path } = pfSplit(k);
    copyProjectPath(path);
  });
  $("btn-projects-move")?.addEventListener("click", (e) => {
    e.stopPropagation();
    openFolderPicker({ mode: "move", keys: projectsDlg.sel.slice(), anchor: $("btn-projects-move") });
  });
  $("btn-projects-delete")?.addEventListener("click", deleteSelectedProjects);
  $("btn-projects-new-folder")?.addEventListener("click", newFolderHere);
  $("btn-projects-back")?.addEventListener("click", showProjectGrid);
  $("btn-projects-keep")?.addEventListener("click", keepVersionFromDialog);
  document.querySelectorAll("#projects-filter [data-filter]").forEach((b) => {
    b.addEventListener("click", () => {
      projectsDlg.filter = b.dataset.filter;
      renderProjectsDialog();
    });
  });
  document.querySelectorAll("#projects-sort [data-sort]").forEach((b) => {
    b.addEventListener("click", () => {
      projectsDlg.sort = b.dataset.sort;
      renderProjectsDialog();
    });
  });
  $("projects-search")?.addEventListener("input", (e) => {
    projectsDlg.q = e.target.value;
    projectsDlg.sel = [];
    projectsDlg.renaming = null;
    renderProjectsDialog();
  });
  $("btn-projects-more")?.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleProjectsMore();
  });
  const zip = $("projects-zip-input");
  $("btn-projects-import")?.addEventListener("click", () => {
    closeProjectsMore();
    zip.click();
  });
  zip?.addEventListener("change", () => {
    const file = zip.files && zip.files[0];
    zip.value = "";
    importProjectZip(file);
  });
  $("btn-projects-pick-folder")?.addEventListener("click", pickProjectsFolder);
  $("btn-projects-show-folder")?.addEventListener("click", () => {
    closeProjectsMore();
    openAppFolder("project-folder", null, "");
  });
  const grid = $("projects-grid");
  const panel = ov.querySelector(".projects-modal-card") || ov;
  let zipDragDepth = 0;
  panel.addEventListener("dragenter", (e) => {
    if (![...(e.dataTransfer?.types || [])].includes("Files")) return;
    zipDragDepth += 1;
    panel.classList.add("drop-on");
  });
  panel.addEventListener("dragover", (e) => {
    if (![...(e.dataTransfer?.types || [])].includes("Files")) return;
    e.preventDefault();
    panel.classList.add("drop-on");
  });
  panel.addEventListener("dragleave", () => {
    zipDragDepth = Math.max(0, zipDragDepth - 1);
    if (!zipDragDepth) panel.classList.remove("drop-on");
  });
  panel.addEventListener("drop", (e) => {
    if (![...(e.dataTransfer?.types || [])].includes("Files")) return;
    e.preventDefault();
    zipDragDepth = 0;
    panel.classList.remove("drop-on");
    importProjectZip(e.dataTransfer?.files?.[0]);
  });
  // a click on the grid's empty space picks nothing
  grid.addEventListener("click", (e) => {
    if (pfDrag.justEnded || e.target.closest(".project-tile, .pf-card, .projects-drag-here, .projects-none") || !projectsDlg.sel.length) return;
    projectsDlg.sel = [];
    closeProjectMenu();
    renderProjectsGrid();
    renderProjectsFoot();
  });
  $("projects-body").addEventListener("mousedown", pfHold);
  $("projects-body").addEventListener("mousedown", pfDragPress);
  $("projects-body").addEventListener("dragstart", (e) => e.preventDefault());
  ov.addEventListener("mouseover", pfTipOver);
  $("folder-picker").addEventListener("mouseover", pfTipOver);
  $("new-proj-menu").addEventListener("mouseover", pfTipOver);
  document.addEventListener("mouseout", (e) => {
    if (!e.relatedTarget || !e.relatedTarget.closest || !e.relatedTarget.closest(".pf-name, .pf-card-name > span, .project-tile-name, #new-proj-in-name, .pf-link > span")) $("projects-tip").hidden = true;
  });
  const picker = $("folder-picker");
  picker.addEventListener("click", (e) => e.stopPropagation());
  picker.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    folderPickerKey(e);
  });
  $("btn-folder-picker-new").addEventListener("click", startPickerFolder);
  $("btn-folder-picker-go").addEventListener("click", () => chooseFolderPicker(folderPicker.pick));
  ov.addEventListener("click", (e) => {
    if (e.target === ov) closeProjectsModal();
  });
  document.addEventListener("click", (e) => {
    const menu = $("project-menu");
    if (menu && !menu.hidden && !menu.contains(e.target)) closeProjectMenu();
    const more = $("projects-more-menu");
    if (more && !more.hidden && !more.contains(e.target)) closeProjectsMore();
    if (folderPickerOpen() && !picker.contains(e.target)) closeFolderPicker();
    const nm = $("new-proj-menu");
    if (!nm.hidden && !nm.contains(e.target)) setNewMenu(false);
  });
  const onProjectsBackspace = (e) => {
    // Backspace in the dialog goes up a folder
    if (e.key !== "Backspace" || ov.hidden || projectsDlg.view !== "grid" || !projectsDlg.cur) return false;
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || folderPickerOpen() || !$("project-menu").hidden) return false;
    if ($("choice-modal-overlay") && !$("choice-modal-overlay").hidden) return false;
    e.preventDefault();
    pfGo(pfParent(projectsDlg.cur));
    return true;
  };
  const onProjectsEsc = (e) => {
    if (e.key !== "Escape") return false;
    if ($("choice-modal-overlay") && !$("choice-modal-overlay").hidden) return false; // a question on top answers Esc itself
    if (e.target.classList && e.target.classList.contains("project-tile-rename")) return false; // Esc ends the rename
    if (folderPickerOpen()) {
      e.preventDefault();
      e.stopPropagation();
      const wasNew = folderPicker.mode === "new";
      closeFolderPicker();
      if (wasNew) setNewMenu(true);
      return true;
    }
    if (!$("project-menu").hidden || !$("projects-more-menu").hidden || !$("new-proj-menu").hidden) {
      e.preventDefault();
      e.stopPropagation();
      closeProjectMenu();
      closeProjectsMore();
      setNewMenu(false);
      return true;
    }
    if (ov.hidden) return false;
    e.preventDefault();
    e.stopPropagation();
    if (e.target.id === "projects-search" && projectsDlg.q) {
      e.target.value = "";
      projectsDlg.q = "";
      renderProjectsDialog();
    } else if (projectsDlg.view === "versions") showProjectGrid();
    else closeProjectsModal();
    return true;
  };
  if (window.psKeyDispatch) {
    window.psKeyDispatch.register("projects-esc", onProjectsEsc, { phase: "capture", priority: 70 });
    window.psKeyDispatch.register("projects-backspace", onProjectsBackspace, { phase: "bubble", priority: 30 });
  } else {
    document.addEventListener("keydown", onProjectsBackspace);
    document.addEventListener("keydown", onProjectsEsc, true);
  }
}

window.addEventListener("DOMContentLoaded", initProjectsDialog);
