/* ==== PICTURE-EDIT: the T-pose and the six painted views, edited in place with the picture tools ====
 * Picture mode swaps the 3D view for one flat picture in the same box. The filmstrip on the left picks it
 * (3D, the T-pose, Front … Under), the rail holds the picture tools (Paint B, Inpaint I, Style S, Palette A, and on
 * the T-pose Cut Out C and Outline O), their options sit in the options row and the zoom, Checker and Coverage in the
 * edit bar.
 * Paint, Cut Out, zoom and pan are shared-2d's (image_paint.js, image_cutout.js), Palette and Outline are in
 * picture_looks.js, Inpaint and Style in picture_inpaint.js and picture_style.js: all their edits are pending edits
 * of the 3D screen. Apply saves a T-pose with lowpoly.cutout_save and each view with texture.view_save, the last of
 * which bakes the texture again. Esc turns the tool off, then goes back to 3D. */

const PIC_TOOLS = [
  { id: "paint", label: "Paint", key: "b", canvas: true },
  { id: "cutout", label: "Cut Out", key: "c", canvas: true, tposeOnly: true },
  { id: "inpaint", label: "Inpaint", key: "i", area: true },
  { id: "style", label: "Style", key: "s", area: true },
  { id: "palette", label: "Palette", key: "a" },
  { id: "outline", label: "Outline", key: "o", tposeOnly: true }, // painted views are opaque: no edge to outline
];

const pic = {
  on: false,
  key: null, // the shown picture's key, "<target>:<id>" as the shared tools name it
  tool: null,
  open: null, // "<tool>|<key>|<url>" of the session of a tool with its own canvas (Paint, Cut Out)
  look: null, // "<tool>|<key>" the tool without a canvas (Palette, Outline, Inpaint, Style) is open on
  urls: new Map(), // picture key -> its saved picture, as last listed (an outfit's edits wait while another is open)
  checker: true,
  coverage: false,
  box: null, // where the fitted picture sits in the frame; every layer and the tools' canvases share it
  zoom: { s: 1, tx: 0, ty: 0 }, // over the box, as the shared zoom reports it
  // picture key -> { url, list: [[{ key, before, after }]], n }: what Undo and Redo walk, the first n steps done
  steps: new Map(),
  stepping: false,
};

const picActive = () => pic.on;

/* ------------------------------------------------------------------ the pictures */

// The views the texture is baked from: the refined ones when there are, else the painted ones.
function picViewSet() {
  return uiState.hasRefined && uiState.refined && uiState.refined.length ? "refined" : "painted";
}

function picItems() {
  const o = typeof getActiveOutfitObj === "function" ? getActiveOutfitObj() : null;
  if (!o) return [];
  const items = [];
  const add = (item) => {
    const key = `${item.target}:${item.id}`;
    pic.urls.set(key, item.url);
    items.push({ ...item, outfit: o.id, key });
  };
  if (o.has_tpose && o.tpose_picture_url) {
    add({ target: "outfit", id: o.id, url: o.tpose_picture_url, palette: o.tpose_palette, label: uiState.kind === "prop" ? "View" : "T-Pose" });
  }
  const set = picViewSet();
  const imgs = set === "refined" ? uiState.refined : uiState.painted;
  const painted = viewsPaintedIndex();
  VIEWS_BASE.forEach(([e, a, name]) => {
    const idx = painted.get(viewsKey(e, a));
    if (idx === undefined) return;
    const url = (imgs || [])[idx] || (uiState.painted || [])[idx];
    if (url) add({ target: "view", id: `${o.id}:${set}:${idx}`, idx, palette: o.view_palettes?.[set]?.[idx], camera: [e, a], url, label: name });
  });
  return items;
}

const picItem = () => (pic.on ? picItems().find((it) => it.key === pic.key) || null : null);

// Each edit of a picture saves it with all of them, so whichever is saved last, none is lost. `edit` is the
// pending edit's key.
function picSaveAction(target) {
  const palette = (id) => picTries.entry(`${target}:${id}`)?.palette;
  const picture = async (id) => (await picLooks.finishedUrl(`${target}:${id}`)).replace(/^data:[^;]+;base64,/, "");
  if (target === "outfit") {
    return { action: "lowpoly.cutout_save", args: async (_target, id) => ({ target, id, palette: palette(id), cutout_b64: await picture(id) }) };
  }
  return { action: "texture.view_save", args: async (_target, id, _value, edit) => {
    const [variant, set, index] = id.split(":");
    // Apply saves the edits in the order they are listed: the outfit's last one bakes for them all.
    const last = picPendingEdits().filter((key) => key.includes(`:view:${variant}:`)).pop();
    return { variant, set, index: Number(index), palette: palette(id), image_b64: await picture(id), bake: last === edit };
  } };
}

const PIC_EDIT = /^(cut|paint|outline|inpaint):/;

// The edits waiting for Apply, in the order Apply saves them, and the picture of each.
const picPendingEdits = () => ps.pending.keys("3d").filter((key) => PIC_EDIT.test(key));
const picPendingKeys = () => picPendingEdits().map((key) => key.replace(PIC_EDIT, ""));

/* ------------------------------------------------------------------ open / close */

function openPicture(key) {
  if (uiState.busy || !picItems().some((it) => it.key === key)) return;
  if (!pic.on) {
    if (uiState.knifeOn && typeof setKnifeActive === "function") setKnifeActive(false);
    if (uiState.editTool && uiState.editTool !== "orbit" && typeof setActiveEditTool === "function") setActiveEditTool("orbit");
    if (typeof psToolOff === "function") psToolOff();
    if (typeof closeMultiviewPreview === "function" && uiState.mvPreviewOpen) closeMultiviewPreview();
  }
  pic.on = true;
  pic.key = key;
  if (pic.tool && !picToolFits(picToolDef(), picItem())) pic.tool = null;
  picSync();
  picSyncCoverage();
}

function closePictures() {
  if (!pic.on) return;
  pic.on = false;
  pic.key = null;
  pic.tool = null;
  picSync();
  if (typeof syncEditButtonsState === "function") syncEditButtonsState();
}

function picStep(dir) {
  const items = picItems();
  if (!items.length) return;
  const at = items.findIndex((it) => it.key === pic.key);
  openPicture(items[(at + dir + items.length) % items.length].key);
}

/* ------------------------------------------------------------------ the picture's box, zoom and pan */

// Fit the picture in the frame, as the shared tools fit their canvases. A zoomed picture keeps its zoom and
// the spot under the view's center, measured in picture widths (the T-pose and the views can differ in size).
function picLayout() {
  const frame = $("pic-frame");
  const img = $("pic-img");
  const cw = frame.clientWidth;
  const ch = frame.clientHeight;
  if (!pic.on || !img.naturalWidth || !cw || !ch) return;
  const fit = Math.min(Math.max(1, cw - 28) / img.naturalWidth, Math.max(1, ch - 24) / img.naturalHeight);
  const w = img.naturalWidth * fit;
  const h = img.naturalHeight * fit;
  const box = { left: (cw - w) / 2, top: (ch - h) / 2, w, h, fit, cw, ch };
  const was = pic.box;
  if (was && Object.keys(box).every((k) => was[k] === box[k])) return;
  picCloseTool();
  pic.box = box;
  for (const el of [img, $("pic-cover")]) {
    el.style.left = `${box.left}px`;
    el.style.top = `${box.top}px`;
    el.style.width = `${w}px`;
    el.style.height = `${h}px`;
  }
  const { s, tx, ty } = pic.zoom;
  if (was && !picIsFit()) {
    const fx = (was.cw / 2 - was.left - tx) / (s * was.w);
    const fy = (was.ch / 2 - was.top - ty) / (s * was.h);
    picSetZoom(s, cw / 2 - box.left - fx * s * w, ch / 2 - box.top - fy * s * h);
  } else {
    picOnZoom({ scale: s, tx, ty });
  }
}

const picIsFit = () => pic.zoom.s === 1 && Math.hypot(pic.zoom.tx, pic.zoom.ty) <= 1;

function picSetZoom(s, tx, ty) {
  $("pic-frame")._setTransform(s, tx, ty);
  picOnZoom({ scale: s, tx, ty });
}

// 1:1 or 2× of the picture's own pixels, around the view's center.
function picZoomTo(k) {
  const b = pic.box;
  if (!b) return;
  const s = k / b.fit;
  const cx = b.cw / 2 - b.left;
  const cy = b.ch / 2 - b.top;
  picSetZoom(s, cx - ((cx - pic.zoom.tx) * s) / pic.zoom.s, cy - ((cy - pic.zoom.ty) * s) / pic.zoom.s);
}

function picOnZoom({ scale, tx, ty }) {
  pic.zoom = { s: scale, tx, ty };
  $("pic-cover").style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
  document.querySelectorAll("#pic-view-controls [data-pic-zoom]").forEach((b) => {
    const v = b.dataset.picZoom;
    b.classList.toggle("active", v === "fit" ? picIsFit() : !picIsFit() && !!pic.box && Math.abs(scale * pic.box.fit - Number(v)) < 1e-3);
  });
}

/* ------------------------------------------------------------------ the shared tools */

function picCloseTool() {
  if (!pic.open) return;
  pic.open = null;
  $("pic-frame")._closePaintMode();
  $("pic-frame")._closeCutoutMode();
}

const picToolDef = () => PIC_TOOLS.find((t) => t.id === pic.tool) || null;
const picToolFits = (def, item) => !def.tposeOnly || item.target === "outfit";

// The open session follows the picked tool and picture, and starts again when the saved picture changes.
function picSyncTool(item) {
  if (pic.stepping) return; // it opens on what the whole step leaves
  const want = picToolDef()?.canvas ? `${pic.tool}|${item.key}|${picLooks.baseUrl(item.key)}` : null;
  if (pic.open === want) return;
  picCloseTool();
  if (!want || !pic.box || !$("pic-img").complete) return; // the picture's load opens it
  pic.open = want;
  const opts = { target: item.target, id: item.id, screen: "3d" };
  if (pic.tool === "paint") $("pic-frame")._enterPaintMode({ ...opts, item: { ...item, data: { url: item.url } } });
  else $("pic-frame")._enterCutoutMode(opts);
}

// Palette, Outline, Inpaint and Style have no canvas of their own, only a bar (and a panel) that follows the shown
// picture.
function picSyncLook(item) {
  const want = item && pic.tool && !picToolDef().canvas ? `${pic.tool}|${item.key}` : null;
  if (pic.look === want) return;
  if (want && picToolDef().area && !$("pic-img").complete) return; // the picture's load opens it
  pic.look = want;
  if (pic.tool !== "palette") picLooks.paletteTool.close();
  if (pic.tool !== "outline") picLooks.outline.close();
  picInpaint.close();
  picStyle.close();
  if (!want) return;
  if (pic.tool === "palette") picLooks.paletteTool.open();
  else if (pic.tool === "outline") picLooks.outline.open(item.target, item.id);
  else if (pic.tool === "inpaint") picInpaint.open(item.key);
  else picStyle.open(item.key);
}

function picSetTool(tool) {
  const item = picItem();
  if (!item || uiState.busy) return;
  if (!picToolFits(PIC_TOOLS.find((t) => t.id === tool), item)) return;
  pic.tool = pic.tool === tool ? null : tool;
  if (pic.tool) xsCompare.cutOn = false;
  picSync();
}

/* ------------------------------------------------------------------ undo, redo, applied strokes */

const picStepsOf = (key) => pic.steps.get(key) || { url: picItems().find((it) => it.key === key)?.url, list: [], n: 0 };

function picAddStep(key, edits) {
  const st = picStepsOf(key);
  st.list.length = st.n;
  st.list.push(edits);
  st.n += 1;
  pic.steps.set(key, st);
}

// Past a picture's own steps comes the last Apply, once nothing newer waits for the next one.
const picApplyHistory = () => (!ps.pending.keys("3d").length && uiState.applyHistory) || {};

// A step that takes other edits with it, as a try does the strokes it was drawn from. Its first edit is in already.
async function picTakeStep(key, edits) {
  picAddStep(key, edits);
  pic.stepping = true;
  try {
    await Promise.all(edits.slice(1).map((e) => ps.pending.restore(e.key, e.after)));
  } finally {
    pic.stepping = false;
    picOnPending();
    syncEditButtonsState();
  }
}

function picOnEdit(edit) {
  const key = edit.key.replace(PIC_EDIT, "");
  if (key === edit.key) return;
  const edits = picTries.editStep(edit);
  if (edits.length > 1) {
    picTakeStep(key, edits);
    return;
  }
  // A cleared look no longer waits for Apply, so picOnPending has already made its step, as for Discard.
  const last = picStepsOf(key).list[picStepsOf(key).n - 1];
  if (edit.value || !last?.some((e) => e.key === edit.key && !e.after)) {
    picAddStep(key, edits);
  }
  picSync();
  if (typeof syncEditButtonsState === "function") syncEditButtonsState();
}

function picMoveStep(dir) {
  if (uiState.busy || pic.stepping) return false;
  const st = picStepsOf(pic.key);
  const step = st.list[dir < 0 ? st.n - 1 : st.n];
  if (!step) {
    const last = picApplyHistory();
    return !!(dir < 0 ? last.can_undo : last.can_redo) && stepLastApply(dir > 0);
  }
  pic.stepping = true;
  st.n += dir;
  const doc = pictureDocs.get(pic.key);
  Promise.all(step.map((e) => (e.go ? e.go(dir) : ps.pending.restore(e.key, dir < 0 ? e.before : e.after))))
    .catch((err) => toast(err.message, true))
    .finally(() => {
      pic.stepping = false;
      if (pictureDocs.get(pic.key) !== doc) picCloseTool(); // it opens again on the strokes that came back
      picOnPending();
      syncEditButtonsState();
    });
  return true;
}

const picUndo = () => picMoveStep(-1);
const picRedo = () => picMoveStep(1);

// Edits still drawn that no pending edit holds were applied, and their steps with them. Steps whose edits are gone
// were discarded: the Discard is one more step to undo.
function picOnPending() {
  if (pic.stepping) return;
  const waits = new Set(picPendingKeys());
  const stroked = [...pictureDocs].filter(([, doc]) => pictureStrokes(doc).length).map(([key]) => key);
  const applied = [...new Set([...stroked, ...picLooks.outline.keys(), ...picTries.keys()])].filter((key) => !waits.has(key));
  pictureDocsForget(applied.map((key) => `paint:${key}`));
  picLooks.forget(applied);
  picInpaint.forget(applied.map((key) => `inpaint:${key}`));
  picStyle.forget(applied);
  applied.forEach((key) => pic.steps.delete(key));
  for (const [key, st] of pic.steps) {
    if (waits.has(key)) continue;
    const held = new Map(st.list.slice(0, st.n).flat().filter((e) => e.key).map((e) => [e.key, e.after]));
    const dropped = [...held].filter(([, value]) => value && value.n !== 0).map(([k, value]) => ({ key: k, before: value, after: null }));
    if (dropped.length) picAddStep(key, dropped);
  }
  picSync();
}

/* ------------------------------------------------------------------ coverage */

// Coverage dims what the other views paint. A view's share of a surface is its bake weight times how
// squarely it faces it (to the bake's falloff), over the same for every view; occlusion is ignored. The
// normals come from the views' layout maps, and each view's direction is the mean of the normals it sees.
const picCover = { outfit: null, loading: null, weights: null, cosExp: 1, normals: null, dirs: null, maps: new Map() };

async function picCoverageLoad(outfit) {
  if (picCover.outfit === outfit && picCover.normals) return true;
  if (picCover.loading) return picCover.loading;
  picCover.loading = (async () => {
    const urls = uiState.normals || [];
    const [w, imgs] = await Promise.all([
      ps.call("texture.view_weights", { variant: outfit }),
      Promise.all(urls.map((u) => (u ? loadImageElement(u) : null))),
    ]);
    const normals = imgs.map((im) => {
      if (!im) return null;
      const c = document.createElement("canvas");
      c.width = im.naturalWidth;
      c.height = im.naturalHeight;
      const cx = c.getContext("2d", { willReadFrequently: true });
      cx.drawImage(im, 0, 0);
      return cx.getImageData(0, 0, c.width, c.height);
    });
    const dirs = normals.map((nd) => {
      if (!nd) return null;
      const d = nd.data;
      let x = 0; let y = 0; let z = 0;
      for (let i = 0; i < d.length; i += 4) {
        if (d[i] === 255 && d[i + 1] === 255 && d[i + 2] === 255) continue;
        x += d[i] / 127.5 - 1; y += d[i + 1] / 127.5 - 1; z += d[i + 2] / 127.5 - 1;
      }
      const l = Math.hypot(x, y, z) || 1;
      return [x / l, y / l, z / l];
    });
    Object.assign(picCover, { outfit, weights: w.weights, cosExp: w.cos_exp, normals, dirs, maps: new Map() });
    return true;
  })().catch((err) => { toast(err.message || String(err), true); return false; })
    .finally(() => { picCover.loading = null; });
  return picCover.loading;
}

function picCoverageMap(idx) {
  if (picCover.maps.has(idx)) return picCover.maps.get(idx);
  const nd = picCover.normals[idx];
  if (!nd) return null;
  const { dirs, weights, cosExp } = picCover;
  const out = new ImageData(nd.width, nd.height);
  const d = nd.data;
  const o = out.data;
  for (let i = 0; i < d.length; i += 4) {
    if (d[i] === 255 && d[i + 1] === 255 && d[i + 2] === 255) continue;
    let nx = d[i] / 127.5 - 1; let ny = d[i + 1] / 127.5 - 1; let nz = d[i + 2] / 127.5 - 1;
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    let own = 0;
    let sum = 0;
    for (let k = 0; k < dirs.length; k++) {
      if (!dirs[k]) continue;
      const c = Math.max(0, nx * dirs[k][0] + ny * dirs[k][1] + nz * dirs[k][2]);
      const wk = (weights[k] ?? 0) * Math.pow(c, cosExp);
      sum += wk;
      if (k === idx) own = wk;
    }
    const share = sum > 0 ? own / sum : 0;
    o[i] = 12; o[i + 1] = 10; o[i + 2] = 11;
    o[i + 3] = Math.round((1 - share) * 0.78 * 255);
  }
  const c = document.createElement("canvas");
  c.width = nd.width;
  c.height = nd.height;
  c.getContext("2d").putImageData(out, 0, 0);
  picCover.maps.set(idx, c);
  return c;
}

async function picSyncCoverage() {
  const host = $("pic-cover");
  const item = picItem();
  if (!item || item.target !== "view" || !pic.coverage) { host.hidden = true; return; }
  if (!(await picCoverageLoad(item.outfit))) return;
  if (pic.key !== item.key || !pic.coverage) return;
  const map = picCoverageMap(item.idx);
  if (!map) { host.hidden = true; return; }
  host.replaceChildren(map);
  host.hidden = false;
}

/* ------------------------------------------------------------------ one sync for every control */

function picSync() {
  const panel = $("panel-3d");
  if (!panel) return;
  panel.classList.toggle("pic-mode", pic.on);
  const items = pic.on ? picItems() : [];
  const item = items.find((it) => it.key === pic.key) || null;

  // the Views grid marks the open view and the views with pending edits
  const o = typeof getActiveOutfitObj === "function" ? getActiveOutfitObj() : null;
  const edited = new Set(picPendingKeys());
  document.querySelectorAll("#views-grid .vt").forEach((t) => {
    const idx = t.dataset.picIdx;
    t.classList.toggle("cur", !!item && item.target === "view" && idx === String(item.idx));
    t.classList.toggle("pending", !!o && idx !== undefined && edited.has(`view:${o.id}:${picViewSet()}:${idx}`));
  });
  if (!pic.on) {
    if (pic.compare) xsSyncCompare({ dom: pic.compare, keys: [] });
    picCloseTool();
    picSyncLook(null);
    return;
  }

  // filmstrip
  $("pic-strip").replaceChildren(picTile({ key: "3d", label: "3D" }, false, false),
    ...items.map((it) => picTile(it, it.key === pic.key, edited.has(it.key))));

  // the picture with its edits; a tool's canvas covers it with the strokes alone
  if (item) {
    const img = $("pic-img");
    const url = picLooks.shownUrl(item.key);
    if (img.getAttribute("src") !== url) {
      if (pic.open && !pic.open.endsWith(`|${item.key}|${picLooks.baseUrl(item.key)}`)) picCloseTool();
      img.src = url;
    }
    if (img.complete) picLayout();
    picSyncTool(item);
  }
  picSyncLook(item);
  xsSyncCompare({
    dom: pic.compare, tool: pic.tool, before: item?.url,
    keys: picPendingEdits().filter((key) => key.replace(PIC_EDIT, "") === pic.key),
  });

  // rail
  document.querySelectorAll("#pic-rail [data-pic-tool]").forEach((b) => {
    const def = PIC_TOOLS.find((t) => t.id === b.dataset.picTool);
    b.hidden = !!item && !picToolFits(def, item);
    b.classList.toggle("active", pic.tool === def.id);
    b.disabled = !item || !!uiState.busy;
  });

  // edit bar: checker and (views) coverage
  $("pic-checker").classList.toggle("active", pic.checker);
  $("pic-coverage").hidden = !(item && item.target === "view");
  $("pic-coverage").classList.toggle("active", pic.coverage);
  $("pic-frame").classList.toggle("checkerboard", pic.checker);

  // options row: the tool's name, its options (Paint and Cut Out fill their own), keys at the right end
  $("pic-tool-name").textContent = picToolDef()?.label || "";
  $("pic-hint").textContent = !pic.tool ? "Wheel to zoom · Drag to pan · Esc for 3D"
    : pic.tool === "cutout" ? "Alt+Drag to restore · Esc" : "Esc";

  picSyncEditBar();
}

function picTile(it, sel, edited) {
  const tile = document.createElement("div");
  tile.className = "xs-tile pic-tile";
  tile.setAttribute("role", "option");
  const picture = document.createElement("span");
  picture.className = "xs-ti";
  const label = document.createElement("span");
  label.className = "xs-tl";
  label.textContent = it.label;
  tile.append(picture, label);
  tile.classList.toggle("sel", sel);
  tile.setAttribute("aria-selected", String(sel));
  if (it.key === "3d") {
    tile.classList.add("pic-tile-3d");
    picture.innerHTML = '<svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-human"/></svg>';
    tile.title = "Back to 3D (Esc)";
  } else {
    const img = document.createElement("img");
    img.src = picLooks.shownUrl(it.key);
    img.alt = "";
    img.draggable = false;
    picture.appendChild(img);
    tile.title = it.label;
    tile.classList.toggle("pending", edited);
  }
  tile.onclick = () => {
    if (it.key === "3d" || sel) closePictures();
    else openPicture(it.key);
  };
  return tile;
}

// Undo / Redo in the edit bar walk the shown picture's steps, then the last Apply, while picture mode is on.
function picSyncEditBar() {
  if (typeof picStyle !== "undefined") {
    picInpaint.sync();
    picStyle.sync();
    if (picLooks.paletteTool.active()) picLooks.paletteTool.render();
  }
  if (!pic.on) return;
  const st = picStepsOf(pic.key);
  const busy = !!uiState.busy;
  $("pic-frame").classList.toggle("is-busy", busy);
  const last = picApplyHistory();
  const sync = (button, redo, keys, hasStep, hasApply) => {
    button.disabled = busy || !(hasStep || hasApply);
    button.classList.toggle("is-apply-step", !hasStep && !!hasApply);
    button.title = !hasStep && hasApply ? `${redo ? "Redo" : "Undo"} ${lastStepName(redo)} · ${keys}` : keys;
  };
  sync($("btn-edit-undo"), false, "Ctrl+Z", st.n > 0, last.can_undo);
  sync($("btn-edit-redo"), true, "Ctrl+Y", st.n < st.list.length, last.can_redo);
}

/* ------------------------------------------------------------------ input */

function picNudgeSize(dir) {
  const el = document.querySelector("#pic-paint-host [data-paint-size], #pic-cut-host [data-cut-size], #pic-inpaint-host input[type=range], #pic-style-host input[type=range]");
  if (!el) return;
  if (dir > 0) el.stepUp();
  else el.stepDown();
  el.dispatchEvent(new Event("input"));
}

function picOnKey(e) {
  if (!pic.on || e.defaultPrevented || e.isComposing) return;
  const el = e.target;
  if (/^(TEXTAREA|SELECT)$/.test(el?.tagName || "") || (el?.tagName === "INPUT" && el.type !== "range") || el?.isContentEditable) return;
  if (document.querySelector(".models-modal-overlay:not([hidden]), #multiview-preview-overlay:not([hidden])")) return;
  const key = e.key.toLowerCase();
  const mod = e.ctrlKey || e.metaKey;
  const handled = () => { e.preventDefault(); e.stopImmediatePropagation(); };
  const painting = pic.tool === "paint";
  const paintMode = (mode) => { paintState.picking = false; $("pic-frame")._setPaintSubMode(mode); };
  if (mod && key === "z") { handled(); if (e.shiftKey) picRedo(); else picUndo(); return; }
  if (mod && key === "y") { handled(); picRedo(); return; }
  if (mod && key === "s") { handled(); if (!$("btn-save-edits").disabled) save3dEdits(); return; }
  if (mod) return;
  if (key === "escape") {
    if (document.querySelector("body > .brush-color-pop:not([hidden])")) return; // Paint closes its colors
    handled();
    if (ppalEscape()) return; // the palette panel steps back, then closes
    if (painting && paintState.picking) paintMode(paintState.mode);
    else if (pic.tool) picSetTool(pic.tool);
    else closePictures();
    return;
  }
  if (key === " ") { xsCompareHold(true); e.preventDefault(); return; }
  if (painting && ((key === "b" && paintState.mode !== "brush") || key === "g" || key === "l")) {
    handled();
    paintMode({ b: "brush", g: "fill", l: "line" }[key]);
    return;
  }
  const tool = PIC_TOOLS.find((t) => t.key === key);
  if (tool) { handled(); picSetTool(tool.id); return; }
  if (key === "[" || key === "]") { handled(); picNudgeSize(key === "]" ? 1 : -1); return; }
  if (["arrowleft", "arrowup", "arrowright", "arrowdown"].includes(key) && el?.tagName !== "INPUT") {
    handled();
    picStep(key === "arrowleft" || key === "arrowup" ? -1 : 1);
    return;
  }
  // the 3D tools' keys do nothing over a picture
  if (/^[a-z]$/.test(key)) handled();
}

window.addEventListener("keydown", picOnKey, { capture: true });

function initPictureEdit() {
  const frame = $("pic-frame");
  const img = $("pic-img");
  pic.compare = { button: xsCompareButton(), body: frame, view: frame };
  $("btn-edit-compare").before(pic.compare.button);
  const picture = () => img;
  const inpaintUrl = (target, id, look) => picTries.url(`${target}:${id}`, look);
  attachInlineZoomPan(frame, picture, null, picOnZoom, {
    externalBarHost: $("pic-cut-host"),
    pending: true,
    inpaintUrl,
    actions: { layers: "lowpoly.cutout_layers", save: "lowpoly.cutout_save", args: picSaveAction("outfit").args },
    pictureOffset: () => (pic.box ? [pic.box.left, pic.box.top] : [0, 0]),
  });
  attachPixelPaint(frame, picture, {
    externalBarHost: $("pic-paint-host"), save: picSaveAction, inpaintUrl, palette: picLooks.palette,
  });
  img.onload = () => picSync();
  new ResizeObserver(() => { picLayout(); picSync(); }).observe(frame);
  ps.on("pending.edit", picOnEdit);
  ps.on("pending", picOnPending);

  $("pic-rail").addEventListener("click", (e) => {
    const b = e.target.closest("[data-pic-tool]");
    if (b) picSetTool(b.dataset.picTool);
  });
  $("pic-view-controls").addEventListener("click", (e) => {
    const z = e.target.closest("[data-pic-zoom]");
    if (z) {
      if (z.dataset.picZoom === "fit") frame._resetZoom();
      else picZoomTo(Number(z.dataset.picZoom));
      return;
    }
    if (e.target.closest("#pic-checker")) { pic.checker = !pic.checker; picSync(); }
    if (e.target.closest("#pic-coverage")) { pic.coverage = !pic.coverage; picSync(); picSyncCoverage(); }
  });
}

// The outfit's pictures changed (a new state): a picture that is gone closes picture mode, or moves to the same
// view of the other set.
function picOnState() {
  picCover.outfit = null;
  // the steps of a picture that changed since don't fit it, unless their strokes still wait for Apply
  const waits = new Set(picPendingKeys());
  const urls = new Map(picItems().map((it) => [it.key, it.url]));
  for (const [key, st] of pic.steps) if (!waits.has(key) && urls.get(key) !== st.url) pic.steps.delete(key);
  if (pic.on && !picItem()) {
    const [target, id] = [pic.key.slice(0, pic.key.indexOf(":")), pic.key.split(":").pop()];
    const same = target === "view" && picItems().find((it) => it.target === "view" && String(it.idx) === id);
    if (same) {
      pic.key = same.key;
    } else {
      closePictures();
      return;
    }
  }
  picSync();
  picSyncCoverage();
}
/* ==== /PICTURE-EDIT ==== */
