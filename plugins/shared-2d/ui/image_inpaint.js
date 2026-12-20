// =========================================================================
// The Inpaint tool of Concept, Sprites and the 3D screen's pictures, and what it shares with the Style tool
// (image_style.js): the tries that wait for Apply, and the brush that paints an area over a picture
// =========================================================================
// What the page that loads this file provides, as globals from its own scripts: xsEl, xsHud, ppalClose
// (palette_panel.js), pictureDocs and pictureEditUrl (image_cutout.js), uiState.busy, setBusy(on, label, kind), toast,
// isAbortError and notifyStopped.

// What a picture tool's job made, or null when it was stopped or failed (and said so).
async function pictureJob(label, kind, start) {
  setBusy(true, label, kind);
  try {
    const out = await start();
    if (!out.interrupted) return out;
    notifyStopped();
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
  }
  return null;
}

// The prompt a pass adds its own to: what the concept was drawn from.
const inpaintBasePrompt = (meta, character) =>
  [meta?.appearance_tags ?? character?.appearance_tags, meta?.prompt].map((s) => String(s ?? "").trim()).filter(Boolean).join(", ");

// The bar's switch for drawing with the project's style references, or null when it has none. `tool` holds
// useStyleRefs.
function inpaintRefsButton(tool, count) {
  if (!count) return null;
  const button = xsHud("Style ref", () => {
    tool.useStyleRefs = !tool.useStyleRefs;
    sync();
  });
  const sync = () => {
    button.classList.toggle("active", tool.useStyleRefs);
    button.setAttribute("aria-pressed", String(tool.useStyleRefs));
  };
  button.title = "Draw with the project's style references";
  sync();
  return button;
}

// A try as a job returns it.
const pictureTry = ({ image_b64, restore_b64, seed, pixel_lora_file }) => ({
  pixel_lora_file,
  imageB64: image_b64, url: inpaintPng(image_b64), restoreUrl: inpaintPng(restore_b64), seed: seed ?? null,
});

// One page's redrawn pictures (Inpaint, Style, Palette), by picture "<target>:<id>". A picture stacks the passes that were kept,
// then the tries of the next one; the one that shows is its pending edit, "inpaint:<target>:<id>". The tries of a pass
// are one tool's: to another tool the shown one is the picture, and its own first try keeps it.
//   screen        the screen its pending edits belong to
//   save(target)  how the page stores a try, { action, args(target, id, entry, edit) }, edit its pending edit's key
//   redraw(key)   shows the picture again
// An entry is { imageB64, url, restoreUrl (its colors under the cutout, or null), tool, label, base } and what the page
// adds.
function inpaintTries({ screen, save, redraw }) {
  const docs = new Map(); // picture -> { passes, n (passes that count), draft: { tries, idx } | null, snaps, rev }

  const shown = (doc) => (doc?.draft ? doc.draft.tries[doc.draft.idx] : doc?.passes[doc.n - 1]) || null;

  const draftOf = (key, tool) => {
    const draft = docs.get(key)?.draft;
    return draft?.tries[0].tool === tool ? draft : null;
  };

  // The shown try joins the passes, and the next one starts from it.
  function keepShown(doc) {
    doc.passes = [...doc.passes.slice(0, doc.n), shown(doc)];
    doc.n = doc.passes.length;
    doc.draft = null;
  }

  // A pending value crosses to the host as JSON, so it names a snapshot kept here.
  function snapshot(doc, draft = doc.draft) {
    const rev = ++doc.rev;
    doc.snaps.set(rev, { passes: doc.passes.slice(0, doc.n), n: doc.n, draft: draft && { ...draft, tries: draft.tries.slice() } });
    return { rev };
  }

  // The picture's strokes as they count now: [{ key (their pending edit), value }].
  function strokesOf(key) {
    const doc = pictureDocs.get(key);
    return Object.keys(doc?.edits || {}).filter((tool) => doc.edits[tool].n)
      .map((tool) => ({ key: `${tool}:${key}`, value: pictureStrokesValue(doc, tool) }));
  }

  function restore(key, value) {
    const doc = docs.get(key);
    if (doc) {
      const snap = value && doc.snaps.get(value.rev);
      Object.assign(doc, snap
        ? { passes: snap.passes.slice(), n: snap.n, draft: snap.draft && { ...snap.draft, tries: snap.draft.tries.slice() } }
        : { passes: [], n: 0, draft: null });
    }
    redraw(key);
  }

  function pend(key, label) {
    const at = key.indexOf(":");
    const [target, id, pendingKey] = [key.slice(0, at), key.slice(at + 1), `inpaint:${key}`];
    const doc = docs.get(key);
    const { action, args } = save(target);
    return ps.pending.add({
      key: pendingKey, screen, item: id, label, value: snapshot(doc), previous: null, action,
      args: (v) => args(target, id, shown(doc.snaps.get(v.rev)), pendingKey),
      show: (v) => restore(key, v),
    });
  }

  return {
    get: (key) => docs.get(key) || null,
    entry: (key) => shown(docs.get(key)),
    // The tries of a tool's next pass: { tries, idx }, or null.
    draft: draftOf,
    // What a tool's next try is drawn from: { drawn: the picture's URL with its strokes, kept: the entry under them }, each
    // null without one, and those `strokes`. A reroll starts where the first try did.
    base(key, tool) {
      const at = key.indexOf(":");
      return draftOf(key, tool)?.tries[0].base
        || { drawn: pictureEditUrl(key.slice(0, at), key.slice(at + 1)), kept: shown(docs.get(key)), strokes: strokesOf(key) };
    },
    url(key, look = "processed") {
      const entry = shown(docs.get(key));
      return entry && (look === "raw" ? entry.restoreUrl || entry.url : entry.url);
    },
    keys: () => [...docs.keys()].filter((key) => shown(docs.get(key))),
    add(key, entry) {
      if (!docs.has(key)) docs.set(key, { passes: [], n: 0, draft: null, snaps: new Map(), rev: 0 });
      const doc = docs.get(key);
      if (doc.draft && !draftOf(key, entry.tool)) keepShown(doc);
      const tries = [...(doc.draft?.tries || []), entry];
      doc.draft = { tries, idx: tries.length - 1 };
      return pend(key, `${entry.tool} ${entry.label}`.trim());
    },
    // The try before or after the shown one: whether there is one.
    canStep(key, delta) {
      const draft = docs.get(key)?.draft;
      return !!draft?.tries[draft.idx + delta];
    },
    step(key, delta) {
      const { draft } = docs.get(key);
      draft.idx += delta;
      return pend(key, `${draft.tries[0].tool} try ${draft.idx + 1}`);
    },
    keep(key) {
      const doc = docs.get(key);
      const { tool } = shown(doc);
      keepShown(doc);
      return pend(key, `Keep ${tool} pass ${doc.n}`);
    },
    // The edits of the undo step that `edit`, a "pending.edit", makes. A try was drawn from the picture with its
    // strokes: they leave with its step, and come back when it is undone.
    editStep(edit) {
      const key = edit.key.replace(/^inpaint:/, "");
      const strokes = key !== edit.key && docs.get(key)?.draft ? strokesOf(key) : [];
      return [{ key: edit.key, before: edit.before, after: edit.value }, ...strokes.map((s) => ({ key: s.key, before: s.value, after: null }))];
    },
    // The edits that take a tool's tries away: the picture is the one they were drawn from again, with its strokes.
    dropStep(key, tool) {
      const draft = draftOf(key, tool);
      if (!draft) return [];
      const doc = docs.get(key);
      const pendingKey = `inpaint:${key}`;
      const strokes = new Map(strokesOf(key).map((s) => [s.key, { key: s.key, before: s.value, after: null }]));
      for (const { key: k, value } of draft.tries[0].base.strokes) strokes.set(k, { before: null, ...strokes.get(k), key: k, after: value });
      return [{ key: pendingKey, before: ps.pending.value(pendingKey), after: doc.n ? snapshot(doc, null) : null }, ...strokes.values()];
    },
    // Applied: the try is in the saved picture now.
    forget(keys) {
      (keys || []).filter((k) => k.startsWith("inpaint:")).forEach((k) => docs.delete(k.slice("inpaint:".length)));
    },
    clear: () => docs.clear(),
  };
}

// The area painted over a page's pictures, for its Inpaint or Style tool: one for each picture, all with one brush. It
// lies on the picture's own pixels (up to 256 a side), so its edges stay on pixel boundaries.
//   frame(), picture()      the frame's element and the picture's in it
//   addStep(key, what, go)  an undo step of a picture's area: go(-1) takes it back, go(1) brings it back
//   what, color             what its undo steps are called, and the area's color
//   sync()                  the tool's controls, after the area changed
function pictureMask({ frame, picture, addStep, what, color, sync }) {
  const masks = new Map(); // picture -> its area, Uint8Array; none when nothing is painted
  let open = null; // { key, brush, overlay, observers }
  let mode = "paint";
  let size = 10;
  let shown = true;

  // Over the picture as it shows in its frame: fitted, zoomed and panned.
  function layout() {
    const img = picture();
    if (!open || !img || img.hidden || !img.naturalWidth) return;
    const r = img.getBoundingClientRect();
    const fr = frame().getBoundingClientRect();
    if (!r.width || !r.height) return;
    const k = Math.min(r.width / img.naturalWidth, r.height / img.naturalHeight);
    const w = img.naturalWidth * k;
    const h = img.naturalHeight * k;
    Object.assign(open.overlay.style, {
      left: `${r.left - fr.left + (r.width - w) / 2}px`,
      top: `${r.top - fr.top + (r.height - h) / 2}px`,
      width: `${w}px`,
      height: `${h}px`,
    });
  }

  function show(on) {
    shown = on;
    if (open) open.brush.el.style.opacity = on ? "1" : "0";
  }

  function set(key, mask) {
    if (mask.some(Boolean)) masks.set(key, mask.slice());
    else masks.delete(key);
    if (key === open?.key) {
      open.brush.setMask(mask);
      show(true);
    }
    sync();
  }

  function step(key, before, after) {
    set(key, after);
    addStep(key, what, (dir) => set(key, dir < 0 ? before : after));
  }

  function close() {
    if (!open) return;
    open.observers.forEach((o) => o.disconnect());
    open.brush.destroy();
    open.overlay.remove();
    frame().classList.remove("is-inpaint-open");
    open = null;
  }

  return {
    // Opens the brush on a picture. width and height are its own, for a page that shows another one until it has loaded.
    open(key, { width, height } = {}) {
      if (key === open?.key) return;
      close();
      const img = picture();
      const [w, h] = [width || img.naturalWidth, height || img.naturalHeight];
      const side = (px) => Math.max(16, px * Math.min(1, 256 / Math.max(w, h)));
      const brush = ps.ui.pixelBrush({
        width: side(w), height: side(h), color, size, mode,
        onStroke: ({ before, after }) => step(key, before.slice(), after.slice()),
      });
      const mask = masks.get(key);
      if (mask?.length === brush.width * brush.height) brush.setMask(mask);
      brush.el.addEventListener("pointerdown", () => { show(true); sync(); });
      const overlay = xsEl("div", "picture-mask");
      overlay.appendChild(brush.el);
      frame().appendChild(overlay);
      frame().classList.add("is-inpaint-open"); // the shared zoom leaves the left button to the brush
      const moved = new MutationObserver(layout);
      moved.observe(img, { attributes: true, attributeFilter: ["style", "src", "class"] });
      const resized = new ResizeObserver(layout);
      resized.observe(frame());
      if (!img.complete) img.addEventListener("load", layout, { once: true });
      open = { key, brush, overlay, observers: [moved, resized] };
      show(true);
      requestAnimationFrame(layout);
    },
    close,
    show,
    has: (key) => masks.has(key),
    b64: () => open.brush.toPngDataUrl().split(",")[1],
    // The area is in the picture now, or the next one is painted on it.
    forget(key) {
      masks.delete(key);
      if (key !== open?.key) return;
      open.brush.clear();
      show(true);
    },
    clear: () => masks.clear(),
    // The brush's part of the tool's bar, ps.ui.inpaintBar: its options, and what its update() takes.
    controls: {
      size, sizeMax: 64, sizeStep: 2,
      onMode: (next) => { mode = next; open?.brush.setMode(mode); show(true); sync(); },
      onSize: (next) => { size = next; open?.brush.setSize(size); },
      onToggleMask: () => { show(!shown); sync(); },
      onClear: () => { const mask = open.brush.getMask().slice(); step(open.key, mask, new Uint8Array(mask.length)); },
    },
    state: () => ({ mode: open ? mode : "none", size, showMask: !!open && shown, hasMask: masks.has(open?.key) }),
  };
}

// A page's Inpaint tool. It opens on a picture by its key, "<target>:<id>".
//   screen, save, redraw    inpaintTries'
//   frame(), picture()      pictureMask's
//   host(), view()          the options row's element for the bar, and the view the panel opens in
//   basePrompt(key)         the prompt a pass adds its own to
//   styleRefs()             how many style references the project has, where passes can use them
//   run(key, args, base)    the job, args { mask_b64, prompt, negative, base_prompt, denoise, use_style_refs }. base is
//                           what the pass starts from (inpaintTries' base)
//   entry(out)              what else a try keeps of the job's result
//   addStep(key, what, go)  an undo step of the painted area: go(-1) takes it back, go(1) brings it back
//   copied(out, keys)       after Save as Copy, on a page that has it
// A page with a card for the words has no panel. Its host() is the card's element, where the bar stays while another tool
// is on:
//   words()                 the card's { prompt, negative, denoise }
//   key()                   the picture the card is about, or null: no bar then
//   changed()               the area, the tries or the base prompt changed
function pictureInpaint(page) {
  const inCard = !!page.words;
  const tool = {
    key: null, // the picture it is open on
    panel: null,
    bar: null,
    refs: null, // the bar's switch for the style references
    panelOpen: true,
    denoise: 0.75,
    prompt: "",
    negative: "",
    basePrompt: null, // null: the picture's own
    ownPrompt: "",
    useStyleRefs: true,
  };
  const words = () => page.words?.() || tool;
  const basePrompt = (key) => tool.basePrompt ?? page.basePrompt(key);
  function setBasePrompt(text) {
    tool.basePrompt = text;
    sync();
  }
  const redraw = (key) => { page.redraw(key); sync(); };
  const tries = inpaintTries({ ...page, redraw });
  const area = pictureMask({ ...page, what: "Inpaint area", color: "rgba(255, 110, 70, 0.55)", sync });

  function buildPanel() {
    tool.panel = ps.ui.inpaintPanel({
      showHeader: false, denoise: tool.denoise,
      onPrompt: (v) => { tool.prompt = v; },
      onNegative: (v) => { tool.negative = v; },
      onBasePrompt: setBasePrompt,
      onResetBase: () => setBasePrompt(null),
      onDenoise: (v) => { tool.denoise = v; },
      onSubmit: run,
      onKeepNext: keep,
    });
    // the panel's buttons, for while it is hidden: beside its own button, where a narrow bar still shows them
    tool.bar.run = xsHud("Generate", run, "primary");
    tool.bar.el.firstChild.after(tool.bar.run, tool.bar.keep);
  }

  function build() {
    tool.bar = ps.ui.inpaintBar({
      ...area.controls,
      ...(!inCard && { onTogglePanel: () => { tool.panelOpen = !tool.panelOpen; sync(); page.redraw(tool.key); } }),
      onSwitchTry: (delta) => tries.canStep(tool.key, delta) && tries.step(tool.key, delta).then(() => redraw(tool.key)),
    });
    tool.bar.keep = xsHud("Keep", keep);
    tool.bar.keep.title = "Keep this try, to paint another area";
    if (inCard) tool.bar.el.append(tool.bar.keep);
    else buildPanel();
  }

  // `size` is the picture's { width, height }, for a page that shows another one until it has loaded.
  function open(key, size) {
    if (key === tool.key) return sync();
    close();
    if (!inCard) ppalClose();
    const ownPrompt = page.basePrompt(key);
    if (ownPrompt !== tool.ownPrompt) Object.assign(tool, { ownPrompt, basePrompt: null });
    area.open(key, size);
    area.show(!tries.draft(key, "Inpaint"));
    tool.key = key;
    if (!tool.bar) build();
    tool.refs?.remove();
    tool.refs = inpaintRefsButton(tool, page.styleRefs?.());
    if (tool.refs) tool.bar.el.append(tool.refs);
    page.host().replaceChildren(tool.bar.el);
    if (tool.panel) page.view().appendChild(tool.panel.el);
    sync();
  }

  function close() {
    if (!tool.key) return;
    area.close();
    tool.key = null;
    if (!inCard) {
      tool.panel.el.remove();
      page.host().replaceChildren();
    }
    sync();
  }

  // Every control of the open tool, from the state.
  function sync() {
    const key = inCard ? page.key() : tool.key;
    const { panel, bar, panelOpen } = tool;
    page.host().hidden = !key;
    page.changed?.();
    if (panel) page.view().classList.toggle("inpaint-panel-open", !!key && panelOpen);
    if (!key || !bar) return;
    const doc = tries.get(key);
    const draft = tries.draft(key, "Inpaint");
    const drafts = draft?.tries || [];
    const busy = !!uiState.busy || !tool.key; // the tries are this tool's, so they wait while another one is on
    const counts = { triesCount: drafts.length, tryIdx: draft?.idx || 0, busy };
    bar.update({ ...counts, ...area.state(), panelOpen });
    bar.keep.hidden = (!!panel && panelOpen) || !drafts.length;
    bar.keep.disabled = busy;
    if (!panel) return;
    const hasMask = area.has(key);
    const own = page.basePrompt(key);
    panel.el.hidden = !panelOpen;
    panel.update({
      ...counts, prompt: tool.prompt, negative: tool.negative, denoise: tool.denoise,
      basePrompt: basePrompt(key), basePromptDefault: own, canGenerate: hasMask,
      passes: (doc?.passes.slice(0, doc.n) || []).map((pass) => ({ prompt: pass.label })),
      activeTry: draft ? { prompt: drafts[draft.idx].label } : null,
    });
    bar.run.hidden = panelOpen;
    bar.run.textContent = drafts.length ? "Reroll" : "Generate";
    bar.run.disabled = busy || !hasMask;
  }

  async function keep() {
    const { key } = tool;
    if (uiState.busy || !tries.draft(key, "Inpaint")) return;
    area.forget(key);
    await tries.keep(key);
    redraw(key);
  }

  // The result waits on the picture the pass was started on, whichever shows when it ends.
  async function run() {
    const { key } = tool;
    if (!key || uiState.busy || !area.has(key)) return;
    const base = tries.base(key, "Inpaint");
    const prompt = words().prompt.trim();
    const negative = words().negative.trim();
    const args = {
      mask_b64: area.b64(), // now: the brush closes with the picture
      prompt, negative, base_prompt: basePrompt(key), denoise: words().denoise,
      ...(page.styleRefs?.() ? { use_style_refs: tool.useStyleRefs } : {}),
    };
    const out = await pictureJob("Inpainting picture…", "inpaint", () => page.run(key, args, base));
    if (!out) return;
    area.show(false);
    await tries.add(key, {
      ...pictureTry(out), tool: "Inpaint", palette: base.kept?.palette,
      base, prompt, label: prompt || (negative ? `Remove ${negative}` : ""), ...page.entry?.(out),
    });
    redraw(key);
    return out;
  }

  // The shown try as a picture of its own; the one it was drawn on stays as saved.
  async function saveCopy(key) {
    const entry = tries.entry(key);
    if (!entry || uiState.busy) return;
    const at = key.indexOf(":");
    const { action, args } = page.save(key.slice(0, at));
    const out = await pictureJob("Saving a copy…", "inpaint", async () => ps.runJob("Saving a copy…", action,
      { ...await args(key.slice(0, at), key.slice(at + 1), entry), as_copy: true }, { toast: false, rethrow: true, syncState: false }));
    if (!out) return;
    const keys = [`inpaint:${key}`];
    await ps.pending.drop(keys);
    forget(keys);
    await page.copied(out, keys);
    toast("Saved a copy.");
  }

  // Applied or gone: their tries and areas, by the keys of their pending edits.
  function forget(keys) {
    tries.forget(keys);
    keys.filter((k) => k.startsWith("inpaint:")).forEach((k) => area.forget(k.slice("inpaint:".length)));
  }

  function clear() {
    close();
    tries.clear();
    area.clear();
    tool.basePrompt = null;
  }

  return { tries, active: () => !!tool.key, hasArea: area.has, basePrompt, setBasePrompt, open, close, sync, run, saveCopy, forget, clear };
}

const inpaintPng = (b64) => (b64 ? `data:image/png;base64,${b64}` : null);
