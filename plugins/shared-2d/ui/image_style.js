// =========================================================================
// The Style tool of Concept, Sprites and the 3D screen's pictures: the sliders and how far they reach in a panel, the area they
// restyle, and Auto, Preview and Reset
// =========================================================================
// What the page that loads this file provides, as globals from its own scripts: xsEl, xsHud, uiState.busy and, from
// shared-2d, palette_panel.js, style_options.js, style_sliders.js and image_inpaint.js.

// What a Style tool keeps. A page may keep more beside it.
const pictureStyleState = () => ({
  keepEdits: true, outlineTag: "auto",
  panelOpen: true, values: {}, styleDenoise: 0.60, area: "whole", autoPreview: false, previewing: false,
});

const OUTLINE_CHOICES = [
  ["auto", "Auto"],
  ["black outline", "Black"],
  ["colored outline", "Colored"],
];

function mountPixelGenControls(prefix, state, onUpdate) {
  const host = document.getElementById(`${prefix}-gen-pixel-controls`);
  if (!host) return;
  if (!host.dataset.mountedPixelGen) {
    host.dataset.mountedPixelGen = "1";
    host.innerHTML =
      `<div class="tex-row">` +
        `<span class="tex-row-label">Outlines</span>` +
        `<span class="tex-seg" id="${prefix}-outline-tag" role="group" aria-label="Outlines"></span>` +
      `</div>`;
  }
  renderGenPixelTags(prefix, state, onUpdate);
}

function renderGenPixelTags(prefix, state, onChange) {
  const outlineBox = document.getElementById(`${prefix}-outline-tag`);
  if (outlineBox && typeof pxFillSeg === "function") {
    pxFillSeg(outlineBox, OUTLINE_CHOICES, state.outlineTag || "auto", (v) => {
      const previous = state.outlineTag;
      state.outlineTag = v;
      renderGenPixelTags(prefix, state, onChange);
      onChange(previous);
    });
  }
}

function pictureRedraw(state, row, changed, { alwaysKeep = () => false } = {}) {
  const fromPicture = (item = row()) => !!item && (item.seed == null || !!((item.edited_pixels || alwaysKeep()) && state.keepEdits));

  function keepEdits() {
    const item = row();
    if ((!item?.edited_pixels && !alwaysKeep()) || item?.seed == null) return null;
    const keep = xsEl("label", "check-row");
    const box = document.createElement("input");
    Object.assign(box, { type: "checkbox", checked: state.keepEdits, disabled: !!uiState.busy || state.previewing });
    box.onchange = () => {
      const keepEdits = state.keepEdits;
      state.keepEdits = box.checked;
      return changed("Keep edits", { keepEdits });
    };
    keep.title = "Restyle the picture with its painted and inpainted edits. Off redraws it from its seed, without them.";
    keep.append(box, "Keep edits");
    return keep;
  }

  return {
    fromPicture, keepEdits,
    options(host, pixel) {
      const keep = keepEdits();
      host.replaceChildren();
      if (keep) host.append(keep);
      if (row() && !fromPicture() && pixel) {
        const tags = xsEl("div");
        tags.id = "restyle-gen-pixel-controls";
        host.append(tags);
        mountPixelGenControls("restyle", state, (previous) => {
          if (previous !== state.outlineTag) changed("Outlines", { outlineTag: previous });
        });
      }
    },
  };
}

function pictureStrength(state, key, label, limits, auto, changed) {
  const [min, max] = limits;
  const fine = xsEl("span", "ssl-end ssl-left", "Fine");
  const coarse = xsEl("span", "ssl-end ssl-right", "Coarse");
  const input = document.createElement("input");
  Object.assign(input, { type: "range", className: "ssl-range", min, max, step: 0.05 });
  input.dataset.style = "strength";
  input.setAttribute("aria-label", label + ", fine to coarse");
  const syncStrength = () => {
    const v = state[key];
    input.value = String(v);
    input.disabled = !!uiState.busy;
    input.style.setProperty("--ssl-a", "0%");
    input.style.setProperty("--ssl-b", `${((v - min) / (max - min)) * 100}%`);
    input.style.setProperty("--ssl-o", "-10%");
    fine.classList.toggle("lit", v < 0.5);
    coarse.classList.toggle("lit", v > 0.6);
  };
  input.oninput = () => { state[key] = parseFloat(input.value); syncStrength(); changed?.(); };
  input.onchange = () => auto();
  const track = xsEl("div", "ssl-row");
  track.append(fine, input, coarse);
  const strength = xsEl("div", "tex-row");
  strength.append(xsEl("span", "tex-row-label", label), track);

  syncStrength();
  return { el: strength, sync: syncStrength };
}

// A page's Style tool. It opens on a picture by its key, "<target>:<id>".
//   state                            pictureStyleState() with the project's sliders (withProjectSliders)
//   frame(), picture(), addStep()    pictureMask's
//   host(), view()                   the options row's element for the bar, and the view the panel opens in
//   redraw()                         shows the page's controls and picture again, and calls the tool's sync()
//   pixel()                          whether the Pixel Art LoRA's sliders show
//   saved()                          the values the picture has: where the sliders' fill starts
//   fromPicture()                    whether it is restyled from its pixels: only then strength and area count
//   status()                         { moved: the sliders ask for a restyle, matches: the shown preview is that
//                                    restyle, reroll: it can be drawn again with another seed }, and on a page that
//                                    keeps its previews as tries { triesCount, tryIdx }
//   preview(args)                    draws it, with args { mask_b64, seed } where they apply: whether it did
//   released({ before, after })      it was let go: update the preview
//   reset()                          back to the saved values
//   changed(), listChanged()         a slider is moving, one was added or removed: what else follows it, if anything
//   switchTry(delta), keep()         on a page that keeps its previews as tries
function pictureStyle(page) {
  const { state } = page;
  const tool = { key: null, size: null, panel: null, bar: null };
  const area = pictureMask({ ...page, what: "Style area", color: "rgba(90, 200, 170, 0.5)", sync: page.redraw });

  const needsPaint = () => tool.key && painted() && !area.has(tool.key);

  async function preview() {
    if (uiState.busy || state.previewing || needsPaint()) return;
    const { reroll } = page.status();
    state.previewing = true;
    page.redraw();
    try {
      const done = await page.preview({
        ...(tool.key && painted() ? { mask_b64: area.b64() } : {}),
        ...(reroll ? { seed: Math.floor(Math.random() * 2147483647) } : {}),
      });
      if (done) area.show(false);
    } finally {
      state.previewing = false;
      page.redraw();
    }
  }

  // With Auto on, a change is previewed as it is made.
  function auto(status = page.status, draw = preview) {
    const { moved, matches } = status();
    if (state.autoPreview && moved && !matches) return draw();
  }

  function toggleAuto(status, draw) {
    state.autoPreview = !state.autoPreview;
    ps.preferences.set("styleAutoPreview", state.autoPreview ? "1" : "0").catch(() => {});
    page.redraw();
    return auto(status, draw);
  }
  ps.preferences.get("styleAutoPreview").then((saved) => {
    state.autoPreview = saved === "1";
    sync();
  }).catch(() => {});

  // Auto and Preview, for a bar or a panel: { auto, run, sync }.
  function previewButtons(status = page.status, draw = preview) {
    const autoButton = xsHud("Auto", () => toggleAuto(status, draw));
    autoButton.dataset.style = "auto";
    autoButton.title = "Preview each change";
    const run = xsHud("Preview", draw);
    run.dataset.style = "preview";
    run.dataset.lockBusy = "";
    const syncButtons = () => {
      const { moved, matches, reroll } = status();
      const wanted = moved && !matches;
      autoButton.classList.toggle("active", state.autoPreview);
      autoButton.setAttribute("aria-pressed", String(state.autoPreview));
      const missing = needsPaint();
      run.textContent = missing ? "Paint an area" : state.previewing ? "Updating…" : reroll ? "Reroll" : state.autoPreview && !wanted ? "Auto-preview" : "Preview";
      run.disabled = !!uiState.busy || state.previewing || missing || !(wanted || reroll);
      run.classList.toggle("primary", !run.disabled);
    };
    syncButtons();
    return { auto: autoButton, run, sync: syncButtons };
  }

  const painted = () => state.area === "painted" && page.fromPicture();

  function keepButton() {
    const button = xsHud("Keep", () => page.keep());
    button.dataset.style = "keep";
    return button;
  }

  // How much of the picture the sliders may change: Fine keeps its details, Coarse lets them reach further.
  function strengthField() {
    const el = xsEl("div", "ssl ssl-single");
    const strength = pictureStrength(state, "styleDenoise", "Restyle", [0.30, 0.80], auto, sync);
    const choices = xsEl("span", "tex-seg");
    choices.setAttribute("role", "group");
    choices.setAttribute("aria-label", "Area to restyle");
    const areaRow = xsEl("div", "tex-row");
    areaRow.append(xsEl("span", "tex-row-label", "Area"), choices);
    el.append(strength.el, areaRow);
    return {
      el,
      sync() {
        strength.sync();
        pxFillSeg(choices, [["whole", "Whole"], ["painted", "Painted"]], state.area, (v) => { state.area = v; page.redraw(); });
      },
    };
  }

  function buildPanel() {
    const el = xsEl("aside", "ppal style-panel");
    el.setAttribute("aria-label", "Style");
    const summary = xsEl("span", "ppal-nm");
    const current = xsEl("div", "ppal-scope-cur");
    current.append(summary);
    const scope = xsEl("div", "ppal-scope");
    scope.append(xsEl("span", "ppal-scope-kicker", "Style"), current);
    const hide = xsHud("✕", togglePanel, "ppal-ib");
    hide.title = "Hide panel";
    hide.setAttribute("aria-label", "Hide panel");
    const head = xsEl("div", "ppal-head");
    head.append(scope, hide);

    const sliderHost = xsEl("div");
    const sliders = mountStyleSliders(sliderHost, state, {
      pixel: page.pixel,
      reset: page.reset,
      moved: () => page.status().moved,
      origin: (id) => page.saved()[id] ?? 0,
      onInput: () => { page.changed?.(); sync(); },
      onCommit: page.released,
      onList: () => { page.listChanged?.(); sync(); },
    });
    const strength = strengthField();
    const body = xsEl("div", "ppal-body");
    const options = xsEl("div", "ssl");
    const settings = xsEl("div", "ssl ssl-settings");
    settings.append(options, strength.el);
    body.append(sliderHost, settings);

    const buttons = previewButtons();
    const keep = keepButton();
    const foot = xsEl("div", "ppal-foot style-actions");
    foot.append(buttons.auto, keep, buttons.run);
    el.append(head, body, foot);
    return { el, summary, sliders, settings, options, strength, buttons, keep };
  }

  function buildBar() {
    const bar = ps.ui.inpaintBar({
      ...area.controls, panelLabel: "Panel", panelTitle: "Show or hide Style panel",
      onTogglePanel: togglePanel,
      onSwitchTry: page.switchTry,
    });
    const buttons = previewButtons();
    const reset = xsHud("Reset", () => page.reset());
    reset.title = "Reset style";
    const keep = keepButton();
    // the panel's buttons, for while it is hidden
    bar.el.firstChild.after(reset, buttons.auto, buttons.run, keep);
    return { ...bar, buttons, reset, keep };
  }

  function togglePanel() {
    state.panelOpen = !state.panelOpen;
    if (state.panelOpen) ppalClose();
    page.redraw();
  }

  // `size` is the picture's { width, height }, for a page that shows another one until it has loaded.
  function open(key, size) {
    if (key !== tool.key) {
      ppalClose();
      tool.panel ??= buildPanel();
      tool.bar ??= buildBar();
      page.host().replaceChildren(tool.bar.el);
      page.view().appendChild(tool.panel.el);
    }
    Object.assign(tool, { key, size });
    sync();
  }

  function close() {
    if (!tool.key) return;
    tool.key = null;
    tool.panel.el.remove();
    page.host().replaceChildren();
    sync();
  }

  // Every control of the open tool, from the state.
  function sync() {
    const { key, size, panel, bar } = tool;
    page.host().hidden = !key;
    page.view().classList.toggle("style-panel-open", !!key && state.panelOpen);
    if (!key) return area.close();
    const brush = painted();
    if (brush) area.open(key, size);
    else area.close();
    const status = page.status();
    const busy = !!uiState.busy || state.previewing;
    panel.el.hidden = !state.panelOpen;
    panel.summary.textContent = styleSummary(state.values, styleSlidersFor(state.list, page.pixel()));
    panel.sliders.render();
    page.options?.(panel.options, page.pixel());
    panel.options.hidden = !panel.options.childElementCount;
    panel.strength.el.hidden = !page.fromPicture();
    panel.settings.hidden = panel.options.hidden && panel.strength.el.hidden;
    panel.strength.sync();
    bar.update({ triesCount: status.triesCount, tryIdx: status.tryIdx, ...area.state(), brush, panelOpen: state.panelOpen, busy });
    bar.reset.hidden = bar.buttons.auto.hidden = bar.buttons.run.hidden = state.panelOpen;
    bar.reset.disabled = busy || !status.moved;
    panel.buttons.sync();
    bar.buttons.sync();
    for (const keep of [panel.keep, bar.keep]) {
      keep.hidden = !status.triesCount;
      keep.disabled = busy;
    }
    bar.keep.hidden ||= state.panelOpen;
  }

  function clear() {
    close();
    area.clear();
  }

  return { active: () => !!tool.key, open, close, sync, preview, auto, previewButtons, forget: area.forget, clear };
}

// A Style tool whose restyles are tries like Inpaint's (image_inpaint.js): one starts from the picture with its strokes
// and lies under what is painted after it. The sliders' middle is the picture as it is, so nothing is stored per
// picture.
//   frame(), picture(), view(), redraw(), addStep(), host(), pixel()   pictureStyle's
//   tries                       the page's inpaintTries
//   key()                       the open picture's
//   run(key, args, base)        the job, args styleRequest's and { denoise, mask_b64, seed }. base is what the restyle
//                               starts from (inpaintTries' base)
//   entry(out)                  what else a try keeps of the job's result
//   takeStep(key, go, edits)    makes one undo step: go(-1) and the edits' `before` take it back, go(1) and their
//                               `after`, which it puts in now, bring it back
function pictureRestyle(page) {
  const { tries } = page;
  const state = withProjectSliders(pictureStyleState());
  const sliders = () => styleSlidersFor(state.list, page.pixel());
  let selected;
  const source = () => {
    const key = page.key();
    if (key !== selected) {
      selected = key;
      state.keepEdits = true;
      state.outlineTag = "auto";
    }
    const item = page.item?.();
    if (!item?.can_redraw) return {};
    const { drawn, kept } = tries.base(key, page.paletteActive() ? "Palette" : "Style");
    return { seed: item.seed, edited_pixels: !!(drawn || kept || item.edited_pixels) };
  };
  const redraw = pictureRedraw(state, source, async () => {
    page.redraw();
    if (page.paletteActive?.()) await page.paletteChanged();
    else await tool.auto();
  }, { alwaysKeep: () => !!page.paletteActive?.() });
  const outline = () => redraw.fromPicture() ? "auto" : state.outlineTag;
  const moved = () => outline() !== "auto" || styleValuesDiffer(state.values, {}, sliders());

  // The settings of the shown restyle, if any.
  function made() {
    const draft = tries.draft(page.key(), "Style");
    return draft && draft.tries[draft.idx].style;
  }

  // The sliders say how the shown restyle was drawn; without one they are in the middle.
  function follow() {
    const style = made();
    state.values = { ...style?.values };
    source();
    if (style) Object.assign(state, { styleDenoise: style.denoise, keepEdits: style.keepEdits, outlineTag: style.outlineTag });
    tool.sync();
  }

  // Returning to the middle can remove a pending restyle. Only that changes the picture.
  function step(before, after) {
    if (moved()) return;
    const go = (dir) => {
      const settings = dir < 0 ? before : after;
      Object.assign(state, settings, { values: { ...settings.values } });
      tool.sync();
    };
    const edits = tries.dropStep(page.key(), "Style");
    if (edits.length) return page.takeStep(page.key(), go, edits);
  }

  async function preview(tool, args, label, style) {
    const key = page.key();
    const base = tries.base(key, tool);
    if (page.item?.()?.can_redraw) {
      args.use_img2img = redraw.fromPicture();
      if (!args.use_img2img) {
        args.outline_tag = outline();
        delete args.denoise;
      }
    }
    const out = await pictureJob("Updating style…", "style", () => page.run(key, args, base));
    if (!out) return false;
    await tries.add(key, {
      ...pictureTry(out), tool, base, style, label, palette: args.palette_swap || base.kept?.palette, ...page.entry?.(out),
    });
    return true;
  }

  const tool = pictureStyle({
    ...page,
    state,
    saved: () => ({}),
    ...redraw,
    status: () => {
      const style = made();
      const draft = tries.draft(page.key(), "Style");
      const matches = !!style && style.fromPicture === redraw.fromPicture() && style.outlineTag === outline()
        && (!style.fromPicture || style.denoise === state.styleDenoise) && !styleValuesDiffer(state.values, style.values, sliders());
      return { moved: moved(), matches, reroll: redraw.fromPicture() && moved() && matches, triesCount: draft?.tries.length || 0, tryIdx: draft?.idx || 0 };
    },
    // The result waits on the picture it was started on, whichever shows when it ends.
    preview: async (args) => {
      const { values, list, styleDenoise: denoise } = state;
      return preview("Style", { ...styleRequest(values, list), denoise, ...args }, styleSummary(values, sliders()), {
        values: { ...values }, denoise, fromPicture: redraw.fromPicture(), keepEdits: state.keepEdits, outlineTag: outline(),
      });
    },
    released: async ({ before, after }) => {
      await step({ values: before }, { values: after });
      await tool.auto();
    },
    reset: () => {
      const before = { values: state.values, outlineTag: state.outlineTag };
      const after = { values: {}, outlineTag: "auto" };
      Object.assign(state, after);
      return step(before, after);
    },
    switchTry: async (delta) => {
      if (!tries.canStep(page.key(), delta)) return;
      await tries.step(page.key(), delta);
      follow();
      page.redraw();
    },
    keep: async () => {
      if (uiState.busy) return;
      tool.forget(page.key());
      await tries.keep(page.key());
      follow();
      page.redraw();
    },
  });

  return {
    ...tool,
    ...redraw,
    resetPalette(key) {
      const edits = tries.dropStep(key, "Palette");
      if (edits.length) return page.takeStep(key, () => {}, edits);
    },
    palette: (palette_swap, denoise) => preview("Palette", { palette_swap, denoise }, "", null),
    open(key, size) {
      follow();
      tool.open(key, size);
    },
    // Applied: the restyles are in the saved pictures now.
    forget(keys) {
      keys.forEach(tool.forget);
      if (keys.includes(page.key())) {
        selected = null;
        follow();
      }
    },
  };
}
