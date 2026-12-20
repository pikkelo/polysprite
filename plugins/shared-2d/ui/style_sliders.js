/* Style sliders: each slider runs between two ends described in words, or from nothing to one word
   (a one-way slider such as "rough"). The project keeps its own list, starting from two defaults the
   user may remove; the Pixel Art LoRA's two axes come on top with Pixel Art on and can't be removed.
   A page provides, as globals from its own scripts: uiState.styleSliders (the saved list), STYLE_SLIDERS_ACTION (the
   action that saves it), xsEl, xsHud and toast. */

const PIXEL_STYLE_MAX = 3;
const STYLE_SLIDER_MAX = 2.5;
const STYLE_SLIDER_STEP = 0.25;

// `look` and `render` are the Pixel Art LoRA's own axes: the backend sends them as prompt tags.
const PIXEL_STYLE_SLIDERS = [
  { id: "look", left: "Game asset", right: "Illustration", pixel: true },
  { id: "render", left: "Simplified", right: "Layered", pixel: true },
];

function styleSliderMax(s) {
  return s.max ?? (s.pixel ? PIXEL_STYLE_MAX : STYLE_SLIDER_MAX);
}

function styleSliderMin(s) {
  return s.min ?? (s.left ? -styleSliderMax(s) : 0);
}

function clampPixelStyle(v) {
  return clampStyleSlider(v, PIXEL_STYLE_MAX);
}

function clampStyleSlider(v, max = STYLE_SLIDER_MAX) {
  const n = parseFloat(v);
  if (!Number.isFinite(n)) return 0;
  return Math.round(Math.max(-max, Math.min(max, n)) * 100) / 100;
}

function styleSliderId(left, right) {
  return `${(left || "").trim().toLowerCase()}|${right.trim().toLowerCase()}`;
}

// Gives `state` the project's slider list, with ids for the UI: every card and panel of a page shows and edits that one.
function withProjectSliders(state) {
  return Object.defineProperty(state, "list", {
    get: () => (uiState.styleSliders || []).map((s) => ({ ...s, id: styleSliderId(s.left, s.right) })),
    set: (list) => {
      uiState.styleSliders = list.map(({ left, right, words }) => ({ left, right, ...(words ? { words } : {}) }));
      ps.call(STYLE_SLIDERS_ACTION, { sliders: uiState.styleSliders }).catch((err) => toast(err.message, true));
    },
  });
}

// The Pixel Art LoRA's axes act on a picture drawn with it, and on an upload, which is restyled with it.
function styleIsPixel(row) {
  const { seed, meta } = row || {};
  if (seed == null || meta?.lora_file === undefined) return true;
  return isInternalPixelLoraFile(meta.lora_file) && Number(meta.lora_strength ?? 1) !== 0;
}

function styleSlidersFor(list, pixel) {
  return (pixel ? PIXEL_STYLE_SLIDERS : []).concat(list);
}

// The word sliders a request carries: the moved ones. Pixel axes travel as style_x / style_y instead.
function styleSlidersPayload(values, list) {
  const out = [];
  for (const s of list) {
    const v = Math.max(styleSliderMin(s), clampStyleSlider(values[s.id]));
    if (v) out.push({ left: s.left, right: s.right, ...(s.words ? { words: s.words } : {}), value: v });
  }
  return out;
}

// What the sliders ask for, as the restyle actions take it.
function styleRequest(values, list) {
  return { style_x: clampPixelStyle(values.look), style_y: clampPixelStyle(values.render), style_sliders: styleSlidersPayload(values, list) };
}

function styleValue(values, s) {
  return clampStyleSlider(values[s.id], styleSliderMax(s));
}

function styleValuesDiffer(a, b, sliders) {
  return sliders.some((s) => Math.abs(styleValue(a, s) - styleValue(b, s)) > 0.001);
}

// The sliders away from their middle, in words.
function styleSummary(values, sliders) {
  const words = sliders.flatMap((s) => {
    const v = styleValue(values, s);
    if (Math.abs(v) < 0.25) return [];
    const much = Math.abs(v) >= 1.75 ? "very " : Math.abs(v) < 0.75 ? "a bit " : "";
    return [`${much}${(v > 0 ? s.right : s.left).toLowerCase()}`];
  });
  return words.length ? words.join(", ") : "As generated";
}

function styleValuesFromPayload(list) {
  const values = {};
  for (const e of Array.isArray(list) ? list : []) values[styleSliderId(e.left, e.right)] = clampStyleSlider(e.value);
  return values;
}

function styleSliderFill(input, v, origin, min) {
  const pct = (x) => ((x - min) / (Number(input.max) - min)) * 100;
  const a = Math.min(pct(v), pct(origin));
  const b = Math.max(pct(v), pct(origin));
  input.style.setProperty("--ssl-a", `${a}%`);
  input.style.setProperty("--ssl-b", `${b}%`);
  input.style.setProperty("--ssl-o", `${pct(origin)}%`);
}

/* A list of sliders bound to a state object:
   state.values {id: value}, state.list [{id, left, right, words?}] (withProjectSliders)
   opts.pixel() -> bool, opts.origin(id) -> value the fill starts from (the saved style),
   opts.onInput(), opts.onCommit({id, before, after}), opts.onList() after the list changed. */
function mountStyleSliders(host, state, opts) {
  if (!host) return null;
  host.classList.add("ssl");
  const list = xsEl("div", "ssl-list");
  const foot = xsEl("div", "ssl-foot");
  host.replaceChildren(list, foot);

  const origin = (s) => clampStyleSlider(opts.origin(s.id), styleSliderMax(s));
  const addBtn = xsHud("+ Slider", () => openEditor());
  addBtn.classList.add("ssl-add");
  addBtn.title = "Add a slider between two ends you describe";
  const resetBtn = xsHud("", opts.reset || (() => {
    const before = { ...state.values };
    for (const s of styleSlidersFor(state.list, opts.pixel())) state.values[s.id] = origin(s);
    render();
    opts.onInput?.();
    opts.onCommit?.({ id: null, before, after: { ...state.values } });
  }));
  resetBtn.classList.add("ssl-reset");
  resetBtn.innerHTML = `<svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-revert"></use></svg>`;
  resetBtn.title = "Reset sliders";
  resetBtn.setAttribute("aria-label", "Reset sliders");
  if (opts.add !== false) foot.append(addBtn);
  foot.append(resetBtn);

  let editor = null;
  function openEditor(slider, row) {
    if (editor) { editor.querySelector("input").focus(); return; }
    editor = xsEl("div", "ssl-row ssl-edit");
    const left = document.createElement("input");
    const right = document.createElement("input");
    left.type = right.type = "text";
    left.placeholder = opts.pairs ? "Left end" : "optional";
    right.placeholder = "e.g. rough";
    left.setAttribute("aria-label", "Left end");
    right.setAttribute("aria-label", "Right end");
    left.maxLength = right.maxLength = 40;
    const arrow = xsEl("span", "ssl-arrow", "↔");
    left.value = slider?.left || "";
    right.value = slider?.right || "";
    const ok = xsHud(slider ? "Save" : "Add", () => commitEditor());
    ok.classList.add("primary");
    const cancel = xsHud("×", () => closeEditor());
    cancel.classList.add("ssl-x");
    cancel.setAttribute("aria-label", "Cancel");
    const sync = () => { ok.disabled = opts.pairs ? !left.value.trim() || !right.value.trim() : !left.value.trim() && !right.value.trim(); };
    for (const inp of [left, right]) {
      inp.addEventListener("input", sync);
      inp.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !ok.disabled) { e.preventDefault(); commitEditor(); }
        else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeEditor(); }
      });
    }
    sync();
    const actions = xsEl("div", "ssl-foot");
    actions.append(ok, cancel);
    editor.append(left, arrow, right, actions);
    if (row) row.replaceWith(editor);
    else host.insertBefore(editor, foot);
    addBtn.hidden = true;
    left.focus();
    function commitEditor() {
      // One word on its own makes a one-way slider, written as its right end.
      let l = left.value.trim();
      let r = right.value.trim();
      if (!r) [l, r] = [r, l];
      if (!r) return;
      const id = styleSliderId(l, r);
      const sliders = state.list;
      const index = slider ? sliders.findIndex(c => c.id === slider.id) : sliders.length;
      if (index >= 0 && !sliders.some((c, i) => i !== index && c.id === id)
          && (slider?.left !== l || slider?.right !== r)) {
        const next = { id, left: l, right: r, ...opts.rowDefaults };
        const value = slider ? Math.max(styleSliderMin(next), clampStyleSlider(state.values[slider.id])) : 0;
        if (slider) delete state.values[slider.id];
        sliders[index] = next;
        state.values[id] = value;
        state.list = sliders;
        opts.onList?.();
        opts.onInput?.();
      }
      closeEditor();
    }
  }
  function closeEditor() {
    editor?.remove();
    editor = null;
    shownKey = null;
    addBtn.hidden = false;
    render();
  }

  function row(s) {
    const r = xsEl("div", "ssl-row");
    r.dataset.slider = s.id;
    const min = styleSliderMin(s);
    // A one-way slider reads as "word: how much": the word on the left, the track lined up with the others.
    const oneWay = !s.left;
    if (oneWay) r.classList.add("is-oneway");
    const l = xsEl("span", "ssl-end ssl-left", oneWay ? s.right : s.left);
    const rr = xsEl("span", "ssl-end ssl-right", s.right);
    l.title = oneWay ? s.right : s.left;
    rr.title = s.right;
    const input = document.createElement("input");
    input.type = "range";
    input.className = "ssl-range";
    input.min = String(min);
    input.max = String(styleSliderMax(s));
    input.step = String(s.step ?? STYLE_SLIDER_STEP);
    input.setAttribute("aria-label", s.left ? `${s.left} to ${s.right}` : s.right);
    let before = null;
    const set = (v) => {
      if (before === null) before = { ...state.values };
      state.values[s.id] = Math.max(min, clampStyleSlider(v, styleSliderMax(s)));
      paint();
      opts.onInput?.();
    };
    const commit = () => {
      if (before === null) return;
      const b = before;
      before = null;
      if (b[s.id] !== state.values[s.id]) opts.onCommit?.({ id: s.id, before: b, after: { ...state.values } });
    };
    input.addEventListener("input", () => set(input.value));
    input.addEventListener("change", commit);
    // Clicking an end word nudges the slider toward it; double-click on the track resets it.
    l.addEventListener("click", () => { if (!input.disabled) { set((state.values[s.id] || 0) + (oneWay ? 0.5 : -0.5)); commit(); } });
    rr.addEventListener("click", () => { if (!input.disabled) { set((state.values[s.id] || 0) + 0.5); commit(); } });
    input.addEventListener("dblclick", () => { set(origin(s)); commit(); });
    const paint = () => {
      const v = styleValue(state.values, s);
      const o = origin(s);
      if (document.activeElement !== input || String(v) !== input.value) input.value = String(v);
      styleSliderFill(input, v, o, min);
      r.classList.toggle("moved", Math.abs(v - o) > 0.001);
      const offset = v - (min + styleSliderMax(s)) / 2;
      l.classList.toggle("lit", oneWay ? v > 0.2 : offset < -0.2);
      rr.classList.toggle("lit", offset > 0.2);
    };
    r._paint = paint;
    r.append(...(oneWay ? [l, input] : [l, input, rr]));
    if (!s.pixel && !s.fixed) {
      const x = xsHud("×", () => {
        state.list = state.list.filter((c) => c.id !== s.id);
        delete state.values[s.id];
        opts.onList?.();
        render();
        opts.onInput?.();
      });
      x.classList.add("ssl-x");
      x.title = s.left ? `Remove ${s.left} ↔ ${s.right}` : `Remove ${s.right}`;
      x.setAttribute("aria-label", x.title);
      const edit = xsHud("", () => openEditor(s, r), "ssl-pencil");
      edit.innerHTML = `<svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-paint"></use></svg>`;
      edit.title = "Edit " + input.getAttribute("aria-label");
      edit.setAttribute("aria-label", edit.title);
      r.append(edit, x);
    }
    paint();
    return r;
  }

  let shownKey = "";
  function render() {
    const sliders = styleSlidersFor(state.list, opts.pixel());
    const key = JSON.stringify(sliders);
    if (key !== shownKey) {
      if (editor && list.contains(editor)) {
        editor = null;
        addBtn.hidden = false;
      }
      list.replaceChildren(...sliders.map(row));
      shownKey = key;
    } else {
      for (const r of list.children) r._paint?.();
    }
    const busy = !!uiState.busy;
    list.querySelectorAll("input, button").forEach((el) => { el.disabled = busy; });
    addBtn.disabled = busy;
    resetBtn.disabled = busy || !(opts.moved?.() ?? sliders.some((s) => Math.abs(styleValue(state.values, s) - origin(s)) > 0.001));
  }
  render();
  return { el: host, render };
}
