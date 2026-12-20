// =========================================================================
// The Shape, Megapixels, Seed and automatic tag rows of a generation card, and the small helpers the screens' parts are built with
// =========================================================================
// What the page that loads this file provides: $. A page writes the rows into its card's markup, then binds them.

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

function xsFormTarget(t) {
  return !!(t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)));
}

function xsAnyDialog() {
  return !!document.querySelector(".models-modal-overlay:not([hidden]), .hud-popover.header-pop:not([hidden]), dialog[open]");
}

/* ------------------------------------------------------------------ Shape */

// The choices as "w:h", on a <select id> that holds the value; bound by xsBindSegs().
const xsShapeRow = (id, choices, value) => `
  <span class="xs-holder" hidden>
    <select id="${id}">${choices.map((v) => `<option value="${v}"${v === value ? " selected" : ""}>${v}</option>`).join("")}</select>
  </span>
  <div class="field xs-field" id="${id}-wrap">
    <span>Shape</span>
    <span class="xs-seg xs-shapes tpose-shapes" role="group" aria-label="Shape" data-xs-seg="${id}"></span>
  </div>`;

// Segmented controls backed by a <select> (`data-xs-seg="<select id>"`), drawn as the shapes of its aspect choices with
// the class xs-shapes.
function xsBindSegs() {
  document.querySelectorAll("[data-xs-seg]").forEach((box) => {
    const sel = $(box.dataset.xsSeg);
    if (!sel) return;
    const shapes = box.classList.contains("xs-shapes");
    box.replaceChildren();
    Array.from(sel.options).forEach((o) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "hud-btn";
      b.dataset.v = o.value;
      if (shapes) {
        const [w, h] = o.value.split(":").map(Number);
        const k = 14 / Math.max(w || 1, h || 1);
        const i = document.createElement("i");
        i.className = "xs-shape";
        i.style.width = `${Math.max(6, Math.round((w || 1) * k))}px`;
        i.style.height = `${Math.max(6, Math.round((h || 1) * k))}px`;
        b.append(i, document.createTextNode(o.value));
      } else {
        b.textContent = o.textContent.trim();
      }
      b.onclick = () => {
        sel.value = o.value;
        sel.dispatchEvent(new Event("change", { bubbles: true }));
        xsSyncSegs();
      };
      box.appendChild(b);
    });
    if (!sel.dataset.xsSegBound) {
      sel.dataset.xsSegBound = "1";
      sel.addEventListener("change", xsSyncSegs);
    }
  });
  xsSyncSegs();
}

function xsSyncSegs() {
  document.querySelectorAll("[data-xs-seg]").forEach((box) => {
    const sel = $(box.dataset.xsSeg);
    if (!sel) return;
    box.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.v === sel.value));
  });
}

/* ------------------------------------------------------------------ Megapixels */

// Bound by xsMegapixelsInit(); the output shows the size that comes of it and the shape.
const xsMegapixelsRow = (id, outId, value = 0.5) => `
  <div class="field xs-mp">
    <label for="${id}">Megapixels</label>
    <span class="xs-mp-row">
      <span class="xs-step">
        <button type="button" class="hud-btn" data-mp="-0.25" aria-label="Fewer megapixels" title="Smaller">−</button>
        <input type="text" id="${id}" value="${value}" inputmode="decimal" autocomplete="off" />
        <button type="button" class="hud-btn" data-mp="0.25" aria-label="More megapixels" title="Larger">+</button>
      </span>
      <output id="${outId}" class="mono-dim" aria-live="polite"></output>
    </span>
  </div>`;

function xsMegapixelsInit({ inputId, aspectId, outId, containerSel, getBounds, computeSize, onChange }) {
  const bounds = () => (typeof getBounds === "function" ? getBounds() : { min: 0.25, max: 2, def: 0.5 });
  const value = () => {
    const el = $(inputId);
    const raw = el ? parseFloat(String(el.value || "").replace(",", ".")) : NaN;
    const { def } = bounds();
    return Number.isFinite(raw) ? raw : (def || 0.5);
  };
  const size = () => {
    const { min, max } = bounds();
    const mp = Math.max(min, Math.min(max, value()));
    const aspect = $(aspectId)?.value || "1:1";
    if (typeof computeSize === "function") return computeSize(aspect, mp);
    const [w, h] = aspect.split(":").map(Number);
    const ratio = w / h;
    return {
      width: Math.round(Math.sqrt(mp * 1000000 * ratio) / 64) * 64,
      height: Math.round(Math.sqrt(mp * 1000000 / ratio) / 64) * 64,
    };
  };
  const sync = () => {
    const out = $(outId);
    const s = size();
    if (out && s) out.textContent = `${s.width} × ${s.height} px`;
    const { min, max } = bounds();
    const mp = value();
    document.querySelectorAll(`${containerSel} [data-mp]`).forEach((b) => {
      b.disabled = parseFloat(b.dataset.mp) < 0 ? mp <= min : mp >= max;
    });
    if (typeof onChange === "function") onChange(s);
  };
  const step = (delta) => {
    const el = $(inputId);
    if (!el) return;
    const { min, max } = bounds();
    const cur = value();
    const raw = delta ? Math.round((cur + delta) * 4) / 4 : cur;
    const v = Math.max(min, Math.min(max, Number(raw.toFixed(2))));
    el.value = String(v);
    sync();
  };
  const bind = () => {
    const el = $(inputId);
    if (!el || el.dataset.xsMpBound) return sync();
    el.dataset.xsMpBound = "1";
    $(aspectId)?.addEventListener("change", sync);
    el.addEventListener("input", sync);
    el.addEventListener("change", () => step(0));
    document.querySelectorAll(`${containerSel} [data-mp]`).forEach((b) => {
      b.onclick = () => step(parseFloat(b.dataset.mp));
    });
    sync();
  };
  return { value, size, sync, step, bind };
}

/* ------------------------------------------------------------------ Seed */

const xsRandomSeed = () => Math.floor(Math.random() * 0x80000000);

const xsSeedRow = (screen, id, seed = null) => `
  <div class="xs-seed-row" data-xs-seed="${screen}">
    <label for="${id}">Seed</label>
    <span class="xs-seed-box"><input type="number" id="${id}" min="0" ${seed == null ? 'placeholder="Random"' : `value="${seed}" required`} /><span class="xs-seed-from"></span></span>
    <button type="button" class="hud-btn xs-seed-lock"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-${seed == null ? "lock" : "dice"}"></use></svg></button>
  </div>`;

const xsSeedFrom = {}; // screen -> { seed, label }
const xsSeedOpts = {}; // screen -> { form, getPicked, action, onChange, onCommit }

function xsSeedEls(screen) {
  const row = document.querySelector(`[data-xs-seed="${screen}"]`);
  return row && { row, input: row.querySelector("input"), from: row.querySelector(".xs-seed-from"), lock: row.querySelector(".xs-seed-lock") };
}

function xsSeedValue(screen) {
  const e = xsSeedEls(screen);
  const v = e?.input.valueAsNumber;
  return Number.isInteger(v) && v >= 0 ? v : -1;
}

function xsSeedPicked(screen) {
  const { form, getPicked } = xsSeedOpts[screen] || {};
  const item = form ? { seed: form.generatedSeed } : getPicked?.();
  return item && item.seed !== undefined && item.seed !== null && item.seed >= 0 ? item : null;
}

function xsSetSeed(screen, seed, label = "") {
  const e = xsSeedEls(screen);
  if (!e) return;
  e.input.value = seed >= 0 ? String(seed) : "";
  xsSeedFrom[screen] = seed >= 0 && label ? { seed, label } : null;
  xsSyncSeed(screen);
}

function xsRestoreSeeds(state, previous) {
  for (const [screen, opts] of Object.entries(xsSeedOpts)) {
    if (!opts.action) continue;
    const seed = state.seed_locks?.[screen] ?? -1;
    if ((!previous || (previous.seed_locks?.[screen] ?? -1) !== seed) && xsSeedValue(screen) !== seed) {
      xsSetSeed(screen, seed);
    }
  }
}

function xsKeepSeed(screen, seed, label) {
  xsSetSeed(screen, seed, label);
  const { input } = xsSeedEls(screen);
  input.dispatchEvent(new Event("input"));
  input.dispatchEvent(new Event("change"));
}

function xsSyncSeed(screen) {
  const e = xsSeedEls(screen);
  if (!e) return;
  const v = xsSeedValue(screen);
  const locked = v >= 0;
  const f = xsSeedFrom[screen];
  e.from.textContent = locked && f && f.seed === v ? f.label : "";
  if (e.input.required) return;
  e.lock.classList.toggle("active", locked);
  e.lock.setAttribute("aria-pressed", String(locked));
  const source = xsSeedPicked(screen);
  if (xsSeedOpts[screen]?.form) e.input.placeholder = source ? String(source.seed) : "Random";
  e.lock.title = locked ? "Back to random" : "Keep seed";
  e.lock.setAttribute("aria-label", e.lock.title);
  e.lock.disabled = !locked && !source;
}

function xsSeedInit(screen, opts = null) {
  if (opts) xsSeedOpts[screen] = opts;
  const e = xsSeedEls(screen);
  if (!e) return;
  e.input.addEventListener("input", () => {
    xsSyncSeed(screen);
    opts?.onChange?.(xsSeedValue(screen));
  });
  e.input.addEventListener("change", () => {
    if (e.input.required && !e.input.validity.valid) return xsKeepSeed(screen, xsRandomSeed());
    const seed = xsSeedValue(screen);
    if (opts?.action) ps.call(opts.action, { card: screen, seed }).catch(err => toast(err.message, true));
    opts?.onCommit?.(seed);
  });
  if (e.input.required) {
    e.lock.title = "New Seed";
    e.lock.setAttribute("aria-label", e.lock.title);
    e.lock.onclick = () => xsKeepSeed(screen, xsRandomSeed());
    return;
  }
  e.lock.onclick = () => {
    if (xsSeedValue(screen) >= 0) xsKeepSeed(screen, -1);
    else {
      const item = xsSeedPicked(screen);
      if (item) xsKeepSeed(screen, item.seed, item.label || item.id);
    }
  };
  xsSyncSeed(screen);
}

/* ------------------------------------------------------------------ Automatic tags */

// Tags the app adds from the settings. The field follows them until it is typed in; what it holds then replaces them, and
// reset goes back. Bound by xsAutoTagsInit(id, onChange).
const xsAutoTagsRow = (id, label, title) => `
  <label class="field">
    <span class="row-between">
      <span title="${title}">${label}</span>
      <span id="btn-reset-${id}" class="inline-action" title="Restore automatic tags" hidden>reset</span>
    </span>
    <textarea id="${id}" rows="2" placeholder="None"></textarea>
  </label>`;

// What was typed, or undefined while the field follows the settings.
function xsAutoTagsValue(id) {
  const el = $(id);
  return el.dataset.custom === "1" ? el.value : undefined;
}

// `tags` is an override to show, or null to follow the settings again.
function xsAutoTagsSet(id, tags) {
  const el = $(id);
  if (tags == null) delete el.dataset.custom;
  else {
    el.dataset.custom = "1";
    el.value = tags;
  }
  $(`btn-reset-${id}`).hidden = tags == null;
}

function xsAutoTagsSync(id, tags) {
  const el = $(id);
  if (el.dataset.custom !== "1" && document.activeElement !== el) el.value = tags || "";
}

function xsAutoTagsInit(id, onChange) {
  const el = $(id);
  el.addEventListener("input", () => {
    xsAutoTagsSet(id, el.value);
    onChange();
  });
  $(`btn-reset-${id}`).addEventListener("click", (e) => {
    e.preventDefault();
    xsAutoTagsSet(id, null);
    onChange();
  });
}
