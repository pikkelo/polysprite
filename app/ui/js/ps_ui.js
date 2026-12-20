/* ==== PS-UI: window.PsUi ====
   The studio's own components for page scripts (ps.ui). Plain DOM with the studio's classes (style.css,
   theme.css); `stage3d` needs stage3d.js, `icon` the icon sprite in the page. Loads on its own: no app globals. */

(function () {

  function h(tag, cls, text) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  function asNode(x) {
    return x instanceof Node ? x : x && x.el instanceof Node ? x.el : x;
  }

  function addKids(el, kids) {
    kids.flat().forEach((k) => {
      if (k === null || k === undefined) return;
      const n = asNode(k);
      el.append(n instanceof Node ? n : String(n));
    });
    return el;
  }

  function textOptions(el, opts) {
    if (opts.placeholder !== undefined) el.placeholder = String(opts.placeholder);
    if (opts.value !== undefined && opts.value !== null) el.value = String(opts.value);
    if (opts.spellcheck !== undefined) el.spellcheck = !!opts.spellcheck;
    if (opts.maxLength !== undefined) el.maxLength = Number(opts.maxLength);
    if (opts.readOnly) el.readOnly = true;
    if (opts.ariaLabel) el.setAttribute("aria-label", String(opts.ariaLabel));
    if (opts.lockBusy) el.dataset.lockBusy = "";
    el.style.width = "100%";
    el.style.boxSizing = "border-box";
    if (opts.onInput) el.addEventListener("input", () => opts.onInput(el.value, el));
    if (opts.onChange) el.addEventListener("change", () => opts.onChange(el.value, el));
    return el;
  }

  const ui = {
    // An inset frame (the nine-slice inset tile), with an optional label above its content.
    // kinds: opts=object
    frame(opts = {}, ...kids) {
      const el = h("div", "subbox ps-frame");
      if (opts.title) el.appendChild(h("div", "pane-label", opts.title));
      return addKids(el, kids);
    },
    // A button: { onClick, primary, danger, size: "small" (default) | "tiny" | "", title, disabled, lockBusy (default true) }
    // kinds: label=text, opts=object
    button(label, opts = {}) {
      const size = opts.size === undefined ? "small" : opts.size;
      const b = h("button", [size, opts.primary ? "primary" : "", opts.danger ? "danger" : ""].filter(Boolean).join(" "), label);
      b.type = "button";
      if (opts.title) b.title = opts.title;
      b.disabled = !!opts.disabled;
      if (opts.lockBusy !== false) b.dataset.lockBusy = "";
      if (opts.onClick) b.onclick = opts.onClick;
      return b;
    },
    // A button for the options row and the edit bar.
    // kinds: opts=object
    hudButton(label, opts = {}) {
      const b = h("button", `hud-btn${opts.active ? " active" : ""}${opts.danger ? " danger" : ""}`);
      b.type = "button";
      if (label instanceof Node) b.appendChild(label);
      else b.textContent = label;
      if (opts.title) b.title = opts.title;
      b.disabled = !!opts.disabled;
      if (opts.onClick) b.onclick = opts.onClick;
      return b;
    },
    // A group of options in the options row under the view.
    optionsRow(...kids) {
      return addKids(h("div", "touchup-brush ps-opts"), kids);
    },
    // One of a few: [{ id, label }], { value, onChange(id), label (for screen readers) }
    // kinds: options=list, opts=object
    segmented(options, opts = {}) {
      const seg = h("span", "wiggle-mode-seg ps-seg");
      seg.setAttribute("role", "group");
      if (opts.label) seg.setAttribute("aria-label", opts.label);
      let value = opts.value;
      const paint = () => seg.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.id === String(value)));
      options.forEach((o) => {
        const b = ui.hudButton(o.label, { title: o.title });
        b.dataset.id = String(o.id);
        b.onclick = () => {
          value = o.id;
          paint();
          opts.onChange?.(o.id);
        };
        seg.appendChild(b);
      });
      paint();
      seg.setValue = (v) => {
        value = v;
        paint();
      };
      return seg;
    },
    // A drop-down: options [{ id, label }], { value, onChange(id) } -> the <select> element (read .value).
    // kinds: options=list, opts=object
    select(options, opts = {}) {
      const s = h("select");
      options.forEach((o) => {
        const op = h("option", "", o.label);
        op.value = String(o.id);
        s.appendChild(op);
      });
      if (opts.value !== undefined) s.value = String(opts.value);
      if (opts.onChange) s.onchange = () => opts.onChange(s.value);
      return s;
    },
    // A labelled control, as in the step cards.
    // kinds: label=text, control=element
    field(label, control) {
      const l = h("label", "field");
      l.append(document.createTextNode(label), control);
      return l;
    },
    // A status line, as under a card's header: kind "todo" | "next" | "done" | "locked" | "warn"
    // kinds: text=text, kind=text
    status(text, kind = "todo") {
      return h("div", `step-status ${kind}`, text);
    },
    // An icon from the studio's sprite: symbolId like "ps-icon-gear" (names: plugin.docs api:icons) -> an svg element.
    // kinds: symbolId=text
    icon(symbolId) {
      const NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("class", "ps-ico");
      svg.setAttribute("aria-hidden", "true");
      // The symbol's shapes are copied: a `<use href="#id">` inside a shadow root looks for the symbol there, not in the page.
      const symbol = document.getElementById(String(symbolId).replace(/^#/, ""));
      if (symbol) {
        svg.setAttribute("viewBox", symbol.getAttribute("viewBox") || "0 0 16 16");
        for (const shape of symbol.children) svg.appendChild(shape.cloneNode(true));
      }
      return svg;
    },
    // A pick grid of previews: single-select by default; opts.multi = true for multi-select; opts.pinnable = true for pin badges.
    // kinds: items=list, opts=object
    pickGrid(items, opts = {}) {
      const grid = h("div", "views-grid ps-pick-grid");
      const multi = !!opts.multi;
      const pinnable = !!opts.pinnable;
      grid.setAttribute("role", "listbox");
      if (multi) grid.setAttribute("aria-multiselectable", "true");
      let value = multi
        ? new Set((Array.isArray(opts.values) ? opts.values : opts.value != null ? [opts.value] : []).map(String))
        : opts.value ?? null;
      let pinned = new Set((Array.isArray(opts.pinned) ? opts.pinned : []).map(String));
      let list = items || [];
      const isSelected = (id) => (multi ? value.has(String(id)) : String(id) === String(value));
      const getVal = () => (multi ? Array.from(value) : value);
      const render = () => {
        grid.innerHTML = "";
        list.forEach((it) => {
          const sid = String(it.id);
          const sel = isSelected(sid);
          const t = h("button", `vt${sel ? " cur" : ""}`);
          t.type = "button";
          t.dataset.id = sid;
          if (it.title) t.title = String(it.title);
          t.setAttribute("role", "option");
          t.setAttribute("aria-selected", String(sel));
          const im = h("span", "vt-im");
          if (it.el instanceof Node) im.appendChild(it.el);
          else if (it.src) {
            const img = h("img");
            img.src = it.src;
            img.alt = "";
            img.draggable = false;
            im.appendChild(img);
          }
          t.append(im, h("span", "vt-lb", it.label ?? it.id));
          if (pinnable) {
            const isPin = pinned.has(sid);
            const pin = h("span", `ps-pick-pin${isPin ? " is-pinned" : ""}`, "★");
            pin.title = isPin ? "Unpin" : "Pin";
            pin.onclick = (ev) => {
              ev.stopPropagation();
              if (pinned.has(sid)) pinned.delete(sid);
              else pinned.add(sid);
              render();
              opts.onPin?.(Array.from(pinned));
            };
            t.appendChild(pin);
          }
          t.onclick = () => {
            if (multi) {
              if (value.has(sid)) value.delete(sid);
              else value.add(sid);
            } else {
              value = sid === String(value) && opts.allowClear !== false ? null : it.id;
            }
            render();
            opts.onPick?.(getVal(), it);
          };
          grid.appendChild(t);
        });
      };
      grid.set = (next, v, nextPinned) => {
        if (next) list = next;
        if (v !== undefined) {
          value = multi ? new Set((Array.isArray(v) ? v : v != null ? [v] : []).map(String)) : v;
        }
        if (nextPinned !== undefined) {
          pinned = new Set((Array.isArray(nextPinned) ? nextPinned : []).map(String));
        }
        render();
      };
      grid.value = () => getVal();
      grid.pinned = () => Array.from(pinned);
      render();
      return grid;
    },
    // A sidebar step/workbench card: { stepNum, action: { label, primary, disabled, title, onClick }, foldable (default true), folded, status }
    // kinds: title=text, opts=object
    card(title, opts = {}, ...kids) {
      const foldable = opts.foldable !== false;
      const card = h("section", `stage-card ps-card${opts.folded ? " is-folded" : ""}`);
      const head = h("div", `stage-head${foldable ? " is-foldable" : ""}`);
      const h2 = h("h2", "stage-title");
      if (opts.stepNum !== undefined && opts.stepNum !== null) {
        h2.appendChild(h("span", "step-num", String(opts.stepNum)));
        h2.appendChild(document.createTextNode(` ${title}`));
      } else {
        h2.textContent = String(title || "");
      }
      head.appendChild(h2);
      let actBtn = null;
      const syncAction = (spec) => {
        if (!spec) {
          if (actBtn) {
            actBtn.remove();
            actBtn = null;
          }
          return;
        }
        if (!actBtn) {
          actBtn = h("button", "stage-action", spec.label || "Run");
          actBtn.type = "button";
          if (spec.lockBusy !== false) actBtn.dataset.lockBusy = "";
          head.appendChild(actBtn);
        }
        if (spec.label !== undefined) actBtn.textContent = String(spec.label);
        actBtn.classList.toggle("primary", !!spec.primary);
        actBtn.disabled = !!spec.disabled;
        actBtn.title = spec.title ? String(spec.title) : "";
        if (spec.onClick) {
          actBtn.onclick = (ev) => {
            ev.stopPropagation();
            spec.onClick(ev);
          };
        }
      };
      if (opts.action) syncAction(opts.action);
      if (foldable) {
        head.addEventListener("click", (ev) => {
          if (ev.target.closest("button, input, select, a")) return;
          card.classList.toggle("is-folded");
        });
      }
      const statusEl = h("div", "step-status");
      statusEl.setAttribute("aria-live", "polite");
      if (opts.status) {
        if (typeof opts.status === "object") {
          statusEl.className = `step-status ${opts.status.kind || ""}`.trim();
          statusEl.textContent = String(opts.status.text || "");
        } else {
          statusEl.textContent = String(opts.status);
        }
      }
      const body = addKids(h("div", "ps-card-body"), kids);
      card.append(head, statusEl, body);
      card.body = body;
      card.actionButton = () => actBtn;
      card.setAction = syncAction;
      card.setStatus = (text, kind = "") => {
        statusEl.className = `step-status ${kind}`.trim();
        statusEl.textContent = text ? String(text) : "";
      };
      return card;
    },
    // Range slider: { label, min, max, step, value, ends: [lo, hi], unit, format, onInput, onChange }
    // kinds: opts=object
    slider(opts = {}) {
      const min = Number.isFinite(Number(opts.min)) ? Number(opts.min) : 0;
      const max = Number.isFinite(Number(opts.max)) ? Number(opts.max) : 100;
      const step = opts.step !== undefined ? Number(opts.step) : (max - min) / 100;
      const init = Number.isFinite(Number(opts.value)) ? Number(opts.value) : min;
      const r = h("input");
      r.type = "range";
      r.min = String(min);
      r.max = String(max);
      r.step = String(step);
      r.value = String(init);
      if (opts.label) r.setAttribute("aria-label", String(opts.label));
      const fmt = (v) => {
        if (typeof opts.format === "function") return String(opts.format(v));
        const s = Number.isInteger(step) ? String(Math.round(v)) : Number(v).toFixed(step < 0.1 ? 2 : 1);
        return opts.unit ? `${s}${opts.unit}` : s;
      };
      let box;
      let out = null;
      if (Array.isArray(opts.ends) && opts.ends.length >= 2) {
        box = h("div", "xs-slider");
        if (opts.label) box.appendChild(h("span", "xs-slider-label", opts.label));
        box.append(h("span", "xs-end", opts.ends[0]), r, h("span", "xs-end", opts.ends[1]));
      } else {
        box = h("label", "field");
        const head = h("span", "row-between");
        out = h("span", "val-readout", fmt(init));
        head.append(h("span", "", opts.label || ""), out);
        box.append(head, r);
      }
      r.addEventListener("input", () => {
        const v = Number(r.value);
        if (out) out.textContent = fmt(v);
        opts.onInput?.(v, r);
      });
      r.addEventListener("change", () => {
        const v = Number(r.value);
        if (out) out.textContent = fmt(v);
        opts.onChange?.(v, r);
      });
      box.input = r;
      box.getValue = () => Number(r.value);
      box.setValue = (v) => {
        r.value = String(v);
        if (out) out.textContent = fmt(Number(r.value));
      };
      return box;
    },
    // Check row: { checked, title, onChange }
    // kinds: label=text, opts=object
    checkbox(label, opts = {}) {
      const row = h("label", "check-row");
      if (opts.title) row.title = String(opts.title);
      const cb = h("input");
      cb.type = "checkbox";
      cb.checked = !!opts.checked;
      cb.onchange = () => opts.onChange?.(cb.checked, cb);
      row.append(cb, document.createTextNode(` ${label}`));
      row.input = cb;
      row.isChecked = () => cb.checked;
      row.setChecked = (v) => {
        cb.checked = !!v;
      };
      return row;
    },
    // Tag chip input: { value: string[] | "a, b", placeholder, onChange(tags) }
    // kinds: opts=object
    tagInput(opts = {}) {
      const parse = (v) =>
        (Array.isArray(v) ? v : String(v || "").split(","))
          .map((s) => String(s).trim())
          .filter(Boolean);
      let tags = Array.from(new Set(parse(opts.value)));
      const box = h("div", "ps-tag-box");
      const inp = h("input", "ps-tag-inp");
      inp.type = "text";
      inp.autocomplete = "off";
      inp.placeholder = opts.placeholder || "Add tag…";
      if (opts.ariaLabel) inp.setAttribute("aria-label", String(opts.ariaLabel));
      const commit = (raw) => {
        let changed = false;
        parse(raw).forEach((t) => {
          if (!tags.includes(t)) {
            tags.push(t);
            changed = true;
          }
        });
        inp.value = "";
        if (changed) {
          render();
          opts.onChange?.(tags.slice());
        }
      };
      const render = () => {
        box.querySelectorAll(".ps-tag-chip").forEach((c) => c.remove());
        tags.forEach((t, idx) => {
          const chip = h("span", "ps-tag-chip", t);
          const rm = h("button", "", "×");
          rm.type = "button";
          rm.title = `Remove ${t}`;
          rm.onclick = () => {
            tags.splice(idx, 1);
            render();
            opts.onChange?.(tags.slice());
          };
          chip.appendChild(rm);
          box.insertBefore(chip, inp);
        });
      };
      inp.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === ",") {
          e.preventDefault();
          commit(inp.value);
        } else if (e.key === "Backspace" && !inp.value && tags.length) {
          tags.pop();
          render();
          opts.onChange?.(tags.slice());
        }
      });
      inp.addEventListener("blur", () => {
        if (inp.value.trim()) commit(inp.value);
      });
      box.addEventListener("click", (e) => {
        if (e.target === box) inp.focus();
      });
      box.appendChild(inp);
      render();
      box.getTags = () => tags.slice();
      box.setTags = (next) => {
        tags = Array.from(new Set(parse(next)));
        render();
      };
      return box;
    },
    // Stepped frame timeline scrubber: { frames, frame, playing, stepHold, markers, onFrame, onTogglePlay }
    // kinds: opts=object
    timeline(opts = {}) {
      let total = Math.max(1, Math.round(Number(opts.frames) || 24));
      let cur = Math.max(0, Math.min(total - 1, Math.round(Number(opts.frame) || 0)));
      let playing = !!opts.playing;
      let markers = Array.isArray(opts.markers) ? opts.markers.slice() : [];

      const root = h("div", "ps-timeline");
      const playBtn = ui.hudButton(playing ? "Pause" : "Play", {
        active: playing,
        onClick: () => {
          playing = !playing;
          sync();
          opts.onTogglePlay?.(playing);
        },
      });
      const readout = h("span", "ps-tl-readout");
      const track = h("div", "ps-tl-track");
      const ticks = h("div", "ps-tl-ticks");
      const head = h("div", "ps-tl-playhead");
      const markerHost = h("div");
      markerHost.style.cssText = "position:absolute;inset:0;pointer-events:none;";
      track.append(ticks, markerHost, head);

      const sync = () => {
        playBtn.textContent = playing ? "Pause" : "Play";
        playBtn.classList.toggle("active", playing);
        const pad = String(total).length;
        readout.textContent = `${String(cur + 1).padStart(pad, "0")}/${total}`;
        const pct = total > 1 ? (cur / (total - 1)) * 100 : 0;
        head.style.left = `calc(${pct.toFixed(2)}% - 1px)`;
        const w = track.clientWidth || 240;
        const hold = Math.max(1, Math.round(Number(opts.stepHold) || 1));
        ticks.style.setProperty("--ps-tl-step-px", `${Math.max(4, (w / Math.max(1, total - 1)) * hold)}px`);
      };
      const renderMarkers = () => {
        markerHost.replaceChildren();
        markers.forEach((m) => {
          const f = Math.max(0, Math.min(total - 1, Math.round(Number(m.frame) || 0)));
          const dot = h("span", "ps-tl-marker");
          dot.style.pointerEvents = "auto";
          dot.style.left = `${total > 1 ? (f / (total - 1)) * 100 : 0}%`;
          if (m.color) dot.style.background = String(m.color);
          if (m.label) dot.title = String(m.label);
          dot.onclick = (ev) => {
            ev.stopPropagation();
            cur = f;
            sync();
            opts.onMarkerClick ? opts.onMarkerClick(m) : opts.onFrame?.(cur);
          };
          markerHost.appendChild(dot);
        });
      };
      const seekAt = (clientX) => {
        const rect = track.getBoundingClientRect();
        if (rect.width <= 1) return;
        const t = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
        const next = Math.round(t * (total - 1));
        if (next !== cur) {
          cur = next;
          sync();
          opts.onFrame?.(cur);
        }
      };
      track.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        seekAt(e.clientX);
        const move = (ev) => seekAt(ev.clientX);
        const up = () => {
          window.removeEventListener("pointermove", move);
          window.removeEventListener("pointerup", up);
          window.removeEventListener("pointercancel", up);
        };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
        window.addEventListener("pointercancel", up);
      });

      root.append(playBtn, readout, track);
      renderMarkers();
      sync();
      root.setFrame = (f) => {
        cur = Math.max(0, Math.min(total - 1, Math.round(Number(f) || 0)));
        sync();
      };
      root.getFrame = () => cur;
      root.setFrames = (n) => {
        total = Math.max(1, Math.round(Number(n) || 1));
        if (cur >= total) cur = total - 1;
        renderMarkers();
        sync();
      };
      root.setPlaying = (p) => {
        playing = !!p;
        sync();
      };
      root.setMarkers = (list) => {
        markers = Array.isArray(list) ? list.slice() : [];
        renderMarkers();
      };
      return root;
    },
    // Instantiable 3D viewport (Stage3D): mounts onto `el` or creates a `.ps-stage3d` container div.
    // kinds: el=element, opts=object
    stage3d(el, opts = {}) {
      if (typeof window.Stage3D !== "function") {
        throw new Error("ps.ui.stage3d: Stage3D (stage3d.js) is not loaded");
      }
      const box = el instanceof HTMLElement ? el : h("div", "ps-stage3d");
      const st = new window.Stage3D(box, opts);
      return st;
    },
    // A one-line text input: { value, placeholder, maxLength, onInput, onChange } -> the <input> element itself (read .value). `ps.ui.field(label, input)` labels it.
    // kinds: opts=object
    input(opts = {}) {
      const el = h("input");
      el.type = "text";
      return textOptions(el, opts);
    },
    // Sprite Workshop framed textarea: { rows, value, placeholder, onInput, onChange } -> the <textarea> element itself (read .value).
    // kinds: opts=object
    textarea(opts = {}) {
      const ta = h("textarea", "ps-textarea");
      ta.rows = Number(opts.rows) > 0 ? Math.round(Number(opts.rows)) : 3;
      if (opts.resize === false) ta.style.resize = "none";
      return textOptions(ta, opts);
    },
    // Resizable two-pane workbench split: { ratio, vertical }
    // kinds: left=element, right=element, opts=object
    splitPane(left, right, opts = {}) {
      const vertical = !!opts.vertical;
      const clamp = (v) => {
        const n = Number(v);
        if (!Number.isFinite(n)) return 0.5;
        const r = n > 1 ? n / 100 : n;
        return Math.max(0.1, Math.min(0.9, r));
      };
      const initRatio = clamp(opts.ratio !== undefined ? opts.ratio : 0.5);
      let ratio = initRatio;
      const root = h("div", `ps-split${vertical ? " is-vertical" : ""}`);
      root.style.display = "grid";
      root.style.width = "100%";
      root.style.height = "100%";
      root.style.minWidth = "0";
      root.style.minHeight = "0";
      root.style.overflow = "hidden";

      const paneA = h("div", "ps-split-pane");
      const paneB = h("div", "ps-split-pane");
      [paneA, paneB].forEach((p) => {
        p.style.position = "relative";
        p.style.minWidth = "0";
        p.style.minHeight = "0";
        p.style.overflow = "hidden";
        p.style.display = "flex";
        p.style.flexDirection = "column";
      });
      const nodeA = asNode(left);
      const nodeB = asNode(right);
      if (nodeA !== null && nodeA !== undefined) paneA.append(nodeA instanceof Node ? nodeA : String(nodeA));
      if (nodeB !== null && nodeB !== undefined) paneB.append(nodeB instanceof Node ? nodeB : String(nodeB));
      [paneA.firstElementChild, paneB.firstElementChild].forEach((ch) => {
        if (ch && ch.classList && ch.classList.contains("ps-stage3d")) {
          ch.style.flex = "1 1 auto";
          ch.style.minHeight = "0";
          ch.style.minWidth = "0";
        }
      });

      const sash = h("div", "ps-split-sash");
      sash.setAttribute("role", "separator");
      sash.setAttribute("aria-orientation", vertical ? "horizontal" : "vertical");
      sash.title = "Drag to resize · Double-click to reset";
      sash.style.cursor = vertical ? "row-resize" : "col-resize";
      sash.style.display = "grid";
      sash.style.placeItems = "center";
      sash.style.background = "var(--ps-bg-1, #251e21)";
      sash.style.userSelect = "none";
      sash.style.touchAction = "none";
      const rule = h("i", "ps-split-rule");
      rule.style.display = "block";
      rule.style.background = "var(--ps-line, #45383e)";
      rule.style.width = vertical ? "100%" : "var(--ps-px, 2px)";
      rule.style.height = vertical ? "var(--ps-px, 2px)" : "100%";
      sash.appendChild(rule);

      const applyGrid = () => {
        const a = `${ratio.toFixed(4)}fr`;
        const b = `${(1 - ratio).toFixed(4)}fr`;
        if (vertical) {
          root.style.gridTemplateColumns = "minmax(0, 1fr)";
          root.style.gridTemplateRows = `minmax(0, ${a}) 6px minmax(0, ${b})`;
        } else {
          root.style.gridTemplateRows = "minmax(0, 1fr)";
          root.style.gridTemplateColumns = `minmax(0, ${a}) 6px minmax(0, ${b})`;
        }
      };
      applyGrid();

      sash.addEventListener("pointerenter", () => {
        if (!sash.dataset.dragging) rule.style.background = "var(--ps-line-2, #6a5860)";
      });
      sash.addEventListener("pointerleave", () => {
        if (!sash.dataset.dragging) rule.style.background = "var(--ps-line, #45383e)";
      });
      sash.addEventListener("dblclick", () => {
        ratio = initRatio;
        applyGrid();
      });
      sash.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        sash.dataset.dragging = "1";
        rule.style.background = "var(--ps-sel, #6fe0c0)";
        if (typeof sash.setPointerCapture === "function") {
          try {
            sash.setPointerCapture(e.pointerId);
          } catch (_) {}
        }
        const onMove = (ev) => {
          const rect = root.getBoundingClientRect();
          const span = vertical ? rect.height : rect.width;
          if (span <= 12) return;
          const pos = vertical ? ev.clientY - rect.top : ev.clientX - rect.left;
          ratio = clamp(pos / span);
          applyGrid();
        };
        const onUp = () => {
          delete sash.dataset.dragging;
          rule.style.background = "var(--ps-line, #45383e)";
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          window.removeEventListener("pointercancel", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
        window.addEventListener("pointercancel", onUp);
      });

      root.append(paneA, sash, paneB);
      root.setRatio = (r) => {
        ratio = clamp(r);
        applyGrid();
      };
      root.getRatio = () => ratio;
      return root;
    },
    // Framed 2D pixel canvas: { width, height, pixelated: true } -> { el, canvas, ctx }
    // kinds: opts=object
    canvas2d(opts = {}) {
      const w = Math.max(1, Math.round(Number(opts.width) || 256));
      const h2 = Math.max(1, Math.round(Number(opts.height) || 256));
      const pixelated = opts.pixelated !== false;
      const el = h("div", `subbox ps-canvas2d${opts.checkerboard ? " checkerboard" : ""}`);
      el.style.display = "inline-grid";
      el.style.placeItems = "center";
      el.style.overflow = "hidden";
      el.style.padding = "0";
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h2;
      canvas.style.display = "block";
      canvas.style.maxWidth = "100%";
      canvas.style.maxHeight = "100%";
      if (pixelated) canvas.style.imageRendering = "pixelated";
      const ctx = canvas.getContext("2d", opts.willReadFrequently ? { willReadFrequently: true } : undefined);
      if (ctx && pixelated) ctx.imageSmoothingEnabled = false;
      el.appendChild(canvas);
      return { el, canvas, ctx };
    },
    // Pixel-crisp pan/zoom stage wrapping any DOM node or stacked <canvas> container.
    // opts: { checkerboard, minZoom = 0.25, maxZoom = 32, zoom = 1, panMode = false, integerZoom = true, onChange }
    // kinds: contentEl=element, opts=object
    zoomPan(contentEl, opts = {}) {
      const node = asNode(contentEl);
      const minZoom = Number(opts.minZoom) > 0 ? Number(opts.minZoom) : 0.25;
      const maxZoom = Number(opts.maxZoom) >= minZoom ? Number(opts.maxZoom) : 32;
      const integerZoom = opts.integerZoom !== false;
      const ZOOM_STOPS = [0.25, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32];
      const clampScale = (s) => {
        const n = Number(s);
        if (!Number.isFinite(n) || n <= 0) return 1;
        return Math.max(minZoom, Math.min(maxZoom, n));
      };

      const el = h("div", `ps-zoompan${opts.checkerboard ? " checkerboard" : ""}`);
      el.style.position = "relative";
      el.style.overflow = "hidden";
      el.style.width = "100%";
      el.style.height = "100%";
      el.style.userSelect = "none";
      el.style.touchAction = "none";

      const stage = h("div", "ps-zoompan-stage");
      stage.style.position = "absolute";
      stage.style.left = "0";
      stage.style.top = "0";
      stage.style.transformOrigin = "0 0";
      stage.style.willChange = "transform";
      stage.style.imageRendering = "pixelated";
      if (node instanceof Node) stage.appendChild(node);
      el.appendChild(stage);

      let scale = clampScale(opts.zoom !== undefined ? opts.zoom : 1);
      let tx = 0;
      let ty = 0;
      let panMode = !!opts.panMode;
      let spaceDown = false;
      let drag = null;
      let destroyed = false;

      const isEditable = (target) => {
        if (!target || !target.tagName) return false;
        if (target.isContentEditable) return true;
        return /^(INPUT|TEXTAREA|SELECT)$/.test(String(target.tagName).toUpperCase());
      };

      const contentSize = () => {
        if (!node) return { w: 0, h: 0 };
        const w =
          Number(node.naturalWidth) ||
          Number(node.width) ||
          Number(node.offsetWidth) ||
          Number(node.clientWidth) ||
          Number(stage.offsetWidth) ||
          Number(stage.clientWidth) ||
          0;
        const h2 =
          Number(node.naturalHeight) ||
          Number(node.height) ||
          Number(node.offsetHeight) ||
          Number(node.clientHeight) ||
          Number(stage.offsetHeight) ||
          Number(stage.clientHeight) ||
          0;
        return { w, h: h2 };
      };

      const applyTransform = () => {
        stage.style.transform = `translate(${Math.round(tx)}px, ${Math.round(ty)}px) scale(${scale})`;
        el.classList.toggle("is-pan-mode", panMode || spaceDown);
        el.classList.toggle("is-panning", !!drag);
        if (typeof opts.onChange === "function") {
          opts.onChange({ scale, x: tx, y: ty });
        }
      };

      const nextWheelScale = (dir) => {
        if (!integerZoom) {
          return clampScale(dir > 0 ? scale * 1.25 : scale / 1.25);
        }
        const stops = ZOOM_STOPS.filter((s) => s >= minZoom - 1e-9 && s <= maxZoom + 1e-9);
        if (!stops.length) return clampScale(scale);
        if (dir > 0) {
          for (let i = 0; i < stops.length; i++) {
            if (stops[i] > scale + 1e-6) return stops[i];
          }
          return stops[stops.length - 1];
        }
        for (let i = stops.length - 1; i >= 0; i--) {
          if (stops[i] < scale - 1e-6) return stops[i];
        }
        return stops[0];
      };

      const setZoomAt = (nextScale, clientX, clientY) => {
        const clamped = clampScale(nextScale);
        const rect = typeof el.getBoundingClientRect === "function"
          ? el.getBoundingClientRect()
          : { left: 0, top: 0, width: el.clientWidth || 0, height: el.clientHeight || 0 };
        const ax = Number.isFinite(clientX) ? clientX - rect.left : (rect.width || 0) * 0.5;
        const ay = Number.isFinite(clientY) ? clientY - rect.top : (rect.height || 0) * 0.5;
        const lx = (ax - tx) / scale;
        const ly = (ay - ty) / scale;
        scale = clamped;
        tx = ax - lx * scale;
        ty = ay - ly * scale;
        applyTransform();
        return scale;
      };

      const onWheel = (e) => {
        if (destroyed) return;
        const delta = e.deltaY !== undefined ? e.deltaY : 0;
        if (!delta) return;
        e.preventDefault();
        const next = nextWheelScale(delta < 0 ? 1 : -1);
        if (next !== scale) setZoomAt(next, e.clientX, e.clientY);
      };

      const onPointerDown = (e) => {
        if (destroyed) return;
        const middle = e.button === 1;
        const leftPan = e.button === 0 && (spaceDown || panMode);
        if (!middle && !leftPan) return;
        e.preventDefault();
        if (typeof e.stopPropagation === "function") e.stopPropagation();
        drag = { id: e.pointerId, startX: e.clientX, startY: e.clientY, origX: tx, origY: ty };
        if (typeof el.setPointerCapture === "function") {
          try {
            el.setPointerCapture(e.pointerId);
          } catch (_) {}
        }
        applyTransform();
      };

      const onPointerMove = (e) => {
        if (!drag || (drag.id !== undefined && e.pointerId !== undefined && drag.id !== e.pointerId)) return;
        tx = drag.origX + (e.clientX - drag.startX);
        ty = drag.origY + (e.clientY - drag.startY);
        applyTransform();
      };

      const onPointerUp = (e) => {
        if (!drag || (drag.id !== undefined && e.pointerId !== undefined && drag.id !== e.pointerId)) return;
        const pid = drag.id;
        drag = null;
        if (typeof el.releasePointerCapture === "function" && pid !== undefined) {
          try {
            el.releasePointerCapture(pid);
          } catch (_) {}
        }
        applyTransform();
      };

      const onKeyDown = (e) => {
        if (destroyed) return;
        if ((e.code === "Space" || e.key === " ") && !isEditable(e.target)) {
          if (!spaceDown) {
            spaceDown = true;
            el.classList.add("is-pan-mode");
          }
        }
      };
      const onKeyUp = (e) => {
        if (e.code === "Space" || e.key === " ") {
          spaceDown = false;
          if (!panMode) el.classList.remove("is-pan-mode");
        }
      };
      const onBlur = () => {
        spaceDown = false;
        drag = null;
        applyTransform();
      };

      el.addEventListener("wheel", onWheel, { passive: false });
      el.addEventListener("pointerdown", onPointerDown, true);
      window.addEventListener("pointermove", onPointerMove);
      window.addEventListener("pointerup", onPointerUp);
      window.addEventListener("pointercancel", onPointerUp);
      window.addEventListener("keydown", onKeyDown);
      window.addEventListener("keyup", onKeyUp);
      window.addEventListener("blur", onBlur);

      const fit = (padding = 16) => {
        const pad = Math.max(0, Number(padding) || 0);
        const vw = el.clientWidth || (typeof el.getBoundingClientRect === "function" ? el.getBoundingClientRect().width : 0) || 0;
        const vh = el.clientHeight || (typeof el.getBoundingClientRect === "function" ? el.getBoundingClientRect().height : 0) || 0;
        const { w, h: ch } = contentSize();
        if (vw > 0 && vh > 0 && w > 0 && ch > 0) {
          const availW = Math.max(1, vw - pad * 2);
          const availH = Math.max(1, vh - pad * 2);
          let next = Math.min(availW / w, availH / ch);
          if (integerZoom && next >= 1) next = Math.floor(next);
          scale = clampScale(next);
          tx = Math.round((vw - w * scale) * 0.5);
          ty = Math.round((vh - ch * scale) * 0.5);
        } else {
          scale = clampScale(1);
          tx = 0;
          ty = 0;
        }
        applyTransform();
        return { scale, x: tx, y: ty };
      };

      const reset = () => {
        const vw = el.clientWidth || (typeof el.getBoundingClientRect === "function" ? el.getBoundingClientRect().width : 0) || 0;
        const vh = el.clientHeight || (typeof el.getBoundingClientRect === "function" ? el.getBoundingClientRect().height : 0) || 0;
        const { w, h: ch } = contentSize();
        scale = clampScale(1);
        tx = vw > 0 && w > 0 ? Math.round((vw - w * scale) * 0.5) : 0;
        ty = vh > 0 && ch > 0 ? Math.round((vh - ch * scale) * 0.5) : 0;
        applyTransform();
        return { scale, x: tx, y: ty };
      };

      const clientToPixel = (clientX, clientY, pixelWidth, pixelHeight) => {
        const rect = typeof el.getBoundingClientRect === "function"
          ? el.getBoundingClientRect()
          : { left: 0, top: 0, width: 0, height: 0 };
        const { w: cw, h: ch } = contentSize();
        const pw = Math.max(1, Math.round(Number(pixelWidth) || cw || 1));
        const ph = Math.max(1, Math.round(Number(pixelHeight) || ch || 1));
        const refW = cw > 0 ? cw : pw;
        const refH = ch > 0 ? ch : ph;
        const lx = (clientX - rect.left - tx) / scale;
        const ly = (clientY - rect.top - ty) / scale;
        const px = Math.floor((lx * pw) / refW);
        const py = Math.floor((ly * ph) / refH);
        const inside = px >= 0 && px < pw && py >= 0 && py < ph;
        return { x: px, y: py, inside };
      };

      const destroy = () => {
        if (destroyed) return;
        destroyed = true;
        drag = null;
        el.removeEventListener("wheel", onWheel);
        el.removeEventListener("pointerdown", onPointerDown, true);
        window.removeEventListener("pointermove", onPointerMove);
        window.removeEventListener("pointerup", onPointerUp);
        window.removeEventListener("pointercancel", onPointerUp);
        window.removeEventListener("keydown", onKeyDown);
        window.removeEventListener("keyup", onKeyUp);
        window.removeEventListener("blur", onBlur);
      };

      applyTransform();
      return {
        el,
        stage,
        fit,
        reset,
        setZoom: (s, cx, cy) => setZoomAt(s, cx, cy),
        setPanMode: (on) => {
          panMode = !!on;
          applyTransform();
        },
        getTransform: () => ({ scale, x: tx, y: ty }),
        clientToPixel,
        destroy,
      };
    },
    // Transparent pixel-stroke mask overlay: Bresenham rasterized 1..N px circle/square brush onto a Uint8Array(w*h).
    // opts: { width, height, size = 4, shape = "circle" | "square", mode = "paint" | "erase",
    //         color = "rgba(255, 90, 120, 0.55)", onStroke({ mask, bounds, mode, before, after }) }
    // kinds: opts=object
    pixelBrush(opts = {}) {
      const width = Math.max(1, Math.round(Number(opts.width) || 64));
      const height = Math.max(1, Math.round(Number(opts.height) || 64));
      let size = Math.max(1, Math.round(Number(opts.size) || 4));
      let mode = opts.mode === "erase" ? "erase" : "paint";
      let shape = opts.shape === "square" ? "square" : "circle";
      let color = typeof opts.color === "string" && opts.color ? opts.color : "rgba(255, 90, 120, 0.55)";
      let disabled = !!opts.disabled;
      let destroyed = false;

      const mask = new Uint8Array(width * height);

      const el = h("div", "ps-pixel-brush");
      el.style.position = "relative";
      el.style.width = `${width}px`;
      el.style.height = `${height}px`;
      el.style.touchAction = "none";
      el.style.userSelect = "none";

      const canvas = document.createElement("canvas");
      canvas.className = "ps-pixel-brush-mask";
      canvas.width = width;
      canvas.height = height;
      canvas.style.position = "absolute";
      canvas.style.inset = "0";
      canvas.style.width = "100%";
      canvas.style.height = "100%";
      canvas.style.display = "block";
      canvas.style.imageRendering = "pixelated";
      canvas.style.cursor = "crosshair";

      const cursorCanvas = document.createElement("canvas");
      cursorCanvas.className = "ps-pixel-brush-cursor";
      cursorCanvas.width = width;
      cursorCanvas.height = height;
      cursorCanvas.style.position = "absolute";
      cursorCanvas.style.inset = "0";
      cursorCanvas.style.width = "100%";
      cursorCanvas.style.height = "100%";
      cursorCanvas.style.display = "block";
      cursorCanvas.style.imageRendering = "pixelated";
      cursorCanvas.style.pointerEvents = "none";

      el.append(canvas, cursorCanvas);
      const ctx = typeof canvas.getContext === "function" ? canvas.getContext("2d") : null;
      const curCtx = typeof cursorCanvas.getContext === "function" ? cursorCanvas.getContext("2d") : null;
      if (ctx) ctx.imageSmoothingEnabled = false;
      if (curCtx) curCtx.imageSmoothingEnabled = false;

      let hoverPt = null;
      let stroke = null;

      function brushOffsets(n, shp) {
        const out = [];
        const lo = -Math.floor((n - 1) / 2);
        const hi = lo + n - 1;
        if (shp === "square" || n <= 2) {
          for (let dy = lo; dy <= hi; dy++) {
            for (let dx = lo; dx <= hi; dx++) out.push([dx, dy]);
          }
          return out;
        }
        const cx = (lo + hi) * 0.5;
        const cy = (lo + hi) * 0.5;
        const r = n * 0.5;
        const r2 = r * r + 1e-4;
        for (let dy = lo; dy <= hi; dy++) {
          for (let dx = lo; dx <= hi; dx++) {
            const ox = dx - cx;
            const oy = dy - cy;
            if (ox * ox + oy * oy <= r2) out.push([dx, dy]);
          }
        }
        return out;
      }

      function redrawMask() {
        if (!ctx) return;
        ctx.clearRect(0, 0, width, height);
        ctx.fillStyle = color;
        for (let y = 0; y < height; y++) {
          const row = y * width;
          let runStart = -1;
          for (let x = 0; x <= width; x++) {
            const on = x < width && mask[row + x] !== 0;
            if (on && runStart < 0) {
              runStart = x;
            } else if (!on && runStart >= 0) {
              ctx.fillRect(runStart, y, x - runStart, 1);
              runStart = -1;
            }
          }
        }
      }

      function redrawCursor() {
        if (!curCtx) return;
        curCtx.clearRect(0, 0, width, height);
        if (!hoverPt || disabled) return;
        const pts = brushOffsets(size, shape);
        curCtx.fillStyle = mode === "erase" ? "rgba(255, 255, 255, 0.75)" : (opts.cursorColor || "rgba(255, 255, 255, 0.85)");
        for (let i = 0; i < pts.length; i++) {
          const px = hoverPt.x + pts[i][0];
          const py = hoverPt.y + pts[i][1];
          if (px >= 0 && px < width && py >= 0 && py < height) {
            curCtx.fillRect(px, py, 1, 1);
          }
        }
      }

      function stampPixel(cx, cy, val, bounds) {
        const pts = brushOffsets(size, shape);
        let changed = false;
        if (ctx) ctx.fillStyle = color;
        for (let i = 0; i < pts.length; i++) {
          const px = cx + pts[i][0];
          const py = cy + pts[i][1];
          if (px < 0 || px >= width || py < 0 || py >= height) continue;
          const idx = py * width + px;
          if (mask[idx] !== val) {
            mask[idx] = val;
            changed = true;
            if (ctx) {
              if (val) ctx.fillRect(px, py, 1, 1);
              else ctx.clearRect(px, py, 1, 1);
            }
            if (bounds) {
              if (px < bounds.minX) bounds.minX = px;
              if (py < bounds.minY) bounds.minY = py;
              if (px > bounds.maxX) bounds.maxX = px;
              if (py > bounds.maxY) bounds.maxY = py;
            }
          }
        }
        return changed;
      }

      // Integer Bresenham line rasterization between (x0, y0) and (x1, y1).
      function stampLine(x0, y0, x1, y1, val, bounds) {
        let cx = x0 | 0;
        let cy = y0 | 0;
        const tx = x1 | 0;
        const ty = y1 | 0;
        const dx = Math.abs(tx - cx);
        const dy = Math.abs(ty - cy);
        const sx = cx < tx ? 1 : -1;
        const sy = cy < ty ? 1 : -1;
        let err = dx - dy;
        let changed = false;
        while (true) {
          if (stampPixel(cx, cy, val, bounds)) changed = true;
          if (cx === tx && cy === ty) break;
          const e2 = err * 2;
          if (e2 > -dy) {
            err -= dy;
            cx += sx;
          }
          if (e2 < dx) {
            err += dx;
            cy += sy;
          }
        }
        return changed;
      }

      function eventToPixel(e) {
        const rect = typeof canvas.getBoundingClientRect === "function"
          ? canvas.getBoundingClientRect()
          : { left: 0, top: 0, width, height };
        const rw = rect.width || width;
        const rh = rect.height || height;
        const x = Math.floor(((e.clientX - rect.left) * width) / rw);
        const y = Math.floor(((e.clientY - rect.top) * height) / rh);
        return { x, y };
      }

      const onPointerDown = (e) => {
        if (destroyed || disabled || e.button !== 0) return;
        e.preventDefault();
        const pt = eventToPixel(e);
        hoverPt = pt;
        const val = mode === "erase" ? 0 : 1;
        const before = mask.slice();
        const bounds = { minX: width, minY: height, maxX: -1, maxY: -1 };
        const changed = stampPixel(pt.x, pt.y, val, bounds);
        stroke = {
          id: e.pointerId,
          mode,
          val,
          before,
          lastX: pt.x,
          lastY: pt.y,
          bounds,
          changed,
        };
        if (typeof canvas.setPointerCapture === "function" && e.pointerId !== undefined) {
          try {
            canvas.setPointerCapture(e.pointerId);
          } catch (_) {}
        }
        redrawCursor();
        if (changed && typeof opts.onChange === "function") opts.onChange(mask.slice());
      };

      const onPointerMove = (e) => {
        if (destroyed) return;
        const pt = eventToPixel(e);
        hoverPt = pt;
        if (stroke && (stroke.id === undefined || e.pointerId === undefined || stroke.id === e.pointerId)) {
          if (stampLine(stroke.lastX, stroke.lastY, pt.x, pt.y, stroke.val, stroke.bounds)) {
            stroke.changed = true;
            if (typeof opts.onChange === "function") opts.onChange(mask.slice());
          }
          stroke.lastX = pt.x;
          stroke.lastY = pt.y;
        }
        redrawCursor();
      };

      const finishStroke = (e) => {
        if (!stroke || (stroke.id !== undefined && e.pointerId !== undefined && stroke.id !== e.pointerId)) return;
        const st = stroke;
        stroke = null;
        if (typeof canvas.releasePointerCapture === "function" && st.id !== undefined) {
          try {
            canvas.releasePointerCapture(st.id);
          } catch (_) {}
        }
        if (st.changed && typeof opts.onStroke === "function") {
          const after = mask.slice();
          opts.onStroke({
            mask: after.slice(),
            bounds: { ...st.bounds },
            mode: st.mode,
            before: st.before,
            after,
          });
        }
      };

      const onPointerLeave = () => {
        hoverPt = null;
        redrawCursor();
      };

      canvas.addEventListener("pointerdown", onPointerDown);
      window.addEventListener("pointermove", onPointerMove);
      window.addEventListener("pointerup", finishStroke);
      window.addEventListener("pointercancel", finishStroke);
      canvas.addEventListener("pointerleave", onPointerLeave);

      // Pure-JS uncompressed PNG encoder (grayscale white-on-black) so toPngBytes/toPngDataUrl work
      // identically in browsers and headless Node without extra dependencies.
      const CRC_TABLE = (() => {
        const t = new Uint32Array(256);
        for (let n = 0; n < 256; n++) {
          let c = n;
          for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
          t[n] = c >>> 0;
        }
        return t;
      })();

      function crc32(bytes) {
        let c = 0xffffffff;
        for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
        return (c ^ 0xffffffff) >>> 0;
      }

      function adler32(bytes) {
        let a = 1;
        let b = 0;
        for (let i = 0; i < bytes.length; i++) {
          a = (a + bytes[i]) % 65521;
          b = (b + a) % 65521;
        }
        return ((b << 16) | a) >>> 0;
      }

      function pngChunk(type, data) {
        const out = new Uint8Array(12 + data.length);
        const dv = new DataView(out.buffer);
        dv.setUint32(0, data.length, false);
        for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
        out.set(data, 8);
        dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)), false);
        return out;
      }

      function encodeMaskPngBytes() {
        const stride = width + 1;
        const raw = new Uint8Array(stride * height);
        for (let y = 0; y < height; y++) {
          const rOff = y * stride;
          raw[rOff] = 0; // filter: None
          const mOff = y * width;
          for (let x = 0; x < width; x++) raw[rOff + 1 + x] = mask[mOff + x] ? 255 : 0;
        }
        // Stored-block zlib stream (max 65535 bytes per block).
        const maxBlk = 65535;
        const blocks = [];
        let zlibLen = 2 + 4;
        for (let off = 0; off < raw.length; off += maxBlk) {
          const slice = raw.subarray(off, Math.min(raw.length, off + maxBlk));
          blocks.push(slice);
          zlibLen += 5 + slice.length;
        }
        if (!blocks.length) {
          blocks.push(new Uint8Array(0));
          zlibLen += 5;
        }
        const z = new Uint8Array(zlibLen);
        z[0] = 0x78;
        z[1] = 0x01;
        let pos = 2;
        for (let i = 0; i < blocks.length; i++) {
          const blk = blocks[i];
          const len = blk.length;
          const nlen = (~len) & 0xffff;
          z[pos++] = i === blocks.length - 1 ? 0x01 : 0x00;
          z[pos++] = len & 0xff;
          z[pos++] = (len >>> 8) & 0xff;
          z[pos++] = nlen & 0xff;
          z[pos++] = (nlen >>> 8) & 0xff;
          z.set(blk, pos);
          pos += len;
        }
        new DataView(z.buffer).setUint32(pos, adler32(raw), false);

        const ihdr = new Uint8Array(13);
        const ihdv = new DataView(ihdr.buffer);
        ihdv.setUint32(0, width, false);
        ihdv.setUint32(4, height, false);
        ihdr[8] = 8; // bit depth
        ihdr[9] = 0; // color type: grayscale
        const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
        const c1 = pngChunk("IHDR", ihdr);
        const c2 = pngChunk("IDAT", z);
        const c3 = pngChunk("IEND", new Uint8Array(0));
        const png = new Uint8Array(sig.length + c1.length + c2.length + c3.length);
        let p = 0;
        for (const part of [sig, c1, c2, c3]) {
          png.set(part, p);
          p += part.length;
        }
        return png;
      }

      function bytesToBase64(bytes) {
        if (typeof Buffer !== "undefined") return Buffer.from(bytes).toString("base64");
        let bin = "";
        const chunk = 0x8000;
        for (let i = 0; i < bytes.length; i += chunk) {
          bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
        }
        return btoa(bin);
      }

      const toPngBytes = async () => encodeMaskPngBytes();
      const toPngDataUrl = () => `data:image/png;base64,${bytesToBase64(encodeMaskPngBytes())}`;

      const destroy = () => {
        if (destroyed) return;
        destroyed = true;
        stroke = null;
        hoverPt = null;
        canvas.removeEventListener("pointerdown", onPointerDown);
        window.removeEventListener("pointermove", onPointerMove);
        window.removeEventListener("pointerup", finishStroke);
        window.removeEventListener("pointercancel", finishStroke);
        canvas.removeEventListener("pointerleave", onPointerLeave);
      };

      return {
        el,
        canvas,
        cursorCanvas,
        width,
        height,
        setSize(n) {
          size = Math.max(1, Math.round(Number(n) || 1));
          redrawCursor();
        },
        getSize: () => size,
        setShape(s) {
          shape = s === "square" ? "square" : "circle";
          redrawCursor();
        },
        setMode(m) {
          mode = m === "erase" ? "erase" : "paint";
          redrawCursor();
        },
        getMode: () => mode,
        setColor(c) {
          if (typeof c === "string" && c) {
            color = c;
            redrawMask();
          }
        },
        setDisabled(off) {
          disabled = !!off;
          canvas.style.pointerEvents = disabled ? "none" : "auto";
          redrawCursor();
        },
        clear() {
          mask.fill(0);
          redrawMask();
        },
        getMask: () => mask.slice(),
        setMask(u8) {
          mask.fill(0);
          if (u8 && u8.length) {
            const n = Math.min(mask.length, u8.length);
            for (let i = 0; i < n; i++) mask[i] = u8[i] ? 1 : 0;
          }
          redrawMask();
        },
        toPngDataUrl,
        toPngBytes,
        destroy,
      };
    },
    // Docked right-side Inpaint prompt drawer (reused across Concept, Sprites, and 3D Garment).
    // Persistent DOM updated in place via .update(state) so typing never loses focus or selection.
    // kinds: opts=object
    inpaintPanel(opts = {}) {
      const el = h("aside", ["ppal", "ps-inpaint-panel", opts.className || ""].filter(Boolean).join(" "));
      el.setAttribute("aria-label", opts.ariaLabel || "Inpaint prompts");
      el.addEventListener("pointerdown", (e) => e.stopPropagation());

      const showHeader = opts.showHeader !== false;
      let head = null;
      let titleEl = null;
      if (showHeader) {
        head = h("div", "ps-inpaint-head");
        titleEl = h("span", "ps-inpaint-kicker", opts.kicker || "Inpaint");
        head.appendChild(titleEl);
        if (typeof opts.onClose === "function") {
          const closeBtn = ui.hudButton("✕", { title: opts.closeTitle || "Hide prompt panel", onClick: () => opts.onClose() });
          closeBtn.classList.add("ppal-ib");
          head.appendChild(closeBtn);
        }
      }

      const body = h("div", "ps-inpaint-body");
      const submitKey = (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
          e.preventDefault();
          opts.onSubmit?.();
        }
      };

      const promptField = h("div", "ps-inpaint-field");
      const promptLbl = h("label", "ps-inpaint-label", opts.promptLabel || "Inpaint prompt");
      const promptArea = document.createElement("textarea");
      promptArea.rows = 3;
      promptArea.dataset.role = "inpaint-prompt";
      promptArea.placeholder = opts.promptPlaceholder || "Describe what to paint inside the mask…";
      promptArea.oninput = () => opts.onPrompt?.(promptArea.value);
      promptArea.onkeydown = submitKey;
      promptField.append(promptLbl, promptArea);

      const negField = h("div", "ps-inpaint-field");
      const negLbl = h("label", "ps-inpaint-label", opts.negLabel || "Remove / avoid");
      const negArea = document.createElement("textarea");
      negArea.className = "ps-inpaint-neg";
      negArea.rows = 2;
      negArea.dataset.role = "inpaint-negative";
      negArea.placeholder = opts.negPlaceholder || "Tags to remove or avoid (e.g. hat, glasses)…";
      negArea.oninput = () => opts.onNegative?.(negArea.value);
      negArea.onkeydown = submitKey;
      negField.append(negLbl, negArea);

      const showBase = opts.showBasePrompt !== false;
      let baseField = null;
      let baseArea = null;
      let resetBaseBtn = null;
      if (showBase) {
        baseField = h("div", "ps-inpaint-field");
        const baseHead = h("div", "ps-inpaint-field-head");
        baseHead.appendChild(h("label", "ps-inpaint-label", opts.baseLabel || "Base prompt"));
        resetBaseBtn = ui.hudButton("Reset", {
          title: opts.baseResetTitle || "Restore original base prompt",
          onClick: () => opts.onResetBase?.(),
        });
        resetBaseBtn.dataset.action = "reset-base-prompt";
        baseHead.appendChild(resetBaseBtn);
        baseArea = document.createElement("textarea");
        baseArea.className = "ps-inpaint-base";
        baseArea.rows = 3;
        baseArea.dataset.role = "inpaint-base";
        baseArea.placeholder = opts.basePlaceholder || "Base prompt sent alongside your edit (clear or tweak clashing tags)…";
        baseArea.oninput = () => opts.onBasePrompt?.(baseArea.value);
        baseArea.onkeydown = submitKey;
        baseField.append(baseHead, baseArea);
      }

      const denField = h("div", "ps-inpaint-field ps-inpaint-denoise-field");
      denField.appendChild(h("label", "ps-inpaint-label", opts.denoiseLabel || "Strength"));
      const denRow = h("div", "ps-inpaint-denoise");
      const denInp = document.createElement("input");
      denInp.type = "range";
      denInp.min = String(opts.denoiseMin ?? 0.2);
      denInp.max = String(opts.denoiseMax ?? 1.0);
      denInp.step = String(opts.denoiseStep ?? 0.05);
      denInp.value = String(opts.denoise ?? 0.75);
      const denVal = h("span", "ps-inpaint-denoise-val", Number(denInp.value).toFixed(2));
      denInp.oninput = () => {
        const v = parseFloat(denInp.value) || 0.75;
        denVal.textContent = v.toFixed(2);
        opts.onDenoise?.(v);
      };
      denRow.append(denInp, denVal);
      denField.appendChild(denRow);

      const stackEl = h("div", "ps-inpaint-stack");
      stackEl.hidden = true;

      body.append(promptField, negField);
      if (baseField) body.appendChild(baseField);
      body.append(denField, stackEl);

      const foot = h("div", "ps-inpaint-foot");
      const keepBtn = ui.button("Keep", {
        size: "small",
        title: "Keep this try on the pass stack so you can paint another region",
        onClick: () => opts.onKeepNext?.(),
      });
      keepBtn.dataset.action = "inpaint-keep-next";
      const runBtn = ui.button("Generate", {
        primary: true,
        size: "small",
        title: "Generate masked inpaint preview (Ctrl+Enter)",
        onClick: () => opts.onSubmit?.(),
      });
      runBtn.dataset.action = "inpaint-run";
      foot.append(keepBtn, runBtn);

      if (head) el.appendChild(head);
      el.append(body, foot);

      function update(st = {}) {
        if (titleEl && st.kicker != null) titleEl.textContent = st.kicker;
        const triesCount = st.triesCount | 0;
        if (st.promptLabel != null) promptLbl.textContent = st.promptLabel;
        if (st.promptPlaceholder != null) promptArea.placeholder = st.promptPlaceholder;
        if (st.prompt !== undefined && document.activeElement !== promptArea && promptArea.value !== st.prompt) {
          promptArea.value = st.prompt;
        }
        if (st.negative !== undefined && document.activeElement !== negArea && negArea.value !== st.negative) {
          negArea.value = st.negative;
        }
        if (baseArea) {
          if (st.basePrompt !== undefined && document.activeElement !== baseArea && baseArea.value !== st.basePrompt) {
            baseArea.value = st.basePrompt;
          }
          if (resetBaseBtn && st.basePromptDefault !== undefined) {
            resetBaseBtn.disabled = (st.basePrompt ?? baseArea.value) === st.basePromptDefault;
          }
        }
        if (typeof st.denoise === "number" && Number.isFinite(st.denoise)) {
          if (document.activeElement !== denInp) denInp.value = String(st.denoise);
          denVal.textContent = st.denoise.toFixed(2);
        }

        const passes = Array.isArray(st.passes) ? st.passes : [];
        const activeTry = st.activeTry || null;
        stackEl.replaceChildren();
        const showStack = passes.length > 0;
        stackEl.hidden = !showStack;
        if (showStack) {
          const addRow = (cls, stepTxt, descTxt, badgeTxt) => {
            const row = h("div", `ps-inpaint-stack-row ${cls}`);
            row.title = `${stepTxt}: ${descTxt} (${badgeTxt})`;
            row.append(
              h("span", "ps-inpaint-stack-step", stepTxt),
              h("span", "ps-inpaint-stack-text", descTxt),
              h("span", "ps-inpaint-stack-badge", badgeTxt),
            );
            stackEl.appendChild(row);
          };
          passes.forEach((p, i) => addRow("is-locked", `#${i + 1}`, p.prompt || "Inpaint", "Kept"));
          if (activeTry) {
            addRow("is-active", `#${passes.length + 1}`, activeTry.prompt || "Draft", "Current");
          }
        }

        const busy = !!st.busy;
        const hasTries = triesCount > 0;
        const canKeep = hasTries && typeof opts.onKeepNext === "function";
        keepBtn.hidden = !canKeep;
        keepBtn.disabled = busy || !canKeep;
        runBtn.textContent = busy
          ? (st.busyLabel || "Inpainting…")
          : hasTries
            ? (st.rerollLabel || "Reroll")
            : (st.generateLabel || "Generate");
        runBtn.disabled = busy || st.canGenerate === false;
      }

      return {
        el,
        promptArea,
        negArea,
        baseArea,
        runBtn,
        keepBtn,
        update,
        focusPrompt() { promptArea.focus(); },
      };
    },
    // Compact mask & try-switcher toolbar shared by Concept, Sprites, and 3D Garment inpaint modes.
    // kinds: opts=object
    inpaintBar(opts = {}) {
      const el = h("div", ["ps-inpaint-bar", opts.className || ""].filter(Boolean).join(" "));
      let panelBtn = null;
      if (typeof opts.onTogglePanel === "function") {
        panelBtn = ui.hudButton(opts.panelLabel || "Prompts", { title: opts.panelTitle || "Show or hide Inpaint prompts panel", onClick: () => opts.onTogglePanel() });
        el.appendChild(panelBtn);
      }

      const modeSeg = ui.segmented(
        [{ id: "paint", label: "Brush", title: "Paint the area" }, { id: "erase", label: "Erase", title: "Erase from the area" }],
        { value: opts.mode || "paint", label: "Mask tool", onChange: (m) => opts.onMode?.(m) },
      );
      el.appendChild(modeSeg);

      const sizeWrap = h("label", "ps-inpaint-bar-size");
      sizeWrap.appendChild(document.createTextNode("Size"));
      const sizeInp = document.createElement("input");
      sizeInp.type = "range";
      sizeInp.min = String(opts.sizeMin ?? 2);
      sizeInp.max = String(opts.sizeMax ?? 48);
      sizeInp.step = String(opts.sizeStep ?? 1);
      sizeInp.value = String(opts.size ?? 14);
      const sizeVal = h("span", "ps-inpaint-bar-val", String(sizeInp.value));
      sizeInp.oninput = () => {
        const v = Math.max(1, parseInt(sizeInp.value, 10) || 1);
        sizeVal.textContent = String(v);
        opts.onSize?.(v);
      };
      sizeWrap.append(sizeInp, sizeVal);
      el.appendChild(sizeWrap);

      let maskBtn = null;
      if (typeof opts.onToggleMask === "function") {
        maskBtn = ui.hudButton("Mask", { active: opts.showMask !== false, title: "Show or hide mask overlay", onClick: () => opts.onToggleMask() });
        el.appendChild(maskBtn);
      }

      let undoBtn = null;
      let redoBtn = null;
      if (typeof opts.onUndoMask === "function") {
        undoBtn = ui.hudButton("Undo", { title: "Undo mask stroke (Ctrl+Z)", onClick: () => opts.onUndoMask() });
        el.appendChild(undoBtn);
      }
      if (typeof opts.onRedoMask === "function") {
        redoBtn = ui.hudButton("Redo", { title: "Redo mask stroke (Ctrl+Y)", onClick: () => opts.onRedoMask() });
        el.appendChild(redoBtn);
      }

      const clearBtn = ui.hudButton("Clear", { title: "Clear painted mask", onClick: () => opts.onClear?.() });
      el.appendChild(clearBtn);

      const tryWrap = h("span", "ps-inpaint-bar-tries");
      tryWrap.hidden = true;
      const prevTry = ui.hudButton("◀", { title: "Previous try", onClick: () => opts.onSwitchTry?.(-1) });
      const tryLbl = h("span", "ps-inpaint-bar-try-lbl", "1 / 1");
      const nextTry = ui.hudButton("▶", { title: "Next try", onClick: () => opts.onSwitchTry?.(1) });
      tryWrap.append(prevTry, tryLbl, nextTry);
      el.appendChild(tryWrap);

      function update(st = {}) {
        const busy = !!st.busy;
        if (panelBtn && st.panelOpen !== undefined) {
          panelBtn.classList.toggle("active", !!st.panelOpen);
          panelBtn.setAttribute("aria-pressed", String(!!st.panelOpen));
        }
        if (st.brush !== undefined) {
          for (const part of [modeSeg, sizeWrap, maskBtn, clearBtn]) if (part) part.hidden = !st.brush;
        }
        if (st.mode) modeSeg.setValue(st.mode);
        if (typeof st.size === "number") {
          if (document.activeElement !== sizeInp) sizeInp.value = String(st.size);
          sizeVal.textContent = String(st.size);
        }
        if (maskBtn && st.showMask !== undefined) {
          maskBtn.classList.toggle("active", !!st.showMask);
          maskBtn.setAttribute("aria-pressed", String(!!st.showMask));
        }
        if (undoBtn) undoBtn.disabled = busy || !st.canUndo;
        if (redoBtn) redoBtn.disabled = busy || !st.canRedo;
        clearBtn.disabled = busy || !st.hasMask;
        const count = st.triesCount | 0;
        const idx = st.tryIdx | 0;
        tryWrap.hidden = count < 1;
        if (count >= 1) {
          tryLbl.textContent = `${idx + 1} / ${count}`;
          prevTry.disabled = busy || idx <= 0;
          nextTry.disabled = busy || idx >= count - 1;
        }
      }

      return { el, update, modeSeg, sizeInp, maskBtn, clearBtn };
    },
  };

  window.PsUi = Object.freeze(ui);
})();
/* ==== /PS-UI ==== */

// One art pixel is a whole number of device pixels in the shell and its pages.
let artPixelResolution = null;
function snapArtPixel() {
  const d = window.devicePixelRatio || 1;
  const art = Math.max(1, Math.round(2 * d));
  document.documentElement.style.setProperty("--ps-px", `${art / d}px`);
  if (artPixelResolution) artPixelResolution.removeEventListener("change", snapArtPixel);
  artPixelResolution = window.matchMedia?.(`(resolution: ${d}dppx)`);
  artPixelResolution?.addEventListener("change", snapArtPixel);
}
snapArtPixel();

function psOnTextClick(open) {
  document.addEventListener("click", (event) => {
    if (!event.isTrusted || !event.detail) return;
    // Extension controls can live inside a shadow root.
    const field = event.composedPath()[0];
    if (field instanceof HTMLInputElement || field instanceof HTMLTextAreaElement) {
      if (field.readOnly || field.matches(":disabled")) return;
      if (!["textarea", "text", "search", "url", "tel", "email", "password", "number"].includes(field.type)) return;
    } else if (!field.isContentEditable) return;
    open();
  }, true);
}

// Disable browser native autocomplete popups globally across shell dialogs and plugin iframes.
function disableNativeAutocomplete(root) {
  const scope = root || (typeof document !== "undefined" ? document : null);
  if (!scope || typeof scope.querySelectorAll !== "function") return;
  const applyTo = (el) => {
    if (!el || !el.tagName) return;
    const tag = String(el.tagName).toUpperCase();
    if (tag === "FORM" || tag === "TEXTAREA") {
      if (!el.getAttribute("autocomplete")) el.setAttribute("autocomplete", "off");
      return;
    }
    if (tag === "INPUT") {
      const t = String(el.getAttribute("type") || el.type || "text").toLowerCase();
      if (t === "text" || t === "search" || t === "number" || t === "url" || t === "email" || t === "tel" || !t) {
        if (!el.getAttribute("autocomplete")) el.setAttribute("autocomplete", "off");
      }
    }
  };
  applyTo(scope);
  scope.querySelectorAll("form, input, textarea").forEach(applyTo);
}

function initNoAutocomplete() {
  if (initNoAutocomplete.done || typeof document === "undefined") return;
  initNoAutocomplete.done = true;
  const start = () => {
    disableNativeAutocomplete(document);
    if (typeof MutationObserver === "function" && document.documentElement) {
      const mo = new MutationObserver((mutations) => {
        for (const m of mutations) {
          for (const node of m.addedNodes) {
            if (node && node.nodeType === 1) disableNativeAutocomplete(node);
          }
        }
      });
      mo.observe(document.documentElement, { childList: true, subtree: true });
    }
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start, { once: true });
  } else {
    start();
  }
}
initNoAutocomplete();

function attachToolbarScroll(row) {
  if (!row || (row.parentElement && row.parentElement.classList.contains("toolbar-scroll-shell"))) return;
  const shell = document.createElement("div");
  shell.className = "toolbar-scroll-shell";
  if (row.classList.contains("mode-tabs")) shell.classList.add("mode-scroll-shell");
  row.before(shell);
  const label = (row.getAttribute("aria-label") || "controls").toLowerCase();
  const arrows = [-1, 1].map((direction) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "hud-btn toolbar-scroll-arrow";
    button.hidden = true;
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("viewBox", "0 0 16 16");
    icon.setAttribute("aria-hidden", "true");
    icon.setAttribute("shape-rendering", "crispEdges");
    const path = document.createElementNS(icon.namespaceURI, "path");
    path.setAttribute("d", "M5 3h2v2h2v2h2v2H9v2H7v2H5v-2h2V9h2V7H7V5H5z");
    if (direction < 0) path.setAttribute("transform", "translate(16 0) scale(-1 1)");
    icon.appendChild(path);
    button.appendChild(icon);
    button.setAttribute("aria-label", `Scroll ${label} ${direction < 0 ? "left" : "right"}`);
    button.onclick = () => row.scrollBy({ left: direction * Math.max(100, row.clientWidth * 0.75) });
    return button;
  });
  shell.append(arrows[0], row, arrows[1]);
  shell.addEventListener("wheel", (event) => {
    if (event.ctrlKey || event.metaKey || event.defaultPrevented || row.scrollWidth <= row.clientWidth + 1) return;
    // Menus and editable controls keep their own wheel behavior.
    if (event.target.closest(".hud-popover, select, textarea, input[type='number']")) return;
    const delta = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY;
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? row.clientWidth : 1;
    if (!delta) return;
    event.preventDefault();
    row.scrollLeft += delta * unit;
  }, { passive: false });
  const update = () => {
    const overflow = row.scrollWidth > shell.clientWidth + 1;
    arrows.forEach((button) => { button.hidden = !overflow; });
    arrows[0].disabled = row.scrollLeft <= 1;
    arrows[1].disabled = row.scrollLeft + row.clientWidth >= row.scrollWidth - 1;
  };
  new ResizeObserver(update).observe(shell);
  new MutationObserver(() => requestAnimationFrame(update)).observe(row,
    { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ["hidden", "class"] });
  row.addEventListener("scroll", update);
  update();
}

function initHorizontalWheelScroll() {
  if (initHorizontalWheelScroll.done) return;
  initHorizontalWheelScroll.done = true;
  document.addEventListener("wheel", (event) => {
    if (event.ctrlKey || event.metaKey || event.defaultPrevented) return;
    const target = event.target instanceof Element ? event.target : null;
    if (!target || target.closest("canvas, select, textarea, input[type='number']")) return;
    let scroller = null;
    let verticalParent = false;
    for (let el = target; el && el !== document.body && el !== document.documentElement; el = el.parentElement) {
      const style = getComputedStyle(el);
      const canX = (style.overflowX === "auto" || style.overflowX === "scroll") && el.scrollWidth > el.clientWidth + 1;
      const canY = (style.overflowY === "auto" || style.overflowY === "scroll") && el.scrollHeight > el.clientHeight + 1;
      if (!scroller) {
        if (canY && !canX) return; // inside a vertical scroller: keep normal vertical scrolling
        if (canX && !canY) {
          scroller = el;
          continue;
        }
      } else if (canY) {
        verticalParent = true;
        break;
      }
    }
    if (!scroller) return;
    const delta = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY;
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? scroller.clientWidth : 1;
    if (!delta) return;
    const canMove = delta > 0
      ? scroller.scrollLeft + scroller.clientWidth < scroller.scrollWidth - 1
      : scroller.scrollLeft > 1;
    if (verticalParent && !canMove) return;
    event.preventDefault();
    scroller.scrollLeft += delta * unit;
  }, { passive: false });
}
