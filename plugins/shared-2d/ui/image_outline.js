// =========================================================================
// The Outline tool: a 1px outline on a picture, shown live and drawn for good on Apply
// =========================================================================
// What the page that loads this file provides, as globals from its own scripts: xsEl and xsHud.

function parseOutlineHex(hex) {
  const s = String(hex || "#141013").trim().replace(/^#/, "");
  if (s.length === 6 && /^[0-9a-fA-F]{6}$/.test(s)) {
    return [parseInt(s.slice(0, 2), 16), parseInt(s.slice(2, 4), 16), parseInt(s.slice(4, 6), 16)];
  }
  return [20, 16, 19];
}

// Matches src-tauri/crates/kernels/src/pixel_post.rs::apply_outline pixel-for-pixel.
function computeOutlineDataUrl(srcUrl, cfg) {
  return new Promise((resolve, reject) => {
    if (!srcUrl || !cfg || (cfg.outline !== "inner" && cfg.outline !== "outer")) {
      resolve(null);
      return;
    }
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const w = img.naturalWidth | 0;
      const h = img.naturalHeight | 0;
      if (!w || !h) return resolve(null);
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) return resolve(null);
      ctx.drawImage(img, 0, 0);
      const imgData = ctx.getImageData(0, 0, w, h);
      const src = imgData.data;
      const out = new Uint8ClampedArray(src);
      const opaque = new Uint8Array(w * h);
      for (let i = 0; i < w * h; i++) {
        opaque[i] = src[i * 4 + 3] > 127 ? 1 : 0;
      }
      const isInner = cfg.outline === "inner";
      const isSolid = cfg.outline_color === "solid";
      const solid = parseOutlineHex(cfg.outline_hex);
      const factor = 1 - Math.max(0, Math.min(1, Number(cfg.outline_darken ?? 0.5)));
      const dirs = [[0, -1], [0, 1], [-1, 0], [1, 0]]; // in the kernel's order: the last neighbor found gives the color
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const op = opaque[y * w + x] === 1;
          let border = false;
          let nIdx = 0;
          for (let d = 0; d < 4; d++) {
            const nx = Math.max(0, Math.min(w - 1, x + dirs[d][0]));
            const ny = Math.max(0, Math.min(h - 1, y + dirs[d][1]));
            const nop = opaque[ny * w + nx] === 1;
            if (isInner && op && !nop) border = true;
            if (!isInner && !op && nop) {
              border = true;
              nIdx = (ny * w + nx) * 4;
            }
          }
          if (!border) continue;
          const idx = (y * w + x) * 4;
          if (isSolid) {
            out[idx] = solid[0];
            out[idx + 1] = solid[1];
            out[idx + 2] = solid[2];
            out[idx + 3] = 255;
          } else {
            const base = isInner ? idx : nIdx;
            out[idx] = Math.round(src[base] * factor);
            out[idx + 1] = Math.round(src[base + 1] * factor);
            out[idx + 2] = Math.round(src[base + 2] * factor);
            out[idx + 3] = 255;
          }
        }
      }
      imgData.data.set(out);
      ctx.putImageData(imgData, 0, 0);
      resolve(canvas.toDataURL("image/png"));
    };
    img.onerror = () => reject(new Error("Could not load picture for its outline."));
    img.src = srcUrl;
  });
}

// Looks drawn over pictures from their settings (an outline) and not applied yet, by picture
// "<target>:<id>". draw(url, cfg) gives the picture at `url` with the look; redraw() shows the pictures again
// once one is ready.
function pictureLook(draw, redraw) {
  const docs = new Map(); // picture -> { cfg, url (with the look), srcUrl (drawn over), wanted (being drawn over) }

  function start(key, baseUrl) {
    const doc = docs.get(key);
    if (!baseUrl) return;
    doc.wanted = baseUrl;
    draw(baseUrl, doc.cfg).then((url) => {
      if (docs.get(key) !== doc || doc.wanted !== baseUrl || !url) return;
      Object.assign(doc, { url, srcUrl: baseUrl, wanted: null });
      redraw();
    }).catch(() => {});
  }

  return {
    // The last drawn look stays in view until the new one is ready.
    set(key, cfg, baseUrl) {
      const was = docs.get(key);
      if (was && JSON.stringify(was.cfg) === JSON.stringify(cfg)) return;
      docs.set(key, { cfg, url: was?.url || null, srcUrl: null, wanted: null });
      start(key, baseUrl);
    },
    cfg: (key) => docs.get(key)?.cfg || null,
    // The picture with its look over `baseUrl`, or null without one (or while the first is drawn).
    url(key, baseUrl = null) {
      const doc = docs.get(key);
      if (!doc) return null;
      if (baseUrl && doc.srcUrl !== baseUrl && doc.wanted !== baseUrl) start(key, baseUrl);
      return doc.url;
    },
    // The same for Apply, which waits until it is drawn.
    async finished(key, baseUrl) {
      const doc = docs.get(key);
      if (!doc) return null;
      return doc.srcUrl === baseUrl ? doc.url : draw(baseUrl, doc.cfg);
    },
    drop: (key) => docs.delete(key),
    keys: () => [...docs.keys()],
    clear: () => docs.clear(),
  };
}

// One page's Outline tool. Its outlines are pending edits, "outline:<target>:<id>", by picture "<target>:<id>".
//   host()                 the element of the options row its bar goes in
//   screen                 the screen its pending edits belong to
//   sourceUrl(target, id)  the picture under the outline, with its other unapplied edits
//   save(target)           how the page stores the outline, { action, args(target, id, cfg, edit) }, edit its
//                          pending edit's key
//   saved(target, id)      the outline a picture has as a setting (it isn't in its pixels), or null; leave it out where
//                          none has
//   redraw()               shows the pictures again
function pictureOutline({ host, screen, sourceUrl, save, saved = () => null, redraw }) {
  const looks = pictureLook(computeOutlineDataUrl, redraw);
  const tool = {
    key: null, // the open picture
    target: null,
    id: null,
    mode: "none", // "none" | "inner" | "outer"
    color: "darker", // "darker" | "solid"
    darken: 0.5,
    hex: "#141013",
  };

  function readCfg(cfg) {
    tool.mode = cfg ? cfg.outline : "none";
    if (cfg) Object.assign(tool, { color: cfg.outline_color, darken: cfg.outline_darken, hex: cfg.outline_hex });
  }

  function drop(key) {
    looks.drop(key);
    if (tool.key !== key) return;
    readCfg(saved(tool.target, tool.id));
    render();
  }

  function show(target, id, cfg) {
    const key = `${target}:${id}`;
    if (!cfg || JSON.stringify(cfg) === JSON.stringify(saved(target, id))) {
      drop(key);
    } else {
      looks.set(key, cfg, sourceUrl(target, id));
      if (tool.key === key) {
        readCfg(cfg);
        render();
      }
    }
    redraw();
  }

  function toolCfg() {
    if (tool.mode === "none" && !saved(tool.target, tool.id)) return null;
    return {
      outline: tool.mode,
      outline_color: tool.color,
      outline_darken: Math.max(0, Math.min(1, Math.round(tool.darken * 100) / 100)),
      outline_hex: tool.hex,
    };
  }

  // The bar's settings onto the picture; `commit` makes them its pending edit (a slider commits when released).
  function update(commit) {
    const { key, target, id } = tool;
    const cfg = toolCfg();
    if (cfg) looks.set(key, cfg, sourceUrl(target, id));
    else looks.drop(key);
    const pendingKey = `outline:${key}`;
    if (commit && (cfg || ps.pending.keys(screen, id).includes(pendingKey))) {
      const { action, args } = save(target);
      ps.pending.add({
        key: pendingKey,
        screen,
        item: id,
        label: tool.mode === "none" ? "Clear outline" : `Outline (${tool.mode})`,
        value: cfg,
        previous: saved(target, id),
        action,
        args: (v) => args(target, id, v, pendingKey),
        show: (v) => show(target, id, v),
      });
    }
    redraw();
  }

  function segment(label, choices, field) {
    const seg = xsEl("span", "xs-seg");
    seg.setAttribute("role", "group");
    seg.setAttribute("aria-label", label);
    choices.forEach(([value, text]) => {
      const b = xsHud(text, () => {
        if (tool[field] === value) return;
        tool[field] = value;
        render();
        update(true);
      });
      b.classList.toggle("active", tool[field] === value);
      b.setAttribute("aria-pressed", String(tool[field] === value));
      seg.appendChild(b);
    });
    return seg;
  }

  function input(cls, text, label, attrs, field, read, print) {
    const wrap = xsEl("label", cls, text);
    const el = document.createElement("input");
    Object.assign(el, attrs, { value: String(tool[field]) });
    el.setAttribute("aria-label", label);
    const val = xsEl("span", "outline-val", print(tool[field]));
    const onValue = (commit) => () => {
      tool[field] = read(el.value);
      val.textContent = print(tool[field]);
      update(commit);
    };
    el.oninput = onValue(false);
    el.onchange = onValue(true);
    wrap.append(el, val);
    return wrap;
  }

  function render() {
    const box = host();
    if (!box) return;
    box.innerHTML = "";
    box.hidden = !tool.key;
    if (!tool.key) return;
    const bar = xsEl("div", "outline-bar");
    bar.appendChild(segment("Outline placement", [["none", "None"], ["inner", "Inner"], ["outer", "Outer"]], "mode"));
    if (tool.mode !== "none") {
      const sep = xsEl("span", "outline-sep");
      sep.setAttribute("aria-hidden", "true");
      bar.append(sep, segment("Outline color mode", [["darker", "Darker"], ["solid", "Solid"]], "color"));
      bar.appendChild(tool.color === "darker"
        ? input("outline-slider-wrap", "Darken", "Outline darken amount", { type: "range", min: "0.10", max: "1.00", step: "0.05" },
          "darken", (v) => parseFloat(v) || 0.5, (v) => v.toFixed(2))
        : input("outline-color-wrap", "Color", "Outline solid color", { type: "color" }, "hex", (v) => v, (v) => v.toLowerCase()));
    }
    box.appendChild(bar);
  }

  return {
    active: () => !!tool.key,
    open(target, id) {
      Object.assign(tool, { key: `${target}:${id}`, target, id });
      readCfg(looks.cfg(tool.key) || saved(target, id));
      render();
    },
    close() {
      Object.assign(tool, { key: null, target: null, id: null });
      render();
    },
    cfg: looks.cfg,
    url: looks.url,
    finished: looks.finished,
    keys: looks.keys,
    // Applied: the outline is in the saved picture now.
    forget(keys) {
      (keys || []).filter((k) => k.startsWith("outline:")).forEach((k) => drop(k.slice("outline:".length)));
    },
    clear: looks.clear,
  };
}
