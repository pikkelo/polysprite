// =========================================================================
// Direct In-Place 2D Pixel Paint Touch-Up (Brush, Bucket Fill, Line, Pick)
// =========================================================================
// What the page that loads this file provides, as globals from its own scripts: $, toast and uiState.
// Load it after shared-2d/image_cutout.js, which keeps the strokes (pictureDocs).

const PAINT_RECENT_LIMIT = 8;
const paintState = {
  mode: "brush", // "brush" | "fill" | "line" | "smooth"
  size: 1,
  color: "#141013",
  erase: false,
  picking: false,
  contiguous: true,
  tolerance: 0,
  recentColors: [],
  swatchSlots: [],
};

function paintNormalizeHex(value) {
  const s = String(value || "").trim();
  const m6 = /^#?([0-9a-f]{6})$/i.exec(s);
  if (m6) return `#${m6[1].toLowerCase()}`;
  const m3 = /^#?([0-9a-f]{3})$/i.exec(s);
  if (m3) return `#${m3[1].toLowerCase().replace(/./g, (c) => c + c)}`;
  return "";
}

function paintHexToRgb(hex) {
  const norm = paintNormalizeHex(hex) || "#000000";
  return [
    parseInt(norm.slice(1, 3), 16),
    parseInt(norm.slice(3, 5), 16),
    parseInt(norm.slice(5, 7), 16),
  ];
}

function paintRgbToHex(r, g, b) {
  return "#" + [r, g, b].map((v) => Math.max(0, Math.min(255, v | 0)).toString(16).padStart(2, "0")).join("");
}

function paintStableSwatchOrder(colors) {
  const want = new Set(colors);
  const slots = (paintState.swatchSlots || []).map((c) => (want.has(c) ? c : null));
  const fresh = colors.filter((c) => !slots.includes(c));
  for (let i = 0; i < slots.length && fresh.length; i++) {
    if (slots[i] === null) slots[i] = fresh.shift();
  }
  const out = slots.filter((c) => c !== null).concat(fresh);
  paintState.swatchSlots = out;
  return out;
}

function paintPushRecentColor(hex) {
  const norm = paintNormalizeHex(hex);
  if (!norm) return;
  paintState.recentColors = [
    norm,
    ...(paintState.recentColors || []).filter((c) => paintNormalizeHex(c) !== norm),
  ].slice(0, PAINT_RECENT_LIMIT);
}

function paintDiscOffsets(n) {
  const sz = Math.max(1, Math.min(24, Math.round(n) || 1));
  const lo = -Math.floor((sz - 1) / 2);
  const hi = lo + sz - 1;
  const out = [];
  if (sz <= 2) {
    for (let dy = lo; dy <= hi; dy++) {
      for (let dx = lo; dx <= hi; dx++) out.push([dx, dy]);
    }
    return out;
  }
  const cx = (lo + hi) * 0.5;
  const cy = (lo + hi) * 0.5;
  const r = sz * 0.5;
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

function paintExtractCanvasColors(data, limit = 64) {
  const seen = new Set();
  const out = [];
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] < 128) continue;
    const hex = paintRgbToHex(data[i], data[i + 1], data[i + 2]);
    if (!seen.has(hex)) {
      seen.add(hex);
      out.push(hex);
      if (out.length > limit) return [];
    }
  }
  return out;
}

function paintResolvePalette(pal, data) {
  if (pal && Array.isArray(pal.ramps)) {
    const seen = new Set();
    const colors = [];
    pal.ramps.forEach((r) => {
      ((r && r.colors) || []).forEach((c) => {
        const h = paintNormalizeHex(c);
        if (h && !seen.has(h)) {
          seen.add(h);
          colors.push(h);
        }
      });
    });
    if (colors.length) return { colors, label: pal.name || "Palette" };
  }
  if (data) {
    const colors = paintExtractCanvasColors(data, 64);
    if (colors.length) return { colors, label: "Sprite colors" };
  }
  return { colors: [], label: "" };
}

function attachPixelPaint(frameEl, getImgEl, paintUiOpts) {
  if (!frameEl || frameEl.dataset.paintBound) return;
  frameEl.dataset.paintBound = "1";
  const extBarHost = paintUiOpts?.externalBarHost || null;
  // save(target): how the page stores a painted picture, { action, args(target, id, imageB64, edit) },
  // edit its pending edit's key.
  const save = paintUiOpts.save;
  // The page's unapplied inpaint of a picture, "processed" or "raw": a URL, or null.
  const inpaintUrl = paintUiOpts?.inpaintUrl || (() => null);
  // palette(item): the limited palette a picture shows, or null to offer the picture's own colors.
  const palette = paintUiOpts?.palette || (() => null);

  const p = {
    active: false,
    target: null,
    id: null,
    screen: null,
    item: null,
    canvas: null,
    ctx: null,
    work: null,
    before: null,
    strokeBox: null,
    drawing: false,
    lineStart: null,
    lastX: 0,
    lastY: 0,
    lastClientX: null,
    lastClientY: null,
    boxLeft: 0,
    boxTop: 0,
    cursorEl: null,
    cursorKey: "",
    barEl: null,
    popEl: null,
    doc: null,
    openSeq: 0,
  };

  function growBox(box, x0, y0, x1, y1) {
    if (!box) return { x0, y0, x1, y1 };
    return {
      x0: Math.min(box.x0, x0),
      y0: Math.min(box.y0, y0),
      x1: Math.max(box.x1, x1),
      y1: Math.max(box.y1, y1),
    };
  }

  function clientToPixel(clientX, clientY) {
    if (!p.canvas) return { x: -1, y: -1, inside: false };
    const r = p.canvas.getBoundingClientRect();
    if (!r.width || !r.height) return { x: -1, y: -1, inside: false };
    const x = Math.floor(((clientX - r.left) / r.width) * p.canvas.width);
    const y = Math.floor(((clientY - r.top) / r.height) * p.canvas.height);
    return { x, y, inside: x >= 0 && y >= 0 && x < p.canvas.width && y < p.canvas.height };
  }

  function currentRgba() {
    if (paintState.erase) return [0, 0, 0, 0];
    const [r, g, b] = paintHexToRgb(paintState.color);
    return [r, g, b, 255];
  }

  // Sample the stroke snapshot so overlapping stamps blend each pixel once and leave the cutout intact.
  function smoothPixel(x, y, width, height) {
    const src = p.before;
    const center = (y * width + x) * 4;
    const rgb = [0, 0, 0];
    let weight = 0;
    for (const [px, py] of [[x, y], [x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) {
      if (px < 0 || px >= width || py < 0 || py >= height) continue;
      const i = (py * width + px) * 4;
      const alpha = src[i + 3];
      weight += alpha;
      for (let c = 0; c < rgb.length; c++) rgb[c] += src[i + c] * alpha;
    }
    return [...rgb.map(v => Math.round(v / weight)), src[center + 3]];
  }

  function stampAt(cx, cy, rgba, offsets) {
    const W = p.canvas.width;
    const H = p.canvas.height;
    const dst = p.work.data;
    const smooth = paintState.mode === "smooth";
    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    for (let i = 0; i < offsets.length; i++) {
      const px = cx + offsets[i][0];
      const py = cy + offsets[i][1];
      if (px < 0 || py < 0 || px >= W || py >= H) continue;
      const off = (py * W + px) * 4;
      if (smooth && !p.before[off + 3]) continue;
      const [r, g, b, a] = smooth ? smoothPixel(px, py, W, H) : rgba;
      if (dst[off] !== r || dst[off + 1] !== g || dst[off + 2] !== b || dst[off + 3] !== a) {
        dst[off] = r;
        dst[off + 1] = g;
        dst[off + 2] = b;
        dst[off + 3] = a;
        if (px < x0) x0 = px;
        if (py < y0) y0 = py;
        if (px > x1) x1 = px;
        if (py > y1) y1 = py;
      }
    }
    if (x1 >= x0 && y1 >= y0) {
      p.strokeBox = growBox(p.strokeBox, x0, y0, x1, y1);
      return { x0, y0, x1, y1 };
    }
    return null;
  }

  function drawBresenham(x0, y0, x1, y1, rgba, offsets) {
    let bx = null;
    let dx = Math.abs(x1 - x0);
    let dy = Math.abs(y1 - y0);
    const sx = x0 < x1 ? 1 : -1;
    const sy = y0 < y1 ? 1 : -1;
    let err = dx - dy;
    let cx = x0;
    let cy = y0;
    while (true) {
      const hit = stampAt(cx, cy, rgba, offsets);
      if (hit) bx = growBox(bx, hit.x0, hit.y0, hit.x1, hit.y1);
      if (cx === x1 && cy === y1) break;
      const e2 = err * 2;
      if (e2 > -dy) { err -= dy; cx += sx; }
      if (e2 < dx) { err += dx; cy += sy; }
    }
    return bx;
  }

  function snapLineEnd(x0, y0, x1, y1, shiftKey) {
    if (!shiftKey) return [x1, y1];
    const dx = x1 - x0;
    const dy = y1 - y0;
    const adx = Math.abs(dx);
    const ady = Math.abs(dy);
    if (adx === 0 && ady === 0) return [x1, y1];
    const angle = Math.atan2(dy, dx);
    const snapped = Math.round(angle / (Math.PI / 4)) * (Math.PI / 4);
    const dist = Math.max(adx, ady);
    return [x0 + Math.round(Math.cos(snapped) * dist), y0 + Math.round(Math.sin(snapped) * dist)];
  }

  function bucketFill(sx, sy) {
    const W = p.canvas.width;
    const H = p.canvas.height;
    if (sx < 0 || sy < 0 || sx >= W || sy >= H) return null;
    const dst = p.work.data;
    const startOff = (sy * W + sx) * 4;
    const tr = dst[startOff];
    const tg = dst[startOff + 1];
    const tb = dst[startOff + 2];
    const ta = dst[startOff + 3];
    const [nr, ng, nb, na] = currentRgba();
    if (tr === nr && tg === ng && tb === nb && ta === na) return null;

    const tol = Math.max(0, Math.min(64, paintState.tolerance | 0));
    const matches = (off) => {
      const a = dst[off + 3];
      if (ta === 0) return tol === 0 ? a === 0 : a <= tol * 4;
      if (a === 0) return false;
      if (tol === 0) {
        return dst[off] === tr && dst[off + 1] === tg && dst[off + 2] === tb && a === ta;
      }
      return (
        Math.abs(dst[off] - tr) <= tol &&
        Math.abs(dst[off + 1] - tg) <= tol &&
        Math.abs(dst[off + 2] - tb) <= tol &&
        Math.abs(a - ta) <= Math.max(tol, 4)
      );
    };

    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    const setPx = (x, y) => {
      const off = (y * W + x) * 4;
      dst[off] = nr;
      dst[off + 1] = ng;
      dst[off + 2] = nb;
      dst[off + 3] = na;
      if (x < x0) x0 = x;
      if (y < y0) y0 = y;
      if (x > x1) x1 = x;
      if (y > y1) y1 = y;
    };

    if (paintState.contiguous) {
      const seen = new Uint8Array(W * H);
      const queue = new Int32Array(W * H);
      let head = 0;
      let tail = 0;
      const startIdx = sy * W + sx;
      seen[startIdx] = 1;
      queue[tail++] = startIdx;
      while (head < tail) {
        const idx = queue[head++];
        const x = idx % W;
        const y = (idx / W) | 0;
        setPx(x, y);
        if (x > 0) {
          const n = idx - 1;
          if (!seen[n] && matches(n * 4)) { seen[n] = 1; queue[tail++] = n; }
        }
        if (x + 1 < W) {
          const n = idx + 1;
          if (!seen[n] && matches(n * 4)) { seen[n] = 1; queue[tail++] = n; }
        }
        if (y > 0) {
          const n = idx - W;
          if (!seen[n] && matches(n * 4)) { seen[n] = 1; queue[tail++] = n; }
        }
        if (y + 1 < H) {
          const n = idx + W;
          if (!seen[n] && matches(n * 4)) { seen[n] = 1; queue[tail++] = n; }
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const off = (y * W + x) * 4;
          if (matches(off)) setPx(x, y);
        }
      }
    }

    if (x1 < x0 || y1 < y0) return null;
    p.ctx.putImageData(p.work, 0, 0, x0, y0, x1 - x0 + 1, y1 - y0 + 1);
    return { x0, y0, x1, y1 };
  }

  function flushRect(b) {
    if (!b || !p.ctx || !p.work) return;
    p.ctx.putImageData(p.work, 0, 0, b.x0, b.y0, b.x1 - b.x0 + 1, b.y1 - b.y0 + 1);
  }

  function repaintFromDoc() {
    if (!p.active || !p.ctx || !p.work) return;
    p.ctx.putImageData(p.work, 0, 0);
  }

  function recordStroke(box) {
    if (!p.doc) return;
    if (!paintState.erase && paintState.mode !== "smooth") paintPushRecentColor(paintState.color);
    syncBarUi();
    const { action, args } = save(p.target);
    pictureDocRecord(p.doc, "paint", box, { screen: p.screen, label: "Pixel Paint", action, args });
  }

  function pickColorAt(x, y) {
    if (!p.canvas || !p.work) return false;
    if (x < 0 || y < 0 || x >= p.canvas.width || y >= p.canvas.height) return false;
    const off = (y * p.canvas.width + x) * 4;
    if (p.work.data[off + 3] === 0) return false;
    const hex = paintRgbToHex(p.work.data[off], p.work.data[off + 1], p.work.data[off + 2]);
    paintState.color = hex;
    paintState.erase = false;
    paintState.picking = false;
    paintPushRecentColor(hex);
    syncBarUi();
    return true;
  }

  function drawPaintCursor(cs, offsets, color) {
    const el = p.cursorEl;
    if (!el) return;
    const dpr = window.devicePixelRatio || 1;
    let minDx = 0, maxDx = 0, minDy = 0, maxDy = 0;
    offsets.forEach(([dx, dy]) => {
      if (dx < minDx) minDx = dx;
      if (dx > maxDx) maxDx = dx;
      if (dy < minDy) minDy = dy;
      if (dy > maxDy) maxDy = dy;
    });
    const spanX = maxDx - minDx + 1;
    const spanY = maxDy - minDy + 1;
    const margin = 3;
    const cssW = spanX * cs + margin * 2;
    const cssH = spanY * cs + margin * 2;
    el.width = Math.max(1, Math.ceil(cssW * dpr));
    el.height = Math.max(1, Math.ceil(cssH * dpr));
    el.style.width = `${cssW}px`;
    el.style.height = `${cssH}px`;
    const g2 = el.getContext("2d");
    g2.clearRect(0, 0, el.width, el.height);
    const path = new Path2D();
    const o = margin * dpr;
    const c = cs * dpr;
    const set = new Set(offsets.map(([dx, dy]) => `${dx - minDx},${dy - minDy}`));
    const has = (a, b) => set.has(`${a},${b}`);
    const px = (v) => Math.round(o + v * c) + 0.5;
    set.forEach((k) => {
      const [a, b] = k.split(",").map(Number);
      if (!has(a, b - 1)) { path.moveTo(px(a) - 0.5, px(b)); path.lineTo(px(a + 1) + 0.5, px(b)); }
      if (!has(a, b + 1)) { path.moveTo(px(a) - 0.5, px(b + 1)); path.lineTo(px(a + 1) + 0.5, px(b + 1)); }
      if (!has(a - 1, b)) { path.moveTo(px(a), px(b) - 0.5); path.lineTo(px(a), px(b + 1) + 0.5); }
      if (!has(a + 1, b)) { path.moveTo(px(a + 1), px(b) - 0.5); path.lineTo(px(a + 1), px(b + 1) + 0.5); }
    });
    g2.lineCap = "square";
    g2.strokeStyle = "rgba(0, 0, 0, 0.85)";
    g2.lineWidth = 3 * dpr;
    g2.stroke(path);
    g2.strokeStyle = color;
    g2.lineWidth = Math.max(1, Math.round(dpr));
    g2.stroke(path);
    el._minDx = minDx;
    el._minDy = minDy;
  }

  function refreshPaintCursor(clientX = null, clientY = null, altKey = false) {
    if (!p.active || !p.canvas || !p.cursorEl) return;
    if (clientX !== null && clientY !== null) {
      p.lastClientX = clientX;
      p.lastClientY = clientY;
    }
    if (p.lastClientX === null || p.lastClientY === null) return;
    const fRect = frameEl.getBoundingClientRect();
    const cRect = p.canvas.getBoundingClientRect();
    if (!cRect.width || !cRect.height) return;
    const cs = cRect.width / p.canvas.width;
    const picking = paintState.picking || !!altKey;
    const single = picking || paintState.mode === "fill";
    const sz = single ? 1 : paintState.size;
    const offsets = single ? [[0, 0]] : paintDiscOffsets(sz);
    const col = picking ? "#8be9fd" : paintState.erase ? "#ff8a8a" : "#fff0a8";
    const key = `${single ? "1" : sz}|${col}|${cs.toFixed(3)}|${window.devicePixelRatio || 1}`;
    if (key !== p.cursorKey) {
      drawPaintCursor(cs, offsets, col);
      p.cursorKey = key;
    }
    const ix = Math.floor(((p.lastClientX - cRect.left) / cRect.width) * p.canvas.width);
    const iy = Math.floor(((p.lastClientY - cRect.top) / cRect.height) * p.canvas.height);
    if (ix < 0 || iy < 0 || ix >= p.canvas.width || iy >= p.canvas.height) {
      p.cursorEl.hidden = true;
      return;
    }
    const left = cRect.left + (ix + (p.cursorEl._minDx || 0)) * cs - 3 - fRect.left - frameEl.clientLeft;
    const top = cRect.top + (iy + (p.cursorEl._minDy || 0)) * cs - 3 - fRect.top - frameEl.clientTop;
    p.cursorEl.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
    p.cursorEl.hidden = false;
  }

  function openColorPop(open) {
    const pop = p.popEl;
    const btn = p.barEl?.querySelector("[data-paint-swatch]");
    if (!pop || !btn) return;
    if (!open) {
      if (pop.hidden) return;
      pop.hidden = true;
      btn.setAttribute("aria-expanded", "false");
      btn.classList.remove("active");
      return;
    }
    renderColorSwatches();
    pop.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    btn.classList.add("active");
    const r = btn.getBoundingClientRect();
    pop.style.left = `${Math.max(6, Math.min(window.innerWidth - pop.offsetWidth - 6, r.left))}px`;
    pop.style.top = `${Math.max(6, r.top - pop.offsetHeight - 6)}px`;
  }

  function renderColorSwatches() {
    if (!p.popEl) return;
    const palHost = p.popEl.querySelector("[data-paint-palette]");
    const recHost = p.popEl.querySelector("[data-paint-recent]");
    const cur = paintNormalizeHex(paintState.color);
    const { colors, label } = paintResolvePalette(palette(p.item), p.work?.data);
    if (palHost) {
      palHost.replaceChildren();
      palHost.hidden = !colors.length;
      if (colors.length) {
        palHost.title = label ? `${label} (${colors.length} colors)` : `Palette (${colors.length} colors)`;
        colors.forEach((hex) => {
          const b = document.createElement("button");
          b.type = "button";
          b.className = "swatch-btn" + (!paintState.erase && hex === cur ? " active" : "");
          b.dataset.hex = hex;
          b.style.background = hex;
          b.title = hex;
          b.setAttribute("role", "option");
          b.setAttribute("aria-label", `Palette color ${hex}`);
          b.setAttribute("aria-selected", String(!paintState.erase && hex === cur));
          b.onclick = () => {
            paintState.color = hex;
            paintState.erase = false;
            paintState.picking = false;
            syncBarUi();
            openColorPop(false);
          };
          palHost.appendChild(b);
        });
      }
    }
    if (recHost) {
      recHost.replaceChildren();
      const rec = [];
      const seen = new Set();
      for (const hex of paintState.recentColors) {
        const norm = paintNormalizeHex(hex);
        if (!norm || seen.has(norm)) continue;
        seen.add(norm);
        rec.push(norm);
        if (rec.length >= PAINT_RECENT_LIMIT) break;
      }
      recHost.hidden = !rec.length;
      if (rec.length) {
        paintStableSwatchOrder(rec).forEach((hex) => {
          const b = document.createElement("button");
          b.type = "button";
          b.className = "swatch-btn" + (!paintState.erase && hex === cur ? " active" : "");
          b.dataset.hex = hex;
          b.style.background = hex;
          b.title = hex;
          b.onclick = () => {
            paintState.color = hex;
            paintState.erase = false;
            paintState.picking = false;
            paintPushRecentColor(hex);
            syncBarUi();
            openColorPop(false);
          };
          recHost.appendChild(b);
        });
      } else {
        paintState.swatchSlots = [];
      }
    }
  }

  function syncBarUi() {
    const bar = p.barEl;
    if (!bar) return;
    bar.querySelectorAll("[data-paint-mode]").forEach((b) => {
      const on = b.dataset.paintMode === paintState.mode;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    });
    const smooth = paintState.mode === "smooth";
    bar.querySelector(".brush-color-wrap").hidden = smooth;
    bar.querySelector("[data-paint-erase]").hidden = smooth;
    const isFill = paintState.mode === "fill";
    const sizeWrap = bar.querySelector("[data-paint-size-wrap]");
    if (sizeWrap) sizeWrap.hidden = isFill;
    const sizeInp = bar.querySelector("[data-paint-size]");
    if (sizeInp) sizeInp.value = String(paintState.size);
    const sizeVal = bar.querySelector("[data-paint-size-val]");
    if (sizeVal) sizeVal.textContent = String(paintState.size);

    const contWrap = bar.querySelector("[data-paint-fill-wrap]");
    if (contWrap) contWrap.hidden = !isFill;
    const contChk = bar.querySelector("[data-paint-contiguous]");
    if (contChk) contChk.checked = paintState.contiguous;

    const tolWrap = bar.querySelector("[data-paint-tol-wrap]");
    if (tolWrap) tolWrap.hidden = !isFill;
    const tolInp = bar.querySelector("[data-paint-tol]");
    if (tolInp) tolInp.value = String(paintState.tolerance);
    const tolVal = bar.querySelector("[data-paint-tol-val]");
    if (tolVal) tolVal.textContent = String(paintState.tolerance);

    const chip = bar.querySelector("[data-paint-chip]");
    if (chip) {
      chip.style.background = paintState.erase ? "" : paintState.color;
      chip.classList.toggle("is-erase", paintState.erase);
    }
    const colorInp = p.popEl?.querySelector("[data-paint-color]");
    if (colorInp) colorInp.value = paintState.color;

    const pickBtn = bar.querySelector("[data-paint-pick]");
    if (pickBtn) {
      pickBtn.classList.toggle("active", paintState.picking);
      pickBtn.setAttribute("aria-pressed", String(paintState.picking));
    }
    const eraseBtn = bar.querySelector("[data-paint-erase]");
    if (eraseBtn) {
      eraseBtn.classList.toggle("active", paintState.erase);
      eraseBtn.setAttribute("aria-pressed", String(paintState.erase));
    }
    if (p.popEl && !p.popEl.hidden) renderColorSwatches();
    refreshPaintCursor();
  }

  function closePaintMode() {
    p.openSeq += 1;
    if (!p.active) return;
    openColorPop(false);
    if (p.popEl) {
      p.popEl.remove();
      p.popEl = null;
    }
    p.active = false;
    p.drawing = false;
    p.lineStart = null;
    p.before = null;
    p.strokeBox = null;
    p.lastClientX = null;
    p.lastClientY = null;
    p.cursorKey = "";
    if (p.doc) pictureDocClose(p.doc);
    p.doc = null;
    if (p.canvas) p.canvas.remove();
    if (p.cursorEl) p.cursorEl.remove();
    if (p.barEl) p.barEl.remove();
    if (extBarHost) extBarHost.hidden = true;
    p.canvas = null;
    p.ctx = null;
    p.work = null;
    p.cursorEl = null;
    p.barEl = null;
    frameEl._paintSession = null;
    const img = getImgEl();
    if (img) img.style.visibility = "";
    frameEl.classList.remove("is-paint-open");
    const closedScreen = p.screen;
    p.screen = null;
    p.item = null;
    frameEl._exitZoomBox?.(p.boxLeft, p.boxTop);
    if (closedScreen && typeof xsRefresh === "function") xsRefresh(closedScreen);
  }

  function onPointerDown(e) {
    if (!p.active || !p.canvas || !p.work) return false;
    openColorPop(false);
    const pt = clientToPixel(e.clientX, e.clientY);
    if (!pt.inside) return false;

    if (paintState.picking || e.altKey) {
      pickColorAt(pt.x, pt.y);
      setTimeout(() => { frameEl._suppressClick = false; }, 100);
      return false;
    }

    if (paintState.mode === "fill") {
      const box = bucketFill(pt.x, pt.y);
      if (box) recordStroke(box);
      setTimeout(() => { frameEl._suppressClick = false; }, 100);
      return false;
    }

    p.before = p.work.data.slice();
    p.strokeBox = null;
    p.drawing = true;
    p.lastX = pt.x;
    p.lastY = pt.y;
    if (paintState.mode === "line") {
      p.lineStart = [pt.x, pt.y];
      const hit = stampAt(pt.x, pt.y, currentRgba(), paintDiscOffsets(paintState.size));
      flushRect(hit);
    } else {
      const hit = stampAt(pt.x, pt.y, currentRgba(), paintDiscOffsets(paintState.size));
      flushRect(hit);
    }
    refreshPaintCursor(e.clientX, e.clientY, e.altKey);
    return true;
  }

  function onPointerMove(e) {
    if (!p.active || !p.drawing || !p.canvas || !p.work) return;
    const pt = clientToPixel(e.clientX, e.clientY);
    const cx = Math.max(0, Math.min(p.canvas.width - 1, pt.x));
    const cy = Math.max(0, Math.min(p.canvas.height - 1, pt.y));
    const offsets = paintDiscOffsets(paintState.size);
    const rgba = currentRgba();
    if (paintState.mode === "line" && p.lineStart) {
      const prevBox = p.strokeBox;
      if (prevBox && p.before) {
        const W = p.canvas.width;
        const w = prevBox.x1 - prevBox.x0 + 1;
        const h = prevBox.y1 - prevBox.y0 + 1;
        for (let y = 0; y < h; y++) {
          const start = ((prevBox.y0 + y) * W + prevBox.x0) * 4;
          p.work.data.set(p.before.subarray(start, start + w * 4), start);
        }
      }
      p.strokeBox = null;
      const [ex, ey] = snapLineEnd(p.lineStart[0], p.lineStart[1], cx, cy, e.shiftKey);
      const nextBox = drawBresenham(p.lineStart[0], p.lineStart[1], ex, ey, rgba, offsets);
      const dirty = prevBox && nextBox
        ? growBox(prevBox, nextBox.x0, nextBox.y0, nextBox.x1, nextBox.y1)
        : (prevBox || nextBox);
      flushRect(dirty);
    } else {
      const hit = drawBresenham(p.lastX, p.lastY, cx, cy, rgba, offsets);
      flushRect(hit);
      p.lastX = cx;
      p.lastY = cy;
    }
  }

  function onPointerUp() {
    if (!p.drawing) return;
    p.drawing = false;
    p.lineStart = null;
    if (p.strokeBox && p.before) {
      recordStroke(p.strokeBox);
    }
    p.before = null;
    p.strokeBox = null;
  }

  function buildPaintBar() {
    const barEl = document.createElement("div");
    barEl.className = "inline-cutout-bar docked inline-paint-bar";
    barEl.innerHTML = `
      <span class="xs-seg" role="group" aria-label="Paint mode">
        <button type="button" class="hud-btn" data-paint-mode="brush" title="Pixel Brush (B)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-paint"></use></svg>Brush</button>
        <button type="button" class="hud-btn" data-paint-mode="fill" title="Bucket Fill (G)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-fill"></use></svg>Fill</button>
        <button type="button" class="hud-btn" data-paint-mode="line" title="Pixel Line (L)">Line</button>
        <button type="button" class="hud-btn" data-paint-mode="smooth">Smooth</button>
      </span>
      <span class="brush-color-wrap">
        <button type="button" class="hud-btn brush-swatch-btn" data-paint-swatch aria-haspopup="dialog" aria-expanded="false" title="Color &amp; Palette">
          <i class="brush-swatch-chip" data-paint-chip></i>
        </button>
      </span>
      <button type="button" class="hud-btn" data-paint-pick title="Pick color from image (Alt+Click)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-pick"></use></svg>Pick</button>
      <button type="button" class="hud-btn" data-paint-erase title="Paint transparent pixels (erase)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-clear"></use></svg>Erase</button>
      <label class="touchup-slider" data-paint-size-wrap title="Brush size in pixels ([ / ])">
        <span>Size</span>
        <input type="range" min="1" max="24" step="1" value="${paintState.size}" data-paint-size aria-label="Brush size" />
        <span class="val-readout" data-paint-size-val>${paintState.size}</span>
      </label>
      <label class="check-row" data-paint-fill-wrap title="Fill connected pixels only; uncheck to replace all matching pixels" hidden>
        <input type="checkbox" data-paint-contiguous ${paintState.contiguous ? "checked" : ""} />
        Contiguous
      </label>
      <label class="touchup-slider" data-paint-tol-wrap title="Color match tolerance (0 = exact match)" hidden>
        <span>Tolerance</span>
        <input type="range" min="0" max="64" step="1" value="${paintState.tolerance}" data-paint-tol aria-label="Fill tolerance" />
        <span class="val-readout" data-paint-tol-val>${paintState.tolerance}</span>
      </label>
    `;

    const popEl = document.createElement("div");
    popEl.className = "hud-popover brush-color-pop";
    popEl.setAttribute("role", "dialog");
    popEl.setAttribute("aria-label", "Color");
    popEl.hidden = true;
    popEl.innerHTML = `
      <div class="brush-palette-swatches" data-paint-palette role="listbox" aria-label="Palette colors" hidden></div>
      <div class="recent-swatches" data-paint-recent title="Recent colors" hidden></div>
      <label class="brush-custom-color">Custom <input type="color" value="${paintState.color}" data-paint-color aria-label="Custom color" /></label>
    `;

    ["pointerdown", "click", "dblclick"].forEach((ev) => {
      barEl.addEventListener(ev, (e) => e.stopPropagation());
      popEl.addEventListener(ev, (e) => e.stopPropagation());
    });

    barEl.querySelectorAll("[data-paint-mode]").forEach((b) => {
      b.onclick = () => {
        paintState.mode = b.dataset.paintMode;
        if (paintState.mode === "smooth") paintState.erase = false;
        paintState.picking = false;
        syncBarUi();
      };
    });
    barEl.querySelector("[data-paint-swatch]").onclick = (e) => {
      e.stopPropagation();
      openColorPop(popEl.hidden);
    };
    barEl.querySelector("[data-paint-pick]").onclick = () => {
      paintState.picking = !paintState.picking;
      syncBarUi();
    };
    barEl.querySelector("[data-paint-erase]").onclick = () => {
      paintState.erase = !paintState.erase;
      paintState.picking = false;
      syncBarUi();
    };
    barEl.querySelector("[data-paint-size]").oninput = (e) => {
      paintState.size = Math.max(1, Math.min(24, parseInt(e.target.value, 10) || 1));
      syncBarUi();
    };
    barEl.querySelector("[data-paint-contiguous]").onchange = (e) => {
      paintState.contiguous = !!e.target.checked;
    };
    barEl.querySelector("[data-paint-tol]").oninput = (e) => {
      paintState.tolerance = Math.max(0, Math.min(64, parseInt(e.target.value, 10) || 0));
      syncBarUi();
    };
    popEl.querySelector("[data-paint-color]").oninput = (e) => {
      const hex = paintNormalizeHex(e.target.value);
      if (hex) {
        paintState.color = hex;
        paintState.erase = false;
        paintState.picking = false;
        syncBarUi();
      }
    };

    return { barEl, popEl };
  }

  async function enterPaintMode(opts) {
    const seq = ++p.openSeq;
    if (p.active) closePaintMode();
    p.openSeq = seq;
    if (!opts || !opts.id) return false;
    if (opts.initialMode && ["brush", "fill", "line", "smooth"].includes(opts.initialMode)) {
      paintState.mode = opts.initialMode;
    }
    paintState.picking = false;

    const target = opts.target || "concept";
    const id = opts.id;
    const img = getImgEl();
    const src = inpaintUrl(target, id, "processed")
      || opts.item?.data?.url
      || img?.getAttribute("src")
      || "";
    if (!src) return false;

    try {
      const im = await loadImageElement(src);
      if (seq !== p.openSeq) return false;
      const W = im.naturalWidth || 1;
      const H = im.naturalHeight || 1;

      const canvas = document.createElement("canvas");
      canvas.className = "pixel-paint-canvas";
      canvas.width = W;
      canvas.height = H;
      const cw = Math.max(1, frameEl.clientWidth);
      const ch = Math.max(1, frameEl.clientHeight);
      const fit = Math.min(Math.max(1, cw - 28) / W, Math.max(1, ch - 24) / H);
      const dispW = W * fit;
      const dispH = H * fit;
      p.boxLeft = (cw - dispW) * 0.5;
      p.boxTop = (ch - dispH) * 0.5;
      canvas.style.left = `${p.boxLeft}px`;
      canvas.style.top = `${p.boxTop}px`;
      canvas.style.width = `${dispW}px`;
      canvas.style.height = `${dispH}px`;

      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(im, 0, 0, W, H);
      const doc = pictureDocOpen("paint", { target, id, src, W, H, pixels: ctx.getImageData(0, 0, W, H).data });
      doc.repaint = repaintFromDoc;
      const work = new ImageData(doc.cur, W, H); // the tool draws in the document's own pixels
      ctx.putImageData(work, 0, 0);

      const cursorEl = document.createElement("canvas");
      cursorEl.className = "cutout-brush-cursor paint-brush-cursor";
      cursorEl.hidden = true;

      const { barEl, popEl } = buildPaintBar();

      if (img) img.style.visibility = "hidden";
      p.active = true;
      p.target = target;
      p.id = id;
      p.screen = opts.screen || "concept";
      p.item = opts.item || null;
      p.revision = opts.item?.data?.revision || "";
      p.canvas = canvas;
      p.ctx = ctx;
      p.work = work;
      p.cursorEl = cursorEl;
      p.cursorKey = "";
      p.barEl = barEl;
      p.popEl = popEl;
      p.doc = doc;

      // Seed default color from the first palette color if user hasn't picked one yet
      if (!paintState.recentColors.length) {
        const pal = paintResolvePalette(palette(p.item), work.data);
        if (pal.colors.length) paintState.color = pal.colors[0];
      }

      frameEl._paintSession = {
        active: true,
        canvas,
        refreshCursor: refreshPaintCursor,
        isDrawing: () => p.drawing,
        onPointerDown,
        onPointerMove,
        onPointerUp,
        onPointerLeave: () => { if (p.cursorEl) p.cursorEl.hidden = true; },
      };

      frameEl.classList.add("is-paint-open");
      frameEl.appendChild(canvas);
      frameEl.appendChild(cursorEl);
      document.body.appendChild(popEl);
      if (extBarHost) {
        extBarHost.innerHTML = "";
        extBarHost.appendChild(barEl);
        extBarHost.hidden = false;
      } else {
        frameEl.appendChild(barEl);
      }

      syncBarUi();
      frameEl._enterZoomBox?.(p.boxLeft, p.boxTop);
      if (p.screen && typeof xsRefresh === "function") xsRefresh(p.screen);
      return true;
    } catch (err) {
      if (typeof toast === "function") toast(err.message, true);
      return false;
    }
  }

  document.addEventListener("mousedown", (e) => {
    if (!p.popEl || p.popEl.hidden) return;
    const btn = p.barEl?.querySelector("[data-paint-swatch]");
    if (!p.popEl.contains(e.target) && (!btn || !btn.contains(e.target))) {
      openColorPop(false);
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (e.target && e.target.tagName) || "";
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(tag) || e.target?.isContentEditable) return;
    if (e.key === "Escape" && p.popEl && !p.popEl.hidden) {
      e.preventDefault();
      e.stopPropagation();
      openColorPop(false);
      return;
    }
    if (!p.active) return;
    const k = String(e.key || "").toLowerCase();
    if (k === "g" && !e.shiftKey) {
      e.preventDefault();
      paintState.mode = "fill";
      paintState.picking = false;
      syncBarUi();
    } else if (k === "b" && !e.shiftKey && paintState.mode !== "brush") {
      e.preventDefault();
      e.stopPropagation();
      paintState.mode = "brush";
      paintState.picking = false;
      syncBarUi();
    } else if (k === "l" && !e.shiftKey) {
      e.preventDefault();
      paintState.mode = "line";
      paintState.picking = false;
      syncBarUi();
    } else if (e.key === "[") {
      e.preventDefault();
      paintState.size = Math.max(1, paintState.size - 1);
      syncBarUi();
    } else if (e.key === "]") {
      e.preventDefault();
      paintState.size = Math.min(24, paintState.size + 1);
      syncBarUi();
    }
  }, true);

  frameEl._enterPaintMode = enterPaintMode;
  frameEl._closePaintMode = closePaintMode;
  frameEl._syncPaintItem = (item) => {
    if (!p.active || !item || p.id !== item.id) return;
    const rev = item.data?.revision || "";
    if (rev && rev !== p.revision && !pictureEditUrl(p.target, p.id)) {
      enterPaintMode({ target: p.target, id: item.id, screen: p.screen, item });
    }
  };
  frameEl._setPaintSubMode = (mode) => {
    if (["brush", "fill", "line", "smooth"].includes(mode)) {
      paintState.mode = mode;
      syncBarUi();
    }
  };
}
