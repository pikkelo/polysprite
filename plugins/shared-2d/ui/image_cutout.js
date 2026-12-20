// =========================================================================
// Direct In-Place Image Zoom/Pan & Cutout Erase/Restore Touch-Up
// =========================================================================
// What the page that loads this file provides, as globals from its own scripts: $, toast,
// setBusy(on, label) and applySessionSnapshot(state) (after a direct save). Each frame's options name the
// page's cutout actions: { layers, save }, and args(target, id, imageB64, edit) when save takes its own. A page that
// has both pictures' URLs opens the tool with them instead: _enterCutoutMode({ ..., urls: { cutout, raw } }).
// shared-2d/image_paint.js and shared-2d/extra_screens.js join in when the page loads them.

let activeCutoutController = null;
let spaceKeyHeld = false;

// A picture's unapplied strokes, kept here until Apply. Cut Out and Paint are pending edits of their own
// ("cut:<target>:<id>", "paint:<target>:<id>") but draw on the same pixels, so one document holds the strokes of
// both and either edit sends the picture with all of them: whichever is saved last, no stroke is lost.
// "target:id" -> { target, id, W, H, base (the saved pixels), cur (with the strokes), ver,
//   versions (this picture's documents: a pending value names the one its strokes are on),
//   edits: { cut, paint }: { src (the base this tool opened on), log [{ box, after, seq }], n (strokes that count) } }
const pictureDocs = new Map();
let pictureStrokeSeq = 0;

function pictureStrokes(doc) {
  return Object.values(doc.edits).flatMap((e) => e.log.slice(0, e.n)).sort((a, b) => a.seq - b.seq);
}

function pictureDocRebuild(doc) {
  doc.cur.set(doc.base);
  if (doc.mask) doc.mask.cur.set(doc.mask.base);
  for (const { box, after, underneath } of pictureStrokes(doc)) {
    const dst = underneath ? doc.mask : doc;
    const w = (box.x1 - box.x0 + 1) * 4;
    for (let y = box.y0, at = 0; y <= box.y1; y++, at += w) {
      dst.cur.set(after.subarray(at, at + w), (y * dst.W + box.x0) * 4);
    }
  }
  doc.ver += 1;
}

// The picture's document for a tool that opens on `pixels` read from `src`. Strokes that count stay, the other
// tool's too; a picture that changed since this tool last opened it starts over.
function pictureDocOpen(edit, { target, id, src, W, H, pixels }) {
  const key = `${target}:${id}`;
  let doc = pictureDocs.get(key);
  const seen = doc?.edits[edit].src;
  if (!doc || doc.W !== W || doc.H !== H || (seen && seen !== src)) {
    const log = () => ({ src: "", log: [], n: 0 });
    const versions = doc?.versions || [];
    doc = { versions, target, id, W, H, base: pixels.slice(), cur: pixels.slice(), ver: 0, edits: { cut: log(), paint: log() } };
    versions.push(doc);
    pictureDocs.set(key, doc);
  } else if (!pictureStrokes(doc).length) {
    doc.base.set(pixels);
    pictureDocRebuild(doc);
  }
  doc.edits[edit].src = src;
  return doc;
}

// The tool closed: its document stays while there is a stroke to undo, redo or apply, on it or on an earlier one.
function pictureDocClose(doc) {
  doc.repaint = null;
  const key = `${doc.target}:${doc.id}`;
  if (pictureDocs.get(key) === doc && doc.versions.length === 1 && !Object.values(doc.edits).some((e) => e.log.length)) pictureDocs.delete(key);
}

const pictureStrokesValue = (doc, edit) => ({ n: doc.edits[edit].n, doc: doc.versions.indexOf(doc) });

// A finished stroke, already drawn in doc.cur: it drops the tool's undone ones and waits in the edit bar.
function pictureDocRecord(doc, edit, box, { screen, label, action, args, underneath = false }) {
  const e = doc.edits[edit];
  const src = underneath ? doc.mask : doc;
  const w = (box.x1 - box.x0 + 1) * 4;
  const after = new Uint8ClampedArray(w * (box.y1 - box.y0 + 1));
  for (let y = box.y0, at = 0; y <= box.y1; y++, at += w) {
    const from = (y * src.W + box.x0) * 4;
    after.set(src.cur.subarray(from, from + w), at);
  }
  e.log.length = e.n;
  e.log.push({ box, after, underneath, seq: ++pictureStrokeSeq });
  e.n += 1;
  doc.ver += 1;
  const key = `${edit}:${doc.target}:${doc.id}`;
  ps.pending.add({
    key, screen, item: doc.id, label,
    value: pictureStrokesValue(doc, edit), previous: null, action,
    args: () => args(doc.target, doc.id, pictureDocUrl(doc).replace(/^data:[^;]+;base64,/, ""), key),
    show: (v) => {
      // strokes painted before the picture was inpainted come back with the document they were painted on
      const of = (v && doc.versions[v.doc]) || pictureDocs.get(`${doc.target}:${doc.id}`) || doc;
      if (v) pictureDocs.set(`${doc.target}:${doc.id}`, of);
      const shown = of.edits[edit];
      const n = Math.min(v ? v.n : 0, shown.log.length);
      if (n === shown.n) return;
      shown.n = n;
      pictureDocRebuild(of);
      of.repaint?.();
    },
  });
}

function pictureMaskB64(key) {
  const doc = pictureDocs.get(key);
  if (!doc?.mask || !pictureStrokes(doc).some((stroke) => stroke.underneath)) return undefined;
  doc.mask.ver = doc.ver;
  return pictureDocUrl(doc.mask).split(",")[1];
}

function pictureDocUrl(doc) {
  if (doc.urlVer !== doc.ver) {
    const c = document.createElement("canvas");
    c.width = doc.W;
    c.height = doc.H;
    c.getContext("2d").putImageData(new ImageData(doc.cur, doc.W, doc.H), 0, 0);
    doc.url = c.toDataURL("image/png");
    doc.urlVer = doc.ver;
  }
  return doc.url;
}

// The picture with its unapplied strokes, as a URL, or null without any. `edit` asks about one tool's strokes only.
function pictureEditUrl(target, id, edit = null) {
  const doc = pictureDocs.get(`${target}:${id}`);
  if (!doc || !(edit ? doc.edits[edit].n : pictureStrokes(doc).length)) return null;
  return pictureDocUrl(doc);
}

// Applied ("cut:<target>:<id>", or any other edit of that picture): the strokes are in the saved picture now. A
// document a tool still draws on goes on from its pixels.
function pictureDocsForget(keys) {
  (keys || []).forEach((k) => {
    const key = k.slice(k.indexOf(":") + 1);
    const doc = pictureDocs.get(key);
    if (!doc) return;
    if (!doc.repaint) {
      pictureDocs.delete(key);
      return;
    }
    doc.base.set(doc.cur);
    if (doc.mask) doc.mask.base.set(doc.mask.cur);
    doc.versions.splice(0, Infinity, doc);
    Object.values(doc.edits).forEach((e) => Object.assign(e, { src: "", log: [], n: 0 }));
  });
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error("Failed to load cutout layer."));
    im.src = src;
  });
}

// CUTOUT-UX: squared distance from (px, py) to the segment (x0, y0)-(x1, y1)
function segDist2(px, py, x0, y0, x1, y1) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len2 = dx * dx + dy * dy;
  let t = 0;
  if (len2 > 1e-6) t = Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / len2));
  const cx = x0 + t * dx;
  const cy = y0 + t * dy;
  return (px - cx) * (px - cx) + (py - cy) * (py - cy);
}

// Color distance uses the same tolerance scale as white cleanup, relative to the chosen color.
function backgroundColorDistance(src, i, color) {
  const r = 255 - Math.abs(src[i] - color[0]), g = 255 - Math.abs(src[i + 1] - color[1]), b = 255 - Math.abs(src[i + 2] - color[2]);
  const mx = Math.max(r, g, b);
  return (255 - mx) + (mx - Math.min(r, g, b)) * 1.35;
}

// Opaque backgrounds need no existing cutout: only matching regions connected to the image border.
// Brush application is still local. Enclosed clothing of the same color is not a border seed.
function backgroundBorderMask(data, w, h, color, tolerance) {
  const seen = new Uint8Array(w * h), queue = new Int32Array(w * h);
  // Already-cut-out art uses the edge/hole protections below, not image-border flooding.
  for (let k = 0; k < w * h; k++) if (data[k * 4 + 3] < 255) return seen;
  let head = 0, tail = 0;
  const add = (k) => {
    if (seen[k] || data[k * 4 + 3] === 0 || backgroundColorDistance(data, k * 4, color) > tolerance) return;
    seen[k] = 1; queue[tail++] = k;
  };
  for (let x = 0; x < w; x++) { add(x); add((h - 1) * w + x); }
  for (let y = 1; y < h - 1; y++) { add(y * w); add(y * w + w - 1); }
  while (head < tail) {
    const k = queue[head++], x = k % w, y = (k / w) | 0;
    if (x) add(k - 1); if (x + 1 < w) add(k + 1);
    if (y) add(k - w); if (y + 1 < h) add(k + w);
  }
  return seen;
}

// ==== CUTOUT-UX: Background eraser ====
// `segs` is a list of [x0, y0, x1, y1]. `seedAlpha` (optional, w*h): 0 = background, 1 = cleared by an
// earlier Background eraser, 255 = visible. Only real background seeds the pale fill (A), so scrubbing can't creep
// into white clothing; the edge rules (B, D) also count self-cleared pixels near background (see edge).
// `full` (optional, {d, W, H}): the whole image, so rule E can follow a gap past the brush's region.
// Removes, inside the brush:
//  A. pale pixels outside the outline: reachable from transparency through pale pixels (<= 3 px), with a
//     darker outline behind them or part of a tiny pale speck;
//  B. light grey speckles in the edge transition: low-chroma light pixels touching transparency right next
//     to the dark outline (where the outline is broken into dashes);
//  C. background showing through holes: small white (or see-through light grey) spots fully inside the
//     brush, enclosed by dark pixels (gaps between hair strands), not connected to the outside;
//  E. background trapped in a gap open to the background and walled in by dark outline;
//  F. art without outlines (leaves, stone): a small white pocket open to the background that the brush
//     centre is on, cleared under the brush;
//  D. anti-alias blends with the selected background on the edge (grey dots on an outline, pale fringe on
//     skin, the rim of a removed hole): un-mixed against the nearby solid color, keeping their coverage as
//     alpha so thin outlines stay smooth.
function eraseBackgroundBrushSegment(dst, w, h, minX, minY, segs, r, tol, seedAlpha = null, full = null, background = [255, 255, 255]) {
  // Similarity coordinates map the selected background to white. Existing spatial protections
  // then work by color contrast, including for black/colored backgrounds. White is unchanged.
  const [br, bg, bb] = background;
  const distanceAt = (src, i) => backgroundColorDistance(src, i, background);
  const similarityLumaAt = (src, i) => 0.299 * (255 - Math.abs(src[i] - br)) + 0.587 * (255 - Math.abs(src[i + 1] - bg)) + 0.114 * (255 - Math.abs(src[i + 2] - bb));
  const N = w * h;
  const r2 = r * r;
  const inBrush = new Uint8Array(N);
  for (let py = 0; py < h; py++) {
    const gy = minY + py;
    for (let px = 0; px < w; px++) {
      const gx = minX + px;
      for (let s = 0; s < segs.length; s++) {
        const g = segs[s];
        if (segDist2(gx, gy, g[0], g[1], g[2], g[3]) <= r2) { inBrush[py * w + px] = 1; break; }
      }
    }
  }
  const luma = new Float32Array(N);
  const chroma = new Float32Array(N);
  const pale = new Uint8Array(N);
  const clear = new Uint8Array(N); // real background at stroke start
  for (let k = 0; k < N; k++) {
    const i = k * 4;
    const rv = 255 - Math.abs(dst[i] - br), gv = 255 - Math.abs(dst[i + 1] - bg), bv = 255 - Math.abs(dst[i + 2] - bb);
    luma[k] = 0.299 * rv + 0.587 * gv + 0.114 * bv;
    const maxC = Math.max(rv, gv, bv), minC = Math.min(rv, gv, bv);
    chroma[k] = maxC - minC;
    clear[k] = (seedAlpha ? seedAlpha[k] : dst[i + 3]) === 0 ? 1 : 0;
    if (dst[i + 3] === 0) continue;
    if ((255 - maxC) + (maxC - minC) * 1.35 <= tol) pale[k] = 1;
  }
  // edge for rules B / D: background plus pixels Background eraser cleared earlier right next to it (one layer).
  // edgeFar also counts those within 4 px; only see-through mid-grey outline blends may use it (never
  // solid cloth or white).
  // Both are hard limits however often the same spot is scrubbed.
  const edge = clear.slice();
  const edgeFar = clear.slice();
  const oldHole = new Uint8Array(N); // cleared by an earlier Background eraser more than 4 px inside: a removed hole
  if (seedAlpha) {
    const dist4 = new Int8Array(N).fill(-1);
    let fr = [];
    for (let k = 0; k < N; k++) if (clear[k]) { dist4[k] = 0; fr.push(k); }
    for (let d = 1; d <= 4 && fr.length; d++) {
      const nf = [];
      for (const k of fr) {
        const x = k % w, y = (k / w) | 0;
        for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
          const nx = x + ox, ny = y + oy;
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          const n = ny * w + nx;
          if (dist4[n] === -1) { dist4[n] = d; nf.push(n); }
        }
      }
      fr = nf;
    }
    for (let k = 0; k < N; k++) {
      if (seedAlpha[k] === 1 && dist4[k] === -1) oldHole[k] = 1;
      if (seedAlpha[k] !== 1 || dist4[k] === -1) continue;
      edgeFar[k] = 1;
      if (dist4[k] === 1) edge[k] = 1;
    }
  }
  const opaqueDark = (n, ref) => dst[n * 4 + 3] > 200 && luma[n] < ref - 70;
  const darkWithin = (x, y, rad, ref) => {
    for (let yy = Math.max(0, y - rad); yy <= Math.min(h - 1, y + rad); yy++)
      for (let xx = Math.max(0, x - rad); xx <= Math.min(w - 1, x + rad); xx++) if (opaqueDark(yy * w + xx, ref)) return true;
    return false;
  };
  const depth = 3;
  // A: BFS from stroke-start transparency into pale pixels (8-connected), at most `depth` steps
  const dist = new Int16Array(N).fill(-1);
  let q = [];
  for (let k = 0; k < N; k++) if (clear[k]) { dist[k] = 0; q.push(k); }
  for (let d = 1; d <= depth && q.length; d++) {
    const nq = [];
    for (const k of q) {
      const x = k % w, y = (k / w) | 0;
      for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
        if (!ox && !oy) continue;
        const nx = x + ox, ny = y + oy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const n = ny * w + nx;
        if (dist[n] !== -1 || !pale[n]) continue;
        dist[n] = d; nq.push(n);
      }
    }
    q = nq;
  }
  // pale components (8-connected) and their sizes: tiny ones are specks
  const comp = new Int32Array(N).fill(-1);
  const cSize = [];
  for (let k = 0; k < N; k++) {
    if (!pale[k] || comp[k] !== -1) continue;
    const id = cSize.length; const st = [k]; let size = 0; comp[k] = id;
    while (st.length) {
      const c = st.pop(); size++;
      const x = c % w, y = (c / w) | 0;
      for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
        if (!ox && !oy) continue;
        const nx = x + ox, ny = y + oy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const n = ny * w + nx;
        if (pale[n] && comp[n] === -1) { comp[n] = id; st.push(n); }
      }
    }
    cSize.push(size);
  }
  const kill = new Uint8Array(N);
  const borderMask = full && (full.borderMask || backgroundBorderMask(full.d, full.W, full.H, background, tol));
  if (borderMask) for (let k = 0; k < N; k++) {
    if (inBrush[k] && borderMask[(minY + ((k / w) | 0)) * full.W + minX + (k % w)]) kill[k] = 1;
  }
  // A
  for (let k = 0; k < N; k++) {
    if (!inBrush[k] || !pale[k] || dist[k] <= 0) continue;
    const x = k % w, y = (k / w) | 0;
    if (cSize[comp[k]] <= 24 || darkWithin(x, y, depth + 1, luma[k])) kill[k] = 1;
  }
  // E: background trapped in a gap (between sleeve and body, between hair strands): a white area open to the
  //    background and walled in by dark outline, cleared under the brush however deep it goes. White
  //    clothing borders its own shading, not mostly dark outline, so it doesn't qualify.
  //    The white area is followed across the whole image (`full`), up to 6000 px.
  const isGap = new Int8Array(cSize.length); // 0 unknown, 1 gap, -1 not
  const gapCheck = (k) => {
    const src = full ? full.d : dst, SW = full ? full.W : w, SH = full ? full.H : h;
    const ox0 = full ? minX : 0, oy0 = full ? minY : 0;
    const paleAt = (j) => {
      const i = j * 4;
      if (src[i + 3] === 0) return false;
      return distanceAt(src, i) <= tol;
    };
    const start = (oy0 + ((k / w) | 0)) * SW + ox0 + (k % w);
    const seenG = new Set([start]), ring = new Set();
    const st = [start];
    let open = false;
    while (st.length) {
      const c = st.pop();
      if (seenG.size > 6000) return false;
      const x = c % SW, y = (c / SW) | 0;
      for (let oy = -2; oy <= 2; oy++) for (let ox = -2; ox <= 2; ox++) {
        if (!ox && !oy) continue;
        const nx = x + ox, ny = y + oy;
        if (nx < 0 || ny < 0 || nx >= SW || ny >= SH) continue;
        const n = ny * SW + nx;
        const near = ox >= -1 && ox <= 1 && oy >= -1 && oy <= 1;
        if (src[n * 4 + 3] === 0) { if (near) open = true; continue; }
        if (paleAt(n)) { if (near && !seenG.has(n)) { seenG.add(n); st.push(n); } continue; }
        ring.add(n);
      }
    }
    if (!open || seenG.size <= 24 || !ring.size) return false;
    let dark = 0;
    for (const n of ring) { const i = n * 4; if (similarityLumaAt(src, i) < 100) dark++; }
    return dark / ring.size >= 0.45;
  };
  for (let k = 0; k < N; k++) {
    if (!inBrush[k] || !pale[k] || kill[k]) continue;
    const id = comp[k];
    if (!isGap[id]) isGap[id] = gapCheck(k) ? 1 : -1;
    if (isGap[id] === 1) kill[k] = 1;
  }
  const chromaMax = 24 + tol * 0.5;
  // Un-mix pixel k as a blend of the selected background and a contrasting solid pixel nearby (the outline, or
  // the skin / cloth behind a fringe). Returns [r, g, b, coverage] or null when it isn't such a blend.
  const wdOf = (n) => distanceAt(dst, n * 4);
  const maxErr = 24 + tol * 0.4;
  const unmix = (k) => {
    const i = k * 4, x = k % w, y = (k / w) | 0;
    let best = -1, bestW = wdOf(k) + 25;
    for (let yy = Math.max(0, y - 2); yy <= Math.min(h - 1, y + 2); yy++)
      for (let xx = Math.max(0, x - 2); xx <= Math.min(w - 1, x + 2); xx++) {
        const n = yy * w + xx;
        if (dst[n * 4 + 3] > 200 && !kill[n]) { const wv = wdOf(n); if (wv > bestW) { bestW = wv; best = n; } }
      }
    if (best < 0) return null;
    const fr = dst[best * 4], fg = dst[best * 4 + 1], fb = dst[best * 4 + 2];
    const dr = br - fr, dg = bg - fg, db = bb - fb;
    const den = dr * dr + dg * dg + db * db;
    if (den < 2500) return null;
    const af = Math.max(0, Math.min(1, ((br - dst[i]) * dr + (bg - dst[i + 1]) * dg + (bb - dst[i + 2]) * db) / den));
    const err = Math.max(Math.abs(dst[i] - (br - af * dr)), Math.abs(dst[i + 1] - (bg - af * dg)), Math.abs(dst[i + 2] - (bb - af * db)));
    return err > maxErr ? null : [fr, fg, fb, af];
  };
  // soft results: [k, r, g, b, alpha]. A blend keeps its coverage as alpha, so a thin anti-aliased outline
  // stays smooth instead of turning into a sawtooth of kept and cleared pixels.
  const soft = [];
  const softKill = (k, mix) => {
    const a = Math.round(dst[k * 4 + 3] * mix[3]);
    if (a < 24) kill[k] = 1;
    else soft.push([k, mix[0], mix[1], mix[2], a]);
  };
  // B: light low-chroma pixels touching (stroke-start) transparency next to the dark outline
  const bList = [];
  for (let k = 0; k < N; k++) {
    if (!inBrush[k] || kill[k] || dst[k * 4 + 3] === 0) continue;
    if (luma[k] < 140 || chroma[k] > chromaMax) continue;
    const x = k % w, y = (k / w) | 0;
    let touches = false;
    for (let oy = -1; oy <= 1 && !touches; oy++) for (let ox = -1; ox <= 1; ox++) {
      const nx = x + ox, ny = y + oy;
      if ((ox || oy) && nx >= 0 && ny >= 0 && nx < w && ny < h && edge[ny * w + nx]) { touches = true; break; }
    }
    if (touches && darkWithin(x, y, 2, luma[k])) bList.push(k);
  }
  for (const k of bList) { const mix = unmix(k); if (mix) softKill(k, mix); else kill[k] = 1; }
  // C: enclosed holes fully inside the brush, ringed by dark pixels: pale pixels, plus light grey pixels when
  //    the hole is partly see-through (background bleeding through a gap; solid highlights stay) or right
  //    next to a hole already removed (the rest of the same gap). The brush centre steers: a spot the
  //    centre passes over that is at least half near-white counts as background too, and is cleared under
  //    the brush even when it is bigger than the brush. Spots the brush only grazes keep the strict rules.
  const aimR2 = Math.max(2.25, (r * 0.4) * (r * 0.4));
  const aimedAt = (c) => {
    const gx = minX + (c % w), gy = minY + ((c / w) | 0);
    for (const g of segs) if (segDist2(gx, gy, g[0], g[1], g[2], g[3]) <= aimR2) return true;
    return false;
  };
  // F: the white pocket's size across the whole image, or Infinity past `cap`
  const pocketSize = (k, cap) => {
    const src = full ? full.d : dst, SW = full ? full.W : w, SH = full ? full.H : h;
    const start = ((full ? minY : 0) + ((k / w) | 0)) * SW + (full ? minX : 0) + (k % w);
    const seenP = new Set([start]), st = [start];
    while (st.length) {
      const c = st.pop();
      if (seenP.size > cap) return Infinity;
      const x = c % SW, y = (c / SW) | 0;
      for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
        const nx = x + ox, ny = y + oy;
        if ((!ox && !oy) || nx < 0 || ny < 0 || nx >= SW || ny >= SH) continue;
        const n = ny * SW + nx, i = n * 4;
        if (seenP.has(n) || src[i + 3] === 0) continue;
        // white plus light grey (as in the hole rules), so shaded white cloth counts as one big area
        const rv = 255 - Math.abs(src[i] - br), gv = 255 - Math.abs(src[i + 1] - bg), bv = 255 - Math.abs(src[i + 2] - bb);
        const mxC = Math.max(rv, gv, bv), chC = mxC - Math.min(rv, gv, bv);
        const lum = 0.299 * rv + 0.587 * gv + 0.114 * bv;
        if ((255 - mxC) + chC * 1.35 > tol && !(lum >= 150 && chC <= chromaMax)) continue;
        seenP.add(n); st.push(n);
      }
    }
    return seenP.size;
  };
  const holeish = new Uint8Array(N);
  for (let k = 0; k < N; k++) if (pale[k] || (dst[k * 4 + 3] > 0 && luma[k] >= 150 && chroma[k] <= chromaMax)) holeish[k] = 1;
  const seen = new Uint8Array(N);
  const holes = [];
  for (let k0 = 0; k0 < N; k0++) {
    if (!holeish[k0] || seen[k0]) continue;
    const st = [k0], pix = []; seen[k0] = 1;
    let ok = true, allIn = true, allPale = true, seeThrough = false, paleN = 0, aimed = false, open = false, firstPale = -1;
    while (st.length) {
      const c = st.pop(); pix.push(c);
      if (dist[c] > 0) ok = false;
      if (!inBrush[c]) allIn = false;
      if (pale[c]) { paleN++; if (firstPale < 0) firstPale = c; } else allPale = false;
      if (dst[c * 4 + 3] <= 240) seeThrough = true;
      if (!aimed && inBrush[c] && aimedAt(c)) aimed = true;
      const x = c % w, y = (c / w) | 0;
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) allIn = false; // may continue past the region
      for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
        if (!ox && !oy) continue;
        const nx = x + ox, ny = y + oy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const n = ny * w + nx;
        if (edge[n]) ok = false; // touches the background: rules A / B / D handle it
        if (dst[n * 4 + 3] === 0) open = true; // F: background or cleared earlier (the rest of a pocket)
        if (holeish[n] && !seen[n]) { seen[n] = 1; st.push(n); }
      }
    }
    const steered = aimed && paleN * 2 >= pix.length;
    // F: no outline to tell background from object (pixel art with plain color edges), so the aim decides:
    //    a mostly white pocket open to the background, small across the whole image (white cloth on such
    //    art is bigger), is background under the brush.
    if (open && steered && firstPale >= 0 && pocketSize(firstPale, 1500) <= 1500) {
      for (const c of pix) if (inBrush[c]) kill[c] = 1;
      continue;
    }
    if (!ok || pix.length > 400) continue;
    let ringN = 0, ringDark = 0;
    for (const c of pix) {
      const x = c % w, y = (c / w) | 0;
      for (let oy = -2; oy <= 2; oy++) for (let ox = -2; ox <= 2; ox++) {
        const nx = x + ox, ny = y + oy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const n = ny * w + nx;
        if (holeish[n] || dst[n * 4 + 3] === 0) continue;
        ringN++;
        if (luma[n] < 100) ringDark++;
      }
    }
    // a spot bigger than the brush is cleared under it only when steered or next to a removed hole
    if (ringN && ringDark / ringN >= 0.6) holes.push({ pix, sure: (allIn && (allPale || seeThrough)) || steered, partial: !allIn });
  }
  // white-and-grey details (eyelets, highlights) are solid: removed only next to a removed hole
  const holeKill = new Uint8Array(N);
  const nextToHole = (pix) => {
    for (const c of pix) {
      const x = c % w, y = (c / w) | 0;
      for (let oy = -2; oy <= 2; oy++) for (let ox = -2; ox <= 2; ox++) {
        const nx = x + ox, ny = y + oy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const n = ny * w + nx;
        if (holeKill[n] || oldHole[n]) return true;
      }
    }
    return false;
  };
  for (let changed = true; changed;) {
    changed = false;
    for (const hl of holes) {
      if (hl.done || !(hl.sure || nextToHole(hl.pix))) continue;
      hl.done = changed = true;
      for (const c of hl.pix) if (!hl.partial || inBrush[c]) kill[c] = holeKill[c] = 1;
    }
  }
  // D: outline / white blends on the edge (grey or tinted anti-alias left by the selected background), also around
  //    whatever A-C just cleared (the rim of a removed hole): un-mixed, keeping their coverage as alpha.
  //    Only partly transparent or low-chroma pixels, so skin or colored cloth at the edge is left alone.
  const clearedNow = kill.slice();
  const inSoft = new Uint8Array(N);
  for (const t of soft) inSoft[t[0]] = 1;
  for (let k = 0; k < N; k++) {
    if (!inBrush[k] || kill[k] || inSoft[k] || dst[k * 4 + 3] === 0) continue;
    const i = k * 4;
    if (dst[i + 3] === 255 && chroma[k] > 30) continue;
    const x = k % w, y = (k / w) | 0;
    const em = luma[k] < 170 && dst[i + 3] < 255 ? edgeFar : edge;
    let touches = false;
    for (let oy = -1; oy <= 1 && !touches; oy++) for (let ox = -1; ox <= 1; ox++) {
      const nx = x + ox, ny = y + oy;
      if ((ox || oy) && nx >= 0 && ny >= 0 && nx < w && ny < h && (em[ny * w + nx] || clearedNow[ny * w + nx])) { touches = true; break; }
    }
    if (!touches) continue;
    const mix = unmix(k);
    if (!mix || mix[3] >= 0.94) continue;
    softKill(k, mix);
  }
  for (let k = 0; k < N; k++) if (kill[k]) dst[k * 4 + 3] = 0;
  for (const [k, r0, g0, b0, a0] of soft) { dst[k * 4] = r0; dst[k * 4 + 1] = g0; dst[k * 4 + 2] = b0; dst[k * 4 + 3] = a0; }
}
// ==== /CUTOUT-UX ====

function attachInlineZoomPan(
  frameEl,
  getImgEl,
  getCutoutOpts = null,
  onTransformChange = null,
  cutoutUiOpts = null
) {
  if (!frameEl || frameEl.dataset.zoomBound) return;
  frameEl.dataset.zoomBound = "1";
  const extBarHost = cutoutUiOpts?.externalBarHost || null;
  const pendingMode = !!cutoutUiOpts?.pending; // a result screen's Cut Out tool: strokes are pending edits
  const hideTriggerBtn = !!cutoutUiOpts?.hideTriggerBtn || pendingMode;
  const onAfterClose = cutoutUiOpts?.onAfterClose || null;
  // The page's own actions: `layers` reads a picture's cutout and raw layers, `save` stores a cutout.
  const actions = cutoutUiOpts?.actions || null;
  // Other images on the page that follow this view's zoom (a live preview drawn over the picture).
  const zoomImages = cutoutUiOpts?.zoomImages || (() => []);
  // The page's unapplied inpaint of a picture, "processed" or "raw": a URL, or null.
  const inpaintUrl = cutoutUiOpts?.inpaintUrl || (() => null);

  const pill = document.createElement("span");
  pill.className = "inline-zoom-pill";
  pill.title = "Click to reset zoom (100%)";
  pill.hidden = true;
  pill.addEventListener("pointerdown", (e) => e.stopPropagation());
  pill.addEventListener("dblclick", (e) => e.stopPropagation());
  pill.addEventListener("click", (e) => {
    e.stopPropagation();
    frameEl._resetZoom();
    refreshCutoutCursor(e.clientX, e.clientY, e.altKey);
  });
  frameEl.appendChild(pill);

  const st = { scale: 1, tx: 0, ty: 0, dragging: false, moved: false, sx: 0, sy: 0, spaceHeld: false };

  // Cutout touch-up state (lazy created on demand)
  const defaultTool = "erase_background";
  const cut = {
    active: false,
    tool: defaultTool, // "erase" | "erase_background" | "restore"
    size: 5,
    backgroundTol: 95,
    backgroundColor: "#ffffff",
    pickingColor: false,
    target: null,
    id: null,
    canvas: null,
    ctx: null,
    rawData: null,
    undoStack: [],
    redoStack: [],
    painting: false,
    lastPx: 0,
    lastPy: 0,
    lastClientX: null,
    lastClientY: null,
    boxLeft: 0,
    boxTop: 0,
    cursorEl: null,
    barEl: null,
    // CUTOUT-UX: edits go into `work` (the canvas pixels) and reach the canvas once per frame
    grid: 1, // brush cell in image pixels (always 1: the brush edits the image's own pixels)
    work: null,
    before: null, // pixels at stroke start, for the undo record
    strokeBox: null,
    queue: [],
    rafId: 0,
    dirtyBox: null,
    dirty: false, // edits not applied yet
    ewc: null, // pixels Background eraser cleared itself: never treated as background edge, so strokes can't creep inward
    cursorKey: "",
    save: null,
    openSeq: 0,
  };

  let cutoutBtn = null;
  if (typeof getCutoutOpts === "function" && !hideTriggerBtn) {
    cutoutBtn = document.createElement("button");
    cutoutBtn.type = "button";
    cutoutBtn.className = "inline-cutout-btn";
    cutoutBtn.textContent = "Cutout";
    cutoutBtn.title = "Touch up transparency cutout (Erase / Restore)";
    cutoutBtn.hidden = true;
    cutoutBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    cutoutBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (cut.active) requestCloseCutout(); // CUTOUT-UX: asks before dropping edits
      else {
        const opts = getCutoutOpts();
        if (opts) enterCutoutMode(opts);
      }
    });
    frameEl.appendChild(cutoutBtn);
  }

  frameEl._refreshCutoutBtn = () => {
    if (!cutoutBtn) return;
    const opts = typeof getCutoutOpts === "function" ? getCutoutOpts() : null;
    cutoutBtn.hidden = !opts && !cut.active;
  };
  frameEl._refreshCutoutBtn();

  function activePaintSession() {
    const p = frameEl._paintSession;
    return p && p.active && p.canvas ? p : null;
  }

  function getActiveVisualEl() {
    if (cut.active && cut.canvas) return cut.canvas;
    const p = activePaintSession();
    if (p) return p.canvas;
    return getImgEl();
  }

  function isZoomTransformed() {
    return Math.abs(st.scale - 1.0) > 0.01 || Math.hypot(st.tx, st.ty) > 1.0;
  }

  function apply(notify = true) {
    const img = getImgEl();
    const p = activePaintSession();
    const canvasMode = cut.active || !!p;
    const activeEl = getActiveVisualEl();
    const isIdentity = !isZoomTransformed();
    const allImgs = [...zoomImages(), img].filter(Boolean);
    if (!activeEl || (!canvasMode && (!img || img.hidden || !img.src)) || isIdentity) {
      st.scale = 1;
      st.tx = 0;
      st.ty = 0;
      for (const el of allImgs) {
        el.style.transform = "";
        el.classList.remove("zoom-pan-img", "zoom-pixel");
      }
      if (cut.canvas) {
        cut.canvas.style.transform = "";
        cut.canvas.classList.remove("zoom-pixel");
      }
      if (p) {
        p.canvas.style.transform = "";
        p.canvas.classList.remove("zoom-pixel");
      }
      pill.hidden = true;
      frameEl.style.cursor = canvasMode ? (spaceKeyHeld ? "grab" : "crosshair") : "";
      if (p) p.refreshCursor?.();
      if (notify && typeof onTransformChange === "function") onTransformChange(st);
      return;
    }
    const xf = `translate(${st.tx}px, ${st.ty}px) scale(${st.scale})`;
    if (!canvasMode) {
      for (const el of allImgs) {
        el.classList.add("zoom-pan-img");
        el.classList.toggle("zoom-pixel", st.scale >= 2.2);
        el.style.transform = xf;
      }
    } else {
      activeEl.classList.toggle("zoom-pixel", st.scale >= 2.2);
      activeEl.style.transform = xf;
    }
    pill.textContent =
      st.scale < 0.995
        ? `${Math.round(st.scale * 100)}% · dbl-click reset`
        : Math.abs(st.scale - 1.0) < 0.01
          ? "100% · dbl-click reset"
          : `${st.scale.toFixed(1)}× · dbl-click reset`;
    pill.hidden = false;
    if (st.dragging) frameEl.style.cursor = "grabbing";
    else if (canvasMode) frameEl.style.cursor = spaceKeyHeld ? "grab" : "crosshair";
    else frameEl.style.cursor = "grab";
    if (p) p.refreshCursor?.();
    if (notify && typeof onTransformChange === "function") onTransformChange(st);
  }

  frameEl._setTransform = (scale, tx, ty) => {
    st.scale = scale;
    st.tx = tx;
    st.ty = ty;
    apply(false);
  };

  frameEl._reapplyZoom = () => apply(false);

  frameEl._resetZoom = (notify = true) => {
    st.scale = 1;
    st.tx = 0;
    st.ty = 0;
    apply(notify);
  };

  // Where the picture sits in the frame before its zoom; a page that places it at a fraction of a pixel says so.
  const imgBaseOffset = cutoutUiOpts?.pictureOffset || (() => {
    const img = getImgEl();
    return img ? [img.offsetLeft || 0, img.offsetTop || 0] : [0, 0];
  });

  frameEl._enterZoomBox = (boxLeft, boxTop) => {
    if (isZoomTransformed()) {
      const [ox, oy] = imgBaseOffset();
      st.tx += (boxLeft - ox) * (st.scale - 1);
      st.ty += (boxTop - oy) * (st.scale - 1);
    }
    apply();
  };

  frameEl._exitZoomBox = (boxLeft, boxTop) => {
    if (isZoomTransformed()) {
      const [ox, oy] = imgBaseOffset();
      st.tx -= (boxLeft - ox) * (st.scale - 1);
      st.ty -= (boxTop - oy) * (st.scale - 1);
    }
    apply();
  };

  function closeCutoutMode() {
    cut.openSeq += 1;
    if (!cut.active) return;
    if (isZoomTransformed()) {
      const [ox, oy] = imgBaseOffset();
      st.tx -= (cut.boxLeft - ox) * (st.scale - 1);
      st.ty -= (cut.boxTop - oy) * (st.scale - 1);
    }
    cut.active = false;
    cut.tool = defaultTool;
    cut.painting = false;
    cut.lastClientX = null;
    cut.lastClientY = null;
    cut.undoStack = [];
    cut.redoStack = [];
    cut.rawData = null;
    // CUTOUT-UX
    if (cut.rafId) cancelAnimationFrame(cut.rafId);
    cut.rafId = 0;
    cut.queue = [];
    cut.work = null;
    cut.before = null;
    cut.strokeBox = null;
    cut.dirtyBox = null;
    cut.dirty = false;
    cut.cursorKey = "";
    cut.save = null;
    cut.ewc = null;
    if (cut.doc) pictureDocClose(cut.doc);
    cut.doc = null;
    if (cut.canvas) cut.canvas.remove();
    if (cut.cursorEl) cut.cursorEl.remove();
    if (cut.barEl) cut.barEl.remove();
    if (extBarHost) extBarHost.hidden = true;
    cut.canvas = null;
    cut.ctx = null;
    cut.cursorEl = null;
    cut.barEl = null;
    const img = getImgEl();
    if (img) img.style.visibility = "";
    frameEl.classList.remove("is-cutout-open", "is-cutout-pending");
    if (activeCutoutController && activeCutoutController.frameEl === frameEl) {
      activeCutoutController = null;
    }
    frameEl._refreshCutoutBtn();
    const closedScreen = cut.screen;
    cut.screen = null;
    apply();
    if (closedScreen && typeof xsRefresh === "function") xsRefresh(closedScreen);
    if (typeof onAfterClose === "function") onAfterClose();
  }

  function getEffectiveCutTool(altKey = false) {
    if (!altKey) return cut.tool;
    return cut.tool === "restore" ? "erase" : "restore";
  }

  // ==== CUTOUT-UX: brush on the art's pixel grid, thin pixel cursor, edits batched per frame,
  // undo by changed region (no full-image read-backs while painting) ====
  const CUT_UNDO_MAX = 30;

  // Brush radius in grid cells; a cell is hit when its centre is within it.
  // Size 1 maps to radius 0 so Erase/Restore can hit a single 1x1 pixel (or 1 grid cell).
  function cutCellRadius() {
    if (cut.size <= 1) return 0;
    return Math.max(0.5, (cut.size - 1) / Math.max(1, cut.grid));
  }

  // Image-pixel point -> centre of its grid cell, in cell units.
  function cutCell(px, py) {
    const g = Math.max(1, cut.grid);
    return [Math.floor(px / g), Math.floor(py / g)];
  }

  // Cells hit by a brush of radius R (cells) centred on the origin cell: [[di, dj], ...]
  function cutDiscCells(R) {
    const n = Math.ceil(R);
    const r2 = (R + 0.5) * (R + 0.5); // (R + 0.5)^2 with "<" gives round pixel discs without single-cell nubs
    const out = [];
    for (let dj = -n; dj <= n; dj++) for (let di = -n; di <= n; di++) if (di * di + dj * dj < r2) out.push([di, dj]);
    return out;
  }

  function drawCursorShape(mode, cs, R) {
    const el = cut.cursorEl;
    const dpr = window.devicePixelRatio || 1;
    const n = Math.ceil(R);
    const margin = 3;
    const css = (2 * n + 1) * cs + margin * 2;
    el.width = Math.max(1, Math.ceil(css * dpr));
    el.height = el.width;
    el.style.width = `${css}px`;
    el.style.height = `${css}px`;
    const g2 = el.getContext("2d");
    g2.clearRect(0, 0, el.width, el.height);
    const color = mode === "restore" ? "#6ef2a5" : mode === "erase_background" ? "#8be9fd" : "#fff0a8";
    const path = new Path2D();
    const o = margin * dpr;
    const c = cs * dpr;
    if (cs < 2.5) {
      // cells smaller than a few screen pixels: a stepped outline would be noise, draw a plain ring
      const mid = el.width / 2;
      path.arc(mid, mid, Math.max(1, R * c), 0, Math.PI * 2);
    } else {
      // outline of the cells the brush will change, drawn along their edges
      const set = new Set(cutDiscCells(R).map(([a, b]) => `${a},${b}`));
      const has = (a, b) => set.has(`${a},${b}`);
      const px = (v) => Math.round(o + (v + n) * c) + 0.5;
      set.forEach((k) => {
        const [a, b] = k.split(",").map(Number);
        if (!has(a, b - 1)) { path.moveTo(px(a) - 0.5, px(b)); path.lineTo(px(a + 1) + 0.5, px(b)); }
        if (!has(a, b + 1)) { path.moveTo(px(a) - 0.5, px(b + 1)); path.lineTo(px(a + 1) + 0.5, px(b + 1)); }
        if (!has(a - 1, b)) { path.moveTo(px(a), px(b) - 0.5); path.lineTo(px(a), px(b + 1) + 0.5); }
        if (!has(a + 1, b)) { path.moveTo(px(a + 1), px(b) - 0.5); path.lineTo(px(a + 1), px(b + 1) + 0.5); }
      });
    }
    g2.lineCap = "square";
    g2.strokeStyle = "rgba(0, 0, 0, 0.85)";
    g2.lineWidth = 3 * dpr;
    g2.stroke(path);
    g2.strokeStyle = color;
    g2.lineWidth = Math.max(1, Math.round(dpr));
    g2.stroke(path);
  }

  const brushImage = () => cut.underneath ? cut.doc.mask.work : cut.work;

  function refreshCutoutCursor(clientX = null, clientY = null, altKey = false) {
    if (cut.pickingColor) { if (cut.cursorEl) cut.cursorEl.hidden = true; return; }
    if (!cut.active || !cut.canvas || !cut.cursorEl) return;
    if (clientX !== null && clientY !== null) {
      cut.lastClientX = clientX;
      cut.lastClientY = clientY;
    }
    if (cut.lastClientX === null || cut.lastClientY === null) return;
    const fRect = frameEl.getBoundingClientRect();
    const cRect = cut.canvas.getBoundingClientRect();
    const sx = cRect.width / brushImage().width; // screen px per image px
    const g = Math.max(1, cut.grid);
    const cs = g * sx; // screen px per cell
    const R = cutCellRadius();
    const n = Math.ceil(R);
    const mode = getEffectiveCutTool(altKey);
    const key = `${mode}|${cs.toFixed(3)}|${R}|${window.devicePixelRatio || 1}`;
    if (key !== cut.cursorKey) {
      drawCursorShape(mode, cs, R);
      cut.cursorKey = key;
    }
    // snap to the cell under the pointer, so the outline sits exactly on the cells it will change
    const ix = ((cut.lastClientX - cRect.left) / cRect.width) * brushImage().width;
    const iy = ((cut.lastClientY - cRect.top) / cRect.height) * brushImage().height;
    const [ci, cj] = cutCell(ix, iy);
    const left = cRect.left + (ci - n) * cs - 3 - fRect.left - frameEl.clientLeft;
    const top = cRect.top + (cj - n) * cs - 3 - fRect.top - frameEl.clientTop;
    cut.cursorEl.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
    cut.cursorEl.hidden = false;
  }

  function growBox(box, x0, y0, x1, y1) {
    if (!box) return { x0, y0, x1, y1 };
    return { x0: Math.min(box.x0, x0), y0: Math.min(box.y0, y0), x1: Math.max(box.x1, x1), y1: Math.max(box.y1, y1) };
  }

  // Apply one batch of segments [[ax, ay, bx, by], ...] (image px) to `cut.work`.
  function paintSegments(segs, mode) {
    const c = cut.canvas;
    if (!c || !cut.work || !cut.rawData || !segs.length) return;
    const { width: W, height: H } = brushImage();
    const g = Math.max(1, cut.grid);
    const dst = cut.work.data;
    const raw = cut.rawData.data;
    const R = cutCellRadius();
    const R2 = (R + 0.5) * (R + 0.5); // same disc as the cursor (cutDiscCells)

    if (mode === "erase_background") {
      // per-pixel background cleanup in one pass over the frame's region
      const r = Math.max(1, cut.size);
      const pad = 10;
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      segs.forEach((s) => {
        x0 = Math.min(x0, s[0], s[2]); y0 = Math.min(y0, s[1], s[3]);
        x1 = Math.max(x1, s[0], s[2]); y1 = Math.max(y1, s[1], s[3]);
      });
      const minX = Math.max(0, Math.floor((x0 - r - pad) / g) * g);
      const minY = Math.max(0, Math.floor((y0 - r - pad) / g) * g);
      const maxX = Math.min(W - 1, Math.ceil((x1 + r + pad + 1) / g) * g - 1);
      const maxY = Math.min(H - 1, Math.ceil((y1 + r + pad + 1) / g) * g - 1);
      const w = maxX - minX + 1;
      const h = maxY - minY + 1;
      if (w <= 0 || h <= 0) return;
      const region = new Uint8ClampedArray(w * h * 4);
      for (let y = 0; y < h; y++) region.set(dst.subarray(((minY + y) * W + minX) * 4, ((minY + y) * W + minX + w) * 4), y * w * 4);
      const ewc = cut.ewc;
      const seed = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const gk = (minY + y) * W + minX + x;
        seed[y * w + x] = dst[gk * 4 + 3] !== 0 ? 255 : ewc && ewc[gk] ? 1 : 0;
      }
      const background = [1, 3, 5].map((n) => parseInt(cut.backgroundColor.slice(n, n + 2), 16));
      const borderKey = cut.backgroundColor + ":" + cut.backgroundTol;
      if (cut.backgroundBorderKey !== borderKey || !cut.backgroundBorder) {
        cut.backgroundBorder = cut.sourceWasOpaque ? backgroundBorderMask(raw, W, H, background, cut.backgroundTol) : new Uint8Array(W * H);
        cut.backgroundBorderKey = borderKey;
      }
      eraseBackgroundBrushSegment(region, w, h, minX, minY, segs, r, cut.backgroundTol ?? 95, seed, { d: dst, W, H, borderMask: cut.backgroundBorder }, background);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const gk = (minY + y) * W + minX + x;
        if (ewc && dst[gk * 4 + 3] > 0 && region[(y * w + x) * 4 + 3] === 0) ewc[gk] = 1;
      }
      for (let y = 0; y < h; y++) dst.set(region.subarray(y * w * 4, (y + 1) * w * 4), ((minY + y) * W + minX) * 4);
      cut.dirtyBox = growBox(cut.dirtyBox, minX, minY, maxX, maxY);
      return;
    }

    // erase / restore: whole cells whose centre is within the brush of the stroke
    const heal = mode === "restore" && g === 1 ? 5 : 0; // soft rim heal only makes sense without a grid
    const outer2 = (R + 0.5 + heal) * (R + 0.5 + heal);
    const nC = Math.ceil(R + heal);
    const cellsW = Math.ceil(W / g);
    const cellsH = Math.ceil(H / g);
    segs.forEach(([ax, ay, bx, by]) => {
      const [ai, aj] = cutCell(ax, ay);
      const [bi, bj] = cutCell(bx, by);
      const i0 = Math.max(0, Math.min(ai, bi) - nC);
      const i1 = Math.min(cellsW - 1, Math.max(ai, bi) + nC);
      const j0 = Math.max(0, Math.min(aj, bj) - nC);
      const j1 = Math.min(cellsH - 1, Math.max(aj, bj) + nC);
      if (i1 < i0 || j1 < j0) return;
      for (let j = j0; j <= j1; j++) {
        for (let i = i0; i <= i1; i++) {
          const d2 = segDist2(i, j, ai, aj, bi, bj);
          if (d2 > outer2) continue;
          const xEnd = Math.min(W, i * g + g);
          const yEnd = Math.min(H, j * g + g);
          for (let y = j * g; y < yEnd; y++) {
            for (let x = i * g; x < xEnd; x++) {
              const k = (y * W + x) * 4;
              if (cut.underneath) {
                if (d2 < R2) cut.doc.mask.cur[k + 3] = mode === "erase" ? 255 : 0;
                continue;
              }
              if (cut.ewc && d2 < R2) cut.ewc[y * W + x] = 0; // a plain Erase / Restore makes it ordinary again
              if (d2 >= R2) {
                // 5px contour-seam heal band for restore: only heals existing semi-transparent rim (0 < a < 255)
                const dstA = dst[k + 3];
                if (dstA > 0 && dstA < 255) {
                  const blend = Math.max(0, Math.min(1, 1 - (Math.sqrt(d2) - R) / 5));
                  dst[k] = Math.round(dst[k] * (1 - blend) + raw[k] * blend);
                  dst[k + 1] = Math.round(dst[k + 1] * (1 - blend) + raw[k + 1] * blend);
                  dst[k + 2] = Math.round(dst[k + 2] * (1 - blend) + raw[k + 2] * blend);
                  dst[k + 3] = Math.max(dstA, Math.round(dstA + (raw[k + 3] - dstA) * blend));
                }
              } else if (mode === "erase") {
                dst[k + 3] = 0;
              } else {
                dst[k] = raw[k];
                dst[k + 1] = raw[k + 1];
                dst[k + 2] = raw[k + 2];
                dst[k + 3] = raw[k + 3];
              }
            }
          }
        }
      }
      cut.dirtyBox = growBox(cut.dirtyBox, i0 * g, j0 * g, Math.min(W, (i1 + 1) * g) - 1, Math.min(H, (j1 + 1) * g) - 1);
    });
  }

  // Push the changed region of `cut.work` to the canvas.
  function flushCanvas() {
    const b = cut.dirtyBox;
    if (!b || !cut.ctx || !cut.work) return;
    cut.dirtyBox = null;
    if (!cut.underneath) cut.ctx.putImageData(cut.work, 0, 0, b.x0, b.y0, b.x1 - b.x0 + 1, b.y1 - b.y0 + 1);
    cut.strokeBox = growBox(cut.strokeBox, b.x0, b.y0, b.x1, b.y1);
  }

  function flushStroke() {
    cut.rafId = 0;
    if (!cut.queue.length) return;
    const byMode = new Map();
    cut.queue.forEach((q) => {
      if (!byMode.has(q.mode)) byMode.set(q.mode, []);
      byMode.get(q.mode).push(q.seg);
    });
    cut.queue = [];
    byMode.forEach((segs, mode) => paintSegments(segs, mode));
    flushCanvas();
  }

  function queueSegment(x0, y0, x1, y1, mode) {
    cut.queue.push({ seg: [x0, y0, x1, y1], mode });
    if (!cut.rafId) cut.rafId = requestAnimationFrame(flushStroke);
  }

  function cropPixels(data, W, b) {
    const w = b.x1 - b.x0 + 1;
    const h = b.y1 - b.y0 + 1;
    const out = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) out.set(data.subarray(((b.y0 + y) * W + b.x0) * 4, ((b.y0 + y) * W + b.x1 + 1) * 4), y * w * 4);
    return out;
  }

  function pastePixels(pixels, b) {
    const W = cut.canvas.width;
    const w = b.x1 - b.x0 + 1;
    const h = b.y1 - b.y0 + 1;
    for (let y = 0; y < h; y++) cut.work.data.set(pixels.subarray(y * w * 4, (y + 1) * w * 4), ((b.y0 + y) * W + b.x0) * 4);
    cut.ctx.putImageData(cut.work, 0, 0, b.x0, b.y0, w, h);
  }

  function beginStroke() {
    cut.before = cut.doc ? null : cut.work.data.slice(); // a memory copy, much cheaper than reading the canvas back
    cut.strokeBox = null;
  }

  function endStroke() {
    if (cut.rafId) {
      cancelAnimationFrame(cut.rafId);
      flushStroke();
    }
    const b = cut.strokeBox;
    if (b && (cut.doc || cut.before)) {
      const W = cut.canvas.width;
      if (cut.doc) {
        pictureDocRecord(cut.doc, "cut", b, { underneath: cut.underneath, screen: cut.screen, label: "Cut Out", action: actions.save,
          args: actions.args || ((target, id, cutout_b64) => ({ target, id, cutout_b64 })) });
      } else {
        cut.undoStack.push({ box: b, before: cropPixels(cut.before, W, b), after: cropPixels(cut.work.data, W, b) });
        if (cut.undoStack.length > CUT_UNDO_MAX) cut.undoStack.shift();
        cut.redoStack = [];
        cut.dirty = true;
      }
    }
    cut.before = null;
    cut.strokeBox = null;
    updateCutoutBarState();
  }

  function repaintFromDoc() {
    if (!cut.active || !cut.ctx || !cut.work || cut.scope) return;
    cut.ctx.putImageData(cut.work, 0, 0);
  }

  function undoCutout() {
    if (!cut.active || !cut.ctx || !cut.undoStack.length || cut.painting) return;
    const rec = cut.undoStack.pop();
    pastePixels(rec.before, rec.box);
    cut.redoStack.push(rec);
    if (cut.redoStack.length > CUT_UNDO_MAX) cut.redoStack.shift();
    cut.dirty = true;
    updateCutoutBarState();
  }

  function redoCutout() {
    if (!cut.active || !cut.ctx || !cut.redoStack.length || cut.painting) return;
    const rec = cut.redoStack.pop();
    pastePixels(rec.after, rec.box);
    cut.undoStack.push(rec);
    if (cut.undoStack.length > CUT_UNDO_MAX) cut.undoStack.shift();
    cut.dirty = true;
    updateCutoutBarState();
  }

  // Close, asking first when there are edits that aren't applied. Resolves true when closed.
  async function requestCloseCutout() {
    if (!cut.active) return true;
    if (cut.painting) endStroke();
    if (pendingMode) {
      closeCutoutMode(); // the edits stay pending
      return true;
    }
    if (cut.dirty) {
      const pick = await ps.confirm({
        title: "Apply your cutout edits?",
        message: "The cutout has edits that aren't applied yet. Closing without applying throws them away.",
        choices: [
          { id: "keep", label: "Keep Editing" },
          { id: "discard", label: "Discard", danger: true },
          { id: "apply", label: "Apply", primary: true },
        ],
      });
      if (!cut.active) return true;
      if (!pick || pick === "keep") return false;
      if (pick === "apply") return typeof cut.save === "function" ? await cut.save() : false;
    }
    closeCutoutMode();
    return true;
  }
  // ==== /CUTOUT-UX ====

  let undoBtnRef = null;
  let redoBtnRef = null;
  function updateCutoutBarState() {
    if (undoBtnRef) undoBtnRef.disabled = cut.undoStack.length === 0;
    if (redoBtnRef) redoBtnRef.disabled = cut.redoStack.length === 0;
    if (cut.barEl) {
      if (cut.scope) {
        pxFillSeg(cut.scope, [["piece", "Piece"], ["under", "Underneath"]], cut.underneath ? "under" : "piece", (value) => {
          cut.underneath = value === "under";
          const { width, height } = brushImage();
          if (cut.canvas.width !== width || cut.canvas.height !== height) {
            cut.canvas.width = width;
            cut.canvas.height = height;
            cut.ctx.imageSmoothingEnabled = false;
            cut.ctx.drawImage(getImgEl(), 0, 0, width, height);
          }
          cut.pickingColor = false;
          updateCutoutBarState();
        });
        if (cut.underneath && cut.tool === "erase_background") cut.tool = "erase";
      }
      if (pendingMode) cut.barEl.querySelector("[data-cut-remove]").disabled = cut.underneath;
      cut.barEl.querySelectorAll("[data-cut-tool]").forEach((b) => {
        if (b.dataset.cutTool === "erase_background") b.disabled = cut.underneath;
        b.classList.toggle("active", b.dataset.cutTool === cut.tool);
      });
      const tolWrap = cut.barEl.querySelector("[data-cut-tol-wrap]");
      if (tolWrap) tolWrap.hidden = cut.tool !== "erase_background";
      const colorWrap = cut.barEl.querySelector("[data-cut-color-wrap]");
      if (colorWrap) colorWrap.hidden = cut.tool !== "erase_background";
      const colorInput = cut.barEl.querySelector("[data-cut-color]");
      if (colorInput) colorInput.value = cut.backgroundColor;
      cut.barEl.querySelector("[data-cut-pick]")?.classList.toggle("active", cut.pickingColor);
      if (cut.canvas) cut.canvas.style.cursor = cut.pickingColor ? "crosshair" : "";
      if (cut.pickingColor && cut.cursorEl) cut.cursorEl.hidden = true;
    }
    refreshCutoutCursor(null, null, false);
  }

  async function enterCutoutMode(opts) {
    const seq = ++cut.openSeq;
    if (activeCutoutController && activeCutoutController.frameEl !== frameEl) {
      if (!(await activeCutoutController.close())) return false; // CUTOUT-UX: may ask to apply first
    }
    if (cut.active && !(await requestCloseCutout())) return false;
    cut.openSeq = seq;
    const q = new URLSearchParams({ target: opts.target });
    if (opts.id) q.set("id", opts.id);
    try {
      const inpaintCutUrl = inpaintUrl(opts.target, opts.id, "processed");
      const urls = inpaintCutUrl ? { cutout: inpaintCutUrl, raw: inpaintUrl(opts.target, opts.id, "raw") || inpaintCutUrl } : opts.urls;
      let data;
      let cutSrc;
      let rawSrc;
      if (urls) {
        data = { target: opts.target, id: opts.id };
        cutSrc = urls.cutout;
        rawSrc = urls.raw;
      } else {
        data = await ps.call(actions.layers, Object.fromEntries(q));
        if (seq !== cut.openSeq) return false;
        cutSrc = `data:image/png;base64,${data.cutout_b64}`;
        rawSrc = `data:image/png;base64,${data.raw_b64}`;
      }
      const [cutImg, rawImg, maskImg] = await Promise.all([
        loadImageElement(cutSrc),
        loadImageElement(rawSrc),
        opts.underneath?.url && loadImageElement(opts.underneath.url),
      ]);
      if (seq !== cut.openSeq) return false;
      const W = data.width || cutImg.naturalWidth;
      const H = data.height || cutImg.naturalHeight;

      const canvas = document.createElement("canvas");
      canvas.className = "cutout-edit-canvas";
      canvas.width = W;
      canvas.height = H;
      const cw = Math.max(1, frameEl.clientWidth);
      const ch = Math.max(1, frameEl.clientHeight);
      // a result screen's picture keeps its margin (theme.css .xs-frame img): the same size with the tool on
      const fit = pendingMode ? Math.min(Math.max(1, cw - 28) / W, Math.max(1, ch - 24) / H) : Math.min(cw / W, ch / H);
      const dispW = W * fit;
      const dispH = H * fit;
      cut.boxLeft = (cw - dispW) * 0.5;
      cut.boxTop = (ch - dispH) * 0.5;
      canvas.style.left = `${cut.boxLeft}px`;
      canvas.style.top = `${cut.boxTop}px`;
      canvas.style.width = `${dispW}px`;
      canvas.style.height = `${dispH}px`;

      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(cutImg, 0, 0, W, H);

      const rawCanvas = document.createElement("canvas");
      rawCanvas.width = W;
      rawCanvas.height = H;
      const rawCtx = rawCanvas.getContext("2d", { willReadFrequently: true });
      rawCtx.drawImage(rawImg, 0, 0, W, H);

      const cursorEl = document.createElement("canvas"); // CUTOUT-UX: drawn outline of the cells the brush covers
      cursorEl.className = "cutout-brush-cursor";
      cursorEl.hidden = true;

      const barEl = document.createElement("div");
      barEl.className = "inline-cutout-bar" + (extBarHost ? " docked" : "");
      barEl.innerHTML = pendingMode ? `
        <button type="button" class="hud-btn" data-cut-remove>Remove Background</button>
        <span class="xs-seg" role="group" aria-label="Brush">
          <button type="button" class="hud-btn" data-cut-tool="erase_background" title="Erase the background color where you drag">Background</button>
          <button type="button" class="hud-btn" data-cut-tool="erase" title="Erase where you drag">Erase</button>
          <button type="button" class="hud-btn" data-cut-tool="restore" title="Bring the picture back where you drag">Restore</button>
        </span>
        <span data-cut-color-wrap class="cutout-color-controls">
          <input type="color" value="${cut.backgroundColor}" data-cut-color aria-label="Background color" />
          <button type="button" class="hud-btn" data-cut-pick title="Pick the background color in the picture">Pick</button>
        </span>
        <label class="touchup-slider" title="Brush size (Alt+drag swaps Erase and Restore)">
          <span>Size</span>
          <input type="range" min="1" max="80" step="1" value="${cut.size}" data-cut-size />
        </label>
        <label class="touchup-slider" data-cut-tol-wrap title="How far from the background color still counts" hidden>
          <span>Tolerance</span>
          <input type="range" min="5" max="95" step="1" value="${cut.backgroundTol}" data-cut-tol />
        </label>
      ` : `
        <button type="button" class="hud-btn" data-cut-tool="erase">Erase</button>
        <button type="button" class="hud-btn" data-cut-tool="erase_background">Background</button>
        <span data-cut-color-wrap class="cutout-color-controls">
          <input type="color" value="${cut.backgroundColor}" data-cut-color aria-label="Background color to erase" />
          <button type="button" class="hud-btn" data-cut-pick title="Pick background color from image">Pick</button>
        </span>
        <button type="button" class="hud-btn" data-cut-tool="restore">Restore</button>
        <label class="touchup-slider" title="Cutout Brush Size (Alt+Drag swaps Erase/Restore)">
          <span>Size</span>
          <input type="range" min="1" max="80" step="1" value="${cut.size}" data-cut-size />
        </label>
        <label class="touchup-slider" data-cut-tol-wrap title="Background color tolerance" hidden>
          <span>Tolerance</span>
          <input type="range" min="5" max="95" step="1" value="${cut.backgroundTol}" data-cut-tol />
        </label>
        <button type="button" class="hud-btn" data-cut-undo disabled title="Undo (Ctrl+Z)">Undo</button>
        <button type="button" class="hud-btn" data-cut-redo disabled title="Redo (Ctrl+Y)">Redo</button>
        <button type="button" class="hud-btn active" data-cut-save title="Apply the cutout">Apply</button>
        <button type="button" class="hud-btn" data-cut-close title="Close (Esc)">&times;</button>
      `;
      ["pointerdown", "click", "dblclick"].forEach((ev) => {
        barEl.addEventListener(ev, (e) => e.stopPropagation());
      });
      if (pendingMode) barEl.querySelector("[data-cut-remove]").onclick = async () => {
        if (uiState.busy || cut.underneath || cut.painting) return;
        const { doc } = cut;
        const { ver } = doc;
        const project = uiState.project?.path;
        const label = "Removing background…";
        const result = await pictureJob(label, "cutout", async () => {
          const out = await ps.runJob(label, `${ps.frame.plugin}.remove_background`,
            { image_b64: pictureDocUrl(doc).split(",")[1] }, { toast: false, rethrow: true, syncState: false });
          return out.interrupted ? out : loadImageElement(`data:image/png;base64,${out.cutout_b64}`);
        });
        if (!result || project !== uiState.project?.path || seq !== cut.openSeq || !canvas.isConnected) return;
        if (pictureDocs.get(`${doc.target}:${doc.id}`) !== doc || doc.ver !== ver || cut.underneath || cut.painting) return;
        ctx.clearRect(0, 0, W, H);
        ctx.drawImage(result, 0, 0);
        doc.cur.set(ctx.getImageData(0, 0, W, H).data);
        cut.strokeBox = { x0: 0, y0: 0, x1: W - 1, y1: H - 1 };
        endStroke();
      };
      barEl.querySelectorAll("[data-cut-tool]").forEach((b) => {
        b.onclick = () => {
          cut.tool = b.dataset.cutTool;
          cut.pickingColor = false;
          updateCutoutBarState();
        };
      });
      barEl.querySelector("[data-cut-size]").oninput = (e) => {
        cut.size = parseInt(e.target.value || "5", 10);
        refreshCutoutCursor(null, null, false);
      };
      barEl.querySelector("[data-cut-tol]").oninput = (e) => {
        cut.backgroundTol = parseInt(e.target.value || "95", 10);
      };
      barEl.querySelector("[data-cut-color]").oninput = (e) => {
        cut.backgroundColor = e.target.value;
        cut.pickingColor = false;
        updateCutoutBarState();
      };
      barEl.querySelector("[data-cut-pick]").onclick = () => {
        cut.pickingColor = !cut.pickingColor;
        updateCutoutBarState();
      };
      undoBtnRef = barEl.querySelector("[data-cut-undo]");
      redoBtnRef = barEl.querySelector("[data-cut-redo]");
      if (undoBtnRef) undoBtnRef.onclick = undoCutout;
      if (redoBtnRef) redoBtnRef.onclick = redoCutout;
      const closeBtn = barEl.querySelector("[data-cut-close]");
      if (closeBtn) closeBtn.onclick = () => requestCloseCutout(); // CUTOUT-UX
      if (closeBtn && cutoutUiOpts.hideTriggerBtn) closeBtn.hidden = true;
      // CUTOUT-UX: Apply (also used by the close prompt); resolves true when applied and closed
      cut.save = async () => {
        if (cut.painting) endStroke();
        else if (cut.rafId) {
          cancelAnimationFrame(cut.rafId);
          flushStroke();
        }
        const b64 = canvas.toDataURL("image/png").replace(/^data:[^;]+;base64,/, "");
        const savedTarget = data.target;
        setBusy(true, "Applying the cutout…");
        try {
          const stRes = await ps.call(actions.save, { target: savedTarget, id: data.id, cutout_b64: b64 });
          frameEl._suppressClick = true;
          setTimeout(() => {
            frameEl._suppressClick = false;
          }, 120);
          closeCutoutMode();
          await applySessionSnapshot(stRes);
          toast("Applied the cutout.");
          return true;
        } catch (err) {
          toast(err.message, true);
          return false;
        } finally {
          setBusy(false);
        }
      };
      barEl.querySelector("[data-cut-save]")?.addEventListener("click", () => cut.save());

      const img = getImgEl();
      const [ox, oy] = imgBaseOffset();
      if (img) img.style.visibility = "hidden";
      if (isZoomTransformed()) {
        st.tx += (cut.boxLeft - ox) * (st.scale - 1);
        st.ty += (cut.boxTop - oy) * (st.scale - 1);
      }
      cut.pickingColor = false;
      cut.active = true;
      cut.target = data.target;
      cut.id = opts.id || data.id;
      cut.canvas = canvas;
      cut.ctx = ctx;
      cut.rawData = rawCtx.getImageData(0, 0, W, H);
      cut.backgroundBorder = null;
      cut.backgroundBorderKey = "";
      cut.work = ctx.getImageData(0, 0, W, H); // CUTOUT-UX
      cut.sourceWasOpaque = true;
      for (let k = 3; k < cut.work.data.length; k += 4) if (cut.work.data[k] < 255) { cut.sourceWasOpaque = false; break; }
      cut.ewc = new Uint8Array(W * H);
      cut.grid = 1; // CUTOUT-UX
      cut.dirty = false;
      cut.cursorKey = "";
      cut.undoStack = [];
      cut.redoStack = [];
      cut.cursorEl = cursorEl;
      cut.barEl = barEl;
      cut.underneath = false;
      cut.scope = null;
      cut.screen = opts.screen || null;
      cut.doc = null;
      if (pendingMode) {
        cut.doc = pictureDocOpen("cut", { target: data.target, id: cut.id, src: cutSrc, W, H, pixels: cut.work.data });
        if (opts.underneath) {
          cut.scope = document.createElement("span");
          cut.scope.className = "tex-seg";
          cut.scope.setAttribute("role", "group");
          cut.scope.setAttribute("aria-label", "Cut Out");
          barEl.prepend(cut.scope);
          if (!cut.doc.mask) {
            const { width, height } = opts.underneath;
            rawCanvas.width = width;
            rawCanvas.height = height;
            rawCtx.imageSmoothingEnabled = false;
            if (maskImg) rawCtx.drawImage(maskImg, 0, 0, width, height);
            const work = rawCtx.getImageData(0, 0, width, height);
            cut.doc.mask = { W: width, H: height, base: work.data.slice(), cur: work.data, work };
          }
        }
        cut.doc.repaint = repaintFromDoc;
        cut.work = new ImageData(cut.doc.cur, W, H); // the tool draws in the document's own pixels
        ctx.putImageData(cut.work, 0, 0);
        frameEl.classList.add("is-cutout-pending");
      }

      frameEl.classList.add("is-cutout-open");
      frameEl.appendChild(canvas);
      frameEl.appendChild(cursorEl);
      if (extBarHost) {
        extBarHost.innerHTML = "";
        extBarHost.appendChild(barEl);
        extBarHost.hidden = false;
      } else {
        frameEl.appendChild(barEl);
      }
      // CUTOUT-UX: close() asks before dropping edits and resolves true when closed; forceClose() doesn't ask.
      // A result's Cut Out leaves Undo, Redo and Esc to its screen.
      if (!pendingMode) activeCutoutController = { frameEl, close: requestCloseCutout, forceClose: closeCutoutMode, undo: undoCutout, redo: redoCutout };
      updateCutoutBarState();
      apply();
      if (cut.screen && typeof xsRefresh === "function") xsRefresh(cut.screen);
      return true;
    } catch (err) {
      toast(err.message, true);
      return false;
    }
  }

  frameEl._enterCutoutMode = enterCutoutMode;
  frameEl._closeCutoutMode = closeCutoutMode;
  frameEl._setCutoutTool = (toolName) => {
    if (["erase", "restore", "erase_background"].includes(toolName)) {
      cut.tool = toolName;
      cut.pickingColor = false;
      if (cut.active) updateCutoutBarState();
    }
  };
  frameEl._requestCloseCutout = requestCloseCutout; // CUTOUT-UX

  frameEl.addEventListener("contextmenu", (e) => {
    // CUTOUT-UX: right-drag pans a zoomed image in the normal view too, so no menu there either
    if (cut.active || activePaintSession() || isZoomTransformed()) e.preventDefault();
  });

  frameEl.addEventListener(
    "wheel",
    (e) => {
      const p = activePaintSession();
      const el = getActiveVisualEl();
      const img = getImgEl();
      if (!el || (!cut.active && !p && (!img || img.hidden || !img.src))) return;
      e.preventDefault();
      const prev = st.scale;
      const factor = e.deltaY < 0 ? 1.2 : 0.82;
      let next = Math.max(0.25, Math.min(12.0, prev * factor));
      if ((prev > 1.0 && next < 1.0) || (prev < 1.0 && next > 1.0) || Math.abs(next - 1.0) < 0.03) {
        next = 1.0;
      }
      if (next === 1.0) {
        frameEl._resetZoom();
        refreshCutoutCursor(e.clientX, e.clientY, e.altKey);
        if (p) p.refreshCursor?.(e.clientX, e.clientY, e.altKey);
        return;
      }
      const rect = el.getBoundingClientRect();
      const ratio = next / prev;
      st.tx += (e.clientX - rect.left) * (1 - ratio);
      st.ty += (e.clientY - rect.top) * (1 - ratio);
      st.scale = next;
      apply();
      refreshCutoutCursor(e.clientX, e.clientY, e.altKey);
      if (p) p.refreshCursor?.(e.clientX, e.clientY, e.altKey);
    },
    { passive: false }
  );

  frameEl.addEventListener("pointerdown", (e) => {
    const ae = typeof document !== "undefined" ? document.activeElement : null;
    if (
      ae &&
      ae !== document.body &&
      ["INPUT", "SELECT", "BUTTON"].includes((ae.tagName || "").toUpperCase()) &&
      typeof ae.blur === "function"
    ) {
      ae.blur();
    }
    const p = activePaintSession();
    if (p) {
      if (e.button === 0 && !spaceKeyHeld) {
        e.preventDefault();
        e.stopPropagation();
        frameEl._suppressClick = true;
        if (p.onPointerDown(e)) frameEl.setPointerCapture(e.pointerId);
        return;
      }
      if ((e.button === 1 || e.button === 2 || (e.button === 0 && spaceKeyHeld)) && isZoomTransformed()) {
        e.preventDefault();
        e.stopPropagation();
        st.dragging = true;
        st.moved = false;
        st.sx = e.clientX - st.tx;
        st.sy = e.clientY - st.ty;
        frameEl.setPointerCapture(e.pointerId);
        apply();
      }
      return;
    }
    if (cut.active && cut.canvas) {
      if (e.button === 0 && !e.shiftKey && !spaceKeyHeld) {
        e.preventDefault();
        e.stopPropagation();
        frameEl._suppressClick = true;
        const r = cut.canvas.getBoundingClientRect();
        const px = ((e.clientX - r.left) / r.width) * brushImage().width;
        const py = ((e.clientY - r.top) / r.height) * brushImage().height;
        if (cut.pickingColor) {
          setTimeout(() => { frameEl._suppressClick = false; }, 120);
          const x = Math.floor(px), y = Math.floor(py);
          if (x < 0 || y < 0 || x >= cut.canvas.width || y >= cut.canvas.height) return;
          const i = (y * cut.canvas.width + x) * 4;
          if (cut.work.data[i + 3] === 0) return;
          cut.backgroundColor = "#" + Array.from(cut.work.data.slice(i, i + 3), (v) => v.toString(16).padStart(2, "0")).join("");
          cut.pickingColor = false;
          updateCutoutBarState();
          return;
        }
        beginStroke(); // CUTOUT-UX
        cut.painting = true;
        cut.lastPx = px;
        cut.lastPy = py;
        const mode = getEffectiveCutTool(e.altKey);
        queueSegment(px, py, px, py, mode);
        refreshCutoutCursor(e.clientX, e.clientY, e.altKey);
        frameEl.setPointerCapture(e.pointerId);
        return;
      }
      if ((e.button === 1 || e.button === 2 || (e.button === 0 && spaceKeyHeld)) && isZoomTransformed()) {
        e.preventDefault();
        e.stopPropagation();
        st.dragging = true;
        st.moved = false;
        st.sx = e.clientX - st.tx;
        st.sy = e.clientY - st.ty;
        frameEl.setPointerCapture(e.pointerId);
        apply();
      }
      return;
    }

    // CUTOUT-UX: left, middle or right drag pans a zoomed image (right / middle as in cutout mode).
    // When Inpaint mask brush is active, let left-drag paint the mask and use middle/right/Space+left to pan.
    if (frameEl.classList.contains("is-inpaint-open")) {
      if (e.button === 0 && !spaceKeyHeld) return;
      if (e.button > 2 || !isZoomTransformed()) return;
    } else if (e.button > 2 || !isZoomTransformed()) {
      return;
    }
    const img = getImgEl();
    if (!img || img.hidden) return;
    e.preventDefault();
    st.dragging = true;
    st.moved = false;
    st.sx = e.clientX - st.tx;
    st.sy = e.clientY - st.ty;
    frameEl.setPointerCapture(e.pointerId);
    apply();
  });

  frameEl.addEventListener("pointermove", (e) => {
    const p = activePaintSession();
    if (p) {
      p.refreshCursor?.(e.clientX, e.clientY, e.altKey);
      if (p.isDrawing?.()) {
        p.onPointerMove(e);
        return;
      }
    }
    if (cut.active && cut.canvas && cut.cursorEl) {
      refreshCutoutCursor(e.clientX, e.clientY, e.altKey);
    }
    if (cut.active && cut.painting && cut.canvas) {
      const r = cut.canvas.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * brushImage().width;
      const py = ((e.clientY - r.top) / r.height) * brushImage().height;
      const mode = getEffectiveCutTool(e.altKey);
      queueSegment(cut.lastPx, cut.lastPy, px, py, mode); // CUTOUT-UX: painted once per frame
      cut.lastPx = px;
      cut.lastPy = py;
      return;
    }
    if (!st.dragging) return;
    const nx = e.clientX - st.sx;
    const ny = e.clientY - st.sy;
    if (Math.hypot(nx - st.tx, ny - st.ty) > 4) st.moved = true;
    st.tx = nx;
    st.ty = ny;
    apply();
  });

  frameEl.addEventListener("pointerleave", () => {
    if (cut.cursorEl) cut.cursorEl.hidden = true;
    const p = activePaintSession();
    if (p) p.onPointerLeave?.();
  });

  const endDrag = (e) => {
    const p = activePaintSession();
    if (p && p.isDrawing?.()) {
      p.onPointerUp(e);
      setTimeout(() => {
        frameEl._suppressClick = false;
      }, 80);
    }
    if (cut.painting) {
      cut.painting = false;
      endStroke(); // CUTOUT-UX
      setTimeout(() => {
        frameEl._suppressClick = false;
      }, 80);
    }
    if (!st.dragging) return;
    st.dragging = false;
    if (st.moved) {
      frameEl._suppressClick = true;
      setTimeout(() => {
        frameEl._suppressClick = false;
      }, 60);
    }
    apply();
  };
  frameEl.addEventListener("pointerup", endDrag);
  frameEl.addEventListener("pointercancel", endDrag);
  frameEl.addEventListener("dblclick", () => {
    if (!cut.active && !activePaintSession() && isZoomTransformed()) frameEl._resetZoom();
  });
}

// A picture in the view at Fit, 1:1 or 2×, through the view's own zoom and pan (so the wheel, drag
// and the tools' brushes keep working on it). Keyed by zoom + frame size (never preview src)
// so pre-apply previews preserve pan & zoom with identical framing to the final image.
function xsSizeImg(frame, img, zoom, itemKey = "") {
  const set = () => {
    if (typeof frame._setTransform !== "function") return;
    const k = zoom === "2x" ? 2 : zoom === "1x" ? 1 : 0;
    // an open tool's canvas covers the picture only, not the margin around it
    const el = frame.querySelector(":scope > :is(.cutout-edit-canvas, .pixel-paint-canvas)") || img;
    const W = parseFloat(el.style.width) || el.clientWidth;
    const H = parseFloat(el.style.height) || el.clientHeight;
    const pw = el.naturalWidth || el.width;
    if (!k || !pw || !W || !H) return frame._resetZoom(false);
    const sc = k / Math.min(W / pw, H / (el.naturalHeight || el.height));
    frame._setTransform(sc, (W / 2) * (1 - sc), (H / 2) * (1 - sc));
  };
  const scopeKey = itemKey === "__live__" ? "__live__" : "";
  const key = `${scopeKey}|${zoom}|${frame.clientWidth}x${frame.clientHeight}`;
  if (frame.dataset.xsZoom === key) return;
  frame.dataset.xsZoom = key;
  if (img.complete && img.naturalWidth) set();
  else img.addEventListener("load", set, { once: true });
}

function initInlineZoomFrames() {
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space") spaceKeyHeld = true;
  });
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") spaceKeyHeld = false;
  });
  window.addEventListener("blur", () => {
    spaceKeyHeld = false;
  });
}
