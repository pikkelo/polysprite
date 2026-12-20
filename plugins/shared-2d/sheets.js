// Reference preparation and positioning.
import { decodeRgba, encodeRgba, f32 as F, imageSize, revealRawRgb, toWhiteRgb } from "./generate2d.js";

const SIZE = 1024;
const round = x => Math.sign(x) * Math.round(Math.abs(x));
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

export function resize(ctx, image, width, height, nearest = false) {
  return ctx.kernels.image_resize({ image, width, height, filter: nearest ? "nearest" : "lanczos" }).blob;
}

function crop(ctx, image, x, y, width, height) {
  return ctx.kernels.image_crop({ image, x, y, width, height }).blob;
}

export function resizeRef(ctx, image, megapixels, nearest = false) {
  const rgb = toWhiteRgb(ctx, image);
  const [w, h] = imageSize(ctx, rgb);
  const mp = F(megapixels);
  if (mp <= 0 || !w || !h) return rgb;
  const scale = Math.sqrt(clamp(mp, F(0.1), 2) * 1024 * 1024 / (w * h));
  const side = v => Math.max(round(v * scale / 16) * 16, 64);
  const width = side(w), height = side(h);
  if (width === w && height === h) return rgb;
  if (nearest && scale > 1) {
    const k = Math.max(1, round(scale));
    const kw = w * k, kh = h * k;
    if (kw >= 64 && kh >= 64 && kw % 16 === 0 && kh % 16 === 0) return resize(ctx, rgb, kw, kh, true);
    return resize(ctx, rgb, width, height, true);
  }
  return resize(ctx, rgb, width, height);
}

function median(hist, count) {
  if (!count) return 0;
  const lower = (count - 1) >> 1, upper = count >> 1;
  let total = 0, left = null;
  for (let i = 0; i < hist.length; i++) {
    total += hist[i];
    if (left === null && total > lower) left = i;
    if (total > upper) return F(F(left + i) * F(0.5));
  }
  return 0;
}

export function hasLightBorder(ctx, image, minLuma) {
  const { width: w, height: h, data } = decodeRgba(ctx, image);
  const b = Math.min(Math.max(Math.floor(Math.min(w, h) / 64), 2), w, h);
  const hist = new Uint32Array(256);
  let count = 0;
  function add(x, y) {
    const i = (w * y + x) * 4;
    hist[Math.floor((2126 * data[i] + 7152 * data[i + 1] + 722 * data[i + 2]) / 10000)]++;
    count++;
  }
  for (let y = 0; y < b; y++) {
    for (let x = 0; x < w; x++) { add(x, y); add(x, h - b + y); }
  }
  for (let x = 0; x < b; x++) {
    for (let y = 0; y < h; y++) { add(x, y); add(w - b + x, y); }
  }
  return median(hist, count) >= F(minLuma);
}

function silhouette({ width, height, data }, prop) {
  let x0 = width, y0 = height, x1 = -1, y1 = -1, count = 0;
  const all = new Uint32Array(width);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (data[(y * width + x) * 4 + 3] <= 24) continue;
      x0 = Math.min(x0, x); y0 = Math.min(y0, y);
      x1 = Math.max(x1, x); y1 = Math.max(y1, y);
      all[x]++;
      count++;
    }
  }
  const w = x1 - x0 + 1, h = y1 - y0 + 1;
  if (count < 4 || (!prop && (w < 2 || h < 2))) return null;
  if (prop) return { x0, y0, w, h };
  const band = new Uint32Array(width);
  let bandCount = 0;
  const top = Math.ceil(F(F(y0) + F(F(0.40) * F(h))));
  const end = Math.floor(F(F(y0) + F(F(0.80) * F(h))));
  for (let y = top; y <= Math.min(end, y1); y++) {
    for (let x = x0; x <= x1; x++) {
      if (data[(y * width + x) * 4 + 3] <= 24) continue;
      band[x]++;
      bandCount++;
    }
  }
  return { x0, y0, w, h, torso: median(bandCount ? band : all, bandCount || count) };
}

function placement(sil, pixel, prop) {
  const { x0, w, h, torso } = sil;
  const span = Math.max(w, h);
  let nw, nh, blocks = null;
  if (prop) {
    const scale = F(F(SIZE * F(0.82)) / span);
    const k = pixel && span <= SIZE ? clamp(round(scale), 1, Math.floor(SIZE / span)) : null;
    nw = k === null ? Math.max(round(F(w * scale)), 1) : w * k;
    nh = k === null ? Math.max(round(F(h * scale)), 1) : h * k;
    return { nw, nh, x: Math.trunc((SIZE - nw) / 2), y: Math.trunc((SIZE - nh) / 2), scale: k ?? scale, blocks: k };
  }
  const target = round(F(SIZE * F(0.86)));
  if (pixel && span <= SIZE) {
    blocks = clamp(round(F(target / h)), 1, Math.floor(SIZE / span));
    nw = w * blocks;
    nh = h * blocks;
  } else {
    const maxW = round(F(SIZE * F(0.96)));
    nh = target;
    nw = Math.max(round(F(w * F(target / h))), 1);
    if (nw > maxW) {
      nw = maxW;
      nh = Math.max(round(F(h * F(maxW / w))), 1);
    }
  }
  const rel = F(F(F(torso - x0) + 0.5) * F(nw / w));
  const x = clamp(round(F(SIZE * 0.5 - rel)), Math.min(0, SIZE - nw), Math.max(0, SIZE - nw));
  const y = round(F(SIZE * F(1 - F(0.06)))) - nh;
  return { nw, nh, x, y: nh <= SIZE ? clamp(y, 0, SIZE - nh) : y, blocks };
}

function spanOut(length, out, offset) {
  const scale = out / length;
  const lo = Math.max(offset, 0), hi = Math.min(offset + out, SIZE);
  if (hi <= lo) return null;
  const start = clamp(Math.floor((lo - offset) / scale) - 3, 0, length);
  const end = clamp(Math.ceil((hi - offset) / scale) + 3, 0, length);
  if (end <= start) return null;
  const dst = round(start * scale);
  return [start, end - start, Math.max(round(end * scale) - dst, 1), offset + dst];
}

function sheet(ctx, image, width, height, x, y, nearest, white = false) {
  const data = new Uint8Array(SIZE * SIZE * 4);
  if (white) data.fill(255);
  if (image && width * height > 4 * SIZE * SIZE) {
    const [w, h] = imageSize(ctx, image);
    const sx = spanOut(w, width, x), sy = spanOut(h, height, y);
    if (sx && sy) {
      image = crop(ctx, image, sx[0], sy[0], sx[1], sy[1]);
      [, , width, x] = sx;
      [, , height, y] = sy;
    } else image = null;
  }
  if (image) {
    const scaled = decodeRgba(ctx, resize(ctx, image, width, height, nearest));
    const left = Math.max(x, 0), right = Math.min(x + width, SIZE);
    const top = Math.max(y, 0), bottom = Math.min(y + height, SIZE);
    if (right > left) {
      for (let row = top; row < bottom; row++) {
        const from = ((row - y) * width + (left - x)) * 4;
        data.set(scaled.data.subarray(from, from + (right - left) * 4), (row * SIZE + left) * 4);
      }
    }
  }
  const blob = encodeRgba(ctx, { width: SIZE, height: SIZE, data });
  return white ? toWhiteRgb(ctx, blob) : blob;
}

// Pixel art on a sheet: each of its pixels is a block of `scale` x `scale`, the first whole one at (x, y).
const pixelBlocks = (scale, x = 0, y = 0) => (scale > 1 ? { scale, x: x % scale, y: y % scale } : null);

// The picture at its own pixels, from a sheet that holds it in blocks.
export function offSheet(ctx, image, { scale, x, y }) {
  const [w, h] = imageSize(ctx, image);
  const cols = Math.floor((w - x) / scale), rows = Math.floor((h - y) / scale);
  return resize(ctx, crop(ctx, image, x, y, cols * scale, rows * scale), cols, rows, true);
}

// The picture back on its sheet as blocks, over what `under` (a sheet of that size) has around them.
export function onSheet(ctx, image, { scale, x, y }, under) {
  const out = decodeRgba(ctx, under);
  const [w, h] = imageSize(ctx, image);
  const blocks = decodeRgba(ctx, resize(ctx, image, w * scale, h * scale, true));
  for (let row = 0; row < blocks.height; row++) {
    const from = row * blocks.width * 4;
    out.data.set(blocks.data.subarray(from, from + blocks.width * 4), ((y + row) * out.width + x) * 4);
  }
  return encodeRgba(ctx, out);
}

// [the framed cutout, the framed picture with its background, its pixelBlocks when it is pixel art]
export function frameSheet(ctx, raw, cut, { pixel, removeBg, prop }) {
  const [rw, rh] = imageSize(ctx, raw);
  if (!removeBg) {
    const k = pixel ? Math.floor(SIZE / Math.max(rw, rh)) : 1;
    const image = k > 1 ? resize(ctx, raw, rw * k, rh * k, true) : raw;
    return [image, toWhiteRgb(ctx, image), pixelBlocks(k)];
  }
  const rgba = decodeRgba(ctx, cut);
  const sil = silhouette(rgba, prop);
  const rgb = revealRawRgb(ctx, raw);
  if (!sil) {
    return [prop ? resize(ctx, cut, SIZE, SIZE, pixel) : sheet(ctx, null, 0, 0, 0, 0, pixel),
      resize(ctx, rgb, SIZE, SIZE, pixel), null];
  }
  const { width, height } = rgba;
  const { x0, y0, w, h } = sil;
  const { nw, nh, x, y, scale, blocks } = placement(sil, pixel, prop);
  const cutSheet = sheet(ctx, crop(ctx, cut, x0, y0, w, h), nw, nh, x, y, pixel);
  const sx = scale ?? F(nw / w), sy = scale ?? F(nh / h);
  const aligned = rw === width && rh === height ? rgb : resize(ctx, rgb, width, height, pixel);
  const rawSheet = sheet(ctx, aligned, Math.max(round(F(width * sx)), 1), Math.max(round(F(height * sy)), 1),
    round(F(x - F(x0 * sx))), round(F(y - F(y0 * sy))), pixel, true);
  return [cutSheet, rawSheet, blocks ? pixelBlocks(blocks, x, y) : null];
}

export function stitchRef(ctx, primary, extra, primaryNearest) {
  let left = toWhiteRgb(ctx, primary), right = toWhiteRgb(ctx, extra);
  let [lw, lh] = imageSize(ctx, left);
  let [rw, rh] = imageSize(ctx, right);
  if (primaryNearest && lh && rh > lh) {
    let k = Math.max(1, round(F(rh / lh)));
    const cap = Math.max(rh, 1024);
    if (lh * k > cap && k > 1) k = Math.max(1, Math.floor(cap / lh));
    if (k > 1) {
      lw *= k; lh *= k;
      left = resize(ctx, left, lw, lh, true);
    }
  }
  if (rh !== lh && rh) {
    rw = Math.max(1, round(F(rw * F(lh / rh))));
    right = resize(ctx, right, rw, lh);
  }
  const l = decodeRgba(ctx, left), r = decodeRgba(ctx, right);
  const stride = 4 * (lw + rw), data = new Uint8Array(stride * lh);
  for (let y = 0; y < lh; y++) {
    data.set(l.data.subarray(y * lw * 4, (y + 1) * lw * 4), y * stride);
    data.set(r.data.subarray(y * rw * 4, (y + 1) * rw * 4), y * stride + lw * 4);
  }
  return toWhiteRgb(ctx, encodeRgba(ctx, { width: lw + rw, height: lh, data }));
}
