// Picture helpers for the agent's look-at-results tools (render_preview, view_3d, pick_3d).
// Decoding, resizing, encoding and the labelled contact sheet run in the kernel (ctx.kernels.*); the
// pixels the agent tools draw themselves are plain {width, height, channels, data: Uint8Array}.

export const BG = [36, 36, 42];

export function toU8(v) {
  if (v instanceof Uint8Array) return v;
  if (ArrayBuffer.isView(v)) return new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
  return new Uint8Array(v);
}

export function isBlob(v) {
  return Boolean(v) && typeof v === "object" && v.$blob !== undefined && v.$blob !== null;
}

export function asBlob(ctx, blobOrBytes) {
  return isBlob(blobOrBytes) ? blobOrBytes : ctx.blobs.create(toU8(blobOrBytes));
}

/** The bytes of a blob handle as a Uint8Array. */
export function blobBytes(ctx, blob) {
  return toU8(ctx.blobs.read(blob));
}

/** Decode a PNG (blob handle or bytes) to RGBA: {width, height, channels: 4, data}. */
export function decodeRgba(ctx, blobOrBytes) {
  const nd = ctx.kernels.image_decode_rgba_nd({ image: asBlob(ctx, blobOrBytes) });
  const shape = nd.$nd.shape;
  return { width: shape[1], height: shape[0], channels: 4, data: toU8(nd.data) };
}

export function rgbaOf(img) {
  if (img.channels === 4) return img.data;
  const n = img.width * img.height;
  const out = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    out[i * 4] = img.data[i * 3];
    out[i * 4 + 1] = img.data[i * 3 + 1];
    out[i * 4 + 2] = img.data[i * 3 + 2];
    out[i * 4 + 3] = 255;
  }
  return out;
}

/** Encode an RGB or RGBA picture to a PNG blob. */
export function encodePng(ctx, img) {
  const res = ctx.kernels.image_encode_rgba_nd({
    tensor: ctx.nd("uint8", [img.height, img.width, 4], rgbaOf(img)),
  });
  return res.blob;
}

function roundF32(x) {
  // Rust `f32::round`: half away from zero (values here are never negative).
  return Math.floor(Math.fround(x) + 0.5);
}

/**
 * Square `size x size` RGB tile of a 2D picture (`preview3d::fit_image`): transparent -> BG, nearest
 * scaling when it grows (pixel art), Lanczos3 when it shrinks, centred.
 */
export function fitImage(ctx, blobOrBytes, size) {
  const sz = Math.max(1, Math.trunc(size));
  const blob = asBlob(ctx, blobOrBytes);
  const info = ctx.kernels.image_info({ image: blob });
  const w = Math.max(1, info.width);
  const h = Math.max(1, info.height);
  const scale = Math.fround(sz / Math.max(w, h));
  const nw = Math.min(Math.max(roundF32(Math.fround(w * scale)), 1), sz);
  const nh = Math.min(Math.max(roundF32(Math.fround(h * scale)), 1), sz);
  const resized = ctx.kernels.image_resize({
    image: blob,
    width: nw,
    height: nh,
    filter: scale >= 1.0 ? "nearest" : "lanczos",
  });
  const src = decodeRgba(ctx, resized.blob);
  const out = new Uint8Array(sz * sz * 3);
  for (let i = 0; i < sz * sz; i++) {
    out[i * 3] = BG[0];
    out[i * 3 + 1] = BG[1];
    out[i * 3 + 2] = BG[2];
  }
  const ox = Math.floor((sz - nw) / 2);
  const oy = Math.floor((sz - nh) / 2);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const s = (y * nw + x) * 4;
      const a = Math.fround(src.data[s + 3] / 255.0);
      const inv = Math.fround(1.0 - a);
      const d = ((oy + y) * sz + ox + x) * 3;
      for (let c = 0; c < 3; c++) {
        out[d + c] = roundF32(Math.fround(Math.fround(src.data[s + c] * a) + Math.fround(BG[c] * inv)));
      }
    }
  }
  return { width: sz, height: sz, channels: 3, data: out };
}

/**
 * Labelled grid of tiles: `tiles` = [{label, blob}], all the same square
 * size. Returns {blob, width, height}.
 */
export function contactSheet(ctx, tiles, title, cols) {
  if (!tiles.length) {
    throw new ActionError("No preview tiles to compose.", { code: "bad_request", status: 400 });
  }
  const res = ctx.kernels.image_contact_sheet({
    tiles: tiles.map((t) => ({ label: String(t.label), image: t.blob })),
    title,
    cols: Math.max(1, Math.trunc(cols)),
  });
  return { blob: res.blob, width: res.width, height: res.height };
}

/** One image of a tool's answer: the kernel stores it as a job file. */
export function imageEntry(ctx, name, blob, label, width, height) {
  return { label: label || name, name, png: ctx.blobs.read(blob), width, height };
}
