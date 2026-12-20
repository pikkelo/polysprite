import { actionError, bytesToBase64 } from "./common.js";
import { decodeRgba, encodeRgba, hasTransparency, imageSize, toWhiteRgb } from "./generate2d.js";
import { multipart, multipartBoundary } from "./multipart.js";

const MAX_BYTES = 64 * 1024 * 1024;

export function readBlob(files, name) {
  return name && files.exists(name) ? files.readBlob(name) : null;
}

export function hasGalleryFile(files, name) {
  if (typeof name !== "string" || !name.trim()) return false;
  try {
    return files.exists(name);
  } catch (error) {
    if (error.field === "name" && ["bad_request", "forbidden"].includes(error.code)) return false;
    throw error;
  }
}

export function readGalleryFile(files, name) {
  return hasGalleryFile(files, name) ? files.readBlob(name) : null;
}

export function writeBlob(files, name, blob) {
  if (blob) files.writeBlob(name, blob);
  else if (files.exists(name)) files.remove(name);
}

export function png(ctx, blob, { opaque = false } = {}) {
  const image = decodeRgba(ctx, blob);
  const encoded = encodeRgba(ctx, image);
  if (!opaque || image.data.some((byte, i) => i % 4 === 3 && byte < 255)) return encoded;
  return toWhiteRgb(ctx, encoded);
}

export function decodeImage(ctx, bytes, what = "file", forceAlpha = false) {
  if (!bytes.length) throw actionError("The " + what + " is empty.");
  if (bytes.length > MAX_BYTES) throw actionError("The " + what + " is over 64 MB.");
  const source = ctx.blobs.create(bytes);
  let info;
  try { info = ctx.kernels.image_probe({ image: source }); } catch (_) {
    throw actionError("The " + what + " isn't an image (use a PNG, JPEG or WebP).");
  }
  const { width, height, has_alpha } = info;
  if (Math.max(width, height) > 8192) {
    throw actionError(`The image is too big (${width}×${height}): at most 8192×8192.`);
  }
  if (width < 1 || height < 1) {
    throw actionError("The " + what + " isn't an image (use a PNG, JPEG or WebP).");
  }
  try {
    const raw = forceAlpha || has_alpha ? png(ctx, source) : toWhiteRgb(ctx, source);
    return { raw, transparent: hasTransparency(ctx, raw), width, height };
  } catch (_) {
    throw actionError("The " + what + " is damaged and can't be read.");
  }
}

export function decodeBase64Bytes(text, what) {
  const payload = text.split(",").pop().trim();
  if (payload.length > Math.floor(MAX_BYTES * 4 / 3) + 4) throw actionError("The " + what + " is over 64 MB.");
  let binary;
  try {
    if (payload.length % 4 || /[^a-z0-9+/=]/i.test(payload)) throw new Error();
    binary = atob(payload);
  } catch (_) {
    throw actionError("The " + what + " isn't valid base64.");
  }
  return Uint8Array.from(binary, c => c.charCodeAt(0));
}

export function decodeBase64(ctx, text, what = "cutout") {
  return decodeImage(ctx, decodeBase64Bytes(text, what), what, true).raw;
}

export function base64(ctx, blob) {
  return blob ? bytesToBase64(ctx.blobs.read(blob)) : null;
}

export function fit(ctx, image, reference) {
  const [width, height] = imageSize(ctx, reference);
  const [w, h] = imageSize(ctx, image);
  return w === width && h === height ? image
    : ctx.kernels.image_resize({ image, width, height, filter: "nearest" }).blob;
}

export function imageForm(req) {
  const contentType = req.headers["content-type"] || "";
  if (!/^multipart\/form-data\b/i.test(contentType)) {
    throw actionError("Send the image as a file upload (multipart form, field 'file').");
  }
  const boundary = multipartBoundary(contentType);
  if (!boundary) throw actionError("The upload has no multipart boundary.");
  if (req.bodyBytes?.byteLength > MAX_BYTES + 1024 * 1024) throw actionError("The file is over 64 MB.");
  const fields = multipart(req, boundary);
  if (!fields.size) throw actionError("The upload couldn't be read as a form.");
  return fields;
}

export function imageReply(ctx, blob, filename) {
  return { status: 200, content_type: "image/png", body: ctx.blobs.read(blob), filename,
    headers: { "cache-control": "no-store" } };
}

export function query(req, name) {
  return req.queryParams[name]?.at(-1);
}

export function slugify(text, fallback, limit) {
  return String(text || "").replace(/[^a-z0-9]+/gi, "_").toLowerCase()
    .replace(/^_+|_+$/g, "").slice(0, limit).replace(/_+$/, "") || fallback;
}

// The size of each picture a state reply names, kept until its file changes.
const DIMS_CACHE_MAX = 32;
const fileDimsCache = new Map(); // `${projectPath}\0${scope}\0${name}` -> { modified, size, dims }

function lruSet(map, key, val) {
  if (map.has(key)) map.delete(key);
  map.set(key, val);
  if (map.size > DIMS_CACHE_MAX) map.delete(map.keys().next().value);
}

export function cachedFileDims(ctx, projectPath, scope, files, name) {
  const key = `${projectPath}\0${scope}\0${name}`;
  if (!files.exists(name)) {
    fileDimsCache.delete(key);
    return { exists: false, dims: null, modified: "" };
  }
  const st = typeof files.stat === "function" ? files.stat(name) : null;
  const modified = st?.modified ?? "";
  const hit = st && st.modified != null && st.size != null ? fileDimsCache.get(key) : null;
  if (hit && hit.modified === st.modified && hit.size === st.size) {
    lruSet(fileDimsCache, key, hit);
    return { exists: true, dims: hit.dims, modified };
  }
  const blob = files.readBlob(name);
  const probed = typeof ctx.kernels?.image_probe === "function" ? ctx.kernels.image_probe({ image: blob }) : null;
  const dims = probed ? [probed.width, probed.height] : imageSize(ctx, blob);
  if (st && st.modified != null && st.size != null) {
    lruSet(fileDimsCache, key, { modified: st.modified, size: st.size, dims });
  }
  return { exists: true, dims, modified };
}
