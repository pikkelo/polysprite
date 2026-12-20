// Helpers every 2D plugin uses: errors, blob handles, base64 and variant names.

export const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;

export function actionError(message, code = "bad_request", extra = null) {
  const opts = typeof code === "object" && code !== null ? code : { code, ...(extra || {}) };
  return new ActionError(message, opts);
}

export function isBlobHandle(v) {
  return v !== null && typeof v === "object" && typeof v.$blob === "string" && v.$blob.length > 0;
}

export function toBytes(raw) {
  if (raw instanceof Uint8Array) return raw;
  if (raw instanceof ArrayBuffer) return new Uint8Array(raw);
  if (ArrayBuffer.isView(raw)) return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  if (typeof raw === "string") {
    const clean = raw.startsWith("data:") ? raw.slice(raw.indexOf(",") + 1) : raw;
    let bin = "";
    try {
      bin = atob(clean.replace(/\s+/g, ""));
    } catch (_) {
      throw actionError("Invalid base64 binary data.", "bad_request");
    }
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  throw actionError("Expected binary data or base64 string.", "bad_request");
}

const B64_CODES = new Uint8Array(64);
{
  const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (let i = 0; i < 64; i++) B64_CODES[i] = chars.charCodeAt(i);
}

export function bytesToBase64(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const len = u8.length;
  if (len === 0) return "";
  if (typeof u8.toBase64 === "function") return u8.toBase64();
  // Encode directly in chunks (3072 in -> 4096 ASCII code units out) to avoid QuickJS's
  // slow JS btoa() polyfill and per-byte string concatenation.
  const IN_CHUNK = 3072;
  const outBuf = new Uint8Array(4096);
  const parts = [];
  for (let i = 0; i < len; i += IN_CHUNK) {
    const end = i + IN_CHUNK < len ? i + IN_CHUNK : len;
    const fullEnd = end - ((end - i) % 3);
    let o = 0;
    let j = i;
    for (; j < fullEnd; j += 3) {
      const tri = (u8[j] << 16) | (u8[j + 1] << 8) | u8[j + 2];
      outBuf[o] = B64_CODES[(tri >>> 18) & 63];
      outBuf[o + 1] = B64_CODES[(tri >>> 12) & 63];
      outBuf[o + 2] = B64_CODES[(tri >>> 6) & 63];
      outBuf[o + 3] = B64_CODES[tri & 63];
      o += 4;
    }
    if (j < end) {
      const a = u8[j];
      const hasB = j + 1 < end;
      const b = hasB ? u8[j + 1] : 0;
      const tri = (a << 16) | (b << 8);
      outBuf[o] = B64_CODES[(tri >>> 18) & 63];
      outBuf[o + 1] = B64_CODES[(tri >>> 12) & 63];
      outBuf[o + 2] = hasB ? B64_CODES[(tri >>> 6) & 63] : 61;
      outBuf[o + 3] = 61;
      o += 4;
    }
    parts.push(String.fromCharCode.apply(null, o === 4096 ? outBuf : outBuf.subarray(0, o)));
  }
  return parts.join("");
}

// Keep action-specific results (images, seeds, undo tokens) separate from editor snapshots.
export function agentReply(answer, args) {
  if (answer?.clip?.joints) {
    const { joints, root, ...clip } = answer.clip;
    return { ...answer, clip };
  }
  if (!answer?.active_variant || !Array.isArray(answer.variants)) return answer;
  const row = answer.variants.find(item => item.id === args?.variant)
    || answer.variants.find(item => item.id === answer.active_variant);
  const id = row?.id ?? answer.active_variant;
  const status = Object.fromEntries(Object.entries(row || {}).filter(([key, value]) =>
    key.startsWith("has_") && typeof value === "boolean"));
  const result = Object.hasOwn(status, "has_lp_mesh")
    ? { outfit_id: id, name: row.name, status, details: "project.data.variants." + id }
    : { main_concept_id: answer.main_concept_id, details: ["project.data.character", "project.data.concepts"] };
  for (const key of ["variant", "undo", "images", "concept_result_id", "interrupted", "seed", "size",
    "used_pixel_tae", "mode_used", "restyle_mode", "tpose_warning", "last_run"]) {
    if (answer[key] != null) result[key] = answer[key];
  }
  return result;
}

export function defaultVariantName(kind) {
  return kind === "prop" ? "Default Variant" : "Default Outfit";
}
