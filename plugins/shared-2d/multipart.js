// The kernel passes route bodies as ArrayBuffers. Keep file parts as byte slices.
import { toBytes } from "./common.js";

export function multipartBoundary(contentType) {
  const match = /^multipart\/form-data\b[^\r\n]*?;\s*boundary\s*=\s*(?:"([^"]+)"|([^;\s"]+))/i.exec(contentType);
  return match?.[1] ?? match?.[2];
}

export function multipart(req, boundary = multipartBoundary(req.headers["content-type"] || "")) {
  if (!boundary || !req.bodyBytes?.byteLength) return new Map();
  const body = toBytes(req.bodyBytes);
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  const marker = encoder.encode("--" + boundary);
  const delimiter = encoder.encode("\r\n--" + boundary);
  const headerEnd = encoder.encode("\r\n\r\n");
  function find(bytes, from) {
    for (let i = body.indexOf(bytes[0], from); i >= 0; i = body.indexOf(bytes[0], i + 1)) {
      if (i + bytes.length > body.length) return -1;
      if (bytes.every((byte, j) => body[i + j] === byte)) return i;
    }
    return -1;
  }
  const fields = new Map();
  let at = find(marker, 0);
  while (at >= 0) {
    const start = at + marker.length;
    if (body[start] !== 13 || body[start + 1] !== 10) break;
    const end = find(headerEnd, start + 2);
    if (end < 0) break;
    const dataAt = end + headerEnd.length;
    let next = find(delimiter, dataAt);
    while (next >= 0) {
      const tail = next + delimiter.length;
      if ((body[tail] === 13 && body[tail + 1] === 10) || (body[tail] === 45 && body[tail + 1] === 45)) break;
      next = find(delimiter, next + 1);
    }
    if (next < 0) break;
    const headers = decoder.decode(body.subarray(start + 2, end));
    const disposition = /^content-disposition:\s*form-data\b([^\r\n]*)/im.exec(headers)?.[1] || "";
    const name = /(?:^|;)\s*name="([^"]*)"/i.exec(disposition)?.[1];
    const filename = /(?:^|;)\s*filename="([^"]*)"/i.exec(disposition)?.[1];
    if (name && !fields.has(name)) fields.set(name, { filename, bytes: body.subarray(dataAt, next) });
    at = next + 2;
  }
  return fields;
}
