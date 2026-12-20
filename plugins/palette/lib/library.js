// Custom palette ("My palettes") storage, file parsers (.gpl, .pal, .hex, .png), and actions.

import {
  ANCHORS_NOTE,
  MAX_COLORS,
  RAMPS_NOTE,
  actionError,
  cleanName,
  cleanRamps,
  flatColors,
  group,
  listMine,
  mineGet,
  minePath,
  parseHex,
} from "./model.js";

const FORMATS_FIX = "Choose a .gpl, .pal, .hex or .png palette file.";
const MAX_BYTES = 32 * 1024 * 1024;

function toBytes(value) {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  if (ArrayBuffer.isView(value)) return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
  return new Uint8Array(value || 0);
}

function randHex() {
  let s = "";
  for (let i = 0; i < 8; i++) s += Math.floor(Math.random() * 16).toString(16);
  return s;
}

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

function uniqueName(ctx, raw, skip) {
  const name = cleanName(raw);
  if (!name) throw actionError("Enter a name for the palette.", "bad_request", { field: "name" });
  const names = new Set(listMine(ctx).filter((e) => e.id !== skip).map((e) => e.name.toLowerCase()));
  let result = name;
  for (let i = 2; names.has(result.toLowerCase()); i++) {
    const suffix = " " + i;
    result = Array.from(name).slice(0, 60 - suffix.length).join("") + suffix;
  }
  return result;
}

function write(ctx, id, name, ramps) {
  const colors = flatColors({ ramps });
  const anchors = {};
  for (const r of ramps) {
    r.anchors?.forEach((a, i) => {
      if (a !== r.colors[i]) anchors[r.colors[i]] = a;
    });
  }
  const meta = {
    polysprite_name: name,
    [RAMPS_NOTE]: JSON.stringify(ramps.map(({ name: rName, colors: rColors }) => ({ name: rName, colors: rColors }))),
  };
  if (Object.keys(anchors).length) meta[ANCHORS_NOTE] = JSON.stringify(anchors);
  const { blob } = ctx.kernels.palette_encode_strip({ colors, meta });
  ctx.me.data.writeBlob(minePath(id), blob);
}

function save(ctx, rawName, rawRamps) {
  const name = uniqueName(ctx, rawName);
  const ramps = cleanRamps(rawRamps);
  if (!ramps.length) throw actionError("A palette needs at least one color.", "bad_request", { field: "ramps" });
  const data = ctx.me.data;
  let id;
  do { id = randHex(); } while (data.exists(minePath(id)));
  write(ctx, id, name, ramps);
  return id;
}

const mine = (ctx, extra) => ({ mine: listMine(ctx), id: null, undo: null, ...extra });

function badFile(file, why) {
  return actionError("Couldn't read '" + file + "': " + why, "bad_request", { field: "file", fix: FORMATS_FIX });
}

function lines(bytes) {
  let text;
  try { text = new TextDecoder("utf-8", { fatal: true }).decode(bytes); } catch (_) {
    const chunks = [];
    for (let i = 0; i < bytes.length; i += 8192) chunks.push(String.fromCharCode(...bytes.subarray(i, i + 8192)));
    text = chunks.join("");
  }
  return text.split(/\r\n|[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]/).map((line) => line.trim());
}

function rgbLine(line) {
  const fields = line.split(/\s+/).slice(0, 3);
  if (fields.length !== 3 || fields.some((s) => !/^[+-]?\d+$/.test(s))) return null;
  const rgb = fields.map(Number);
  return rgb.every((v) => v >= 0 && v <= 255) ? rgb : null;
}

export function parseGpl(bytes, file = "palette.gpl") {
  const text = lines(bytes).filter(Boolean);
  if (text[0] !== "GIMP Palette") throw badFile(file, `it doesn't start with "GIMP Palette".`);
  const colors = [];
  text.slice(1).forEach((line, i) => {
    if (/^(#|name:|columns:)/i.test(line)) return;
    const rgb = rgbLine(line);
    if (!rgb) throw badFile(file, `line ${i + 2} isn't a color ("R G B name").`);
    colors.push(rgb);
  });
  return colors;
}

export function parseHexFile(bytes, file = "palette.hex") {
  const colors = [];
  lines(bytes).forEach((line, i) => {
    if (!line) return;
    const rgb = parseHex(line);
    if (!rgb) throw badFile(file, "line " + (i + 1) + " isn't a color like ff8800.");
    colors.push(rgb);
  });
  return colors;
}

export function parsePal(bytes, file = "palette.pal") {
  const tag = (i) => String.fromCharCode(...bytes.subarray(i, i + 4));
  if (tag(0) === "RIFF") {
    if (tag(8) !== "PAL ") throw badFile(file, "it's a RIFF file but not a palette.");
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let pos = 12; pos + 8 <= bytes.length;) {
      const size = view.getUint32(pos + 4, true);
      const start = pos + 8;
      const end = Math.min(start + size, bytes.length);
      if (tag(pos) === "data") {
        if (end - start < 4) break;
        const count = view.getUint16(start + 2, true);
        if (end - start - 4 < count * 4) throw badFile(file, "it's cut short.");
        return Array.from({ length: count }, (_, i) => Array.from(bytes.subarray(start + 4 + i * 4, start + 7 + i * 4)));
      }
      pos = start + size + (size & 1);
    }
    throw badFile(file, "it has no color data.");
  }
  const text = lines(bytes).filter(Boolean);
  if (text.length < 3 || text[0] !== "JASC-PAL") throw badFile(file, "it isn't a JASC-PAL or RIFF palette.");
  if (!/^[+-]?\d+$/.test(text[2])) throw badFile(file, "line 3 isn't the number of colors.");
  const count = Number(text[2]);
  const colors = text.slice(3, 3 + count).map((line, i) => {
    const rgb = rgbLine(line);
    if (!rgb) throw badFile(file, `line ${i + 4} isn't a color ("R G B").`);
    return rgb;
  });
  if (colors.length < count) throw badFile(file, "it lists " + count + " colors but has " + colors.length + ".");
  return colors;
}

function uniqueOpaqueColors(ctx, image, limit) {
  const nd = ctx.kernels.image_decode_rgba_nd({ image });
  const data = nd.data instanceof Uint8Array ? nd.data : new Uint8Array(nd.data);
  const found = new Map();
  for (let p = 0; p < data.length; p += 4) {
    if (data[p + 3] < 128) continue;
    const key = (data[p] << 16) | (data[p + 1] << 8) | data[p + 2];
    if (!found.has(key)) found.set(key, [data[p], data[p + 1], data[p + 2]]);
    if (found.size > limit) return ctx.kernels.palette_extract({ image, colors: limit, opaque_only: true }).colors;
  }
  return [...found.values()];
}

function pngColors(ctx, bytes, name) {
  if (bytes.length >= 24 && [137, 80, 78, 71, 13, 10, 26, 10].every((b, i) => bytes[i] === b)) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (Math.max(view.getUint32(16), view.getUint32(20)) > 4096) {
      throw badFile(name, "it's over 4096 pixels wide or tall.");
    }
  }
  try {
    return uniqueOpaqueColors(ctx, ctx.blobs.create(bytes), MAX_COLORS);
  } catch (_) {
    throw badFile(name, "it isn't an image.");
  }
}

function importFile(ctx, filename, bytes) {
  const file = (filename || "").split(/[\\/]/).pop() || "palette";
  const ext = /\.[^.]+$/.exec(file)?.[0].toLowerCase();
  const parsers = { ".gpl": parseGpl, ".pal": parsePal, ".hex": parseHexFile };
  if (ext !== ".png" && !Object.hasOwn(parsers, ext)) {
    throw actionError("'" + file + "' isn't a palette file this app reads.", "bad_request", { field: "file", fix: FORMATS_FIX });
  }
  if (bytes.length > MAX_BYTES) throw badFile(file, "it's over 32 MB.");
  let colors = ext === ".png" ? pngColors(ctx, bytes, file) : parsers[ext](bytes, file);
  colors = [...new Map(colors.map((rgb) => [rgb.join(), rgb])).values()];
  if (!colors.length) throw badFile(file, "it has no colors.");
  if (colors.length > MAX_COLORS) {
    const rgba = new Uint8Array(colors.length * 4);
    colors.forEach((rgb, i) => rgba.set([...rgb, 255], i * 4));
    const image = ctx.kernels.image_encode_rgba_nd({
      tensor: ctx.nd("uint8", [1, colors.length, 4], rgba),
    }).blob;
    colors = ctx.kernels.palette_extract({ image, colors: MAX_COLORS, opaque_only: false }).colors;
  }
  return mine(ctx, { id: save(ctx, file.slice(0, -ext.length) || "Palette", group(ctx, colors)) });
}

function importPalette(ctx, req) {
  if (!/multipart\/form-data/i.test(req.headers["content-type"] || "")) {
    throw actionError("Send the palette as a form upload (multipart/form-data, field 'file').");
  }
  if (req.bodyBytes?.byteLength > MAX_BYTES + 1024 * 1024) throw actionError("The file is over 32 MB.");
  const part = multipart(req).get("file");
  if (!part) throw actionError("Choose a palette file to import.", "bad_request", { fix: FORMATS_FIX });
  return importFile(ctx, part.filename, part.bytes);
}

function paletteAction(title, http, effect, properties, required, run) {
  return {
    title,
    doc: title,
    group: "palettes",
    http,
    effect,
    agent: false,
    args: { type: "object", properties, required, additionalProperties: false },
    run,
  };
}

const id = { type: "string", maxLength: 16 };
const name = { type: "string", maxLength: 200 };
const ramps = { type: "array" };

export function buildMineActions() {
  return {
    "palettes.mine.save": paletteAction("Save a palette to My palettes", "POST /my-palettes/save", "global",
      { name, ramps }, ["name", "ramps"], (ctx, args) => mine(ctx, { id: save(ctx, args.name, args.ramps) })),
    "palettes.mine.import": paletteAction("Import a palette", "POST /my-palettes/import-file", "global",
      { filename: name, file: {} }, ["filename", "file"], (ctx, args) => importFile(ctx, args.filename, new Uint8Array(ctx.blobs.read(args.file)))),
    "palettes.mine.rename": paletteAction("Rename a saved palette", "POST /my-palettes/rename", "global",
      { id, name }, ["id", "name"], (ctx, args) => {
        const entry = mineGet(ctx, args.id);
        write(ctx, entry.id, uniqueName(ctx, args.name, entry.id), entry.ramps);
        return mine(ctx, { id: entry.id });
      }),
    "palettes.mine.delete": paletteAction("Delete a saved palette", "POST /my-palettes/delete", "global",
      { id }, ["id"], (ctx, args) => {
        const entry = mineGet(ctx, args.id);
        const data = ctx.me.data;
        let token;
        do { token = randHex() + randHex(); } while (data.exists("palettes/trash/" + token + ".json"));
        const path = minePath(entry.id);
        data.writeJson("palettes/trash/" + token + ".json", entry);
        data.remove(path);
        return mine(ctx, { undo: token });
      }),
    "palettes.mine.restore": paletteAction("Undo deleting a saved palette", "POST /my-palettes/restore", "global",
      { token: { type: "string", maxLength: 128 } }, ["token"], (ctx, args) => {
        const data = ctx.me.data;
        const record = "palettes/trash/" + args.token + ".json";
        if (!/^[a-f0-9]{16}$/.test(args.token) || !data.exists(record)) {
          throw actionError("There's nothing to restore with that token.", "not_found");
        }
        const entry = data.readJson(record);
        if (data.exists(minePath(entry.id))) throw actionError("A palette with that id is already there.", "conflict");
        write(ctx, entry.id, entry.name, entry.ramps);
        data.remove(record);
        return mine(ctx, { id: entry.id });
      }),
  };
}

export const PALETTE_ROUTES = {
  "POST /my-palettes/import": { effect: "global", run: importPalette },
};
