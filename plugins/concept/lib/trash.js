// Deleted 2D results kept for Undo: a deleted concept, portrait or scene goes to
// `trash/<token>/` in the project's data (its files and its entry), and restore puts it back. Only the
// newest KEEP deletions are kept.
//
//   const token = put(ctx, "scenes", entry, ["path", "raw_path"]);  // files moved, entry kept
//   const rec = take(ctx, "scenes", token);                           // files moved back: {entry, files, extra}

import { actionError } from "../shared-2d/common.js";
import { hasGalleryFile } from "../shared-2d/images_2d.js";

export const DIR = "trash";
export const KEEP = 30;
const TOKEN = /^[a-z0-9][a-z0-9_-]{0,95}$/;
const RECORD = "entry.json";

function gone() {
  return actionError("That delete can't be undone any more.", "not_found",
    { fix: { tool: "get_state", args: {}, needs_user_ok: false } });
}

function isFile(ctx, name) {
  return typeof name === "string" && !name.startsWith(`${DIR}/`) && hasGalleryFile(ctx.projectData, name);
}

function suffix(name) {
  const base = name.split("/").pop();
  const i = base.lastIndexOf(".");
  return i > 0 ? base.slice(i) : "";
}

let counter = 0;

/** Move a deleted result's files (the project-data names under `fileKeys` in `entry`) into the trash and keep
 * its entry; `extra` is kept with it. Returns the token for `take`. */
export function put(ctx, kind, entry, fileKeys, extra = {}) {
  const slug = String(kind).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "item";
  counter = (counter + 1) % 4096;
  const token = `${slug}-${Date.now().toString(16)}-${counter.toString(16)}`;
  const files = {};
  for (const k of fileKeys) {
    const src = entry[k];
    if (!isFile(ctx, src)) continue;
    ctx.projectData.writeBlob(`${DIR}/${token}/${k}${suffix(src)}`, ctx.projectData.readBlob(src));
    ctx.projectData.remove(src);
    files[k] = src;
  }
  ctx.projectData.writeJson(`${DIR}/${token}/${RECORD}`, { kind, entry, files, extra });
  prune(ctx);
  return token;
}

/** The record of a deletion: {entry, files, extra}; not_found when it's gone or not `kind`'s. */
export function peek(ctx, kind, token) {
  if (typeof token !== "string" || !TOKEN.test(token)) throw gone();
  const name = `${DIR}/${token}/${RECORD}`;
  if (!ctx.projectData.exists(name)) throw gone();
  const rec = ctx.projectData.readJson(name);
  if (!rec || rec.kind !== kind || !rec.entry || typeof rec.entry !== "object") throw gone();
  return rec;
}

/** Put a deletion's files back and drop it from the trash: its record. */
export function take(ctx, kind, token) {
  const rec = peek(ctx, kind, token);
  for (const [k, orig] of Object.entries(rec.files || {})) {
    const src = `${DIR}/${token}/${k}${suffix(orig)}`;
    if (ctx.projectData.exists(src)) ctx.projectData.writeBlob(orig, ctx.projectData.readBlob(src));
  }
  drop(ctx, token);
  return rec;
}

function drop(ctx, token) {
  for (const name of ctx.projectData.list(`${DIR}/${token}/`)) ctx.projectData.remove(name);
}

function prune(ctx) {
  const tokens = [...new Set(ctx.projectData.list(`${DIR}/`)
    .map((n) => n.slice(DIR.length + 1).split("/")[0])
    .filter((t) => TOKEN.test(t)))];
  const stamp = (t) => parseInt(t.split("-").slice(-2, -1)[0], 16) || 0;
  tokens.sort((a, b) => stamp(a) - stamp(b));
  for (const t of tokens.slice(0, Math.max(0, tokens.length - KEEP))) drop(ctx, t);
}
