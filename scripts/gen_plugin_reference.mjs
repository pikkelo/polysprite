// Writes plugins/studio/docs/api.json: the members of `ps` (a page's API) and `ctx` (a handler's API),
// read from the code that builds them. plugin.docs serves it as `api:ps` and `api:ctx`; the plugin linter
// takes its list of valid members from the same file.
//
// A member's signature is its parameter list in the code. Options and return shapes come from the
// `//` comment lines directly above the member (one form for every file), so a missing detail is fixed
// where the code is. Run `node scripts/gen_plugin_reference.mjs` after editing those files; with
// `--check` it only compares (the test does the same through `buildReference`).

import fs from "node:fs";
import path from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OUT = path.join(ROOT, "plugins/studio/docs/api.json");
const read = (rel) => fs.readFileSync(path.join(ROOT, rel), "utf8").replace(/\r\n/g, "\n");

const FRAME = "app/ui/js/frame/ps_frame.js";
const UI = "app/ui/js/ps_ui.js";
const RUNTIME = "src-tauri/crates/studio-kernel/src/plugins/runtime.js";
const PRELUDE = "src-tauri/crates/plugin-engine/src/prelude.js";
const INDEX_HTML = "app/ui/index.html";

// ---------------------------------------------------------------- scanning

// `mask` is the source with the insides of strings, templates, regexes and comments blanked, so brackets
// can be matched; `comments` keeps each comment's text and position.
function scan(src) {
  const mask = src.split("");
  const comments = [];
  const blank = (a, b) => { for (let i = a; i < b; i++) if (mask[i] !== "\n") mask[i] = " "; };
  const regexAfter = new Set("(,=:[!&|?{};+-*%<>~^".split(""));
  let i = 0;
  const template = (start) => {
    let j = start + 1;
    while (j < src.length && src[j] !== "`") {
      if (src[j] === "\\") j += 2;
      else if (src[j] === "$" && src[j + 1] === "{") {
        let depth = 1;
        j += 2;
        while (j < src.length && depth) {
          if (src[j] === "`") j = template(j);
          else {
            if (src[j] === "{") depth++;
            else if (src[j] === "}") depth--;
            j++;
          }
        }
      } else j++;
    }
    blank(start + 1, j);
    return j + 1;
  };
  while (i < src.length) {
    const c = src[i];
    if (c === "/" && src[i + 1] === "/") {
      let j = src.indexOf("\n", i);
      if (j < 0) j = src.length;
      comments.push({start: i, end: j, text: src.slice(i + 2, j).trim()});
      blank(i, j);
      i = j;
    } else if (c === "/" && src[i + 1] === "*") {
      const j = src.indexOf("*/", i + 2) + 2;
      comments.push({start: i, end: j, text: ""});
      blank(i, j);
      i = j;
    } else if (c === '"' || c === "'") {
      let j = i + 1;
      while (j < src.length && src[j] !== c && src[j] !== "\n") j += src[j] === "\\" ? 2 : 1;
      blank(i + 1, j);
      i = j + 1;
    } else if (c === "`") {
      i = template(i);
    } else if (c === "/") {
      let k = i - 1;
      while (k >= 0 && /\s/.test(mask[k])) k--;
      const before = src.slice(Math.max(0, k - 6), k + 1);
      if (k < 0 || regexAfter.has(mask[k]) || /\breturn$|\btypeof$/.test(before)) {
        let j = i + 1;
        let inClass = false;
        while (j < src.length && (src[j] !== "/" || inClass) && src[j] !== "\n") {
          if (src[j] === "\\") j++;
          else if (src[j] === "[") inClass = true;
          else if (src[j] === "]") inClass = false;
          j++;
        }
        blank(i + 1, j);
        i = j + 1;
      } else i++;
    } else i++;
  }
  return {src, mask: mask.join(""), comments};
}

const CLOSE = {"{": "}", "(": ")", "[": "]"};

function matching(mask, open) {
  const want = CLOSE[mask[open]];
  let depth = 0;
  for (let i = open; i < mask.length; i++) {
    const c = mask[i];
    if (c === "{" || c === "(" || c === "[") depth++;
    else if (c === "}" || c === ")" || c === "]") {
      depth--;
      if (!depth) {
        if (c !== want) throw new Error(`unbalanced ${mask[open]} at ${open}`);
        return i;
      }
    }
  }
  throw new Error(`unclosed ${mask[open]} at ${open}`);
}

// The comma-separated entries between `from` and `to` at bracket depth 0, as [start, end) ranges.
function entries(mask, from, to) {
  const out = [];
  let depth = 0;
  let start = from;
  for (let i = from; i < to; i++) {
    const c = mask[i];
    if (c === "{" || c === "(" || c === "[") depth++;
    else if (c === "}" || c === ")" || c === "]") depth--;
    else if (c === "," && !depth) { out.push([start, i]); start = i + 1; }
    else if (c === "=" && mask[i + 1] === ">" && !depth) {
      // an arrow function's body ends at the next top-level comma too: nothing to do
    }
  }
  if (mask.slice(start, to).trim()) out.push([start, to]);
  return out;
}

// The `//` lines directly above `pos` (no blank line between), as one string.
function docAbove(file, pos) {
  const {src, comments} = file;
  const lines = [];
  let cursor = src.lastIndexOf("\n", pos - 1);
  for (;;) {
    const lineStart = src.lastIndexOf("\n", cursor - 1) + 1;
    const line = src.slice(lineStart, cursor);
    if (!/^\s*\/\//.test(line)) break;
    const c = comments.find((x) => x.start >= lineStart && x.end <= cursor + 1);
    lines.unshift(c ? c.text : line.replace(/^\s*\/\/\s?/, ""));
    cursor = lineStart - 1;
    if (cursor < 0) break;
  }
  return lines.join(" ").replace(/\s+/g, " ").trim();
}

// ---------------------------------------------------------------- reading members

const IDENT = "[A-Za-z_$][\\w$]*";

function findDecl(file, name) {
  const {mask} = file;
  const fn = new RegExp(`(^|\\n)\\s*(?:async\\s+)?function\\s+${name.replace("$", "\\$")}\\s*\\(`).exec(mask);
  if (fn) {
    const open = mask.indexOf("(", fn.index + fn[0].length - 1);
    return {kind: "function", open, params: file.src.slice(open + 1, matching(mask, open)), pos: fn.index};
  }
  const cls = new RegExp(`(^|\\n)\\s*class\\s+${name}\\b[^{]*\\{`).exec(mask);
  if (cls) {
    const body = cls.index + cls[0].length - 1;
    const ctor = /constructor\s*\(/.exec(mask.slice(body, matching(mask, body)));
    const open = ctor ? body + ctor.index + ctor[0].length - 1 : -1;
    return {kind: "function", params: open > 0 ? file.src.slice(open + 1, matching(mask, open)) : "", pos: cls.index};
  }
  const decl = new RegExp(`(^|\\n)\\s*(?:const|let|var)\\s+${name.replace("$", "\\$")}\\s*=\\s*`).exec(mask);
  if (decl) return {kind: "value", valueStart: decl.index + decl[0].length, pos: decl.index};
  return null;
}

// The object literal a function returns at its own top level (`return Object.freeze({...})` or `return {...}`).
function returnedObject(file, open) {
  const {mask} = file;
  const fnOpen = mask.indexOf("{", matching(mask, open));
  const fnClose = matching(mask, fnOpen);
  let depth = 0;
  let found = null;
  for (let i = fnOpen; i <= fnClose; i++) {
    const c = mask[i];
    if (c === "{" || c === "(" || c === "[") depth++;
    else if (c === "}" || c === ")" || c === "]") depth--;
    else if (depth === 1 && mask.startsWith("return", i) && /\W/.test(mask[i - 1] || " ")) {
      const rest = /^return\s+(Object\.freeze\(\s*)?\{/.exec(mask.slice(i, i + 80));
      if (rest) found = i + rest[0].length - 1;
    }
  }
  return found;
}

// Members of the object literal opening at `open`, prefixed with `prefix`. `ctx` carries the file, the
// source of spreads that name another file's object, and the members found so far.
function readObject(file, open, prefix, out, opts, when = null) {
  const {src, mask} = file;
  const close = matching(mask, open);
  for (const [a, b] of entries(mask, open + 1, close)) {
    const text = mask.slice(a, b).trim();
    const at = a + (mask.slice(a, b).length - mask.slice(a, b).trimStart().length);
    const doc = docAbove(file, at);
    let m;
    if (text.startsWith("...")) {
      readSpread(file, at + 3, b, prefix, out, opts, doc);
      continue;
    }
    if ((m = new RegExp(`^(?:async\\s+)?get\\s+(${IDENT})\\s*\\(`).exec(text))) {
      put(out, {path: prefix + m[1], params: null, doc, when});
      continue;
    }
    if ((m = new RegExp(`^(?:async\\s+)?(${IDENT})\\s*\\(`).exec(text))) {
      const open2 = mask.indexOf("(", at + m[0].length - 1);
      put(out, {path: prefix + m[1], params: tidy(src.slice(open2 + 1, matching(mask, open2))), doc, when});
      continue;
    }
    if ((m = new RegExp(`^(${IDENT}|"[^"]*"|'[^']*')\\s*:\\s*`).exec(text))) {
      const key = src.slice(at, at + m[1].length).replace(/^["']|["']$/g, "");
      readValue(file, at + m[0].length, b, prefix + key, out, opts, doc, when);
      continue;
    }
    if ((m = new RegExp(`^(${IDENT})$`).exec(text))) {
      readNamed(file, m[1], prefix + m[1], out, opts, doc, when, at);
      continue;
    }
    throw new Error(`unreadable member in ${prefix}: ${src.slice(at, Math.min(b, at + 60))}`);
  }
}

function tidy(params) {
  return params.replace(/\s+/g, " ").trim();
}

// A last comment line `kinds: name=kind, ...` states what each parameter takes (text, number, list, object,
// element); the linter checks only parameters that have one.
function takeKinds(doc) {
  const m = /(?:^|\s)kinds:\s*((?:\w+=\w+(?:,\s*)?)+)$/.exec(doc || "");
  if (!m) return {doc, kinds: null};
  return {doc: doc.slice(0, m.index).trim(), kinds: Object.fromEntries(m[1].split(",").map((p) => p.trim().split("=")))};
}

function put(out, member) {
  const i = out.findIndex((x) => x.path === member.path);
  const {doc, kinds} = takeKinds(member.doc);
  const clean = {path: member.path, params: member.params, doc};
  if (kinds) clean.kinds = kinds;
  if (member.when) clean.when = member.when;
  if (i >= 0) {
    if (!clean.doc) clean.doc = out[i].doc;
    out[i] = clean;
  } else out.push(clean);
}

function readSpread(file, from, to, prefix, out, opts, doc) {
  const {src, mask} = file;
  const expr = tidy(src.slice(from, to));
  if (opts.spreads && opts.spreads[expr]) {
    const [rel, root] = opts.spreads[expr];
    const other = loaded(rel);
    const d = findDecl(other, root);
    readObject(other, other.mask.indexOf("{", d.valueStart), prefix, out, opts);
    return;
  }
  // ...(CONDITION ? { members } : {})
  const m = /^\(\s*([^?]+?)\s*\?\s*\{/.exec(mask.slice(from, to).trim());
  if (m) {
    const brace = mask.indexOf("{", from + mask.slice(from, to).indexOf("?"));
    readObject(file, brace, prefix, out, opts, tidy(src.slice(from + 1, from + 1 + m[1].length + (mask.slice(from, to).indexOf("(") + 0))).replace(/^\(/, "") || m[1]);
    return;
  }
  throw new Error(`unreadable spread in ${prefix}: ${expr.slice(0, 60)}`);
}

// A value after `key:`: an arrow function, a function, an object, or a name.
function readValue(file, from, to, path_, out, opts, doc, when) {
  const {src, mask} = file;
  const text = mask.slice(from, to);
  const lead = text.length - text.trimStart().length;
  const v = text.trim();
  const at = from + lead;
  let m;
  if ((m = /^(?:async\s+)?\(/.exec(v)) && !/^\(\s*\{/.test(v)) {
    const open = mask.indexOf("(", at);
    const close = matching(mask, open);
    if (/^\s*=>/.test(mask.slice(close + 1, close + 6))) {
      put(out, {path: path_, params: tidy(src.slice(open + 1, close)), doc, when});
      return;
    }
  }
  if ((m = new RegExp(`^(?:async\\s+)?(${IDENT})\\s*=>`).exec(v))) {
    put(out, {path: path_, params: m[1], doc, when});
    return;
  }
  if ((m = /^(?:async\s+)?function\s*\*?\s*\w*\s*\(/.exec(v))) {
    const open = mask.indexOf("(", at);
    put(out, {path: path_, params: tidy(src.slice(open + 1, matching(mask, open))), doc, when});
    return;
  }
  if ((m = /^(?:Object\.freeze\(\s*)?\{/.exec(v))) {
    put(out, {path: path_, params: null, doc, when, object: true});
    readObject(file, mask.indexOf("{", at), path_ + ".", out, opts, when);
    return;
  }
  if ((m = new RegExp(`^(${IDENT})\\s*(\\(|$)`).exec(v))) {
    readNamed(file, m[1], path_, out, opts, doc, when, at, m[2] === "(");
    return;
  }
  put(out, {path: path_, params: null, doc, when});
}

// A member whose value is a name declared in the file: a function (its parameters), an object, or the
// result of a factory function that returns an object.
function readNamed(file, name, path_, out, opts, doc, when, at, isCall = false) {
  const decl = findDecl(file, name);
  const {mask, src} = file;
  if (!decl) {
    put(out, {path: path_, params: null, doc, when});
    return;
  }
  if (decl.kind === "function" && !isCall) {
    put(out, {path: path_, params: tidy(decl.params), doc: doc || docAbove(file, decl.pos + 1), when});
    return;
  }
  if (decl.kind === "function" && isCall) {
    const obj = returnedObject(file, decl.open);
    put(out, {path: path_, params: null, doc, when, object: true});
    if (obj !== null) readObject(file, obj, path_ + ".", out, opts, when);
    return;
  }
  const v = mask.slice(decl.valueStart, decl.valueStart + 200);
  if (isCall) {
    put(out, {path: path_, params: null, doc: doc || docAbove(file, decl.pos + 1), when});
    return;
  }
  if (/^(Object\.freeze\(\s*)?\{/.test(v)) {
    put(out, {path: path_, params: null, doc: doc || docAbove(file, decl.pos + 1), when, object: true});
    readObject(file, mask.indexOf("{", decl.valueStart), path_ + ".", out, opts, when);
    return;
  }
  let m;
  if ((m = new RegExp(`^(${IDENT})\\s*\\(`).exec(v))) {
    readNamed(file, m[1], path_, out, opts, doc || docAbove(file, decl.pos + 1), when, at, true);
    return;
  }
  if ((m = /^(?:async\s+)?\(/.exec(v))) {
    const open = mask.indexOf("(", decl.valueStart);
    put(out, {path: path_, params: tidy(src.slice(open + 1, matching(mask, open))), doc: doc || docAbove(file, decl.pos + 1), when});
    return;
  }
  put(out, {path: path_, params: null, doc: doc || docAbove(file, decl.pos + 1), when});
}

const cache = new Map();
function loaded(rel) {
  if (!cache.has(rel)) cache.set(rel, scan(read(rel)));
  return cache.get(rel);
}

function objectAfter(file, marker) {
  const at = file.mask.indexOf(marker);
  if (at < 0) throw new Error(`${marker} not found`);
  return file.mask.indexOf("{", at);
}

// ---------------------------------------------------------------- the two references

function psMembers() {
  const file = loaded(FRAME);
  const out = [];
  const opts = {spreads: {"(window.PsUi || {})": [UI, "ui"]}};
  readObject(file, objectAfter(file, "const ps = {"), "ps.", out, opts);
  return out;
}

function psUiMembers() {
  const file = loaded(UI);
  const out = [];
  readObject(file, objectAfter(file, "const ui = {"), "ps.ui.", out, {});
  return out;
}

function ctxMembers() {
  const file = loaded(RUNTIME);
  const out = [];
  const build = findDecl(file, "buildCtx");
  const obj = returnedObject(file, build.open);
  readObject(file, obj, "ctx.", out, {});
  const prelude = loaded(PRELUDE);
  const globals = [];
  for (const name of ["definePlugin", "ActionError", "TextEncoder", "TextDecoder", "atob", "btoa"]) {
    const d = findDecl(prelude, name);
    globals.push({path: name, params: d ? tidy(d.params || "") : null, doc: d ? docAbove(prelude, d.pos + 1) : ""});
  }
  return {members: out, globals};
}

function icons() {
  const html = read(INDEX_HTML);
  return [...new Set([...html.matchAll(/<symbol id="(ps-icon-[a-z0-9-]+)"/g)].map((m) => m[1]))].sort();
}

export function buildReference() {
  const ps = psMembers();
  // ps.ui is the frame's copy of PsUi: members come from ps_ui.js, then the frame's own wrappers.
  const ui = psUiMembers();
  const frameUi = ps.filter((m) => m.path.startsWith("ps.ui."));
  const merged = ps.filter((m) => !m.path.startsWith("ps.ui."));
  const ctx = ctxMembers();
  return {
    ps: [...merged, ...ui.map((m) => frameUi.find((x) => x.path === m.path) ? {...m, params: frameUi.find((x) => x.path === m.path).params ?? m.params} : m)]
      .map(strip),
    ctx: ctx.members.map(strip),
    globals: ctx.globals,
    drawerIcons: icons(),
  };
}

function strip(m) {
  const out = {path: m.path, params: m.params, doc: m.doc};
  if (m.when) out.when = m.when;
  if (m.kinds) out.kinds = m.kinds;
  return out;
}

export function serialize(ref) {
  const lines = (list) => list.map((m) => "    " + JSON.stringify(m)).join(",\n");
  return `{\n  "ps": [\n${lines(ref.ps)}\n  ],\n  "ctx": [\n${lines(ref.ctx)}\n  ],\n  "globals": [\n${lines(ref.globals)}\n  ],\n` +
    `  "drawerIcons": ${JSON.stringify(ref.drawerIcons)}\n}\n`;
}

if (import.meta.url === pathToFileURL(process.argv[1] || "").href) {
  const text = serialize(buildReference());
  if (process.argv.includes("--check")) {
    const same = fs.existsSync(OUT) && fs.readFileSync(OUT, "utf8").replace(/\r\n/g, "\n") === text;
    if (!same) {
      console.error("plugins/studio/docs/api.json is stale: run node scripts/gen_plugin_reference.mjs");
      process.exit(1);
    }
  } else {
    fs.writeFileSync(OUT, text);
    console.log(`wrote ${path.relative(ROOT, OUT)}`);
  }
}
