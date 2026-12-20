import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { pluginDefinition as conceptPlugin } from "../../plugins/concept/plugin.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const CONCEPT_UI_DIR = path.join(REPO_ROOT, "plugins", "concept", "ui");
const PS_FRAME_JS = path.join(REPO_ROOT, "app", "ui", "js", "frame", "ps_frame.js");
const CONCEPT_REQUIRES = JSON.parse(
  fs.readFileSync(path.join(REPO_ROOT, "plugins", "concept", "plugin.toml"), "utf8").match(/^requires = (\[.*\])$/m)[1]);

// Where the kernel reads a page file: the frame kit, a required library's ui/, or Concept's own ui/.
function conceptPageFile(rel) {
  if (rel.startsWith("kit/")) return path.join(REPO_ROOT, "app/ui", rel.slice(4));
  const [first, ...rest] = rel.split("/");
  if (rest.length && CONCEPT_REQUIRES.includes(first)) return path.join(REPO_ROOT, "plugins", first, "ui", ...rest);
  return path.join(CONCEPT_UI_DIR, rel);
}

test("the frame kit loads the shell fonts and pixel theme for every page", () => {
  const css = fs.readFileSync(path.join(REPO_ROOT, "app/ui/css/frame.css"), "utf8");
  assert.deepEqual([...css.matchAll(/@import url\("([^"\n]+)"\);/g)].map(match => match[1]), [
    "../vendor/fonts/fonts.css", "style.css", "theme.css",
  ]);
});

test("UI styles keep the themed scrollbars or hide them", () => {
  for (const dir of ["app/ui", "plugins"]) {
    const root = path.join(REPO_ROOT, dir);
    for (const file of fs.readdirSync(root, { recursive: true }).filter(name => name.endsWith(".css"))) {
      const css = fs.readFileSync(path.join(root, file), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
      assert.doesNotMatch(css, /\bscrollbar-(?:width\s*:\s*thin\b|color\s*:)/i, file);
    }
  }
});

test("concept 2D page matches the kernel page and slot contracts", () => {
  const pages = conceptPlugin.pages;
  assert.deepEqual(pages.map(page => page.id), ["concept"]);
  for (const pg of pages) {
    assert.equal(pg.kit, "core", `${pg.id} must use kit: "core"`);
    assert.equal(pg.slot, "screen.workbench");
    assert.equal(conceptPlugin.screens[pg.screen].layout, "workbench");
    assert.deepEqual(conceptPlugin.screens[pg.screen].slots, ["screen.workbench"]);
    const markup = fs.readFileSync(path.join(CONCEPT_UI_DIR, "concept_markup.js"), "utf8");
    assert.deepEqual([...markup.matchAll(/data-mode-panel="([^"]+)"/g)].map(match => match[1]), [pg.screen]);
    assert.ok(Array.isArray(pg.scripts) && pg.scripts.length >= 2);
    for (const rel of [...pg.scripts, ...(pg.styles || [])]) {
      assert.ok(!rel.startsWith("ui/"), `${pg.id}: asset '${rel}' must be relative to ui/`);
      assert.ok(!rel.includes(".."), `${pg.id}: asset '${rel}' must not traverse`);
      const asset = conceptPageFile(rel);
      assert.ok(fs.existsSync(asset), `${pg.id}: missing ${rel}`);
    }
  }
});

test("all 2D plugin UI assets satisfy strict sandbox, CSP, UX, and ps_frame surface rules", () => {
  const frameSrc = fs.readFileSync(PS_FRAME_JS, "utf8");
  const psObjMatch = frameSrc.match(/const\s+ps\s*=\s*\{([\s\S]*?)\n\s*\};/);
  assert.ok(psObjMatch, "Could not locate const ps = { ... } in ps_frame.js");
  const exportedPs = new Set();
  for (const m of psObjMatch[1].matchAll(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:[:,(])/gm)) {
    exportedPs.add(m[1]);
  }

  const allFiles = Array.from(new Set([
    ...conceptPlugin.pages.flatMap((p) => [...(p.scripts || []), ...(p.styles || []).filter(f => !f.startsWith("kit/"))].map(conceptPageFile)),
  ]));

  for (const file of allFiles) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(REPO_ROOT, file).replace(/\\/g, "/");
    assert.ok(!/game-ready/i.test(src), `${rel}: forbidden phrase 'game-ready'`);

    if (file.endsWith(".css")) {
      assert.ok(!/border-radius/i.test(src), `${rel}: border-radius is forbidden`);
      assert.ok(!/@import\b/i.test(src), `${rel}: CSS @import is forbidden in plugin frames`);
    }
    if (file.endsWith(".js")) {
      const stripped = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      assert.ok(!/\bfetch\s*\(/.test(stripped), `${rel}: raw fetch() is forbidden`);
      assert.ok(!/\bXMLHttpRequest\b/.test(stripped), `${rel}: XMLHttpRequest is forbidden`);
      assert.ok(!/<script\b/i.test(stripped), `${rel}: inline <script> tag is forbidden`);
      assert.ok(!/\son[a-z]+\s*=\s*["']/i.test(stripped), `${rel}: inline on* handler attribute is forbidden`);
      assert.ok(!/\bps\.viewer\b/.test(stripped), `${rel}: 2D frames must not access ps.viewer`);

      for (const m of stripped.matchAll(/(?<![A-Za-z0-9_$.])ps\.([A-Za-z_][A-Za-z0-9_]*)\s*\(/g)) {
        assert.ok(exportedPs.has(m[1]), `${rel}: calls unknown ps.${m[1]}()`);
      }
    }
  }
});
