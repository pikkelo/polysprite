// prompts.js: 400 random cases whose answers were recorded
// (fixtures/prompts_main_cases.json), every function compared exactly.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

globalThis.ActionError = class extends Error {};
const P = await import("../../plugins/shared-2d/prompts.js");
const here = path.dirname(fileURLToPath(import.meta.url));
const cases = JSON.parse(fs.readFileSync(path.join(here, "fixtures", "prompts_main_cases.json"), "utf8"));

test("prompts match the pinned generation cases", () => {
  cases.forEach((c, i) => {
    const [prompt, loras, rgba, extra, sx, sy, ot, lp, pt, at, ch, kind] = c.args;
    const got = {
      auto: P.applyAutoPromptTags(prompt, loras, rgba, extra,
        { styleX: sx, styleY: sy, outlineTag: ot, limitedPalette: lp, paletteTag: pt, autoTags: at }),
      compute: P.computeAutoTags(prompt, loras, rgba, extra, {
        styleX: sx, styleY: sy, outlineTag: ot, limitedPalette: lp, paletteTag: pt,
        whiteBgPrefix: i % 2 ? null : "solid white background, simple background",
      }),
      cutneg: P.withAutoNegatives(prompt, true),
      white: P.ensureWhiteBgFallback(prompt),
      ident: P.composeIdentityPrompt(prompt, kind, ch, (i % 3) !== 0),
      final: P.conceptFinalPrompt(prompt, kind, ch, true),
      char: P.composeCharacterPrompt(prompt, "smile, happy", ch),
      strip: P.stripTags(prompt, new Set(["pixel art", "2d"])),
    };
    for (const k of Object.keys(got)) assert.deepEqual(got[k], c.out[k], `case ${i} ${k}`);
  });
});
