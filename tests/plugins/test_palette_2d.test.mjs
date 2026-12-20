import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";
import {
  effectiveConceptPalette, normalize, paletteTagFor, papifyPayload, rows, sig,
} from "../../plugins/shared-2d/palette.js";
import { parseGpl, parseHexFile, parsePal } from "../../plugins/palette/lib/library.js";
import { CLASSIC_STRIPS } from "../../plugins/palette/lib/strips.js";
import { multipart } from "../../plugins/shared-2d/multipart.js";

globalThis.ActionError = class extends Error {
  constructor(message, options) {
    super(message);
    Object.assign(this, options);
  }
};

const text = value => new TextEncoder().encode(value);
const saved = (ramps, extra = {}) => ({ source: "saved", origin: { kind: "mine", id: "decafbad" }, ramps, ...extra });

test("palette normalization keeps first occurrences and their match colors", () => {
  const pal = normalize(saved([
    { name: " A ", colors: ["#FF0000", "800000"], anchors: [null, "#010203"] },
    { name: "B", colors: ["FF0000", "#00ff00"] },
    { name: "Empty" },
  ]));
  assert.deepEqual(pal.ramps, [
    { name: "A", colors: ["#ff0000", "#800000"], anchors: ["#ff0000", "#010203"] },
    { name: "B", colors: ["#00ff00"], anchors: null },
  ]);
  assert.deepEqual(normalize(pal), pal);
  assert.deepEqual(rows(pal), {
    colors: [[255, 0, 0], [128, 0, 0], [0, 255, 0]],
    anchors: [[255, 0, 0], [1, 2, 3], [0, 255, 0]],
    ramps: [[0, 1], [2]],
    names: ["A", "B"],
  });
  const skin = normalize(saved([{ name: "Skin", colors: ["#ffccaa", "#aa6644"], anchors: ["#ffccab", null] }]));
  assert.deepEqual(rows(skin).anchors, [[255, 204, 171], [170, 102, 68]]);
  assert.throws(() => normalize(saved([{ colors: ["#nothex"] }])), /isn't a color like/);
  const colors = Array.from({ length: 257 }, (_, i) => "#" + i.toString(16).padStart(6, "0"));
  assert.equal(normalize(saved([{ colors: colors.slice(0, 256) }])).ramps[0].colors.length, 256);
  assert.throws(() => normalize(saved([{ colors }])), /at most 256 colors/);
});

test("palette signatures follow colors, order, grouping and anchors", () => {
  const palette = saved([{ name: "A", colors: ["#ff0000", "#800000"] }]);
  const renamed = { ...palette, name: "Other", edited: true, origin: { kind: "classic", id: "test" } };
  assert.equal(sig(palette), sig(renamed));
  assert.equal(sig(palette).length, 16);
  assert.notEqual(sig(palette), sig(saved([{ colors: ["#800000", "#ff0000"] }])));
  assert.notEqual(sig(palette), sig(saved([{ colors: ["#ff0000"] }, { colors: ["#800000"] }])));
  assert.notEqual(sig(palette), sig(saved([{ colors: ["#ff0000", "#800000"], anchors: ["#000000", null] }])));
  assert.equal(sig(null), "none");
});

test("No limit keeps PAPify off and a palette swap controls its picture", () => {
  const none = { source: "none" };
  const palette = saved([{ colors: ["#123456", "#abcdef"] }]);
  const swap = saved([{ colors: ["#ffffff"] }]);
  assert.equal(papifyPayload(none), null);
  assert.deepEqual(effectiveConceptPalette({ palette }, { palette_swap: none }), normalize(palette));
  assert.deepEqual(effectiveConceptPalette({ palette }, { palette_swap: swap }), normalize(swap));
  assert.deepEqual(papifyPayload(palette), {
    palette_rgb: [[18, 52, 86], [171, 205, 239]], block_size: 4, project_steps: [3, 5, 6],
    blend_gamma: 1, use_potts: true,
  });
  const colors = Array.from({ length: 17 }, (_, i) => "#" + i.toString(16).padStart(6, "0"));
  assert.equal(paletteTagFor(saved([{ colors }]), null, { maxSide: 640 }), "rich palette");
  assert.equal(paletteTagFor(saved([{ colors }]), null, { maxSide: 641 }), "limited palette");
  assert.equal(paletteTagFor(saved([{ colors }]), null, { maxSide: 640, isScene: true }), "limited palette");
});

test("all 57 built-in strips are represented", () => {
  const files = readdirSync(new URL("../../app/assets/palettes", import.meta.url))
    .filter(name => name.endsWith(".png")).map(name => name.slice(0, -4)).sort();
  assert.equal(files.length, 57);
  assert.deepEqual(Object.keys(CLASSIC_STRIPS).sort(), files);
  assert.equal(CLASSIC_STRIPS["pico-8-1x"][0].length, 16 * 6);
});

test("import parses GIMP, HEX and both JASC and RIFF PAL", () => {
  assert.deepEqual(parseGpl(text("\ufeffGIMP Palette\nName: Sample\n# comment\n255 0 128 Pink")), [[255, 0, 128]]);
  assert.deepEqual(parseHexFile(text("#ff0080\r\n00ff00")), [[255, 0, 128], [0, 255, 0]]);
  assert.deepEqual(parsePal(text("JASC-PAL\n0100\n2\n16 32 48\n255 255 255")), [[16, 32, 48], [255, 255, 255]]);
  const riff = Uint8Array.of(82, 73, 70, 70, 20, 0, 0, 0, 80, 65, 76, 32,
    100, 97, 116, 97, 8, 0, 0, 0, 0, 3, 1, 0, 255, 64, 32, 0);
  assert.deepEqual(parsePal(riff), [[255, 64, 32]]);
  const riffWithDuplicates = Uint8Array.of(82, 73, 70, 70, 32, 0, 0, 0, 80, 65, 76, 32,
    100, 97, 116, 97, 20, 0, 0, 0, 0, 3, 4, 0, 1, 2, 3, 0, 200, 100, 50, 0, 1, 2, 3, 0, 9, 9, 9, 0);
  assert.deepEqual(parsePal(riffWithDuplicates), [[1, 2, 3], [200, 100, 50], [1, 2, 3], [9, 9, 9]]);
  assert.throws(() => parsePal(riff.subarray(0, -1)), /it's cut short/);
  assert.throws(() => parseHexFile(text("notcolor")), /line 1 isn't a color/);
  assert.throws(() => parseGpl(text("GIMP Palette\n256 0 0")), /line 2 isn't a color/);
});

test("multipart separates fields and does not split a file on a boundary-like string", () => {
  const file = "PNG\r\n--palette_12X\r\nbytes";
  const fields = multipart({
    headers: { "content-type": 'multipart/form-data; boundary="palette_12"' },
    bodyBytes: text("--palette_12\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.png\"\r\n\r\n"
      + file + "\r\n--palette_12\r\nContent-Disposition: form-data; name=\"post_cfg\"\r\n\r\n{}\r\n--palette_12--\r\n").buffer,
  });
  assert.equal(fields.get("file").filename, "sample.png");
  assert.deepEqual(fields.get("file").bytes, text(file));
  assert.deepEqual(fields.get("post_cfg").bytes, text("{}"));
});
