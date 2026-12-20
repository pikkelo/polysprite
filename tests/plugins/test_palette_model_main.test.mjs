// Pure palette model cases, against the actual plugin module.
import assert from "node:assert/strict";
import test from "node:test";
import { cleanRamps, isLimitedTag, normalize, normalizeFit, paletteFlowShift, parseHex, resolveRef, rows, sig } from "../../plugins/shared-2d/palette.js";

globalThis.ActionError = class extends Error {
  constructor(message, options) {
    super(message);
    this.code = options.code;
  }
};

function saved(ramps, extra = {}) {
  return { source: "saved", origin: { kind: "mine", id: "0a1b2c3d" }, name: "Mine", ramps, ...extra };
}

function colours(count) {
  return Array.from({ length: count }, (_, i) => "#" + i.toString(16).padStart(6, "0"));
}

test("test_hex_colors", () => {
  const raw = " #FF0080 ";
  assert.deepEqual(parseHex(raw), [255, 0, 128]);
  assert.deepEqual(cleanRamps([{ colors: [raw] }])[0].colors, ["#ff0080"]);
  for (const invalid of ["#ff00", "#gg0000", "#ff00000", "０".repeat(6)]) {
    assert.equal(parseHex(invalid), null, invalid);
  }
});

test("test_is_limited_tag_matches_training_thresholds", () => {
  const pal = n => saved([{ colors: colours(n) }]);
  assert.equal(isLimitedTag({ source: "none" }, { isScene: false, maxSide: 704 }), false);
  assert.equal(isLimitedTag(pal(16), { isScene: false, maxSide: 640 }), true);
  assert.equal(isLimitedTag(pal(17), { isScene: false, maxSide: 640 }), false);
  assert.equal(isLimitedTag(pal(24), { isScene: false, maxSide: 704 }), true);
  assert.equal(isLimitedTag(pal(25), { isScene: false, maxSide: 704 }), false);
  assert.equal(isLimitedTag(pal(24), { isScene: true, maxSide: 640 }), true);
  assert.equal(isLimitedTag(pal(25), { isScene: true, maxSide: 640 }), false);
});

test("test_no_limit_normalizes_to_just_its_source", async (t) => {
  const inputs = [null, { source: "none" }, { source: "none", ramps: [{ colors: ["#zz"] }], x: 1 }];
  for (const raw of inputs) {
    await t.test(JSON.stringify(raw), () => assert.deepEqual(normalize(raw), { source: "none" }));
  }
});

test("test_bad_palettes_are_refused", async (t) => {
  const inputs = [
    [[1], "an object"], [{ source: "lospec" }, "source is one of"], [{}, "source is one of"],
    [saved([{ colors: ["#ff00"] }]), "isn't a color"],
    [saved([{ colors: ["red"] }]), "isn't a color"],
    [saved([{ colors: ["#ff0000"], anchors: ["nope"] }]), "color to match as"],
    [saved([]), "at least one"], [saved([{ colors: [] }, "x"]), "at least one"],
    [saved([{ colors: colours(257) }]), "at most 256"],
    [saved([{ colors: ["#000000"] }], { origin: null }), "origin"],
    [saved([{ colors: ["#000000"] }], { origin: { kind: "lospec", id: "a" } }), "origin"],
    [saved([{ colors: ["#000000"] }], { origin: { kind: "mine", id: "../x" } }), "origin"],
  ];
  for (const [index, [raw, why]] of inputs.entries()) {
    await t.test(`${index + 1}: ${why}`, () => {
      assert.throws(() => normalize(raw),
        error => error instanceof ActionError && error.code === "bad_request" && error.message.includes(why));
    });
  }
});

test("test_normalize_cleans_dedupes_and_drops_empty_ramps", () => {
  const raw = saved([
    { name: "  Reds  ", colors: ["FF0000", "#880000", " #ff0000 "], anchors: ["#ff0000", "#000000"] },
    { name: 5, colors: [] },
    "junk",
    { name: "x".repeat(99), colors: ["#880000", "#00FF00"] },
  ], { name: "  My   warm\t tones  ", edited: 1, concept_sig: "zz" });
  assert.deepEqual(normalize(raw), {
    source: "saved", origin: { kind: "mine", id: "0a1b2c3d" }, name: "My warm tones",
    ramps: [
      { name: "Reds", colors: ["#ff0000", "#880000"], anchors: ["#ff0000", "#000000"] },
      { name: "x".repeat(40), colors: ["#00ff00"], anchors: null },
    ],
    edited: false,
  });
  assert.equal(normalize(saved([{ colors: [...colours(256), "#000000"] }])).ramps[0].colors.length, 256);
  assert.equal(normalize(saved([{ colors: ["#000000"] }], { name: "" })).name, "Palette");
  assert.equal(normalize(saved([{ colors: ["#000000"] }], { edited: true })).edited, true);
});

test("test_concept_palettes_clamp_their_count", async (t) => {
  const inputs = [[null, 24], ["12", 24], [true, 24], [3, 8], [8, 8], [30, 30], [48, 48], [500, 48]];
  for (const [count, want] of inputs) {
    await t.test(JSON.stringify(count), () => {
      const raw = {
        source: "concept", colors: count, ramps: [{ colors: ["#123456"] }],
        concept_sig: 7, origin: { kind: "mine", id: "x" },
      };
      assert.deepEqual(normalize(raw), {
        source: "concept", colors: want, name: "From the concept",
        ramps: [{ name: "", colors: ["#123456"], anchors: null }], edited: false, concept_sig: "",
      });
    });
  }
});

test("test_normalize_is_idempotent", () => {
  const pal = normalize(saved([{ name: "a", colors: ["#ff0000", "#00ff00"], anchors: [null, "#000000"] }]));
  assert.deepEqual(pal.ramps[0].anchors, ["#ff0000", "#000000"]);
  assert.deepEqual(normalize(pal), pal);
});

test("test_rows_are_the_kernels_shapes", () => {
  const plain = rows(saved([{ name: "A", colors: ["#ff0000", "#800000"] }, { name: "B", colors: ["#00ff00"] }]));
  // The plugin returns JSON RGB triples across the kernel bridge.
  assert.deepEqual(plain, {
    colors: [[255, 0, 0], [128, 0, 0], [0, 255, 0]], anchors: null,
    ramps: [[0, 1], [2]], names: ["A", "B"],
  });
  const anchored = rows(saved([
    { colors: ["#ff0000", "#800000"], anchors: ["#ff0000", "#010203"] }, { colors: ["#00ff00"] },
  ]));
  assert.deepEqual(anchored.anchors, [[255, 0, 0], [1, 2, 3], [0, 255, 0]]);
  assert.deepEqual(rows({ source: "none" }), { colors: [], anchors: null, ramps: [], names: [] });
});

test("test_sig_follows_the_colors_only", () => {
  const a = saved([{ name: "A", colors: ["#ff0000", "#800000"] }]);
  const value = sig(a);
  assert.equal(value, sig(Object.fromEntries(Object.entries(a).reverse())));
  assert.equal(value, sig({ ...a, name: "Other", origin: { kind: "classic", id: "x" }, edited: true }));
  assert.equal(value, sig({ ...a, ramps: [{ name: "B", colors: ["#FF0000", "800000"] }] }));
  assert.notEqual(value, sig({ ...a, ramps: [{ colors: ["#800000", "#ff0000"] }] }));
  assert.notEqual(value, sig({ ...a, ramps: [{ colors: ["#ff0000"] }, { colors: ["#800000"] }] }));
  assert.notEqual(value, sig({ ...a, ramps: [{ colors: ["#ff0000", "#800000"], anchors: ["#000000", null] }] }));
  assert.equal(sig({ source: "none" }), "none");
  assert.equal(sig(null), "none");
  assert.equal(value.length, 16);
});

function conceptContext() {
  const image = { blob: "concept" };
  return {
    call: async (id) => {
      assert.equal(id, "concept.read");
      return { id: "c1", image, cutout: null, post_cfg: {}, raw_is_1x: true };
    },
    project: { data: () => ({}) },
    kernels: {
      image_info: () => ({ width: 1, height: 1, has_alpha: true }),
      image_decode_rgba_nd: () => ({ $nd: { shape: [1, 1, 4] }, data: new Uint8Array([9, 9, 9, 0]) }),
      image_probe: () => ({ width: 1, height: 1 }),
      image_pixel_grid: (args) => ({ blob: args.image }),
      palette_extract: () => ({ colors: [[255, 0, 0]] }),
      palette_ramps: () => ({ ramps: [{ name: "Red", colors: ["#ff0000"] }], authored: true }),
      hash_sha256: () => ({ sha256: "0".repeat(64) }),
    },
  };
}

test("test_3d_palette_from_the_concept_reads_the_concept_image", async () => {
  const pal = await resolveRef(conceptContext(), { source: "concept", colors: 8 });
  assert.deepEqual(pal.ramps.map(r => r.colors), [["#ff0000"]]);
});

test("saved and concept references keep explicit Subtle distinct from a missing fit", async () => {
  const palette = saved([{ colors: ["#ff0000"] }]);
  const library = { call: async () => ({ palette }) };
  for (const [host, ref] of [
    [conceptContext(), { source: "concept", colors: 8 }],
    [library, { source: "saved", origin: palette.origin }],
  ]) {
    const implicit = await resolveRef(host, ref);
    const subtle = await resolveRef(host, { ...ref, fit: "subtle" });
    assert.equal(implicit.fit, undefined);
    assert.equal(paletteFlowShift(implicit, "bold"), 8);
    assert.equal(subtle.fit, "subtle");
    assert.equal(paletteFlowShift(subtle, "bold"), null);
  }
});

test("test_palette_fit_normalization_and_flow_shift", () => {
  assert.equal(normalizeFit(undefined), "subtle");
  assert.equal(normalizeFit(undefined, "bold"), "bold");
  assert.equal(normalizeFit("unknown"), "subtle");
  assert.equal(normalizeFit("unknown", null), null);
  assert.equal(normalizeFit("Subtle", "bold"), "subtle");
  assert.equal(normalizeFit("Balanced"), "balanced");
  assert.equal(normalizeFit("BOLD"), "bold");

  const base = normalize(saved([{ colors: ["#1a1c2c", "#f4f4f4"] }]));
  assert.equal("fit" in base, false);
  assert.equal(paletteFlowShift(base), null);
  assert.equal(paletteFlowShift(base, "bold"), 8.0);

  const sub = normalize(saved([{ colors: ["#1a1c2c", "#f4f4f4"] }], { fit: "subtle" }));
  assert.equal(sub.fit, "subtle");
  assert.equal(paletteFlowShift(sub, "bold"), null);

  const bal = normalize(saved([{ colors: ["#1a1c2c", "#f4f4f4"] }], { fit: "balanced" }));
  assert.equal(bal.fit, "balanced");
  assert.equal(paletteFlowShift(bal), 5.5);
  assert.equal(paletteFlowShift(bal, "bold"), 5.5);

  const bold = normalize(saved([{ colors: ["#1a1c2c", "#f4f4f4"] }], { fit: "bold" }));
  assert.equal(bold.fit, "bold");
  assert.equal(paletteFlowShift(bold), 8.0);

  assert.equal(paletteFlowShift({ source: "none", fit: "bold" }, "bold"), null);
});
