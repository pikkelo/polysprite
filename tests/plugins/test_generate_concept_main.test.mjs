// Pure prompt behaviour of concept generation.
import assert from "node:assert/strict";
import test from "node:test";
import {
  DEFAULT_PROMPT, DEFAULT_PROMPT_SAMPLE, applyAutoPromptTags, composeIdentityPrompt,
  conceptFinalPrompt, ensureWhiteBgFallback, isInternalPixelLora, normTagStripped,
  joinNegatives, stripNegativeTags, tagPresent, withAutoNegatives,
} from "../../plugins/shared-2d/prompts.js";
import { DEFAULT_LORA } from "../../plugins/shared-2d/presets.js";
import { normalize, paletteTagFor } from "../../plugins/shared-2d/palette.js";

test("test_identity_order_and_conflict", () => {
  const ch = { gender_tag: "1boy", appearance_tags: "silver hair, red cape", character_name: "Knight" };
  const r = composeIdentityPrompt(DEFAULT_PROMPT, "character", ch, true);
  assert.ok(r.prompt.startsWith("1boy, silver hair, red cape, "));
  assert.deepEqual(r.added, ["1boy", "silver hair", "red cape"]);
  assert.equal(r.conflict, null);
  const r2 = composeIdentityPrompt("1girl, solo", "character", ch, true);
  assert.equal(r2.conflict, "1girl");
  assert.ok(r2.prompt.startsWith("1girl, silver hair, red cape, solo"));
  const r3 = composeIdentityPrompt("Stylish catgirl wearing streetwear, solo", "character",
    { gender_tag: "none", appearance_tags: "blue hat" }, true);
  assert.equal(r3.prompt, "blue hat, solo");
  assert.equal(r3.dropped, DEFAULT_PROMPT_SAMPLE);
  assert.equal(conceptFinalPrompt(" solo ", "character", {}, true), " solo ");
  assert.equal(conceptFinalPrompt("x", "character", { gender_tag: "1girl" }, false), "x");
});

test("test_auto_prompt_tags", () => {
  const loras = [[DEFAULT_LORA, 1.0]];
  assert.equal(applyAutoPromptTags("1girl, red dress", loras, false), "pixel art, 1girl, red dress");
  assert.equal(applyAutoPromptTags("1girl, (pixel art:-1)", loras, false), "pixel art, 1girl, (pixel art:-1)");
  assert.equal(applyAutoPromptTags("pixel art, 1girl", loras, false), "pixel art, 1girl");
  assert.equal(applyAutoPromptTags("blue background, cutout, 1girl", [], true),
    "simple background, flat background, no shadow, blue background, 1girl");
  assert.equal(applyAutoPromptTags("gray background, a\n\nswap tail", loras, true),
    "grey background, simple background, flat background, no shadow, pixel art, a\n\nswap tail");
  assert.equal(applyAutoPromptTags("x", [[DEFAULT_LORA, 0.0]], false), "x");
  assert.equal(isInternalPixelLora("loras/pixel_art.safetensors"), true);
  assert.equal(isInternalPixelLora("loras/pixelart_anima_200px.safetensors"), false);
  assert.equal(applyAutoPromptTags("1girl, fox", loras, true, null, { styleX: -2.0, styleY: 1.5 }),
    "grey background, simple background, flat background, no shadow, pixel art, (game asset look:2.00), (layered rendering:1.50), 1girl, fox");
  assert.equal(applyAutoPromptTags("pixel art, 1girl", loras, false, null, { styleX: 1.5, styleY: -1.0 }),
    "pixel art, (illustration look:1.50), (simplified rendering:1.00), 1girl");
});

test("LoRA trigger deduplication preserves the cloth-swap tail", () => {
  const loras = [["loras/gamecg.safetensors", 1.0]];
  const tags = ["gamecg_style", "game cg"];
  assert.equal(applyAutoPromptTags("1girl, (Game_CG:1.1)", loras, false, tags),
    "1girl, (Game_CG:1.1), gamecg_style");
  assert.equal(applyAutoPromptTags("1girl, red dress\n\nswap armor", loras, false, tags),
    "1girl, red dress, gamecg_style, game cg\n\nswap armor");
});

test("Prompt tags accept overrides without modifying the supplied tags or swap tail", () => {
  const loras = [["loras/pixel_art.safetensors", 1.0]];
  assert.equal(applyAutoPromptTags("1girl, frog", loras, true, null, { autoTags: "" }), "1girl, frog");
  assert.equal(applyAutoPromptTags("1girl, frog", loras, true, null, { autoTags: "custom bg, retro" }),
    "custom bg, retro, 1girl, frog");
  assert.equal(applyAutoPromptTags("t pose\n\nplate armor", [], true, null, { autoTags: "plain bg" }),
    "plain bg, t pose\n\nplate armor");
});

test("Palette tags follow the training thresholds and explicit overrides", () => {
  const none = { source: "none" };
  const palette = count => {
    const hex = value => (value % 256).toString(16).padStart(2, "0");
    const colors = Array.from({ length: count }, (_, i) => `#${hex(i * 37)}${hex(i * 73)}${hex(i * 113)}`);
    return normalize({ source: "saved", name: "test", origin: { kind: "mine", id: "0a1b2c3d" },
      ramps: [{ name: "r", colors }] });
  };
  assert.equal(paletteTagFor(none, "auto", { maxSide: 704 }), "rich palette");
  assert.equal(paletteTagFor(palette(16), "auto", { maxSide: 704 }), "limited palette");
  assert.equal(paletteTagFor(palette(32), "auto", { maxSide: 704 }), "rich palette");
  assert.equal(paletteTagFor(none, "limited palette"), "limited palette");
  assert.equal(paletteTagFor(palette(16), "rich palette"), "rich palette");
});

test("test_negatives_and_white_background", () => {
  assert.equal(withAutoNegatives("blurry", true), "blurry, drop shadow, cast shadow, sticker border, white outline");
  assert.equal(withAutoNegatives("Drop Shadow, cast shadow, sticker border, white outline", true),
    "Drop Shadow, cast shadow, sticker border, white outline");
  assert.equal(withAutoNegatives("", true), "drop shadow, cast shadow, sticker border, white outline");
  assert.equal(withAutoNegatives("blurry", false), "blurry", "no cutout, nothing added");
  assert.equal(withAutoNegatives("blurry", true, "gradient"), "blurry, gradient", "typed tags replace the automatic ones");
  assert.equal(withAutoNegatives("blurry", true, ""), "blurry", "cleared, nothing is added");
  assert.equal(joinNegatives("blurry, text", "Text, hat"), "blurry, text, hat");
  assert.equal(stripNegativeTags("red cape, (baseball_cap:1.2), hat", "cap"), "red cape, hat");
  assert.equal(ensureWhiteBgFallback("solo, (white_background:1.2)"), "solo, (white_background:1.2)");
  assert.equal(ensureWhiteBgFallback(" solo "), "solid white background, solo");
  assert.equal(ensureWhiteBgFallback(""), "solid white background");
});

test("test_tag_present_whole_words", () => {
  assert.equal(tagPresent("élan", "xélan blue"), false);
  assert.equal(tagPresent("élan", "xélan, élan"), true);
  assert.equal(tagPresent("red cape", "a Red_Cape, b"), true);
  assert.equal(tagPresent("red cap", "red cape"), false);
  assert.equal(normTagStripped("(Silver_Hair:1.2)"), "silver hair");
  assert.equal(normTagStripped("(a:b)"), "a:b");
  assert.equal(normTagStripped("x:1_0"), "x:1 0");
});
