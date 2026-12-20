import assert from "node:assert/strict";
import test from "node:test";
import { slugify } from "../../plugins/shared-2d/images_2d.js";
import { itemCfg } from "../../plugins/concept/lib/item_cfg.js";
import { defaultPortraitPostCfg } from "../../plugins/shared-2d/presets.js";

test("test_slugify_matches_rust", () => {
  assert.equal(slugify("  Big Grin!! ", "x", 40), "big_grin");
  assert.equal(slugify("Über-cool", "x", 40), "ber_cool");
  assert.equal(slugify("!!!", "expr", 40), "expr");
  assert.equal(slugify("a".repeat(39) + " bc", "x", 40), "a".repeat(39));
  assert.equal(slugify("custom_Smile", "custom_expr", 48), "custom_smile");
});

test("test_a_portrait_keeps_only_its_own_settings", () => {
  const defaults = defaultPortraitPostCfg();
  const settings = itemCfg("portrait", { ...defaults, target_px: 96 }, {
    outline: "outer", remove_bg: true, synced_to_concept: true, extra_colors: 8, grid_mode: "fixed",
  });
  assert.deepEqual(settings, { ...defaults, target_px: 96, grid_mode: "fixed", outline: "outer" });
  assert.deepEqual(new Set(Object.keys(settings)), new Set(Object.keys(defaults)));
  for (const key of ["remove_bg", "extra_colors", "synced_to_concept"]) assert.equal(Object.hasOwn(settings, key), false);
});
