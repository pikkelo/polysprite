import assert from "node:assert/strict";
import test from "node:test";
import { itemCfg } from "../../plugins/concept/lib/item_cfg.js";
import { defaultScenePostCfg } from "../../plugins/shared-2d/presets.js";

test("test_a_scene_keeps_only_its_own_settings", () => {
  const defaults = defaultScenePostCfg();
  const settings = itemCfg("scene", defaults, { outline: "inner", remove_bg: true, palette_mode: "auto", dither: "bayer-4" });
  assert.deepEqual(settings, { ...defaults, dither: "bayer-4" });
  assert.deepEqual(new Set(Object.keys(settings)), new Set([
    "enabled", "grid_mode", "target_px", "dither", "dither_amount", "dither_band", "extra_colors",
  ]));
});

test("test_extra_colors_are_none_8_or_16", () => {
  for (const [extra, expected] of [[8, 8], [16, 16], [0, 0], [5, 0], [true, 0], ["8", 0]]) {
    assert.equal(itemCfg("scene", { extra_colors: extra }).extra_colors, expected);
  }
});

test("test_later_settings_win_and_bad_values_keep_the_earlier", () => {
  const defaults = defaultScenePostCfg();
  const tab = { ...defaults, target_px: 96, dither: "bayer-2" };
  const settings = itemCfg("scene", tab, { target_px: 64, dither: null, dither_amount: 1, enabled: 0 });
  assert.deepEqual([settings.target_px, settings.dither, settings.dither_amount, settings.enabled], [64, "bayer-2", 1, true]);
  assert.equal(tab.target_px, 96);
  assert.deepEqual(itemCfg("scene", null, "x"), defaults);
});
