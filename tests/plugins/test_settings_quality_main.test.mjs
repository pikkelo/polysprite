import assert from "node:assert/strict";
import test from "node:test";
import { QUALITY_PRESETS as generation } from "../../plugins/shared-2d/presets.js";
import { QUALITY_PRESETS as meshAndTexture } from "../../plugins/lowpoly/lib/common.js";

// CONTRACTS §2 places each preset in its owning domain module. Values: the quality presets.
test("test_quality_presets_match_main_by_owning_domain", () => {
  const expected = {
    standard: {
      concept: { steps: 8, remove_bg: true },
      tpose: { megapixels: 0.5, steps: 8, rgba_alpha: true },
      mesh: { octree: 256, octree_fine: 384, steps: 5 },
      texture: { paint_steps: 8, mv_steps: 5, mv_scheduler: "beta", mv_bg_ring: 1,
        mv_cfg: 1.0, mv_cfg_steps: 0, mv_tone_match: false },
    },
    fast: {
      concept: { steps: 4, remove_bg: false },
      tpose: { megapixels: 0.5, steps: 4, rgba_alpha: false },
      mesh: { octree: 192, octree_fine: 256, steps: 3 },
      texture: { paint_steps: 4, mv_steps: 4, mv_scheduler: "flow", mv_bg_ring: 1,
        mv_cfg: 1.0, mv_cfg_steps: 0, mv_tone_match: false },
    },
  };
  for (const [name, preset] of Object.entries(expected)) {
    assert.deepEqual({ ...generation[name], ...meshAndTexture[name] }, preset);
  }
});
