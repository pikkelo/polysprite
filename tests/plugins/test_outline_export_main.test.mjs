import test from "node:test";
import assert from "node:assert/strict";
import { defaultTexCfg, normalizeTexCfg } from "../../plugins/shared-2d/presets.js";

globalThis.ActionError = class extends Error {};

test("test_tex_cfg_outline_validation", () => {
  const defaults = defaultTexCfg();
  assert.equal(defaults.outline, "none");
  assert.equal(defaults.outline_width, 0.005);
  assert.equal(defaults.outline_color, "#141013");

  const settings = normalizeTexCfg({ outline: "darker", outline_width: 0.013, outline_color: "#FF00AA" }, { strict: true });
  assert.equal(settings.outline, "darker");
  assert.equal(settings.outline_width, 0.013);
  assert.equal(settings.outline_color, "#ff00aa");

  assert.throws(() => normalizeTexCfg({ outline: "neon" }, { strict: true }), /outline must be/);
  assert.throws(() => normalizeTexCfg({ outline_width: 0.5 }, { strict: true }), /outline_width must be/);
  assert.throws(() => normalizeTexCfg({ outline_color: "red" }, { strict: true }), /outline_color must be/);
});
