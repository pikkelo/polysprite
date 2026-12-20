import assert from "node:assert/strict";
import test from "node:test";
import { validateBakeCfg } from "../../plugins/shared-2d/presets.js";

globalThis.ActionError = class ActionError extends Error {
  constructor(message, fields) {
    super(message);
    Object.assign(this, fields);
  }
};

test("test_validate_bake_cfg_accepts_known_keys_and_rejects_typos", () => {
  assert.deepEqual(validateBakeCfg(null), {});
  const cfg = { symfill: true, paint_lowpoly: false, paint_source: "concept" };
  assert.deepEqual(validateBakeCfg(cfg), cfg);
  assert.throws(() => validateBakeCfg({ symfil: true, tex_size: 256 }), (error) => {
    assert.match(error.message, /symfil\b/);
    assert.match(error.message, /symfill\b/);
    assert.match(error.message, /tex_cfg/);
    return error.code === "bad_request";
  });
  assert.throws(() => validateBakeCfg("not-a-dict"), { code: "bad_request" });
});
