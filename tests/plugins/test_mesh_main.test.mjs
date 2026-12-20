import assert from "node:assert/strict";
import test from "node:test";
import { lpOptions } from "../../plugins/lowpoly/lib/mesh.js";

test("flat panels override the configured layout and keep the planar weight", () => {
  const data = { bake_cfg: {} };
  const ctx = {
    project: { data: () => data, info: () => ({ kind: "character" }) },
    me: { settings: () => ({ uv_layout_character: "axis", decimate_planar_character: 0.002 }) },
  };
  assert.deepEqual(lpOptions(ctx), { layout: "axis", planar: 0.002 });
  data.bake_cfg = { flat_panels: true };
  assert.deepEqual(lpOptions(ctx), { layout: "panels", planar: 0.002 });
});
