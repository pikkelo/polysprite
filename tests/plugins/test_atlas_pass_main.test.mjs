import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";
import { sig as backendPaletteSig } from "../../plugins/shared-2d/palette.js";

test("a new palette clears the previous material targets and preserves their levels", () => {
  const editor = new URL("../../plugins/lowpoly/ui/editor/texture_shading.js", import.meta.url);
  const ctx = vm.createContext({ window: { addEventListener() {} } });
  vm.runInContext(readFileSync(editor, "utf8"), ctx);
  const cfg = { palette_swap: { source: "none" }, shading: {
    ramps: [{ key: { h: 40, c: 10, l: 50 }, levels: 16, target: { id: "p2", key: null } }],
  } };
  const pal = { source: "saved", origin: { kind: "classic", id: "pico-8-1x" } };
  ctx.cfg = cfg;
  vm.runInContext("tsh.applied = cfg", ctx);
  let pending;
  ctx.tshSet = (next) => { pending = next; };
  vm.runInContext("tshSwapScope()", ctx).onPick(pal);
  assert.deepEqual(pending.palette_swap, pal);
  assert.equal(pending.shading.ramps.length, 1);
  assert.equal(pending.shading.ramps[0].target, null);
  assert.equal(pending.shading.ramps[0].levels, cfg.shading.ramps[0].levels);
  assert.equal(cfg.shading.ramps[0].target.id, "p2");
});

test("tshPaletteSig matches backend palette.sig and tshNeedsDiffusionSwap gates diffusion Apply cleanly", () => {
  const editor = new URL("../../plugins/lowpoly/ui/editor/texture_shading.js", import.meta.url);
  const outfit = { id: "default", has_mv_layouts: true, swap_palette_sig: null };
  const ctx = vm.createContext({
    window: { addEventListener() {} },
    TextEncoder,
    ppalIsLimited: (p) => !!p && p.source !== "none",
    uiState: { paintBackends: [{ id: "anima_mvpaint", installed: true }] },
    getActiveOutfitObj: () => outfit,
  });
  vm.runInContext(readFileSync(editor, "utf8"), ctx);

  const pal = {
    source: "saved",
    origin: { kind: "classic", id: "pico-8-1x" },
    name: "Pico 8",
    ramps: [
      { name: "Dark", colors: ["#000000", "#1D2B53"], anchors: null },
      { name: "Warm", colors: ["#FF004D", "#FFEC27"], anchors: ["#AA0033", "#FFEC27"] },
    ],
  };
  const expectedSig = backendPaletteSig(pal);
  ctx.pal = pal;
  assert.equal(vm.runInContext("tshPaletteSig(pal)", ctx), expectedSig);
  assert.equal(vm.runInContext("tshPaletteSig({ source: 'none' })", ctx), "none");

  // Pending limited palette with layouts + MV-Paint installed -> needs diffusion swap
  vm.runInContext("tsh.value = { palette_swap: pal }", ctx);
  assert.equal(vm.runInContext("tshNeedsDiffusionSwap()", ctx), true);

  // Already diffusion-swapped to the same palette (e.g. only Dither/Shading edited) -> fast CPU path
  outfit.swap_palette_sig = expectedSig;
  assert.equal(vm.runInContext("tshNeedsDiffusionSwap()", ctx), false);

  // Reverting to None -> fast CPU path
  outfit.swap_palette_sig = null;
  vm.runInContext("tsh.value = { palette_swap: { source: 'none' } }", ctx);
  assert.equal(vm.runInContext("tshNeedsDiffusionSwap()", ctx), false);

  // Missing cached MV layouts -> fast CPU path
  vm.runInContext("tsh.value = { palette_swap: pal }", ctx);
  outfit.has_mv_layouts = false;
  assert.equal(vm.runInContext("tshNeedsDiffusionSwap()", ctx), false);

  // MV-Paint not installed -> fast CPU path
  outfit.has_mv_layouts = true;
  ctx.uiState.paintBackends = [{ id: "anima_mvpaint", installed: false }];
  assert.equal(vm.runInContext("tshNeedsDiffusionSwap()", ctx), false);
});
