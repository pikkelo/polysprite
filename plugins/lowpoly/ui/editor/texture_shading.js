/* ==== TEXTURE & TUNE (texture_shading.js) ====
   3D Card 3 (Texture): per-outfit Paint Palette (`tsh.genPal`), inheriting Main Concept while unpainted
   and keeping the outfit's `paint_palette` once painted.
   3D Card 4 (Tune): Refine controls (Strength, Views, More) + atlas Size, Palette swap (`tex_cfg.palette_swap`),
   and when Palette swap is active: Dither + Shading (material ramps, tones, Brightness, Contrast).
   Edits to tex_cfg (`tsh.value`) preview live via `POST /texture/preview` and wait in the 3D edit bar
   until Apply (`edits.apply`). */

const TSH_SIZES = [64, 128, 256, 512, 1024, 2048];
const TSH_OUTLINES = [["none", "None"], ["darker", "Darker"], ["black", "Black"], ["color", "Color"]];
const TSH_OUTLINE_WIDTHS = [["0.005", "Thin"], ["0.008", "Med"], ["0.013", "Thick"]];
const TSH_KEY_MATCH = 1.25;
const TSH_STEP = 4;

const tsh = {
  key: null, // `${project}|${outfit}`
  applied: null, // outfit's tex_cfg
  appliedPaintPal: { source: "none" }, // outfit's saved paint_palette
  genPal: { source: "none" }, // Card 3 Texture Palette for next paint
  genPalTouched: false, // user explicitly changed Card 3 palette on this outfit
  value: null, // pending tex_cfg (null: nothing pending)
  hoverPal: null, // hovered Palette swap in .ppal panel
  drag: null, // slider being dragged: { k, v }
  undo: [],
  redo: [],
  info: null,
  sig: "",
  atlas: null,
  labels: null,
  canvas: null,
  sel: null,
  hover: null,
  timer: 0,
  inflight: false,
  diffPreview: null, // { key, sig, info, atlas, labels }
  cmp: { on: false, split: 0.5, els: null },
};

/* ------------------------------------------------------------------ settings */

const tshClone = (v) => JSON.parse(JSON.stringify(v));

function tshCanon(v) {
  if (Array.isArray(v)) return "[" + v.map(tshCanon).join(",") + "]";
  if (v && typeof v === "object") {
    return "{" + Object.keys(v).sort().filter((k) => v[k] !== undefined).map((k) => JSON.stringify(k) + ":" + tshCanon(v[k])).join(",") + "}";
  }
  if (typeof v === "number") return String(Math.round(v * 1000) / 1000);
  return JSON.stringify(v === undefined ? null : v);
}

function tshDefault() {
  return {
    tex_size: 512,
    dither: "none",
    dither_amount: 0.1,
    palette_swap: { source: "none" },
    shading: { ramps: [], global: { brightness: 0, contrast: 0 } },
    outline: "none",
    outline_width: 0.005,
    outline_color: "#141013",
  };
}

function tshNormalizeLocal(raw) {
  const d = tshDefault();
  if (!raw || typeof raw !== "object") return d;
  return {
    tex_size: raw.tex_size || d.tex_size,
    dither: raw.dither || d.dither,
    dither_amount: raw.dither_amount ?? d.dither_amount,
    palette_swap: raw.palette_swap && raw.palette_swap.source ? raw.palette_swap : { source: "none" },
    shading: {
      ramps: Array.isArray(raw.shading && raw.shading.ramps) ? raw.shading.ramps : [],
      global: {
        brightness: Number(raw.shading && raw.shading.global && raw.shading.global.brightness) || 0,
        contrast: Number(raw.shading && raw.shading.global && raw.shading.global.contrast) || 0,
      },
    },
    outline: raw.outline || d.outline,
    outline_width: Number(raw.outline_width) || d.outline_width,
    outline_color: (typeof raw.outline_color === "string" && /^#[0-9a-f]{6}$/i.test(raw.outline_color.trim()))
      ? raw.outline_color.trim().toLowerCase()
      : d.outline_color,
  };
}

function tshSyncOutline() {
  if (typeof LiteViewer === "undefined" || typeof LiteViewer.setOutline !== "function") return;
  if (uiState.activeMode !== "3d") return;
  const cfg = tshShownCfg();
  LiteViewer.setOutline({
    outline: cfg.outline || "none",
    outline_width: cfg.outline_width || 0.005,
    outline_color: cfg.outline_color || "#141013",
  });
}

const tshCfg = () => tsh.value || tsh.applied || tshDefault();

function tshShownCfg() {
  const c = tshCfg();
  if (!tsh.drag) return c;
  const out = tshClone(c);
  out.shading.global[tsh.drag.k] = tsh.drag.v;
  return out;
}

function tshKeyDistance(a, b) {
  if (!a || !b || !!a.neutral !== !!b.neutral) return Infinity;
  const dl = Math.abs((Number(a.l) || 0) - (Number(b.l) || 0)) / 40;
  if (a.neutral) return dl;
  const d = Math.abs((Number(a.h) || 0) - (Number(b.h) || 0)) % 360;
  const dh = Math.min(d, 360 - d) / 30;
  const dc = (Math.abs(Math.log(((Number(a.c) || 0) + 3) / ((Number(b.c) || 0) + 3))) / Math.log(2)) * 0.5;
  return dh + dc + dl;
}

function tshEntryOf(key, ramps) {
  let best = null;
  let bd = TSH_KEY_MATCH;
  (ramps || []).forEach((r) => {
    const d = tshKeyDistance(key, r.key);
    if (d <= bd) {
      bd = d;
      best = r;
    }
  });
  return best;
}

// The active Palette swap (hovered in panel, else current tex_cfg.palette_swap).
function tshSwapPal() {
  if (tsh.hoverPal && tsh.hoverPal.source) return tsh.hoverPal;
  const c = tshShownCfg();
  return (c && c.palette_swap && c.palette_swap.source) ? c.palette_swap : { source: "none" };
}

// Whether Palette swap is active (gates Dither + Shading & Materials in Card 4).
function tshLimited() {
  return typeof ppalIsLimited === "function" && ppalIsLimited(tshSwapPal());
}

// Effective palette of the active outfit (Palette swap if limited, else outfit's paint_palette).
// Used by the 3D Touch-up Paint brush swatches.
function tshEffectivePalette() {
  const swap = tshSwapPal();
  if (typeof ppalIsLimited === "function" && ppalIsLimited(swap)) return swap;
  if (typeof ppalIsLimited === "function" && ppalIsLimited(tsh.appliedPaintPal)) return tsh.appliedPaintPal;
  return { source: "none" };
}

function tshGenPalettePayload() {
  return tsh.genPal && tsh.genPal.source ? tsh.genPal : { source: "none" };
}

function tshRefinePalettePayload() {
  const c = tshShownCfg();
  const swap = c && c.palette_swap && c.palette_swap.source ? c.palette_swap : { source: "none" };
  return typeof ppalIsLimited === "function" && ppalIsLimited(swap) ? swap : null;
}

function tshMoved(pal) {
  const a = (tsh.applied && tsh.applied.palette_swap) || { source: "none" };
  return !!pal && (pal.source !== a.source || (pal.source === "saved" && ppalKey(pal) !== ppalKey(a)));
}

function tshDrawCfg(pal) {
  const cfg = tshClone(tshShownCfg());
  if (!tshMoved(pal)) return cfg;
  const old = (tsh.applied || tshDefault()).shading.ramps;
  cfg.shading.ramps.forEach((r) => {
    if (!r.target) return;
    const a = tshEntryOf(r.key, old);
    if (a && tshCanon(a.target) === tshCanon(r.target)) r.target = null;
  });
  return cfg;
}

/* ------------------------------------------------------------------ scopes for .ppal panel */

function tshGenPaletteScope() {
  return {
    id: "tex-gen",
    title: "Texture Palette",
    emptyLabel: "No limit",
    allowRamps: true,
    get: () => tsh.genPal,
    applied: () => tsh.appliedPaintPal,
    isPending: () => tshBaked() && typeof ppalSig === "function" && ppalSig(tsh.genPal) !== ppalSig(tsh.appliedPaintPal),
    onPick: (pal) => {
      const next = pal && pal.source ? pal : { source: "none" };
      tsh.genPal = next;
      tsh.genPalTouched = true;
      tshRenderPaletteButtons();
      tshSyncRepaintHighlight();
    },
    onEdit: (pal) => {
      tsh.genPal = pal && pal.source ? pal : { source: "none" };
      tsh.genPalTouched = true;
      tshRenderPaletteButtons();
      tshSyncRepaintHighlight();
    },
  };
}

function tshSwapScope() {
  return {
    id: "tex-swap",
    title: "Palette Swap",
    emptyLabel: "None",
    allowRamps: true,
    get: () => {
      const c = tshShownCfg();
      return (c && c.palette_swap && c.palette_swap.source) ? c.palette_swap : { source: "none" };
    },
    applied: () => (tsh.applied && tsh.applied.palette_swap) || { source: "none" },
    isPending: () => {
      const a = (tsh.applied && tsh.applied.palette_swap) || { source: "none" };
      const cur = (tshShownCfg().palette_swap) || { source: "none" };
      return typeof ppalSig === "function" && ppalSig(cur) !== ppalSig(a);
    },
    onPick: (pal, what) => {
      const next = pal && pal.source ? pal : { source: "none" };
      tsh.hoverPal = null;
      tshEdit(what || "Palette swap", (c) => {
        const old = c.palette_swap || { source: "none" };
        c.palette_swap = next;
        if (old.source !== next.source || ppalKey(old) !== ppalKey(next)) {
          c.shading.ramps.forEach((r) => { r.target = null; });
        }
      });
    },
    onEdit: (pal, what) => {
      const next = pal && pal.source ? pal : { source: "none" };
      tshEdit(what || "Palette swap", (c) => {
        c.palette_swap = next;
      });
    },
    onHover: (pal) => {
      tsh.hoverPal = pal;
      tshRender();
      if (typeof syncBrushPixelArtFromAtlas === "function") syncBrushPixelArtFromAtlas();
      tshQueue(pal ? 0 : 60);
    },
  };
}

function tshSyncRepaintHighlight() {
  const btn = $("btn-paint-bake");
  if (!btn) return;
  const changed = tshBaked() && typeof ppalSig === "function" && ppalSig(tsh.genPal) !== ppalSig(tsh.appliedPaintPal);
  if (changed) {
    btn.classList.add("primary");
    btn.textContent = "Repaint";
  } else if (tshBaked()) {
    btn.classList.remove("primary");
    btn.textContent = "Repaint";
  } else {
    btn.textContent = "Generate";
  }
}

const TSH_BLAKE2_IV = [
  0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n, 0x9b05688c2b3e6c1fn, 0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n,
];
const TSH_BLAKE2_ORDER = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
  [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
  [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
  [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
  [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
  [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
  [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
  [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
  [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
  [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];
const TSH_BLAKE2_MASK = 0xffffffffffffffffn;

function tshBlake2b8(bytes) {
  const ror = (x, k) => (x >> k) | ((x << (64n - k)) & TSH_BLAKE2_MASK);
  const state = TSH_BLAKE2_IV.slice();
  state[0] ^= 0x01010008n;
  for (let start = 0; start < Math.max(bytes.length, 1); start += 128) {
    const end = Math.min(start + 128, bytes.length);
    const block = new Uint8Array(128);
    block.set(bytes.subarray(start, end));
    const view = new DataView(block.buffer);
    const words = Array.from({ length: 16 }, (_, i) => view.getBigUint64(i * 8, true));
    const v = [...state, ...TSH_BLAKE2_IV];
    v[12] ^= BigInt(end);
    if (end === bytes.length) v[14] ^= TSH_BLAKE2_MASK;
    const mix = (a, b, c, d, x, y) => {
      v[a] = (v[a] + v[b] + x) & TSH_BLAKE2_MASK;
      v[d] = ror(v[d] ^ v[a], 32n);
      v[c] = (v[c] + v[d]) & TSH_BLAKE2_MASK;
      v[b] = ror(v[b] ^ v[c], 24n);
      v[a] = (v[a] + v[b] + y) & TSH_BLAKE2_MASK;
      v[d] = ror(v[d] ^ v[a], 16n);
      v[c] = (v[c] + v[d]) & TSH_BLAKE2_MASK;
      v[b] = ror(v[b] ^ v[c], 63n);
    };
    for (let round = 0; round < 12; round++) {
      const m = TSH_BLAKE2_ORDER[round % 10].map((i) => words[i]);
      for (let j = 0; j < 4; j++) mix(j, j + 4, j + 8, j + 12, m[j * 2], m[j * 2 + 1]);
      for (let j = 0; j < 4; j++) mix(j, (j + 1) % 4 + 4, (j + 2) % 4 + 8, (j + 3) % 4 + 12, m[8 + j * 2], m[9 + j * 2]);
    }
    for (let i = 0; i < 8; i++) state[i] ^= v[i] ^ v[i + 8];
  }
  return state[0].toString(16).padStart(16, "0").match(/../g).reverse().join("");
}

function tshNormHex(v) {
  const s = typeof v === "string" ? v.trim().replace(/^#+/, "") : "";
  return /^[a-f0-9]{6}$/i.test(s) ? `#${s.toLowerCase()}` : null;
}

// Matches backend palette.sig(pal) so the UI knows whether a pending swap differs from swap_palette_sig.
function tshPaletteSig(pal) {
  if (!pal || !pal.source || pal.source === "none") return "none";
  if (!Array.isArray(pal.ramps) || !pal.ramps.length) return null;
  const seen = new Set();
  const rows = [];
  for (const r of pal.ramps) {
    if (!r || typeof r !== "object" || !Array.isArray(r.colors)) continue;
    const colors = [];
    const anchors = [];
    r.colors.forEach((c, i) => {
      const hex = tshNormHex(c);
      if (!hex || seen.has(hex)) return;
      const a = Array.isArray(r.anchors) && r.anchors[i] != null ? (tshNormHex(r.anchors[i]) || hex) : hex;
      seen.add(hex);
      colors.push(hex);
      anchors.push(a);
    });
    if (colors.length) {
      rows.push([colors, anchors.some((a, i) => a !== colors[i]) ? anchors : null]);
    }
  }
  if (!rows.length) return null;
  return tshBlake2b8(new TextEncoder().encode(JSON.stringify(rows)));
}

function tshMvPaintInstalled() {
  const backends = typeof uiState !== "undefined" && Array.isArray(uiState.paintBackends) ? uiState.paintBackends : [];
  const mv = backends.find((b) => b && b.id === "anima_mvpaint");
  return !!(mv && mv.installed);
}

function tshNeedsDiffusionSwap() {
  if (!tsh.value) return false;
  const swap = tsh.value.palette_swap;
  if (!(typeof ppalIsLimited === "function" && ppalIsLimited(swap))) return false;
  const o = typeof getActiveOutfitObj === "function" ? getActiveOutfitObj() : null;
  if (!o || !o.has_mv_layouts) return false;
  if (!tshMvPaintInstalled()) return false;
  const swapSig = tshPaletteSig(swap);
  if (swapSig && o.swap_palette_sig && swapSig === o.swap_palette_sig) return false;
  return true;
}

function tshDiffPreviewMatches() {
  if (!tsh.diffPreview || tsh.diffPreview.key !== tsh.key) return false;
  const swap = tsh.value && tsh.value.palette_swap;
  if (!(typeof ppalIsLimited === "function" && ppalIsLimited(swap))) return false;
  const sig = tshPaletteSig(swap);
  return Boolean(sig && tsh.diffPreview.sig === sig);
}

function tshSyncDiffPreview() {
  if (!tsh.diffPreview) return;
  if (!tshDiffPreviewMatches()) tsh.diffPreview = null;
}

function tshRenderPaletteButtons() {
  if (typeof ppalRenderBtn !== "function") return;
  const openId = typeof ppalScopeId === "function" ? ppalScopeId() : null;
  const genPending = tshBaked() && typeof ppalSig === "function" && ppalSig(tsh.genPal) !== ppalSig(tsh.appliedPaintPal);
  ppalRenderBtn($("tex-gen-palette-btn"), tsh.genPal, {
    emptyLabel: "No limit",
    active: openId === "tex-gen",
    pending: genPending,
    labelPrefix: "Texture palette",
  });
  const cfg = tshShownCfg();
  const swap = (cfg && cfg.palette_swap) || { source: "none" };
  const appliedSwap = (tsh.applied && tsh.applied.palette_swap) || { source: "none" };
  const swapPending = typeof ppalSig === "function" && ppalSig(swap) !== ppalSig(appliedSwap);
  const diffSwapPending = tshNeedsDiffusionSwap();
  const previewed = diffSwapPending && tshDiffPreviewMatches();
  const swapName = typeof ppalName === "function" ? ppalName(swap, "None") : (swap.name || "None");
  ppalRenderBtn($("tsh-palette-btn"), swap, {
    emptyLabel: "None",
    active: openId === "tex-swap",
    pending: swapPending,
    labelPrefix: "Palette swap",
    title: diffSwapPending
      ? (previewed
        ? `Palette swap: ${swapName} · Diffusion preview ready; Apply commits immediately`
        : `Palette swap: ${swapName} · Apply runs diffusion palette swap`)
      : undefined,
  });
  const prevRow = $("tsh-swap-preview-row");
  const prevBtn = $("tsh-swap-preview");
  if (prevBtn) {
    if (prevRow) prevRow.hidden = !diffSwapPending;
    prevBtn.hidden = !diffSwapPending;
    prevBtn.disabled = !diffSwapPending || !!uiState.busy || previewed;
    prevBtn.textContent = previewed ? "Previewed" : "Preview";
    prevBtn.classList.toggle("active", previewed);
    prevBtn.title = previewed
      ? "6-view diffusion palette swap previewed — click Apply to commit immediately"
      : "Preview the 6-view diffusion palette swap before applying";
  }
}

/* ------------------------------------------------------------------ pending, undo, apply */

function tshPush(what, parts) {
  tsh.undo.push({ what, parts });
  tsh.redo = [];
  uiState.lastEditSource = "shading";
}

function tshSet(next, what) {
  if (next && tshCanon(next) === tshCanon(tsh.applied || tshDefault())) next = null;
  if (tshCanon(next) === tshCanon(tsh.value)) return;
  tshPush(what, [{ kind: "cfg", before: tsh.value, after: next }]);
  tsh.value = next;
  tshSyncDiffPreview();
  tshRefresh();
  tshQueue();
}

function tshEdit(what, fn) {
  const next = tshClone(tshCfg());
  fn(next);
  tshSet(next, what);
}

const tshPending = () => !!tsh.value;
const tshCount = () => (tsh.value ? 1 : 0);
const tshCanUndo = () => tsh.undo.length > 0;
const tshCanRedo = () => tsh.redo.length > 0;

function tshStep(redo) {
  const st = (redo ? tsh.redo : tsh.undo).pop();
  if (!st) return false;
  (redo ? tsh.undo : tsh.redo).push(st);
  st.parts.forEach((p) => {
    tsh.value = redo ? p.after : p.before;
  });
  uiState.lastEditSource = "shading";
  tshSyncDiffPreview();
  tshRefresh();
  tshQueue(0);
  return true;
}
const tshUndo = () => tshStep(false);
const tshRedo = () => tshStep(true);

function tshDiscard() {
  if (!tsh.value) return false;
  tshPush("Discard", [{ kind: "cfg", before: tsh.value, after: null }]);
  tsh.value = null;
  tsh.diffPreview = null;
  tshRefresh();
  tshQueue(0);
  return true;
}

function tshDrop() {
  tsh.value = null;
  tsh.diffPreview = null;
  tsh.undo = [];
  tsh.redo = [];
  tshRefresh();
}

function tshPayload() {
  return { tex_cfg: tsh.value ? tshDrawCfg(tsh.value.palette_swap) : null };
}

function tshCommitted() {
  tsh.value = null;
  tsh.diffPreview = null;
  tsh.undo = [];
  tsh.redo = [];
}

function tshDefaultGenPalette(st, o) {
  const cid = o && o.source_concept_id;
  if (cid && Array.isArray(st.concepts)) {
    const row = st.concepts.find((c) => c && c.id === cid);
    if (row) {
      const swap = row.post_cfg && row.post_cfg.palette_swap;
      if (swap && swap.source && swap.source !== "none") return swap;
      const gen = row.meta && (row.meta.palette || row.meta.gen_palette);
      if (gen && gen.source && gen.source !== "none") return gen;
      return { source: "none" };
    }
  }
  return ppalMainConceptPalette();
}

// Effective palette of the project's Main Concept (swap if active, else generation palette).
function ppalMainConceptPalette() {
  const list = uiState.concepts || [];
  const main = (uiState.mainConceptId && list.find((c) => c.id === uiState.mainConceptId)) || list[list.length - 1] || null;
  if (!main) return { source: "none" };
  const swap = main.post_cfg && main.post_cfg.palette_swap;
  if (ppalIsLimited(swap)) return swap;
  const gen = main.meta && main.meta.palette;
  if (ppalIsLimited(gen)) return gen;
  return { source: "none" };
}

function tshNoteSnapshot(st) {
  const list = Array.isArray(st.variants) ? st.variants : Array.isArray(st.outfits) ? st.outfits : null;
  if (!list) return;
  const oid = st.active_variant || st.active_outfit || uiState.activeOutfit || "default";
  const o = list.find((x) => x.id === oid) || null;
  const proj = st.project && typeof st.project === "object" ? st.project.path : st.project;
  const key = `${proj || ""}|${oid}`;
  const applied = tshNormalizeLocal(o && o.tex_cfg);
  const paintPal = (o && o.paint_palette && o.paint_palette.source) ? o.paint_palette : { source: "none" };
  const outfitPainted = !!(o && (o.has_final_mesh || o.has_baked_mesh || o.has_raw_bake || (o.painted && o.painted.length)));
  if (key !== tsh.key) {
    Object.assign(tsh, {
      key,
      value: null,
      hoverPal: null,
      drag: null,
      undo: [],
      redo: [],
      info: null,
      sig: "",
      atlas: null,
      labels: null,
      diffPreview: null,
      sel: null,
      hover: null,
      genPalTouched: false,
    });
    tsh.applied = applied;
    tsh.appliedPaintPal = paintPal;
    tsh.genPal = outfitPainted ? paintPal : tshDefaultGenPalette(st, o);
  } else {
    const prevPainted = !!(tsh.appliedPaintPal && tsh.appliedPaintPal.source !== "none");
    tsh.applied = applied;
    tsh.appliedPaintPal = paintPal;
    if (tsh.value && tshCanon(tsh.value) === tshCanon(applied)) tsh.value = null;
    tshSyncDiffPreview();
    if (!outfitPainted && !tsh.genPalTouched) {
      tsh.genPal = tshDefaultGenPalette(st, o);
    } else if (outfitPainted && !tsh.genPalTouched && !prevPainted) {
      tsh.genPal = paintPal;
    }
  }
  tshRender();
  tshSyncRepaintHighlight();
  tshQueue(0);
}

/* ------------------------------------------------------------------ the card's edits */

function tshEntry(cfg, m) {
  let e = tshEntryOf(m.key, cfg.shading.ramps);
  if (!e) {
    e = { key: { ...m.key }, levels: null, target: null };
    cfg.shading.ramps.push(e);
  }
  return e;
}

function tshSetTarget(m, id) {
  tshEdit(`${m.name}: ${tshChoiceName(id)}`, (c) => {
    const e = tshEntry(c, m);
    e.target = { id, key: null };
  });
}

function tshMaxTones(m) {
  return Math.max(1, Number(m.max_levels) || 1);
}

function tshStepTones(m, d) {
  const n = Math.max(1, Math.min(tshMaxTones(m), (Number(m.levels) || 1) + d));
  if (n === Number(m.levels)) return;
  tshEdit(`${m.name}: ${n} tone${n === 1 ? "" : "s"}`, (c) => {
    tshEntry(c, m).levels = n;
  });
}

function tshChoiceName(id) {
  const ch = ((tsh.info && tsh.info.choices) || []).find((x) => x.id === id);
  return (ch && ch.name) || "Ramp";
}

/* ------------------------------------------------------------------ the preview */

const tshOutfit = () => uiState.activeOutfit || "default";
const tshBaked = () => outfitFacts().hasRawBake;

function tshAtlasDiff(a, b) {
  if (!a || !b) return false;
  return a.tex_size !== b.tex_size || a.dither !== b.dither ||
    Math.abs((Number(a.dither_amount) || 0) - (Number(b.dither_amount) || 0)) > 1e-4 ||
    tshCanon(a.palette_swap) !== tshCanon(b.palette_swap) ||
    tshCanon(a.shading) !== tshCanon(b.shading);
}

function tshRequest() {
  if (uiState.activeMode !== "3d" || !tshBaked() || uiState.busy) return null;
  const hoverPal = tsh.hoverPal;
  const swap = tshSwapPal();
  const lim = typeof ppalIsLimited === "function" && ppalIsLimited(swap);
  const atlasPending = !!(tsh.value && tshAtlasDiff(tsh.value, tsh.applied || tshDefault()));
  if (!lim && !atlasPending && !tsh.drag && !hoverPal) return null;
  const body = { variant: tshOutfit(), tex_cfg: tshDrawCfg(swap) };
  if (hoverPal) body.palette = hoverPal;
  return body;
}

function tshQueue(delay = 120) {
  clearTimeout(tsh.timer);
  tsh.timer = setTimeout(tshPreview, delay);
}

function tshImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      const x = c.getContext("2d", { willReadFrequently: true });
      x.drawImage(img, 0, 0);
      resolve(x.getImageData(0, 0, c.width, c.height));
    };
    img.onerror = () => reject(new Error("Could not read the preview."));
    img.src = url;
  });
}

async function tshPreview() {
  tsh.timer = 0;
  const body = tshRequest();
  if (!body) {
    if (!tshBaked() || !tshLimited()) Object.assign(tsh, { info: null, sig: "", atlas: null, labels: null });
    tshRender();
    tshShow();
    return;
  }
  const sig = JSON.stringify(body);
  if (sig === tsh.sig && tsh.atlas) {
    tshShow();
    return;
  }
  if (tsh.inflight) return;
  tsh.inflight = true;
  try {
    const out = await ps.call("texture.preview", body);
    const [a, l] = await Promise.all([out.atlas ? tshImage(out.atlas) : null, out.labels ? tshImage(out.labels) : null]);
    Object.assign(tsh, { info: out, sig, atlas: a, labels: l });
    const ids = (out.materials || []).map((m) => m.id);
    if (tsh.sel && !ids.includes(tsh.sel)) tsh.sel = null;
    if (tsh.hover && !ids.includes(tsh.hover)) tsh.hover = null;
  } catch (err) {
    tsh.sig = sig;
    toast(err.message, true);
  } finally {
    tsh.inflight = false;
  }
  const again = tshRequest();
  if (again && JSON.stringify(again) !== tsh.sig) tshQueue(0);
  tshRender();
  tshShow();
  if (typeof syncEditButtonsState === "function") syncEditButtonsState();
  if (typeof refreshBrushPaletteSwatches === "function") refreshBrushPaletteSwatches();
}

async function tshPreviewDiffusionSwap() {
  if (uiState.busy || !tshNeedsDiffusionSwap() || tshDiffPreviewMatches()) return;
  const swap = tsh.value && tsh.value.palette_swap;
  const palSig = tshPaletteSig(swap);
  if (!palSig) return;
  const variant = tshOutfit();
  const texCfg = tshDrawCfg(swap);
  const key = tsh.key;
  clearTimeout(tsh.timer);
  tsh.timer = 0;
  setBusy(true, "Previewing palette…", "paint");
  let completed = null;
  try {
    const out = await runEditorJob(uiState.busyLabel, "texture.palette_swap_preview", {
      variant,
      palette: swap,
      tex_cfg: texCfg,
      bake_cfg: typeof readBakeCfg === "function" ? readBakeCfg() : undefined,
    });
    if (out?.interrupted) {
      notifyStopped();
      return;
    }
    const [atlas, labels] = await Promise.all([
      out.atlas ? tshImage(out.atlas) : null,
      out.labels ? tshImage(out.labels) : null,
    ]);
    completed = { out, atlas, labels };
  } catch (err) {
    if (typeof isAbortError === "function" && isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
  }
  if (!completed || tsh.key !== key) return;
  const { out, atlas, labels } = completed;
  clearTimeout(tsh.timer);
  tsh.timer = 0;
  const req = tshRequest();
  const reqSig = req ? JSON.stringify(req) : "";
  Object.assign(tsh, {
    info: out,
    atlas,
    labels,
    sig: reqSig,
    diffPreview: out.method === "diffusion"
      ? { key, sig: out.swap_palette_sig || palSig, info: out, atlas, labels }
      : null,
  });
  const ids = (out.materials || []).map((m) => m.id);
  if (tsh.sel && !ids.includes(tsh.sel)) tsh.sel = null;
  if (tsh.hover && !ids.includes(tsh.hover)) tsh.hover = null;
  tshRender();
  tshShow();
  if (typeof syncEditButtonsState === "function") syncEditButtonsState();
  if (typeof refreshBrushPaletteSwatches === "function") refreshBrushPaletteSwatches();
}

const tshCompareAble = () => tshBaked() && !!tsh.atlas && !!tsh.value && !(typeof ppalHovering === "function" && ppalHovering());

function tshMatIndex(id) {
  return id && tsh.info ? (tsh.info.materials || []).findIndex((m) => m.id === id) : -1;
}

function tshShow() {
  const on = uiState.activeMode === "3d" && !uiState.busy && !!tsh.atlas && !!(tsh.value || tsh.drag || tsh.hoverPal || tsh.sel || tsh.hover);
  if (!on) {
    if (LiteViewer.hasTexturePreview && LiteViewer.hasTexturePreview()) LiteViewer.setTexturePreview(null);
    tshSyncCompare();
    return;
  }
  const a = tsh.atlas;
  if (!tsh.canvas || tsh.canvas.width !== a.width || tsh.canvas.height !== a.height) {
    tsh.canvas = document.createElement("canvas");
    tsh.canvas.width = a.width;
    tsh.canvas.height = a.height;
  }
  const out = new ImageData(new Uint8ClampedArray(a.data), a.width, a.height);
  const L = tsh.labels && tsh.labels.width === a.width && tsh.labels.height === a.height ? tsh.labels.data : null;
  const si = tshMatIndex(tsh.sel) + 1;
  const hi = tshMatIndex(tsh.hover) + 1;
  if (L && (si || hi)) {
    const d = out.data;
    const W = a.width;
    const H = a.height;
    if (si) {
      for (let i = 0; i < W * H; i++) {
        const lab = L[i * 4];
        if (!lab || lab === si) continue;
        d[i * 4] = d[i * 4] * 0.45 + 6;
        d[i * 4 + 1] = d[i * 4 + 1] * 0.45 + 5;
        d[i * 4 + 2] = d[i * 4 + 2] * 0.45 + 6;
      }
    }
    const outline = (want, color) => {
      const solid = new Uint8Array(W * H);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          let n = 0;
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const xx = x + dx;
              const yy = y + dy;
              if (xx >= 0 && yy >= 0 && xx < W && yy < H && L[(yy * W + xx) * 4] === want) n++;
            }
          }
          solid[y * W + x] = n >= 5 ? 1 : 0;
        }
      }
      const at = (x, y) => (x < 0 || y < 0 || x >= W || y >= H ? 0 : solid[y * W + x]);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if (!solid[y * W + x] || (at(x - 1, y) && at(x + 1, y) && at(x, y - 1) && at(x, y + 1))) continue;
          const c = ((x + y) >> 1) % 2 === 0 ? color : [20, 16, 18];
          const i = (y * W + x) * 4;
          d[i] = c[0];
          d[i + 1] = c[1];
          d[i + 2] = c[2];
        }
      }
    };
    if (hi && hi !== si) outline(hi, [246, 234, 216]);
    if (si) outline(si, [111, 224, 192]);
  }
  tsh.canvas.getContext("2d").putImageData(out, 0, 0);
  LiteViewer.setTexturePreview(tsh.canvas);
  tshSyncCompare();
}

function tshEndPreview() {
  if (LiteViewer.hasTexturePreview && LiteViewer.hasTexturePreview()) LiteViewer.setTexturePreview(null);
  tshSyncCompare();
}

/* ------------------------------------------------------------------ before and after */

function tshSyncCompare() {
  const btn = $("btn-edit-compare");
  const able = tshCompareAble() && LiteViewer.hasTexturePreview && LiteViewer.hasTexturePreview();
  if (btn) {
    btn.hidden = !tshCompareAble();
    btn.disabled = !able || !!uiState.busy;
    btn.classList.toggle("active", able && tsh.cmp.on);
    btn.setAttribute("aria-pressed", String(able && tsh.cmp.on));
  }
  const shown = able && (tsh.cmp.on || !!tsh.cmp.held);
  LiteViewer.setTextureCompare?.(shown ? (tsh.cmp.held ? 1 : tsh.cmp.split) : null);
  let c = tsh.cmp.els;
  if (!shown) {
    if (c) c.box.hidden = true;
    return;
  }
  if (!c) c = tsh.cmp.els = tshMakeCompare();
  c.box.hidden = false;
  tshLayoutCompare();
}

function tshMakeCompare() {
  const host = document.querySelector("#panel-3d .viewport-view");
  const box = xsEl("div", "xs-cmp tsh-cmp");
  const line = xsEl("div", "xs-cmp-line");
  const knob = xsEl("span", "xs-cmp-knob");
  knob.title = "Drag to compare";
  line.append(knob);
  const tb = xsEl("span", "xs-cmp-tag chip", "Before");
  const ta = xsEl("span", "xs-cmp-tag chip", "After");
  box.append(line, tb, ta);
  host.appendChild(box);
  knob.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    knob.setPointerCapture(ev.pointerId);
    knob.onpointermove = (e) => {
      const r = $("viewport").getBoundingClientRect();
      tsh.cmp.split = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      LiteViewer.setTextureCompare(tsh.cmp.split);
      tshLayoutCompare();
    };
    knob.onpointerup = knob.onpointercancel = () => (knob.onpointermove = null);
  });
  new ResizeObserver(tshLayoutCompare).observe(host);
  return { box, line, knob, tb, ta, host };
}

function tshLayoutCompare() {
  const c = tsh.cmp.els;
  if (!c || c.box.hidden) return;
  const r = $("viewport").getBoundingClientRect();
  const vr = c.host.getBoundingClientRect();
  const held = !!tsh.cmp.held;
  const x = r.left + tsh.cmp.split * r.width - vr.left;
  c.line.hidden = c.ta.hidden = held;
  Object.assign(c.line.style, { left: `${x}px`, top: `${r.top - vr.top}px`, height: `${r.height}px` });
  c.tb.style.left = held ? "8px" : `${x - c.tb.offsetWidth - 10}px`;
  c.ta.style.left = `${x + 10}px`;
  c.tb.style.top = c.ta.style.top = `${r.top - vr.top + 8}px`;
}

/* ------------------------------------------------------------------ the card */

function tshTones(colors, cls = "tsh-tones") {
  const box = xsEl("span", cls);
  box.setAttribute("aria-hidden", "true");
  (colors || []).forEach((hex) => {
    const i = document.createElement("i");
    i.style.background = hex;
    box.appendChild(i);
  });
  return box;
}

function tshStepBtn(label, title, fn, disabled) {
  const b = xsEl("button", "small tsh-step", label);
  b.type = "button";
  b.title = title;
  b.setAttribute("aria-label", title);
  b.disabled = !!disabled;
  b.onclick = (ev) => {
    ev.stopPropagation();
    fn();
  };
  return b;
}

function tshSelect(id) {
  tsh.sel = tsh.sel === id ? null : id;
  tshRender();
  tshShow();
  if (typeof syncEditButtonsState === "function") syncEditButtonsState();
}

function tshHover(id) {
  if (tsh.hover === id) return;
  tsh.hover = id;
  document.querySelectorAll("#tsh-mats .tsh-mat").forEach((r) => r.classList.toggle("hov", r.dataset.mat === id));
  tshShow();
}

function tshMatRow(m) {
  const on = tsh.sel === m.id;
  const target = m.target || m.target_auto || null;
  const row = xsEl("div", "tsh-mat");
  row.dataset.mat = m.id;
  row.setAttribute("role", "button");
  row.tabIndex = 0;
  row.setAttribute("aria-expanded", String(on));
  row.classList.toggle("sel", on);
  row.classList.toggle("hov", tsh.hover === m.id);
  row.onclick = () => tshSelect(m.id);
  row.onkeydown = (ev) => (ev.key === "Enter" || ev.key === " ") && ev.target === row && (ev.preventDefault(), tshSelect(m.id));
  row.onmouseenter = () => tshHover(m.id);
  row.onmouseleave = () => tshHover(null);
  const max = tshMaxTones(m);
  const stp = xsEl("span", "tsh-stp");
  stp.append(
    tshStepBtn("−", "Fewer tones", () => tshStepTones(m, -1), m.levels <= 1),
    xsEl("span", "tsh-n", m.levels),
    tshStepBtn("+", "More tones", () => tshStepTones(m, 1), m.levels >= max)
  );
  const nm = xsEl("span", "tsh-nm", m.name);
  nm.title = m.name;
  row.append(nm, tshTones(m.colors), xsEl("span", "tsh-rn", target ? tshChoiceName(target) : ""), stp);
  if (!on) return [row];
  const exp = xsEl("div", "tsh-exp");
  exp.setAttribute("role", "listbox");
  exp.setAttribute("aria-label", `${m.name}: ramp`);
  const uses = new Set((m.colors || []).map((h) => String(h).toLowerCase()));
  ((tsh.info && tsh.info.choices) || []).forEach((ch) => {
    const cols = ch.colors || [];
    const cur = ch.id === target;
    const it = xsEl("div", "tsh-ch");
    it.dataset.id = ch.id;
    it.setAttribute("role", "option");
    it.setAttribute("aria-selected", String(cur));
    it.classList.toggle("sel", cur);
    it.tabIndex = 0;
    const cells = xsEl("span", "tsh-cells");
    cols.forEach((hex) => {
      const i = document.createElement("i");
      i.style.background = hex;
      if (cur && uses.has(String(hex).toLowerCase())) i.className = "use";
      cells.appendChild(i);
    });
    it.append(xsEl("span", "tsh-nm", ch.name), cells);
    it.onclick = (ev) => {
      ev.stopPropagation();
      if (!cur || !m.target) tshSetTarget(m, ch.id);
    };
    it.onkeydown = (ev) => (ev.key === "Enter" || ev.key === " ") && (ev.preventDefault(), it.onclick(ev));
    exp.appendChild(it);
  });
  const foot = xsEl("div", "tsh-exp-foot");
  const pi = /^p(\d+)$/.exec(target || "");
  const ed = xsHud("Edit Colors", (ev) => {
    ev.stopPropagation();
    if (typeof ppalOpenRampFor === "function") ppalOpenRampFor(tshSwapScope(), pi ? Number(pi[1]) : null);
  });
  foot.append(xsEl("span", "edit-bar-spacer"), ed);
  exp.appendChild(foot);
  return [row, exp];
}

function tshSlider(id, k) {
  const el = $(id);
  const out = $(`${id}-v`);
  if (!el || !out) return;
  const v = Math.round((Number(tshShownCfg().shading.global[k]) || 0) * TSH_STEP);
  if (document.activeElement !== el || !tsh.drag) el.value = String(v);
  out.textContent = v > 0 ? `+${v}` : v < 0 ? `−${-v}` : "0";
}

function tshRender() {
  const card = $("card-colors");
  if (!card) return;
  const cfg = tshShownCfg();
  const lim = tshLimited();
  tshRenderPaletteButtons();
  pxFillSeg($("tsh-size"), TSH_SIZES.map((v) => [String(v), String(v)]), String(cfg.tex_size), (v) => tshEdit(`Size ${v}`, (c) => (c.tex_size = Number(v))));
  const olMode = cfg.outline || "none";
  pxFillSeg($("tsh-outline"), TSH_OUTLINES, olMode, (v) => tshEdit(`Outline ${v}`, (c) => (c.outline = v)));
  const olMore = $("tsh-outline-more");
  if (olMore) olMore.hidden = olMode === "none";
  const olWidthEl = $("tsh-outline-width");
  if (olWidthEl) {
    const curW = Number(cfg.outline_width) || 0.005;
    const nearest = TSH_OUTLINE_WIDTHS.reduce((best, item) =>
      Math.abs(Number(item[0]) - curW) < Math.abs(Number(best[0]) - curW) ? item : best
    )[0];
    pxFillSeg(olWidthEl, TSH_OUTLINE_WIDTHS, nearest, (v) => tshEdit("Outline thickness", (c) => (c.outline_width = Number(v))));
  }
  const olColEl = $("tsh-outline-color");
  if (olColEl) {
    olColEl.hidden = olMode !== "color";
    if (document.activeElement !== olColEl) olColEl.value = cfg.outline_color || "#141013";
  }
  tshSyncOutline();
  $("tsh-dither-row").hidden = !lim;
  pxFillSeg($("tsh-dither"), pxDitherChoices(cfg.dither), cfg.dither, (v) => tshEdit("Dither", (c) => (c.dither = v)));
  $("tsh-shading").hidden = !lim || !tshBaked();
  const list = $("tsh-mats");
  const mats = lim && tsh.info && tsh.info.limited ? tsh.info.materials || [] : [];
  const focus = document.activeElement && list.contains(document.activeElement) ? document.activeElement.closest(".tsh-mat")?.dataset.mat : null;
  list.replaceChildren(...mats.flatMap((m) => tshMatRow(m)));
  list.classList.toggle("wait", lim && !mats.length);
  if (focus) list.querySelector(`.tsh-mat[data-mat="${CSS.escape(focus)}"]`)?.focus();
  tshSlider("tsh-bright", "brightness");
  tshSlider("tsh-contrast", "contrast");
}

function tshRefresh() {
  tshRender();
  if (typeof syncEditButtonsState === "function") syncEditButtonsState();
  if (typeof syncBrushPixelArtFromAtlas === "function") syncBrushPixelArtFromAtlas();
  tshShow();
}

/* ------------------------------------------------------------------ picking on the model */

const tshPickable = () =>
  uiState.activeMode === "3d" && !!tsh.labels && !!tsh.info && (tsh.info.materials || []).length > 0 &&
  (uiState.editTool || "orbit") === "orbit" && !uiState.knifeOn && !uiState.busy && tshLimited();

function tshMatAt(ev) {
  const uv = LiteViewer.textureUvAt ? LiteViewer.textureUvAt(ev.clientX, ev.clientY) : null;
  const L = tsh.labels;
  if (!uv || !L) return null;
  const x = Math.max(0, Math.min(L.width - 1, Math.floor(uv.x * L.width)));
  const y = Math.max(0, Math.min(L.height - 1, Math.floor(uv.y * L.height)));
  const lab = L.data[(y * L.width + x) * 4];
  const m = lab ? (tsh.info.materials || [])[lab - 1] : null;
  return m ? m.id : null;
}

function tshBindPicking() {
  const vp = $("viewport");
  if (!vp) return;
  let down = null;
  let raf = 0;
  vp.addEventListener("pointerdown", (ev) => {
    down = ev.button === 0 && tshPickable() ? { x: ev.clientX, y: ev.clientY } : null;
  });
  vp.addEventListener("pointerup", (ev) => {
    if (!down || ev.button !== 0 || Math.hypot(ev.clientX - down.x, ev.clientY - down.y) > 4 || !tshPickable()) return;
    down = null;
    const id = tshMatAt(ev);
    if (!id) {
      if (tsh.sel) tshSelect(tsh.sel);
      return;
    }
    if (typeof openSideCard === "function") openSideCard("card-colors");
    tshSelect(id);
    $("tsh-mats").querySelector(`.tsh-mat[data-mat="${CSS.escape(id)}"]`)?.scrollIntoView({ block: "nearest" });
  });
  vp.addEventListener("pointermove", (ev) => {
    if (ev.buttons || raf) return;
    const p = { clientX: ev.clientX, clientY: ev.clientY };
    raf = requestAnimationFrame(() => {
      raf = 0;
      tshHover(tshPickable() ? tshMatAt(p) : null);
    });
  });
  vp.addEventListener("pointerleave", () => tshHover(null));
}

function tshHint(base) {
  let h = base;
  if (tshPickable()) h = `Click a material to shade it · ${h}`;
  if (tsh.sel) h += " · Esc Clear";
  if (tshCompareAble()) h += " · Space Hold for before";
  return h;
}

/* ------------------------------------------------------------------ start */

function tshOnBusy(on) {
  tshRenderPaletteButtons();
  if (on) tshEndPreview();
  else tshQueue(0);
}

function tshOnModelLoaded() {
  tsh.sig = "";
  tshSyncOutline();
  tshQueue(60);
}

window.addEventListener("DOMContentLoaded", () => {
  $("tex-gen-palette-btn")?.addEventListener("click", () => ppalOpenFor(tshGenPaletteScope()));
  $("tsh-palette-btn")?.addEventListener("click", () => ppalOpenFor(tshSwapScope()));
  $("tsh-swap-preview")?.addEventListener("click", () => tshPreviewDiffusionSwap());
  const olColInput = $("tsh-outline-color");
  if (olColInput) {
    olColInput.addEventListener("input", () => {
      if (typeof LiteViewer !== "undefined" && typeof LiteViewer.setOutline === "function") {
        const cfg = tshShownCfg();
        LiteViewer.setOutline({ outline: cfg.outline, outline_width: cfg.outline_width, outline_color: olColInput.value });
      }
    });
    olColInput.addEventListener("change", () => {
      tshEdit("Outline color", (c) => (c.outline_color = olColInput.value));
    });
  }
  if (!$("card-colors")) return;
  [["tsh-bright", "brightness", "Brightness"], ["tsh-contrast", "contrast", "Contrast"]].forEach(([id, k, label]) => {
    const el = $(id);
    el.addEventListener("input", () => {
      tsh.drag = { k, v: Number(el.value) / TSH_STEP };
      tshSlider(id, k);
      tshQueue(150);
    });
    el.addEventListener("change", () => {
      const v = Number(el.value) / TSH_STEP;
      tsh.drag = null;
      tshEdit(label, (c) => (c.shading.global[k] = v));
      tshRender();
    });
  });
  const cmp = $("btn-edit-compare");
  if (cmp) {
    cmp.onclick = () => {
      tsh.cmp.on = !tsh.cmp.on;
      tshSyncCompare();
    };
  }
  tshBindPicking();
  document.addEventListener("keydown", (ev) => {
    if (uiState.activeMode !== "3d" || ev.defaultPrevented) return;
    const target = (typeof ev.composedPath === "function" && ev.composedPath()[0]) || ev.target;
    if (ev.code === "Space" && !tsh.cmp.held && tshCompareAble() && !(typeof xsFormTarget === "function" && xsFormTarget(target))) {
      tsh.cmp.held = true;
      tshSyncCompare();
    }
    if (ev.key === "Escape" && tsh.sel && !ppal.open && !xsAnyDialog() && !(typeof xsFormTarget === "function" && xsFormTarget(target))) {
      ev.preventDefault();
      tshSelect(tsh.sel);
    }
  }, true);
  const release = () => {
    if (!tsh.cmp.held) return;
    tsh.cmp.held = false;
    tshSyncCompare();
  };
  document.addEventListener("keyup", (ev) => ev.code === "Space" && release());
  window.addEventListener("blur", release);
  LiteViewer.onTexturePreviewEnded = () => {
    tsh.sel = null;
    tsh.hover = null;
    tshRender();
    tshSyncCompare();
  };
  const prevLoaded = LiteViewer.onModelLoaded;
  LiteViewer.onModelLoaded = (info) => {
    if (typeof prevLoaded === "function") prevLoaded(info);
    tsh.sig = "";
    tshSyncOutline();
    tshQueue(60);
  };
  tshRender();
});
/* ==== /TEXTURE & TUNE ==== */
