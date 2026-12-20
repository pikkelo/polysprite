// ==== CODE-SPLIT: SURFACE-BRUSH (wrapped so its helpers can't collide with app globals) ====
const {
  surfaceBrushAdd, surfaceBrushDrop, surfaceBrushOf, surfaceToolBrush, surfaceActivate, surfaceSetMode,
  surfaceBeginStroke, surfaceDab, surfaceEndStroke, surfaceRingColor, surfaceHover,
} = (() => {
  /* ==== SURFACE-BRUSH ====
     A brush that tells its owner which texels of the current atlas each dab covers (ps.viewer.surfaceBrush);
     the owner keeps whatever it builds from them. The viewer tool "surface" paints the active brush.

     A texel is under a dab or not, no falloff: its point on the surface (the texel centre carried onto its
     triangle, the same reach as the Pixel paint brush) is inside the dab's sphere, on a triangle facing the
     dab, or it is the texel the brush centre is on (as paint: a brush smaller than a texel hits that one).
     The radius and mode are fixed for a stroke; dabs follow the stroke every DAB_SPACING radius, filling
     the gap to the previous one unless the pointer jumped (as paint); Mirror X dabs the mirrored point too.

     Brush spec (surfaceBrushAdd):
       id, label
       modes      [{ id, color }] (color: 0xRRGGBB | "#rrggbb"); the first one is current
       modeOf(e, current) -> a mode id for a stroke starting with pointer event e (default: current)
       tint       true: the texels the stroke covers are tinted in its mode's color while it's drawn
       onDab(dab)       dab { mode, texels: Int32Array [x, y, ...] new to the stroke, size: [W, H],
                        points: [[x, y, z], ...] (GLB space; two with Mirror X), radius }
       onStroke(stroke) at release, when the stroke covered any texel: { mode, texels (all, once each),
                        size, dabs } */
  const DAB_SPACING = STAMP_DAB_SPACING; // the same spacing as the stamp brushes
  const JUMP = 3.0; // no fill-in past this many radii (the paint brush's rule)
  const UV_REACH = 0.65; // texel centres this far outside a triangle in UV still belong to it (Pixel paint)
  const TINT_ALPHA = 0.5; // the stroke tint over the texture (the stamp tint's mix)
  const brushes = new Map(); // id -> brush
  let activeId = null;

  function hexOf(c) {
    if (typeof c === "number" && Number.isFinite(c)) return c & 0xffffff;
    if (typeof c === "string" && /^#?[0-9a-f]{6}$/i.test(c.trim())) return parseInt(c.trim().replace("#", ""), 16);
    return 0x38bdf8;
  }

  function surfaceBrushAdd(spec) {
    const id = String((spec && spec.id) || "");
    if (!id) throw new Error("surfaceBrush: id is required");
    const modes = (Array.isArray(spec.modes) ? spec.modes : [])
      .filter((m) => m && typeof m.id === "string" && m.id)
      .map((m) => ({ id: m.id, color: hexOf(m.color) }));
    if (!modes.length) modes.push({ id: "paint", color: 0x38bdf8 });
    const b = {
      id,
      label: spec.label || "",
      modes,
      mode: modes[0].id,
      modeOf: typeof spec.modeOf === "function" ? spec.modeOf : null,
      tint: spec.tint !== false,
      onDab: typeof spec.onDab === "function" ? spec.onDab : null,
      onStroke: typeof spec.onStroke === "function" ? spec.onStroke : null,
    };
    brushes.set(id, b);
    return b;
  }

  function surfaceBrushDrop(id) {
    if (!brushes.delete(id)) return false;
    if (activeId === id) activeId = null;
    setTextureOverlay(`surface:${id}`, null);
    return true;
  }

  function surfaceBrushOf(id) {
    return brushes.get(id) || null;
  }

  // The brush the "surface" tool paints, or null.
  function surfaceToolBrush() {
    return brush.tool === "surface" && activeId ? brushes.get(activeId) || null : null;
  }

  function surfaceActivate(id) {
    if (!brushes.has(id)) return false;
    activeId = id;
    syncRing();
    return true;
  }

  function modeEntry(b, id) {
    return b.modes.find((m) => m.id === id) || null;
  }

  function surfaceSetMode(id, mode) {
    const b = brushes.get(id);
    if (!b || !modeEntry(b, mode)) return false;
    b.mode = mode;
    syncRing();
    return true;
  }

  function surfaceRingColor(mode) {
    const b = surfaceToolBrush();
    if (!b) return null;
    return (modeEntry(b, mode || b.mode) || b.modes[0]).color;
  }

  function syncRing(mode) {
    const c = surfaceRingColor(mode);
    if (c !== null && brushRing && brushRing.material && brushRing.material.color) brushRing.material.color.setHex(c);
  }

  function strokeMode(b, e) {
    if (!b.modeOf) return b.mode;
    try {
      const got = b.modeOf(e, b.mode);
      return modeEntry(b, got) ? got : b.mode;
    } catch (err) {
      console.warn("[surface]", err);
      return b.mode;
    }
  }

  // Pointer over the model: the ring shows the mode a stroke would start in (Ctrl may swap it).
  function surfaceHover(e) {
    const b = surfaceToolBrush();
    if (b) syncRing(strokeMode(b, e));
  }

  // ---- the footprint

  // Texels under one sphere (GLB space) into `out` (pixel indices), skipping those `seen` already has.
  function texelsInSphere(model, p, n, radius, seen, out) {
    const W = model.texWidth;
    const H = model.texHeight;
    const pos = model.worldPositions;
    const tris = model.triData;
    const r2 = radius * radius;
    const { hitPidx, onlyHit } = brushCentreTexel(model, p, n, radius);
    const take = (pidx) => {
      if (seen[pidx]) return;
      seen[pidx] = 1;
      out.push(pidx);
    };
    if (hitPidx >= 0) take(hitPidx);
    if (onlyHit) return;
    for (let ti = 0; ti < tris.length; ti++) {
      const t = tris[ti];
      if (!t.hasUV) continue;
      if (t.maxX < p.x - radius || t.minX > p.x + radius || t.maxY < p.y - radius || t.minY > p.y + radius ||
        t.maxZ < p.z - radius || t.minZ > p.z + radius) continue;
      if (t.nx * n.x + t.ny * n.y + t.nz * n.z <= 0.05) continue; // facing the dab, as paint
      const i0 = t.gv0 * 3, i1 = t.gv1 * 3, i2 = t.gv2 * 3;
      const yEnd = Math.min(H - 1, t.uvMaxY);
      const xEnd = Math.min(W - 1, t.uvMaxX);
      for (let py = Math.max(0, t.uvMinY); py <= yEnd; py++) {
        for (let px = Math.max(0, t.uvMinX); px <= xEnd; px++) {
          const pidx = py * W + px;
          if (seen[pidx]) continue;
          const b = closestTriangleEdgeBary(px + 0.5, py + 0.5, t.u0, t.v0, t.u1, t.v1, t.u2, t.v2);
          if (!b || b.dUv > UV_REACH) continue;
          const dx = b.cw0 * pos[i0] + b.cw1 * pos[i1] + b.cw2 * pos[i2] - p.x;
          const dy = b.cw0 * pos[i0 + 1] + b.cw1 * pos[i1 + 1] + b.cw2 * pos[i2 + 1] - p.y;
          const dz = b.cw0 * pos[i0 + 2] + b.cw1 * pos[i1 + 2] + b.cw2 * pos[i2 + 2] - p.z;
          if (dx * dx + dy * dy + dz * dz < r2) take(pidx);
        }
      }
    }
  }

  // ---- strokes (input.js)

  function surfaceBeginStroke(b, e) {
    const m = editModel;
    if (!m || !m.texWidth || !m.texHeight || !m.triData) return null;
    const mode = strokeMode(b, e);
    syncRing(mode);
    const W = m.texWidth;
    const H = m.texHeight;
    const stroke = {
      kind: "surface",
      brush: b.id,
      mode,
      size: [W, H],
      seen: new Uint8Array(W * H),
      texels: [], // pixel indices, in the order they were covered
      dabs: 0,
      last: null,
      lastN: null,
      tint: null,
      changed: false, // input.js finishes only a stroke that covered something
    };
    if (b.tint) {
      const cv = document.createElement("canvas");
      cv.width = W;
      cv.height = H;
      const g = cv.getContext("2d");
      const c = modeEntry(b, mode).color;
      g.fillStyle = `rgba(${(c >> 16) & 255}, ${(c >> 8) & 255}, ${c & 255}, ${TINT_ALPHA})`;
      stroke.tint = { canvas: cv, ctx: g };
    }
    return stroke;
  }

  function dabOnce(stroke, b, p, n, radius) {
    const m = editModel;
    const out = [];
    const points = [[p.x, p.y, p.z]];
    texelsInSphere(m, p, n, radius, stroke.seen, out);
    if (brush.mirrorX) {
      const mp = new THREE.Vector3(2 * brush.mirrorPlaneX - p.x, p.y, p.z);
      points.push([mp.x, mp.y, mp.z]);
      texelsInSphere(m, mp, new THREE.Vector3(-n.x, n.y, n.z), radius, stroke.seen, out);
    }
    stroke.dabs += 1;
    if (!out.length) return;
    stroke.changed = true;
    const W = stroke.size[0];
    const texels = new Int32Array(out.length * 2);
    for (let i = 0; i < out.length; i++) {
      texels[i * 2] = out[i] % W;
      texels[i * 2 + 1] = (out[i] / W) | 0;
      stroke.texels.push(out[i]);
    }
    if (stroke.tint) {
      for (let i = 0; i < texels.length; i += 2) stroke.tint.ctx.fillRect(texels[i], texels[i + 1], 1, 1);
      setTextureOverlay(`surface:${b.id}`, { rect: [0, 0, 1, 1], src: stroke.tint.canvas });
    }
    if (b.onDab) {
      try {
        b.onDab({ mode: stroke.mode, texels, size: stroke.size.slice(), points, radius });
      } catch (err) {
        console.warn("[surface]", err);
      }
    }
  }

  // A dab at p (GLB space) with surface normal n; the gap from the previous dab is filled in.
  function surfaceDab(stroke, p, n, radius) {
    const b = brushes.get(stroke.brush);
    if (!b || !editModel || editModel.texWidth !== stroke.size[0] || editModel.texHeight !== stroke.size[1]) return false;
    const step = Math.max(1e-6, radius * DAB_SPACING);
    if (stroke.last) {
      const d = stroke.last.distanceTo(p);
      if (d < step) return false;
      if (d <= radius * JUMP) {
        const k = Math.ceil(d / step);
        const q = new THREE.Vector3();
        const qn = new THREE.Vector3();
        for (let i = 1; i < k; i++) {
          q.lerpVectors(stroke.last, p, i / k);
          qn.lerpVectors(stroke.lastN, n, i / k).normalize();
          dabOnce(stroke, b, q, qn, radius);
        }
      }
    }
    dabOnce(stroke, b, p, n, radius);
    stroke.last = p.clone();
    stroke.lastN = n.clone();
    return true;
  }

  function surfaceEndStroke(stroke) {
    const b = brushes.get(stroke.brush);
    if (stroke.tint) setTextureOverlay(`surface:${stroke.brush}`, null);
    syncRing();
    if (!b || !b.onStroke || !stroke.texels.length) return;
    const W = stroke.size[0];
    const texels = new Int32Array(stroke.texels.length * 2);
    stroke.texels.forEach((pidx, i) => {
      texels[i * 2] = pidx % W;
      texels[i * 2 + 1] = (pidx / W) | 0;
    });
    try {
      b.onStroke({ mode: stroke.mode, texels, size: stroke.size.slice(), dabs: stroke.dabs });
    } catch (err) {
      console.warn("[surface]", err);
    }
  }
  /* ==== /SURFACE-BRUSH ==== */

  return {
    surfaceBrushAdd, surfaceBrushDrop, surfaceBrushOf, surfaceToolBrush, surfaceActivate, surfaceSetMode,
    surfaceBeginStroke, surfaceDab, surfaceEndStroke, surfaceRingColor, surfaceHover,
  };
})(); // ==== /CODE-SPLIT ====
