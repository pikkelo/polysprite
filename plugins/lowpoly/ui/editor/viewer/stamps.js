// ==== CODE-SPLIT: STAMP-LAYERS (wrapped so its helpers can't collide with app globals) ====
const {
  stampLayer, stampDropLayer, stampLayerOf, stampToolLayer, stampActivate, stampShow, stampSetErase,
  stampSet, stampGet, stampEdit, stampApplySnapshot, stampHeat, stampBeginStroke, stampDab, stampEndStroke,
  stampAttachModel, stampSyncView, stampRingColor, stampHover, stampVertsVisible, stampPatchShader, STAMP_DAB_SPACING,
} = (() => {
  /* ==== STAMP-LAYERS ====
     Sphere-stamp brushes on the model: every dab is a row [x, y, z, radius, ...extra] in GLB (bind)
     space and the rows are the layer's whole state; the owner stores them. One registry for every
     such brush (core's Density, a plugin's mask), one stroke loop (dab spacing, Mirror X, Ctrl/Alt
     erases, [ ] size from the shared brush), one per-vertex tint in one shader patch.

     Layer spec (stampLayer):
       id            unique id ("detail:mesh", "ps:decals.region")
       tool          the viewer tool that paints it (default "stamp"); each tool paints its active layer
       color         tint (and ring) color: 0xRRGGBB, "#rrggbb" or [r, g, b] in 0..1
       weighted      false: a mask, rows [x, y, z, r], tint where any sphere covers a vertex.
                     true: rows [x, y, z, r, weight, stroke]; per stroke a vertex takes its strongest
                     dab (smooth falloff), strokes add up; heat / limit gives -1..1 and colorLess tints
                     the negative side. modeOf(e) -> "add" | "sub" | "erase", weight() -> 0..1.
       checker       texels per checker square drawn under the tint (0 = none)
       onStroke(before, after)  the owner records the edit (e.g. ps.pending); without it the viewer
                     puts a "stamp" step in the one history (key = the layer id)
       onChange(rows)  after an edit, undo or redo changed the rows (not after stampSet) */
  const DAB_SPACING = 0.35; // a new dab every 0.35 radius along a stroke
  const MIN_RADIUS = 0.002;
  const layers = new Map(); // id -> layer
  const activeByTool = {}; // tool -> layer id it paints
  let shownOrder = []; // ids shown outside their tool, latest last
  let displayed = null; // the layer whose heat is in the _stamp attribute
  let vertsPts = null; // THREE.Points vertex overlay while a `vertices: true` stamp layer is active
  const uOn = { value: 0.0 };
  const uPos = { value: new THREE.Vector3(1, 0, 1) };
  const uNeg = { value: new THREE.Vector3(0, 0, 1) };
  const uTint = { value: new THREE.Vector4(0, 0.5, 0, 0.5) }; // grey, base mix, mix gain, cut
  const uChecker = { value: 0.0 };
  const uAtlas = { value: 512.0 };

  function rgbOf(c, dflt) {
    if (Array.isArray(c) && c.length >= 3 && c.every((x) => Number.isFinite(Number(x)))) return c.slice(0, 3).map(Number);
    let n = typeof c === "number" ? c : typeof c === "string" && /^#?[0-9a-f]{6}$/i.test(c.trim()) ? parseInt(c.trim().replace("#", ""), 16) : NaN;
    if (!Number.isFinite(n)) return dflt;
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
  }

  function hexOf(rgb) {
    return (Math.round(rgb[0] * 255) << 16) | (Math.round(rgb[1] * 255) << 8) | Math.round(rgb[2] * 255);
  }

  // Register (or update, keeping its rows) a layer. spec.active: the default layer of its tool.
  function stampLayer(spec) {
    const id = String((spec && spec.id) || "");
    if (!id) throw new Error("stampLayer: id is required");
    const old = layers.get(id);
    const weighted = !!spec.weighted;
    const layer = {
      id,
      label: spec.label || "",
      tool: spec.tool || "stamp",
      color: rgbOf(spec.color, [0.93, 0.28, 0.85]),
      colorLess: rgbOf(spec.colorLess, [0.23, 0.51, 0.96]),
      weighted,
      vertices: !!spec.vertices,
      limit: Number(spec.limit) > 0 ? Number(spec.limit) : 1,
      checker: Math.max(0, Number(spec.checker) || 0),
      tint: weighted ? [0.6, 0.3, 0.6, 0.01] : [0, 0.5, 0, 0.5],
      modeOf: spec.modeOf || null,
      weight: spec.weight || null,
      ringColor: spec.ringColor || null,
      onStroke: spec.onStroke || null,
      onChange: spec.onChange || null,
      rows: old ? old.rows : [],
      nextStroke: old ? old.nextStroke : 0,
      heat: null,
      shown: old ? old.shown : false,
      erase: old ? old.erase : false,
    };
    layers.set(id, layer);
    if (spec.active && !activeByTool[layer.tool]) activeByTool[layer.tool] = id;
    if (old && displayed === id) displayed = null; // its colors may have changed: rewrite on the next sync
    return layer;
  }

  function stampDropLayer(id) {
    if (!layers.delete(id)) return false;
    for (const t of Object.keys(activeByTool)) if (activeByTool[t] === id) delete activeByTool[t];
    shownOrder = shownOrder.filter((x) => x !== id);
    if (displayed === id) displayed = null;
    stampSyncView();
    return true;
  }

  function stampLayerOf(id) {
    return layers.get(id) || null;
  }

  // The layer the current viewer tool paints, or null.
  function stampToolLayer() {
    const id = activeByTool[brush.tool];
    return (id && layers.get(id)) || null;
  }

  function stampActivate(id) {
    const layer = layers.get(id);
    if (!layer) return false;
    activeByTool[layer.tool] = id;
    stampSyncView();
    return true;
  }

  // Tint the layer outside its tool too (on), or only while its tool paints it (off).
  function stampShow(id, on) {
    const layer = layers.get(id);
    if (!layer) return false;
    layer.shown = !!on;
    shownOrder = shownOrder.filter((x) => x !== id);
    if (layer.shown) shownOrder.push(id);
    stampSyncView();
    return true;
  }

  // A sticky erase mode (the brush removes dabs without Shift / Ctrl / Alt).
  function stampSetErase(id, on) {
    const layer = layers.get(id);
    if (!layer) return false;
    layer.erase = !!on;
    syncRing();
    return true;
  }

  function cleanRows(layer, rows) {
    const n = layer.weighted ? 6 : 4;
    const out = [];
    for (const row of Array.isArray(rows) ? rows : []) {
      if (!Array.isArray(row) || row.length < n) continue;
      const v = row.slice(0, n).map(Number);
      if (!v.every(Number.isFinite) || v[3] <= 0 || (layer.weighted && v[4] === 0)) continue;
      out.push(v);
    }
    return out;
  }

  // Replace the rows without recording anything (loading saved rows, showing a pending value).
  function stampSet(id, rows) {
    const layer = layers.get(id);
    if (!layer) return 0;
    layer.rows = cleanRows(layer, rows);
    if (layer.weighted) {
      let maxStroke = -1;
      for (const r of layer.rows) maxStroke = Math.max(maxStroke, r[5]);
      layer.nextStroke = Math.max(layer.nextStroke, maxStroke + 1);
    }
    refreshHeat(layer);
    return layer.rows.length;
  }

  function stampGet(id) {
    const layer = layers.get(id);
    return layer ? layer.rows.map((r) => r.slice()) : [];
  }

  function record(layer, before, after) {
    if (layer.onStroke) {
      try {
        layer.onStroke(before, after);
      } catch (err) {
        console.warn("[stamps]", err);
      }
    } else if (editModel) {
      pushUndoEntry(editModel, { kind: "stamp", layer: layer.id, before, after });
    }
    if (layer.onChange) layer.onChange(after);
  }

  // Replace the rows as one edit (Clear, an automatic guess): recorded like a stroke.
  function stampEdit(id, rows) {
    const layer = layers.get(id);
    if (!layer) return false;
    const before = stampGet(id);
    stampSet(id, rows);
    const after = stampGet(id);
    if (JSON.stringify(before) === JSON.stringify(after)) return false;
    record(layer, before, after);
    return true;
  }

  // Undo / redo / discard of a "stamp" step.
  function stampApplySnapshot(id, rows) {
    const layer = layers.get(id);
    if (!layer) return;
    stampSet(id, rows);
    if (layer.onChange) layer.onChange(stampGet(id));
  }

  // ---- heat: per edit-model vertex, raw (mask 0 / 1; weighted: summed strongest dab per stroke)

  function falloff(d2, r2) {
    if (d2 >= r2) return 0;
    const t = 1 - d2 / r2;
    return t * t;
  }

  function maskHeat(model, rows, out) {
    const n = model.totalVerts;
    const P = model.worldPositions;
    for (const [x, y, z, r] of rows) {
      const r2 = r * r;
      for (let v = 0; v < n; v++) {
        if (out[v] >= 1) continue;
        const dx = P[v * 3] - x;
        const dy = P[v * 3 + 1] - y;
        const dz = P[v * 3 + 2] - z;
        if (dx * dx + dy * dy + dz * dz <= r2) out[v] = 1;
      }
    }
    return out;
  }

  function weightedHeat(model, rows) {
    const n = model.totalVerts;
    const out = new Float32Array(n);
    const P = model.worldPositions;
    const byStroke = new Map();
    for (const s of rows) {
      if (!byStroke.has(s[5])) byStroke.set(s[5], []);
      byStroke.get(s[5]).push(s);
    }
    const scratch = new Float32Array(n);
    byStroke.forEach((list) => {
      scratch.fill(0);
      for (const [x, y, z, r, w] of list) {
        const r2 = r * r;
        for (let v = 0; v < n; v++) {
          const dx = P[v * 3] - x;
          const dy = P[v * 3 + 1] - y;
          const dz = P[v * 3 + 2] - z;
          const f = falloff(dx * dx + dy * dy + dz * dz, r2) * w;
          if (Math.abs(f) > Math.abs(scratch[v])) scratch[v] = f;
        }
      }
      for (let v = 0; v < n; v++) out[v] += scratch[v];
    });
    return out;
  }

  function computeHeat(layer) {
    const m = editModel;
    if (!m || !m.totalVerts) return null;
    if (!layer.rows.length) return new Float32Array(m.totalVerts);
    return layer.weighted ? weightedHeat(m, layer.rows) : maskHeat(m, layer.rows, new Float32Array(m.totalVerts));
  }

  // The layer's raw heat on the current model (computed when missing); null without a model.
  function stampHeat(id) {
    const layer = layers.get(id);
    if (!layer || !editModel) return null;
    if (!layer.heat || layer.heat.length !== editModel.totalVerts) layer.heat = computeHeat(layer);
    return layer.heat;
  }

  function refreshHeat(layer) {
    layer.heat = null;
    if (displayed === layer.id) writeHeat(layer, stampHeat(layer.id));
  }

  function disposeVerts() {
    if (!vertsPts) return;
    if (vertsPts.parent) vertsPts.parent.remove(vertsPts);
    if (vertsPts.geometry) vertsPts.geometry.dispose();
    if (vertsPts.material) vertsPts.material.dispose();
    vertsPts = null;
  }

  function syncVertsOverlay(layer, heat) {
    const active = stampToolLayer();
    const show = !!(active && active.vertices && editModel && editModel.totalVerts && currentGroup);
    if (!show) {
      if (vertsPts) vertsPts.visible = false;
      return;
    }
    const n = editModel.totalVerts;
    if (!vertsPts || vertsPts.parent !== currentGroup || vertsPts.userData.n !== n) {
      disposeVerts();
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(editModel.worldPositions), 3));
      geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
      const mat = new THREE.PointsMaterial({
        size: 4.5,
        sizeAttenuation: false,
        vertexColors: true,
        depthTest: true,
        depthWrite: false,
        transparent: true,
        opacity: 0.9,
      });
      vertsPts = new THREE.Points(geo, mat);
      vertsPts.name = "stamp-verts";
      vertsPts.raycast = () => {};
      vertsPts.frustumCulled = false;
      vertsPts.renderOrder = 3;
      vertsPts.userData.n = n;
      currentGroup.add(vertsPts);
    } else {
      const posAttr = vertsPts.geometry.attributes.position;
      posAttr.array.set(editModel.worldPositions);
      posAttr.needsUpdate = true;
    }
    const h = layer === active && heat ? heat : stampHeat(active.id);
    const col = vertsPts.geometry.attributes.color;
    const arr = col.array;
    for (let v = 0; v < n; v++) {
      const on = h && h[v] > 0.5;
      arr[v * 3] = on ? 1.0 : 0.85;
      arr[v * 3 + 1] = on ? 0.92 : 0.9;
      arr[v * 3 + 2] = on ? 0.45 : 0.98;
    }
    col.needsUpdate = true;
    vertsPts.visible = true;
  }

  function stampVertsVisible() {
    return !!(vertsPts && vertsPts.visible);
  }

  function writeHeat(layer, heat) {
    const m = editModel;
    if (!m || !m.meshRecords) return;
    for (const rec of m.meshRecords) {
      const geom = rec.mesh && rec.mesh.geometry;
      if (!geom) continue;
      let attr = geom.attributes._stamp;
      if (!attr || attr.count !== rec.vertexCount) {
        attr = new THREE.BufferAttribute(new Float32Array(rec.vertexCount), 1);
        geom.setAttribute("_stamp", attr);
      }
      const a = attr.array;
      for (let i = 0; i < rec.vertexCount; i++) {
        const h = heat ? heat[rec.vertexOffset + i] : 0;
        a[i] = layer && layer.weighted ? Math.max(-1, Math.min(1, h / layer.limit)) : h;
      }
      attr.needsUpdate = true;
    }
    if (vertsPts && vertsPts.visible && layer && stampToolLayer() === layer) syncVertsOverlay(layer, heat);
  }

  // ---- the tint: the current tool's layer, else the latest shown one

  function stampSyncView() {
    let layer = stampToolLayer();
    if (!layer) {
      for (let i = shownOrder.length - 1; i >= 0 && !layer; i--) {
        const l = layers.get(shownOrder[i]);
        if (l && l.shown) layer = l;
      }
    }
    uOn.value = layer ? 1.0 : 0.0;
    if (layer) {
      uPos.value.set(...layer.color);
      uNeg.value.set(...layer.colorLess);
      uTint.value.set(...layer.tint);
      uChecker.value = layer.checker;
      const img = editModel && editModel.liveImageData;
      if (img && img.width) uAtlas.value = img.width;
      if (displayed !== layer.id || !layer.heat) {
        displayed = layer.id;
        writeHeat(layer, stampHeat(layer.id));
      }
    }
    syncVertsOverlay(layer, layer ? layer.heat : null);
    if (typeof syncTriWire === "function") syncTriWire();
    syncRing();
  }

  function stampRingColor() {
    const layer = stampToolLayer();
    if (!layer) return null;
    if (layer.ringColor) return layer.ringColor();
    return !layer.weighted && layer.erase ? 0xe5e7eb : hexOf(layer.color);
  }

  function syncRing() {
    const c = stampRingColor();
    if (c !== null && brushRing && brushRing.material && brushRing.material.color) brushRing.material.color.setHex(c);
  }

  // Pointer hover or modifier key change: show erase ring while Shift / Ctrl / Alt is held.
  function stampHover(e) {
    const layer = stampToolLayer();
    if (!layer || layer.weighted) return;
    const c = modeOf(layer, e) === "erase" ? 0xe5e7eb : hexOf(layer.color);
    if (brushRing && brushRing.material && brushRing.material.color) brushRing.material.color.setHex(c);
  }

  // A new model: every layer's heat is rebuilt on it when shown.
  function stampAttachModel() {
    disposeVerts();
    layers.forEach((l) => (l.heat = null));
    displayed = null;
    stampSyncView();
  }

  // ---- strokes (input.js): the radius is fixed for the stroke, like the jiggle brush

  function modeOf(layer, e) {
    if (layer.modeOf) return layer.modeOf(e);
    return (e && (e.shiftKey || e.ctrlKey || e.altKey)) || layer.erase ? "erase" : "add";
  }

  function stampBeginStroke(layer, e, mode = modeOf(layer, e)) {
    const n = editModel ? editModel.totalVerts : 0;
    const heat = layer.weighted ? stampHeat(layer.id) : null;
    return {
      kind: "stamp",
      layer: layer.id,
      mode,
      id: layer.weighted ? layer.nextStroke++ : 0,
      before: stampGet(layer.id),
      last: null,
      max: layer.weighted ? new Float32Array(n) : null, // this stroke's strongest dab per vertex (signed)
      base: layer.weighted ? (heat ? new Float32Array(heat) : new Float32Array(n)) : null,
      changed: false,
    };
  }

  // One dab at pLocal (GLB space), world radius `radius`; mirrored across the chosen X plane with Mirror X.
  function stampDab(stroke, pLocal, radius) {
    const layer = layers.get(stroke.layer);
    if (!editModel || !layer) return false;
    if (stroke.last && stroke.last.distanceTo(pLocal) < radius * DAB_SPACING) return false;
    stroke.last = pLocal.clone();
    const centres = [[pLocal.x, pLocal.y, pLocal.z]];
    if (brush.mirrorX && Math.abs(pLocal.x - brush.mirrorPlaneX) > radius * 0.25) centres.push([2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z]);
    if (stroke.mode === "erase") {
      const before = layer.rows.length;
      layer.rows = layer.rows.filter((s) => centres.every(([x, y, z]) => (s[0] - x) ** 2 + (s[1] - y) ** 2 + (s[2] - z) ** 2 > radius * radius));
      if (layer.rows.length === before) return false;
      refreshHeat(layer);
      stroke.changed = true;
      return true;
    }
    const r = Math.max(MIN_RADIUS, radius);
    const n = editModel.totalVerts;
    let heat;
    if (layer.weighted) {
      const w = (stroke.mode === "sub" ? -1 : 1) * Math.max(0.05, Math.min(1, layer.weight ? layer.weight() : 1));
      const P = editModel.worldPositions;
      for (const [x, y, z] of centres) {
        layer.rows.push([x, y, z, r, w, stroke.id]);
        for (let v = 0; v < n; v++) {
          const dx = P[v * 3] - x;
          const dy = P[v * 3 + 1] - y;
          const dz = P[v * 3 + 2] - z;
          const f = falloff(dx * dx + dy * dy + dz * dz, r * r) * w;
          if (Math.abs(f) > Math.abs(stroke.max[v])) stroke.max[v] = f;
        }
      }
      heat = new Float32Array(n);
      for (let v = 0; v < n; v++) heat[v] = stroke.base[v] + stroke.max[v];
    } else {
      const added = centres.map(([x, y, z]) => [x, y, z, r]);
      layer.rows.push(...added);
      const cur = layer.heat && layer.heat.length === n ? layer.heat : stampHeat(layer.id) || new Float32Array(n);
      heat = maskHeat(editModel, added, cur);
    }
    layer.heat = heat;
    if (displayed === layer.id) writeHeat(layer, heat);
    stroke.changed = true;
    return true;
  }

  // Stroke end: exact heat from all rows, then the edit is recorded.
  function stampEndStroke(stroke) {
    const layer = layers.get(stroke.layer);
    if (!layer) return;
    refreshHeat(layer);
    record(layer, stroke.before, stampGet(layer.id));
  }

  // Vertex attribute _stamp (-1..1) -> the shown layer's tint; weighted layers grey the texture first.
  function stampPatchShader(shader) {
    shader.uniforms.uStampOn = uOn;
    shader.uniforms.uStampPos = uPos;
    shader.uniforms.uStampNeg = uNeg;
    shader.uniforms.uStampTint = uTint;
    shader.uniforms.uStampChecker = uChecker;
    shader.uniforms.uStampAtlas = uAtlas;
    if (!shader.vertexShader.includes("vStampHeat")) {
      shader.vertexShader =
        "attribute float _stamp;\nvarying float vStampHeat;\n" +
        shader.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\nvStampHeat = _stamp;");
    }
    if (!shader.fragmentShader.includes("uStampOn")) {
      shader.fragmentShader =
        "uniform float uStampOn;\nuniform vec3 uStampPos;\nuniform vec3 uStampNeg;\nuniform vec4 uStampTint;\n" +
        "uniform float uStampChecker;\nuniform float uStampAtlas;\nvarying float vStampHeat;\n" +
        shader.fragmentShader.replace(
          "#include <dithering_fragment>",
          "#include <dithering_fragment>\n" +
            "if (uStampOn > 0.5) {\n" +
            "  float sh = clamp(vStampHeat, -1.0, 1.0);\n" +
            "  float sLum = dot(gl_FragColor.rgb, vec3(0.299, 0.587, 0.114));\n" +
            "  vec3 sBase = mix(gl_FragColor.rgb, vec3(sLum), uStampTint.x);\n" +
            "#if defined( USE_MAP )\n" +
            "  if (uStampChecker > 0.5) {\n" +
            "    vec2 sCell = floor(vUv * uStampAtlas / uStampChecker);\n" +
            "    sBase *= 0.86 + 0.14 * mod(sCell.x + sCell.y, 2.0);\n" +
            "  }\n" +
            "#endif\n" +
            "  if (sh > uStampTint.w) sBase = mix(sBase, uStampPos, uStampTint.y + uStampTint.z * sh);\n" +
            "  else if (sh < -uStampTint.w) sBase = mix(sBase, uStampNeg, uStampTint.y + uStampTint.z * (-sh));\n" +
            "  gl_FragColor.rgb = sBase;\n" +
            "}"
        );
    }
  }
  /* ==== /STAMP-LAYERS ==== */

  return {
    stampLayer, stampDropLayer, stampLayerOf, stampToolLayer, stampActivate, stampShow, stampSetErase,
    stampSet, stampGet, stampEdit, stampApplySnapshot, stampHeat, stampBeginStroke, stampDab, stampEndStroke,
    stampAttachModel, stampSyncView, stampRingColor, stampHover, stampVertsVisible, stampPatchShader, STAMP_DAB_SPACING: DAB_SPACING,
  };
})(); // ==== /CODE-SPLIT ====
