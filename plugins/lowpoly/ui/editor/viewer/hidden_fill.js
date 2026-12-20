  /* ==== HIDDEN-FILL ==== */
  // Hidden areas = atlas texels no bake view saw (server GET /mesh/bake-seen);
  // the bake filled them from the nearest seen texel, so they often carry the wrong material.
  // Fill tool, "Hidden" mode: click recolors the connected hidden region under the cursor, connected
  // along the mesh surface (UV neighbours + seam links, the same graph as the bucket fill) and, on a
  // rigged mesh, cut where the dominant bone's body part changes (torso / head+neck / each arm / each
  // leg / tail), so the hidden back under hair is not merged with hidden arm tops.
  // Ctrl+click: the whole connected hidden region across parts. Shift+click: only the flat-color
  // patch under the cursor. Mirror X also fills the mirrored region. Flat color: the bake's fill is
  // already flat colors copied from neighbours, so there is no shading to keep.
  // View > Hidden Areas hatches every hidden texel. Both tints are drawn in the material shader from
  // a mask texture, so the paint canvas (what Save Edits exports) never contains the preview.
  brush.fillMode = brush.fillMode || "color";
  const hfMaskUniform = { value: null };
  const hfOnUniform = { value: 0.0 };
  const hfShowUniform = { value: 0.0 };
  const hfColorUniform = { value: new THREE.Color(1, 1, 1) };
  const hiddenFill = {
    url: null,
    token: 0,
    status: "none", // none | idle | loading | ready | error
    message: "",
    source: "",
    promise: null,
    forModel: null,
    part: null, // hidden regions split at body parts (= all when the mesh is not skinned)
    all: null, // whole connected hidden regions
    byPart: false,
    regions: 0,
    total: 0,
    island: 0,
    tex: null,
    texData: null,
    hovered: null,
    hoverKey: "",
    lastHit: null,
    show: false,
  };

  function hfPatchShader(shader) {
    shader.uniforms.uHfMask = hfMaskUniform;
    shader.uniforms.uHfOn = hfOnUniform;
    shader.uniforms.uHfShow = hfShowUniform;
    shader.uniforms.uHfColor = hfColorUniform;
    if (shader.fragmentShader.includes("uHfMask")) return;
    shader.fragmentShader =
      "uniform sampler2D uHfMask;\nuniform float uHfOn;\nuniform float uHfShow;\nuniform vec3 uHfColor;\n" +
      shader.fragmentShader.replace(
        "#include <dithering_fragment>",
        "#include <dithering_fragment>\n" +
          "#if defined( USE_MAP )\n" +
          "if (uHfOn > 0.5) {\n" +
          "  vec4 hfM = texture2D(uHfMask, vUv);\n" +
          "  float hfStripe = mod(floor((gl_FragCoord.x + gl_FragCoord.y) / 4.0), 2.0);\n" +
          "  if (hfM.r > 0.5) {\n" + // hovered region: the new color, hatched with a yellow highlight
          "    gl_FragColor.rgb = hfStripe > 0.5 ? uHfColor : mix(gl_FragColor.rgb, vec3(1.0, 0.86, 0.2), 0.6);\n" +
          "  } else if (uHfShow > 0.5 && hfM.g > 0.5) {\n" + // View > Hidden Areas: magenta hatch
          "    gl_FragColor.rgb = mix(gl_FragColor.rgb, vec3(1.0, 0.0, 1.0), hfStripe > 0.5 ? 0.72 : 0.3);\n" +
          "  }\n" +
          "}\n" +
          "#endif"
      );
  }

  function hfReady() {
    return hiddenFill.status === "ready" && !!hiddenFill.part && !!editModel && hiddenFill.forModel === editModel;
  }

  function hfSyncUniforms() {
    const ready = hfReady() && !!hiddenFill.tex;
    hfOnUniform.value = ready ? 1.0 : 0.0;
    hfMaskUniform.value = ready ? hiddenFill.tex : null;
    hfShowUniform.value = hiddenFill.show ? 1.0 : 0.0;
    const [r, g, b] = parseHexRgb(brush.color);
    hfColorUniform.value.setRGB(r / 255, g / 255, b / 255); // shader output is already sRGB
  }

  function getHiddenFillInfo() {
    return {
      status: hiddenFill.status,
      message: hiddenFill.message,
      source: hiddenFill.source,
      ready: hfReady(),
      regions: hiddenFill.regions,
      byPart: hiddenFill.byPart,
      texels: hiddenFill.total,
      percent: hiddenFill.island > 0 ? (100 * hiddenFill.total) / hiddenFill.island : 0,
      show: hiddenFill.show,
      fillMode: brush.fillMode,
      hoveredTexels: hiddenFill.hovered ? hiddenFill.hovered.reduce((n, a) => n + a.length, 0) : 0,
    };
  }

  function hfNotify() {
    hfSyncUniforms();
    if (typeof LiteViewer.onHiddenFillStatus === "function") LiteViewer.onHiddenFillStatus(getHiddenFillInfo());
  }

  function hfReset() {
    hiddenFill.token += 1;
    hiddenFill.status = hiddenFill.url ? "idle" : "none";
    hiddenFill.message = "";
    hiddenFill.source = "";
    hiddenFill.promise = null;
    hiddenFill.forModel = editModel;
    hiddenFill.part = hiddenFill.all = null;
    hiddenFill.byPart = false;
    hiddenFill.regions = hiddenFill.total = hiddenFill.island = 0;
    hiddenFill.hovered = null;
    hiddenFill.hoverKey = "";
    hiddenFill.texData = null;
    if (hiddenFill.tex) hiddenFill.tex.dispose();
    hiddenFill.tex = null;
  }

  // `url`: /api/lite/mesh/bake-seen?outfit=… for the loaded model (null = none). Fetched lazily.
  function setHiddenMaskSource(url) {
    const next = url || null;
    if (next === hiddenFill.url && hiddenFill.forModel === editModel && hiddenFill.status !== "error") return;
    hiddenFill.url = next;
    hfReset();
    if (hiddenFill.url && (hiddenFill.show || brush.fillMode === "hidden")) ensureHiddenMask();
    hfNotify();
  }

  // Called when a new model (and so a new edit model / atlas) is loaded.
  function hfAttachModel() {
    if (hiddenFill.forModel === editModel) return;
    hfReset();
    if (hiddenFill.url && (hiddenFill.show || brush.fillMode === "hidden")) ensureHiddenMask();
    hfNotify();
  }

  function ensureHiddenMask() {
    const m = editModel;
    if (hfReady()) return Promise.resolve(true);
    if (!hiddenFill.url || !m || !m.liveImageData || m.texWidth <= 0) {
      hiddenFill.status = "none";
      hiddenFill.message = "Texture the model first (3 Texture) to find its hidden areas.";
      hfNotify();
      return Promise.resolve(false);
    }
    if (hiddenFill.forModel !== m) hfReset();
    if (hiddenFill.status === "loading" && hiddenFill.promise) return hiddenFill.promise;
    const token = hiddenFill.token;
    const url = hiddenFill.url;
    hiddenFill.status = "loading";
    hiddenFill.message = "Finding hidden areas…";
    hfNotify();
    hiddenFill.promise = ps.call("texture.hidden_areas", { variant: url, width: m.texWidth, height: m.texHeight })
      .then(async ({ image, source }) => {
        const bmp = await createImageBitmap(await loadImageElement(image));
        if (token !== hiddenFill.token) return false;
        if (bmp.width !== m.texWidth || bmp.height !== m.texHeight) {
          throw new Error("The hidden-area map does not match this texture's size.");
        }
        const cv = document.createElement("canvas");
        cv.width = bmp.width;
        cv.height = bmp.height;
        const ctx = cv.getContext("2d", { willReadFrequently: true }) || cv.getContext("2d");
        ctx.drawImage(bmp, 0, 0);
        bmp.close();
        const px = ctx.getImageData(0, 0, cv.width, cv.height).data;
        const mask = new Uint8Array(cv.width * cv.height);
        for (let i = 0; i < mask.length; i++) mask[i] = px[i * 4] > 127 ? 1 : 0;
        hfBuild(m, mask, source);
        return true;
      })
      .catch((err) => {
        if (token !== hiddenFill.token) return false;
        hiddenFill.status = "error";
        hiddenFill.message = (err && err.message) || String(err);
        hiddenFill.promise = null;
        hfNotify();
        return false;
      });
    return hiddenFill.promise;
  }

  // Body part of a bone name (Mixamo / Polysprite rig names). Hidden regions are split where the
  // dominant bone's part changes, so the hidden back under long hair is not one region with the
  // hidden tops of the arms and the back of the neck (usually different materials).
  function hfBoneGroup(name) {
    const n = String(name || "").toLowerCase().replace(/^.*:/, "");
    const side = /left|^l_|_l$|\.l$/.test(n) ? "L" : /right|^r_|_r$|\.r$/.test(n) ? "R" : "";
    if (/shoulder|clavicle|arm|hand|thumb|index|middle|ring|pinky|finger/.test(n)) return "arm" + side;
    if (/leg|thigh|knee|calf|foot|toe/.test(n)) return "leg" + side;
    if (/head|neck|eye|jaw/.test(n)) return "head";
    if (!n || /hips|spine|chest|pelvis|root/.test(n)) return "body";
    return n.replace(/[\d_.]+$/, "") || "body"; // tail1..3 -> one "tail" part
  }

  // Per hidden texel: body-part id from the skin weights (null when the mesh is not skinned)
  function hfTexelGroups(m, mask) {
    const W = m.texWidth;
    const H = m.texHeight;
    const vg = new Int16Array(m.totalVerts).fill(-1);
    const ids = new Map();
    for (const rec of m.meshRecords) {
      const mesh = rec.mesh;
      const g = mesh && mesh.geometry;
      const si = g && g.attributes.skinIndex;
      const sw = g && g.attributes.skinWeight;
      if (!mesh || !mesh.isSkinnedMesh || !mesh.skeleton || !si || !sw) continue;
      const bones = mesh.skeleton.bones;
      const isz = si.itemSize || 4;
      const wsz = sw.itemSize || 4;
      for (let i = 0; i < rec.vertexCount; i++) {
        let best = -1;
        let bw = -Infinity;
        for (let k = 0; k < Math.min(isz, wsz); k++) {
          const w = sw.array[i * wsz + k];
          if (w > bw) {
            bw = w;
            best = si.array[i * isz + k];
          }
        }
        const key = hfBoneGroup(bones[best] ? bones[best].name : "");
        let id = ids.get(key);
        if (id === undefined) {
          id = ids.size;
          ids.set(key, id);
        }
        vg[rec.vertexOffset + i] = id;
      }
    }
    if (ids.size < 2) return null;
    const groups = new Int16Array(W * H).fill(-1);
    for (const t of m.triData) {
      if (!t.hasUV) continue;
      const den = (t.v1 - t.v2) * (t.u0 - t.u2) + (t.u2 - t.u1) * (t.v0 - t.v2);
      if (Math.abs(den) < 1e-9) continue;
      const x0 = Math.max(0, Math.floor(Math.min(t.u0, t.u1, t.u2)));
      const x1 = Math.min(W - 1, Math.ceil(Math.max(t.u0, t.u1, t.u2)));
      const y0 = Math.max(0, Math.floor(Math.min(t.v0, t.v1, t.v2)));
      const y1 = Math.min(H - 1, Math.ceil(Math.max(t.v0, t.v1, t.v2)));
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const idx = y * W + x;
          if (!mask[idx] || groups[idx] >= 0) continue;
          const px = x + 0.5;
          const py = y + 0.5;
          const w0 = ((t.v1 - t.v2) * (px - t.u2) + (t.u2 - t.u1) * (py - t.v2)) / den;
          const w1 = ((t.v2 - t.v0) * (px - t.u2) + (t.u0 - t.u2) * (py - t.v2)) / den;
          const w2 = 1 - w0 - w1;
          if (w0 < -0.02 || w1 < -0.02 || w2 < -0.02) continue;
          const gv = w0 >= w1 && w0 >= w2 ? t.gv0 : w1 >= w2 ? t.gv1 : t.gv2;
          groups[idx] = vg[gv];
        }
      }
    }
    // Hidden texels no triangle centre landed on take a neighbour's part
    for (let pass = 0; pass < 3; pass++) {
      let left = 0;
      for (let idx = 0; idx < W * H; idx++) {
        if (!mask[idx] || groups[idx] >= 0) continue;
        const x = idx % W;
        const nb = [x > 0 ? idx - 1 : -1, x + 1 < W ? idx + 1 : -1, idx - W, idx + W];
        let gsel = -1;
        for (let k = 0; k < 4 && gsel < 0; k++) {
          if (nb[k] >= 0 && nb[k] < W * H && groups[nb[k]] >= 0) gsel = groups[nb[k]];
        }
        if (gsel >= 0) groups[idx] = gsel;
        else left++;
      }
      if (!left) break;
    }
    return groups;
  }

  // Connected hidden regions (UV 4-neighbours + seam links, the bucket fill's graph; with `groups`
  // not across body parts) as CSR lists: region r = order[offsets[r] .. offsets[r + 1]).
  function hfLabel(m, mask, groups) {
    const W = m.texWidth;
    const H = m.texHeight;
    const N = W * H;
    const seams = m.bucketCache ? m.bucketCache.seamNeighbors : null;
    const joins = (a, b) => mask[b] && labels[b] < 0 && (!groups || groups[a] === groups[b]);
    const labels = new Int32Array(N).fill(-1);
    const queue = new Int32Array(N);
    const sizes = [];
    let regions = 0;
    let total = 0;
    for (let s = 0; s < N; s++) {
      if (!mask[s] || labels[s] >= 0) continue;
      const lab = regions++;
      let head = 0;
      let tail = 0;
      queue[tail++] = s;
      labels[s] = lab;
      while (head < tail) {
        const c = queue[head++];
        const x = c % W;
        const y = (c - x) / W;
        const nbs = [x > 0 ? c - 1 : -1, x + 1 < W ? c + 1 : -1, y > 0 ? c - W : -1, y + 1 < H ? c + W : -1];
        for (let k = 0; k < 4; k++) {
          const nb = nbs[k];
          if (nb >= 0 && joins(c, nb)) {
            labels[nb] = lab;
            queue[tail++] = nb;
          }
        }
        const links = seams ? seams.get(c) : null;
        if (links) {
          for (let k = 0; k < links.length; k++) {
            const nb = links[k];
            if (joins(c, nb)) {
              labels[nb] = lab;
              queue[tail++] = nb;
            }
          }
        }
      }
      sizes.push(tail);
      total += tail;
    }
    const offsets = new Int32Array(regions + 1);
    for (let r = 0; r < regions; r++) offsets[r + 1] = offsets[r] + sizes[r];
    const cursor = offsets.slice(0, regions);
    const order = new Int32Array(total);
    for (let i = 0; i < N; i++) {
      const l = labels[i];
      if (l >= 0) order[cursor[l]++] = i;
    }
    return { labels, order, offsets, regions, total };
  }

  function hfBuild(m, mask, source) {
    const W = m.texWidth;
    const H = m.texHeight;
    const N = W * H;
    const bc = ensureBucketCache(m); // seam links for hfLabel
    const groups = hfTexelGroups(m, mask);
    const part = hfLabel(m, mask, groups);
    const all = groups ? hfLabel(m, mask, null) : part;
    let island = 0;
    if (bc && bc.uvValidMask) for (let i = 0; i < N; i++) island += bc.uvValidMask[i] ? 1 : 0;

    const texData = new Uint8Array(N * 4);
    for (let i = 0; i < N; i++) {
      if (mask[i]) texData[i * 4 + 1] = 255;
      texData[i * 4 + 3] = 255;
    }
    const tex = new THREE.DataTexture(texData, W, H, THREE.RGBAFormat);
    tex.magFilter = THREE.NearestFilter;
    tex.minFilter = THREE.NearestFilter;
    tex.generateMipmaps = false;
    tex.flipY = !!(m.paintTexture && m.paintTexture.flipY); // same row order as the paint canvas
    tex.needsUpdate = true;

    Object.assign(hiddenFill, {
      status: "ready",
      message: "",
      source,
      part,
      all,
      byPart: !!groups,
      regions: part.regions,
      total: part.total,
      island: island || part.total,
      tex,
      texData,
      hovered: null,
      hoverKey: "",
    });
    hfNotify();
  }

  function hfTexelFromUv(m, uvx, uvy) {
    const W = m.texWidth;
    const H = m.texHeight;
    const v = m.paintTexture && m.paintTexture.flipY ? 1 - uvy : uvy;
    const px = Math.max(0, Math.min(W - 1, Math.floor(uvx * W)));
    const py = Math.max(0, Math.min(H - 1, Math.floor(v * H)));
    return { px, py };
  }

  // Hidden texel at (px, py), or one of its 8 neighbours when that texel itself is gutter
  function hfSeedAt(m, px, py) {
    const W = m.texWidth;
    const H = m.texHeight;
    const labels = hiddenFill.part.labels;
    const idx = py * W + px;
    if (labels[idx] >= 0) return idx;
    const bc = m.bucketCache;
    if (bc && bc.uvValidMask && bc.uvValidMask[idx]) return -1; // a seen texel: not hidden
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const nx = px + dx;
        const ny = py + dy;
        if (nx >= 0 && nx < W && ny >= 0 && ny < H && labels[ny * W + nx] >= 0) return ny * W + nx;
      }
    }
    return -1;
  }

  // What a click at `seed` takes. mode "part": the hidden region within this body part (default);
  // "all": the whole connected hidden region (Ctrl); "patch": only the texels of the part region
  // connected to the seed in the seed's current color (Shift), e.g. one wrong-material patch.
  function hfRegion(m, seed, mode) {
    const L = mode === "all" ? hiddenFill.all : hiddenFill.part;
    const lab = L.labels[seed];
    const all = L.order.subarray(L.offsets[lab], L.offsets[lab + 1]);
    if (mode !== "patch") return { pixels: all, key: `${mode === "all" ? "a" : "r"}${lab}` };
    const W = m.texWidth;
    const H = m.texHeight;
    const labels = L.labels;
    const d = m.liveImageData.data;
    const sr = d[seed * 4];
    const sg = d[seed * 4 + 1];
    const sb = d[seed * 4 + 2];
    const tol = 10;
    const same = (i) =>
      Math.abs(d[i * 4] - sr) <= tol && Math.abs(d[i * 4 + 1] - sg) <= tol && Math.abs(d[i * 4 + 2] - sb) <= tol;
    const seams = m.bucketCache ? m.bucketCache.seamNeighbors : null;
    const seenSet = new Set([seed]);
    const out = [seed];
    let minIdx = seed;
    for (let h = 0; h < out.length; h++) {
      const c = out[h];
      const x = c % W;
      const y = (c - x) / W;
      const nbs = [x > 0 ? c - 1 : -1, x + 1 < W ? c + 1 : -1, y > 0 ? c - W : -1, y + 1 < H ? c + W : -1];
      const links = seams ? seams.get(c) : null;
      if (links) for (let k = 0; k < links.length; k++) nbs.push(links[k]);
      for (let k = 0; k < nbs.length; k++) {
        const nb = nbs[k];
        if (nb < 0 || seenSet.has(nb) || labels[nb] !== lab || !same(nb)) continue;
        seenSet.add(nb);
        out.push(nb);
        if (nb < minIdx) minIdx = nb;
      }
    }
    return { pixels: Int32Array.from(out), key: `p${lab}:${minIdx}` };
  }

  function hfModeOf(e) {
    if (!e) return "part";
    return e.shiftKey ? "patch" : e.ctrlKey || e.metaKey ? "all" : "part";
  }

  // Everything a click at `hit` would recolor: {pixels: [Int32Array...], key} or null
  function hfTargets(m, hit, mode) {
    if (!hfReady() || !hit || !hit.uv) return null;
    const { px, py } = hfTexelFromUv(m, hit.uv.x, hit.uv.y);
    const seed = hfSeedAt(m, px, py);
    if (seed < 0) return null;
    const main = hfRegion(m, seed, mode);
    const res = { pixels: [main.pixels], key: main.key };
    if (brush.mirrorX) {
      const { pLocal, nLocal } = hitToGlbSpace(hit);
      const mUV = findClosestSurfaceUV(
        m,
        new THREE.Vector3(2 * brush.mirrorPlaneX - pLocal.x, pLocal.y, pLocal.z),
        new THREE.Vector3(-nLocal.x, nLocal.y, nLocal.z)
      );
      const mSeed = mUV ? hfSeedAt(m, mUV.px, mUV.py) : -1;
      if (mSeed >= 0) {
        const mir = hfRegion(m, mSeed, mode);
        if (mir.key !== main.key) {
          res.pixels.push(mir.pixels);
          res.key += `|${mir.key}`;
        }
      }
    }
    return res;
  }

  function hfSetHover(targets) {
    const key = targets ? targets.key : "";
    if (key === hiddenFill.hoverKey) return;
    const td = hiddenFill.texData;
    if (td && hiddenFill.tex) {
      if (hiddenFill.hovered) {
        for (const arr of hiddenFill.hovered) for (let i = 0; i < arr.length; i++) td[arr[i] * 4] = 0;
      }
      if (targets) {
        for (const arr of targets.pixels) for (let i = 0; i < arr.length; i++) td[arr[i] * 4] = 255;
      }
      hiddenFill.tex.needsUpdate = true;
    }
    hiddenFill.hovered = targets ? targets.pixels : null;
    hiddenFill.hoverKey = key;
    hfSyncUniforms();
  }

  // Hover tint for the Fill tool's Hidden mode (null hit clears it). `mods`: the pointer / key event
  function hfHover(hit, mods = null) {
    const active = !!hit && brush.tool === "bucket" && brush.fillMode === "hidden" && !spaceHeld && hfReady();
    hiddenFill.lastHit = active ? hit : null;
    if (!active) {
      hfSetHover(null);
      return;
    }
    const mode = hfModeOf(mods);
    // Patch hover: still inside the patch shown -> nothing to recompute
    if (mode === "patch" && hiddenFill.hoverKey.startsWith("p") && hiddenFill.texData) {
      const { px, py } = hfTexelFromUv(editModel, hit.uv.x, hit.uv.y);
      if (hiddenFill.texData[(py * editModel.texWidth + px) * 4] === 255) return;
    }
    hfSetHover(hfTargets(editModel, hit, mode));
  }

  // Shift / Ctrl change what a click takes: re-tint without waiting for the mouse to move
  if (typeof window !== "undefined" && window.addEventListener) {
    const reHover = (e) => {
      if ((e.key === "Shift" || e.key === "Control" || e.key === "Meta") && hiddenFill.lastHit) {
        hfHover(hiddenFill.lastHit, e);
      }
    };
    window.addEventListener("keydown", reHover);
    window.addEventListener("keyup", reHover);
  }

  function hfApplyFill(m, hit, mode) {
    if (!m || !m.paintCtx || !m.liveImageData) return false;
    if (!hfReady()) {
      ensureHiddenMask().then((ok) => {
        if (!ok && typeof LiteViewer.onEditMessage === "function") LiteViewer.onEditMessage(hiddenFill.message);
      });
      if (hiddenFill.status === "loading" && typeof LiteViewer.onEditMessage === "function") {
        LiteViewer.onEditMessage("Still finding the hidden areas, try again in a moment.");
      }
      return false;
    }
    const t = hfTargets(m, hit, mode);
    if (!t) {
      if (typeof LiteViewer.onEditMessage === "function") {
        LiteViewer.onEditMessage("Hover to find a hatched patch, then click it.");
      }
      return false;
    }
    const W = m.texWidth;
    const H = m.texHeight;
    const liveData = m.liveImageData.data;
    const baseData = new Uint8ClampedArray(liveData);
    const [br, bg, bb] = parseHexRgb(brush.color);
    const fillClear = !!brush.fillClear; // PAINT-ALPHA
    const filled = [];
    const dirtyBox = { minX: W, maxX: -1, minY: H, maxY: -1 };
    for (const arr of t.pixels) {
      for (let i = 0; i < arr.length; i++) {
        const pidx = arr[i];
        const off = pidx * 4;
        if (fillClear) {
          liveData[off + 3] = 0;
        } else {
          liveData[off] = br;
          liveData[off + 1] = bg;
          liveData[off + 2] = bb;
          liveData[off + 3] = 255;
        }
        filled.push(pidx);
        const x = pidx % W;
        const y = (pidx - x) / W;
        if (x < dirtyBox.minX) dirtyBox.minX = x;
        if (x > dirtyBox.maxX) dirtyBox.maxX = x;
        if (y < dirtyBox.minY) dirtyBox.minY = y;
        if (y > dirtyBox.maxY) dirtyBox.maxY = y;
      }
    }
    if (filled.length === 0) return false;
    const bc = ensureBucketCache(m);
    if (bc) dilateGutterPixels(W, H, liveData, baseData, bc.uvValidMask, filled, dirtyBox, 2);
    m.paintCtx.putImageData(
      m.liveImageData,
      0,
      0,
      dirtyBox.minX,
      dirtyBox.minY,
      dirtyBox.maxX - dirtyBox.minX + 1,
      dirtyBox.maxY - dirtyBox.minY + 1
    );
    if (m.paintTexture) m.paintTexture.needsUpdate = true;
    m.paletteDirty = true;
    if (!m.hasRealTexture) {
      m.hasRealTexture = true;
      applyMaterialState();
    }
    syncCutoutMaterial(m); // PAINT-ALPHA
    pushUndoEntry(m, { kind: "paint", before: baseData, after: new Uint8ClampedArray(liveData) });
    hfSetHover(null); // the patch colors changed; the next move re-tints
    return true;
  }

  function hfSetFillMode(mode) {
    if (mode !== "color" && mode !== "hidden") return;
    if (brush.fillMode === mode) return;
    brush.fillMode = mode;
    if (mode === "hidden") ensureHiddenMask();
    else hfSetHover(null);
    hfNotify();
  }

  function setShowHiddenAreas(on) {
    hiddenFill.show = !!on;
    if (hiddenFill.show) ensureHiddenMask();
    hfNotify();
    return hiddenFill.show;
  }
  /* ==== /HIDDEN-FILL ==== */

