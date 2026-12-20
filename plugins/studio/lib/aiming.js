// 3D spatial aiming for the agent: `view_3d`, `pick_3d`, and the "top" / "under" preview views.
// GLB scene parsing (nodes, skins, animations), an orthographic z-buffer rasterizer with
// deterministic tie-breaks, the exact ray picker, focus framing, overlays and the unseen-texel mask.
// Data comes from the open project
// through `files` (see project_files.js); pictures are decoded/encoded by the kernel.

import { decodeRgba, toU8 } from "./images.js";
import { requireVariant, variantAssetId, variantMeshes, readAsset } from "./project_files.js";

export const BG_RGB = [36, 36, 42];
export const VALID_OVERLAYS = ["none", "wireframe", "hidden", "parts", "joints", "uv_grid"];
export const VALID_COORDS = ["norm", "normalized", "px"];
export const NAMED_REGIONS = ["head", "hands", "torso", "feet"];
export const NAMED_DETAIL_KEYS = ["head", "face", "hands", "feet"];
export const RASTER_CHUNK = 2_000_000;
export const MESH_KINDS = ["hp", "lp", "baked_raw", "final", "rigged"];

export const PART_PALETTE = [
  [92, 168, 255],
  [255, 146, 72],
  [104, 218, 132],
  [242, 98, 146],
  [186, 132, 255],
  [248, 214, 84],
  [78, 214, 214],
  [255, 112, 96],
  [164, 218, 88],
  [224, 156, 218],
];

function badRequest(message) {
  return new ActionError(message, { code: "bad_request", status: 400 });
}

function notFound(message) {
  return new ActionError(message, { code: "not_found", status: 404 });
}

function isCancel(e) {
  return e instanceof ActionError && e.code === "cancelled";
}

// ---------------------------------------------------------------------------------------------
// Number formatting the answers depend on

/** `a` modulo 1.0, never negative. */
export function pyMod1(a) {
  let m = a % 1.0;
  if (m !== 0 && m < 0) m += 1.0;
  return m;
}

/** `x` rounded to `n` decimals for the answer's numbers (no -0). */
export function pyRound(x, n) {
  const v = Number(Number(x).toFixed(n));
  return v === 0 ? 0 : v;
}

/** A float as text with a decimal point: 35.0 -> "35.0". */
export function pyFloatStr(x) {
  const v = Number(x);
  return Number.isInteger(v) ? v.toFixed(1) : String(v);
}

/** A list of strings in quotes: ['a', 'b']. */
export function pyListRepr(items) {
  return `[${items.map((s) => (typeof s === "string" ? `'${s}'` : String(s))).join(", ")}]`;
}

function roundHalfEven(x) {
  const r = Math.round(x);
  if (Math.abs(x % 1) === 0.5) return 2 * Math.round(x / 2);
  return r;
}

function npLerp(a, b, t) {
  const d = b - a;
  return t >= 0.5 ? b - d * (1 - t) : a + d * t;
}

/** numpy `np.percentile(values, q)` (linear) of a plain number array. */
export function percentile(values, q) {
  const a = Float64Array.from(values).sort();
  const n = a.length;
  if (n === 0) return NaN;
  const virt = (n - 1) * (q / 100);
  const lo = Math.floor(virt);
  const hi = Math.min(lo + 1, n - 1);
  return npLerp(a[lo], a[hi], virt - lo);
}

/** numpy `np.median`. */
export function median(values) {
  const a = Float64Array.from(values).sort();
  const n = a.length;
  if (n === 0) return NaN;
  const m = n >> 1;
  return n % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

// ---------------------------------------------------------------------------------------------
// Transform & GLB scene parsing (nodes, skins, animations, textures)

function mat4Identity() {
  const m = new Float64Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

function mat4Mul(a, b) {
  const o = new Float64Array(16);
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      o[i * 4 + j] = a[i * 4] * b[j] + a[i * 4 + 1] * b[4 + j] + a[i * 4 + 2] * b[8 + j] + a[i * 4 + 3] * b[12 + j];
    }
  }
  return o;
}

/** Column-major glTF matrix (16 numbers) -> row-major. */
function mat4FromColumnMajor(m, off = 0) {
  const o = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[r * 4 + c] = Number(m[off + c * 4 + r]);
  return o;
}

export function quatToMat3(q) {
  let x = Number(q[0]), y = Number(q[1]), z = Number(q[2]), w = Number(q[3]);
  const n = Math.sqrt(x * x + y * y + z * z + w * w) + 1e-12;
  x /= n; y /= n; z /= n; w /= n;
  return [
    1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
    2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
    2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y),
  ];
}

/** Node translation/rotation/scale to a 4x4 matrix (it scales the rotation's rows by s). */
export function trsToMat4(t, r, s) {
  const rm = quatToMat3(r);
  const m = mat4Identity();
  for (let c = 0; c < 3; c++) {
    m[c] = rm[c] * Number(s[0]);
    m[4 + c] = rm[3 + c] * Number(s[1]);
    m[8 + c] = rm[6 + c] * Number(s[2]);
  }
  m[3] = Number(t[0]);
  m[7] = Number(t[1]);
  m[11] = Number(t[2]);
  return m;
}

export function quatSlerp(a, b, t) {
  const norm = (q) => {
    const n = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) + 1e-12;
    return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
  };
  const qa = norm(a.map(Number));
  let qb = norm(b.map(Number));
  let dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
  if (dot < 0.0) {
    qb = qb.map((v) => -v);
    dot = -dot;
  }
  if (dot > 0.9995) {
    return norm(qa.map((v, i) => v + t * (qb[i] - v)));
  }
  const theta0 = Math.acos(Math.min(Math.max(dot, -1.0), 1.0));
  const theta = theta0 * t;
  const sinTheta = Math.sin(theta);
  const sinTheta0 = Math.sin(theta0);
  const s0 = Math.cos(theta) - (dot * sinTheta) / sinTheta0;
  const s1 = sinTheta / sinTheta0;
  return qa.map((v, i) => s0 * v + s1 * qb[i]);
}

/** Samples an animation track: `times` and `values` are accessors ({data, ncomp, count}). */
export function sampleTrack(times, values, interp, t, isRot) {
  const n = times.count;
  if (n === 0 || values.count === 0) return isRot ? [0.0, 0.0, 0.0, 1.0] : [0.0, 0.0, 0.0];
  const total = values.data.length;
  let row;
  if (interp === "CUBICSPLINE" && values.count === n * 3) {
    const w = total / (n * 3);
    row = (i) => Array.from(values.data.subarray((i * 3 + 1) * w, (i * 3 + 2) * w));
  } else {
    const w = Math.floor(total / n);
    row = (i) => Array.from(values.data.subarray(i * w, (i + 1) * w));
  }
  const tm = times.data;
  if (n === 1 || t <= tm[0]) return row(0);
  if (t >= tm[n - 1]) return row(n - 1);
  let right = 0;
  while (right < n && tm[right] <= t) right++;
  const idx = Math.max(0, right - 1);
  if (interp === "STEP" || idx >= n - 1) return row(idx);
  const dt = tm[idx + 1] - tm[idx];
  const u = dt > 1e-9 ? (t - tm[idx]) / dt : 0.0;
  const a = row(idx);
  const b = row(idx + 1);
  if (isRot) return quatSlerp(a, b, u);
  return a.map((v, i) => (1.0 - u) * v + u * b[i]);
}

const GLB_MAGIC = [0x67, 0x6c, 0x54, 0x46];

/** (gltf JSON, BIN chunk) of a GLB (parsed). */
export function parseGlb(raw) {
  const u8 = toU8(raw);
  if (u8.length < 20 || GLB_MAGIC.some((b, i) => u8[i] !== b)) throw badRequest("Not a valid GLB file.");
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const jLen = dv.getUint32(12, true);
  const isJson = u8[16] === 0x4a && u8[17] === 0x53 && u8[18] === 0x4f && u8[19] === 0x4e;
  if (!isJson || 20 + jLen > u8.length) throw badRequest("Corrupt GLB JSON chunk.");
  let gltf;
  try {
    gltf = JSON.parse(new TextDecoder("utf-8").decode(u8.subarray(20, 20 + jLen)));
  } catch (e) {
    throw badRequest(`GLB JSON: ${e && e.message ? e.message : e}`);
  }
  if (!gltf || typeof gltf !== "object" || Array.isArray(gltf)) throw badRequest("GLB JSON: not an object.");
  const bOff = 20 + jLen;
  let bin = new Uint8Array(0);
  if (bOff + 8 <= u8.length && u8[bOff + 4] === 0x42 && u8[bOff + 5] === 0x49 && u8[bOff + 6] === 0x4e && u8[bOff + 7] === 0) {
    const bLen = dv.getUint32(bOff, true);
    bin = u8.subarray(bOff + 8, Math.min(bOff + 8 + bLen, u8.length));
  }
  return { gltf, bin };
}

const COMPONENTS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const DTYPES = {
  5120: Int8Array,
  5121: Uint8Array,
  5122: Int16Array,
  5123: Uint16Array,
  5125: Uint32Array,
  5126: Float32Array,
};

/** Reads a glTF accessor: {data (flat typed array), ncomp, count} or null. */
export function readAccessor(gltf, bin, idx) {
  const accessors = gltf.accessors || [];
  const views = gltf.bufferViews || [];
  if (!Number.isInteger(idx) || idx < 0 || idx >= accessors.length) return null;
  const acc = accessors[idx] || {};
  const bvIdx = acc.bufferView;
  if (bvIdx === undefined || bvIdx === null || bvIdx < 0 || bvIdx >= views.length) return null;
  const bv = views[bvIdx] || {};
  const cnt = Math.trunc(Number(acc.count || 0));
  if (cnt <= 0) return null;
  const off = Math.trunc(Number(bv.byteOffset || 0)) + Math.trunc(Number(acc.byteOffset || 0));
  const ctype = Math.trunc(Number(acc.componentType || 0));
  const ncomp = COMPONENTS[String(acc.type || "SCALAR")];
  const Ctor = DTYPES[ctype];
  if (ncomp === undefined || Ctor === undefined) return null;
  const stride = Math.trunc(Number(bv.byteStride || 0));
  const itemSz = Ctor.BYTES_PER_ELEMENT * ncomp;
  const needed = (cnt - 1) * (stride ? stride : itemSz) + itemSz;
  if (off < 0 || off + needed > bin.length) return null;
  const raw = new Uint8Array(cnt * itemSz);
  if (stride && stride !== itemSz) {
    for (let i = 0; i < cnt; i++) raw.set(bin.subarray(off + i * stride, off + i * stride + itemSz), i * itemSz);
  } else {
    raw.set(bin.subarray(off, off + cnt * itemSz));
  }
  let data = new Ctor(raw.buffer);
  if (acc.normalized && ctype !== 5126) {
    const f = new Float32Array(data.length);
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (ctype === 5120) f[i] = Math.max(v / 127.0, -1.0);
      else if (ctype === 5121) f[i] = v / 255.0;
      else if (ctype === 5122) f[i] = Math.max(v / 32767.0, -1.0);
      else if (ctype === 5123) f[i] = v / 65535.0;
      else f[i] = v;
    }
    data = f;
  }
  return { data, ncomp, count: cnt };
}

/** The GLB's texture as RGBA: the base colour atlas with its cutout mask,
 *  else the first image that decodes. */
function decodeGlbRgba(ctx, glb, gltf, bin) {
  try {
    const res = ctx.kernels.mesh_base_texture({ mesh: glb.blob });
    if (res && res.blob) {
      const img = decodeRgba(ctx, res.blob);
      const px = img.data;
      let anyClear = false;
      for (let i = 3; i < px.length; i += 4) {
        if (px[i] < 128) {
          anyClear = true;
          break;
        }
      }
      for (let i = 3; i < px.length; i += 4) px[i] = anyClear ? (px[i] < 128 ? 0 : 255) : 255;
      return img;
    }
  } catch (e) {
    if (isCancel(e)) throw e;
  }
  const views = gltf.bufferViews || [];
  for (const imgDef of gltf.images || []) {
    const bvIdx = imgDef && imgDef.bufferView;
    if (Number.isInteger(bvIdx) && bvIdx >= 0 && bvIdx < views.length) {
      const bv = views[bvIdx] || {};
      const off = Math.trunc(Number(bv.byteOffset || 0));
      const ln = Math.trunc(Number(bv.byteLength || 0));
      if (off >= 0 && off + ln <= bin.length && ln > 0) {
        try {
          return decodeRgba(ctx, bin.slice(off, off + ln));
        } catch (e) {
          if (isCancel(e)) throw e;
        }
      }
    }
  }
  return null;
}

/**
 * Parse a GLB into world-space vertices, faces, UVs, RGBA atlas, clips, and skeleton joints.
 * `glb` = {bytes, blob}.
 */
export function parseGlbScene(ctx, glb, { clip = null, clipFrac = 0.5 } = {}) {
  const { gltf, bin } = parseGlb(glb.bytes);
  const nodesJson = gltf.nodes || [];
  const nNodes = nodesJson.length;

  const clipsJson = gltf.animations || [];
  const clipNames = clipsJson.map((a, i) => String((a && a.name) || `clip_${i}`));
  if (clip !== null && clip !== undefined && !clipNames.includes(clip)) {
    throw badRequest(`Clip '${clip}' not found in mesh (available: ${pyListRepr(clipNames)}).`);
  }

  const nodeT = [];
  const nodeR = [];
  const nodeS = [];
  const nodeM = [];
  const parents = new Array(nNodes).fill(-1);
  for (let ni = 0; ni < nNodes; ni++) {
    const nd = nodesJson[ni] || {};
    const t = nd.translation;
    const r = nd.rotation;
    const s = nd.scale;
    const m = nd.matrix;
    nodeT.push(Array.isArray(t) && t.length >= 3 ? [Number(t[0]), Number(t[1]), Number(t[2])] : [0.0, 0.0, 0.0]);
    nodeR.push(Array.isArray(r) && r.length >= 4 ? [Number(r[0]), Number(r[1]), Number(r[2]), Number(r[3])] : [0.0, 0.0, 0.0, 1.0]);
    nodeS.push(Array.isArray(s) && s.length >= 3 ? [Number(s[0]), Number(s[1]), Number(s[2])] : [1.0, 1.0, 1.0]);
    nodeM.push(Array.isArray(m) && m.length === 16 ? mat4FromColumnMajor(m) : null);
    for (const ch of nd.children || []) {
      if (Number.isInteger(ch) && ch >= 0 && ch < nNodes) parents[ch] = ni;
    }
  }

  if (clip !== null && clip !== undefined) {
    const anim = clipsJson[clipNames.indexOf(clip)] || {};
    let dur = 0.0;
    const parsed = [];
    for (const smp of anim.samplers || []) {
      const tArr = readAccessor(gltf, bin, smp.input);
      const vArr = readAccessor(gltf, bin, smp.output);
      const interp = String(smp.interpolation || "LINEAR");
      if (tArr !== null && tArr.count > 0) {
        for (let i = 0; i < tArr.data.length; i++) dur = Math.max(dur, tArr.data[i]);
      }
      parsed.push([tArr, vArr, interp]);
    }
    const sampleT = Math.min(Math.max(Number(clipFrac), 0.0), 1.0) * dur;
    for (const ch of anim.channels || []) {
      const tgt = ch.target || {};
      const ni = tgt.node;
      const si = ch.sampler;
      if (!(Number.isInteger(ni) && ni >= 0 && ni < nNodes && Number.isInteger(si) && si >= 0 && si < parsed.length)) continue;
      const [tArr, vArr, interp] = parsed[si];
      if (tArr === null || vArr === null) continue;
      if (tgt.path === "translation") {
        nodeT[ni] = sampleTrack(tArr, vArr, interp, sampleT, false).slice(0, 3);
        nodeM[ni] = null;
      } else if (tgt.path === "rotation") {
        nodeR[ni] = sampleTrack(tArr, vArr, interp, sampleT, true).slice(0, 4);
        nodeM[ni] = null;
      } else if (tgt.path === "scale") {
        nodeS[ni] = sampleTrack(tArr, vArr, interp, sampleT, false).slice(0, 3);
        nodeM[ni] = null;
      }
    }
  }

  const localMats = [];
  for (let i = 0; i < nNodes; i++) localMats.push(nodeM[i] !== null ? nodeM[i] : trsToMat4(nodeT[i], nodeR[i], nodeS[i]));
  const worldMats = [];
  for (let i = 0; i < nNodes; i++) worldMats.push(mat4Identity());
  const visited = new Array(nNodes).fill(false);
  const evalWorld = (ni) => {
    if (visited[ni]) return worldMats[ni];
    visited[ni] = true;
    const p = parents[ni];
    worldMats[ni] = p >= 0 ? mat4Mul(evalWorld(p), localMats[ni]) : localMats[ni];
    return worldMats[ni];
  };
  for (let ni = 0; ni < nNodes; ni++) evalWorld(ni);

  // Skins & joints
  const skinMats = [];
  const joints = [];
  for (const sk of gltf.skins || []) {
    const jnodes = (sk.joints || []).filter((j) => Number.isInteger(j) && j >= 0 && j < nNodes);
    const ibm = readAccessor(gltf, bin, sk.inverseBindMatrices);
    const jmats = [];
    for (let ji = 0; ji < Math.max(jnodes.length, 1); ji++) jmats.push(new Float64Array(16));
    jnodes.forEach((jn, ji) => {
      const inv = ibm !== null && ji < ibm.count ? mat4FromColumnMajor(ibm.data, ji * 16) : mat4Identity();
      jmats[ji] = mat4Mul(worldMats[jn], inv);
    });
    skinMats.push(jmats);
    if (!joints.length && jnodes.length) {
      const jset = new Map(jnodes.map((jn, idx) => [jn, idx]));
      jnodes.forEach((jn, ji) => {
        const rawName = String((nodesJson[jn] && nodesJson[jn].name) || `joint_${ji}`);
        const cleanName = rawName.startsWith("mixamorig:") ? rawName.slice("mixamorig:".length) : rawName;
        const wm = worldMats[jn];
        let pNode = parents[jn];
        while (pNode >= 0 && !jset.has(pNode)) pNode = parents[pNode];
        joints.push({
          name: cleanName,
          raw_name: rawName,
          pos: [wm[3], wm[7], wm[11]],
          parent_idx: jset.has(pNode) ? jset.get(pNode) : null,
        });
      });
    }
  }

  const materials = gltf.materials || [];
  const meshesJson = gltf.meshes || [];
  const instances = [];
  const seen = new Set();
  nodesJson.forEach((nd, ni) => {
    const mi = nd && nd.mesh;
    if (Number.isInteger(mi) && mi >= 0 && mi < meshesJson.length) {
      const si = nd.skin;
      instances.push([mi, ni, Number.isInteger(si) && si >= 0 && si < skinMats.length ? si : null]);
      seen.add(mi);
    }
  });
  for (let mi = 0; mi < meshesJson.length; mi++) if (!seen.has(mi)) instances.push([mi, null, null]);

  const posParts = [];
  const uvParts = [];
  const faceParts = [];
  const faceFlags = [];
  let anyUvs = false;
  let vOffset = 0;
  let nVerts = 0;
  let nFaces = 0;
  for (const [mi, ni, skinIdx] of instances) {
    const wmat = ni !== null ? worldMats[ni] : mat4Identity();
    for (const prim of (meshesJson[mi] && meshesJson[mi].primitives) || []) {
      const mode = prim.mode === undefined ? 4 : Math.trunc(Number(prim.mode));
      if (mode !== 4) continue;
      const attrs = prim.attributes || {};
      const pos = readAccessor(gltf, bin, attrs.POSITION);
      if (pos === null || pos.count === 0) continue;
      const nv = Math.floor(pos.data.length / 3);
      const pw = new Float32Array(nv * 3);
      let skinned = false;
      if (skinIdx !== null) {
        const jAcc = readAccessor(gltf, bin, attrs.JOINTS_0);
        const wAcc = readAccessor(gltf, bin, attrs.WEIGHTS_0);
        const smats = skinMats[skinIdx];
        if (jAcc !== null && wAcc !== null && jAcc.count === nv && wAcc.count === nv) {
          skinned = true;
          const last = smats.length - 1;
          for (let v = 0; v < nv; v++) {
            const ww = [0, 0, 0, 0];
            let wsum = 0;
            for (let k = 0; k < 4; k++) {
              ww[k] = Math.fround(wAcc.data[v * 4 + k]);
              wsum = Math.fround(wsum + ww[k]);
            }
            if (wsum > 1e-8) {
              for (let k = 0; k < 4; k++) ww[k] = ww[k] / Math.max(wsum, 1e-8);
            } else {
              ww[0] = 1.0; ww[1] = 0.0; ww[2] = 0.0; ww[3] = 0.0;
            }
            const x = pos.data[v * 3], y = pos.data[v * 3 + 1], z = pos.data[v * 3 + 2];
            let ox = 0, oy = 0, oz = 0;
            for (let k = 0; k < 4; k++) {
              const j = Math.min(Math.max(Math.trunc(jAcc.data[v * 4 + k]), 0), last);
              const m = smats[j];
              ox += ww[k] * (m[0] * x + m[1] * y + m[2] * z + m[3]);
              oy += ww[k] * (m[4] * x + m[5] * y + m[6] * z + m[7]);
              oz += ww[k] * (m[8] * x + m[9] * y + m[10] * z + m[11]);
            }
            pw[v * 3] = ox; pw[v * 3 + 1] = oy; pw[v * 3 + 2] = oz;
          }
        }
      }
      if (!skinned) {
        const m = wmat;
        for (let v = 0; v < nv; v++) {
          const x = pos.data[v * 3], y = pos.data[v * 3 + 1], z = pos.data[v * 3 + 2];
          pw[v * 3] = m[0] * x + m[1] * y + m[2] * z + m[3];
          pw[v * 3 + 1] = m[4] * x + m[5] * y + m[6] * z + m[7];
          pw[v * 3 + 2] = m[8] * x + m[9] * y + m[10] * z + m[11];
        }
      }

      const uv = readAccessor(gltf, bin, attrs.TEXCOORD_0);
      let uvF;
      if (uv !== null && uv.count === nv) {
        uvF = Float32Array.from(uv.data.subarray(0, nv * 2));
        anyUvs = true;
      } else {
        uvF = new Float32Array(nv * 2);
      }

      const idx = readAccessor(gltf, bin, prim.indices);
      const flatLen = idx === null ? nv : idx.data.length;
      const nTri = Math.floor(flatLen / 3);
      if (nTri <= 0) continue;
      const f = new Int32Array(nTri * 3);
      for (let i = 0; i < nTri * 3; i++) f[i] = (idx === null ? i : idx.data[i]) + vOffset;

      const matIdx = prim.material;
      const mat = Number.isInteger(matIdx) && matIdx >= 0 && matIdx < materials.length ? materials[matIdx] || {} : {};
      const isMask = String(mat.alphaMode || "OPAQUE").toUpperCase() === "MASK";
      const cutoff = isMask ? Number(mat.alphaCutoff === undefined ? 0.5 : mat.alphaCutoff) : 0.0;
      const doubleSided = Boolean(mat.doubleSided);

      posParts.push(pw);
      uvParts.push(uvF);
      faceParts.push(f);
      faceFlags.push([nTri, isMask, cutoff, isMask && !doubleSided]);
      vOffset += nv;
      nVerts += nv;
      nFaces += nTri;
    }
  }

  const positions = new Float32Array(nVerts * 3);
  const uvs = new Float32Array(nVerts * 2);
  const faces = new Int32Array(nFaces * 3);
  const faceCutout = new Uint8Array(nFaces);
  const faceCutoff = new Float32Array(nFaces);
  const faceCull = new Uint8Array(nFaces);
  let pv = 0;
  let pf = 0;
  for (let i = 0; i < posParts.length; i++) {
    positions.set(posParts[i], pv * 3);
    uvs.set(uvParts[i], pv * 2);
    faces.set(faceParts[i], pf * 3);
    const [nTri, isMask, cutoff, cull] = faceFlags[i];
    faceCutout.fill(isMask ? 1 : 0, pf, pf + nTri);
    faceCutoff.fill(cutoff, pf, pf + nTri);
    faceCull.fill(cull ? 1 : 0, pf, pf + nTri);
    pv += posParts[i].length / 3;
    pf += nTri;
  }

  return {
    positions,
    uvs,
    has_uvs: anyUvs,
    faces,
    face_cutout: faceCutout,
    face_cutoff: faceCutoff,
    face_cull: faceCull,
    tex: decodeGlbRgba(ctx, glb, gltf, bin),
    clips: clipNames,
    joints,
  };
}

// ---------------------------------------------------------------------------------------------
// Variant context helpers: mesh selection, prop parts, character joints, unseen mask

/** The variant's mesh to use: [vid, kind, assetId]. */
export function chooseVariantMesh(ctx, files, variant, meshArg) {
  const vid = requireVariant(ctx, variant);
  const meshes = variantMeshes(files, vid);
  const want = String(meshArg || "auto").trim().toLowerCase();
  let chosen;
  if (want === "auto") {
    chosen = ["rigged", "final", "lp"].find((k) => k in meshes);
    if (chosen === undefined) {
      throw notFound(`No 3D mesh on outfit '${vid}' yet: run generate_mesh or import_mesh first.`);
    }
  } else {
    if (!MESH_KINDS.includes(want)) {
      throw badRequest(`Unknown mesh '${want}'. Use auto, lp, final, rigged, baked_raw, or hp.`);
    }
    if (!(want in meshes)) {
      const avail = Object.keys(meshes).sort();
      throw notFound(`No '${want}' mesh on outfit '${vid}'. Available: ${avail.length ? avail.join(", ") : "none"}.`);
    }
    chosen = want;
  }
  return [vid, chosen, meshes[chosen]];
}

/** Connected components over position-welded vertices: [vComp, n]. */
export function weldedComponents(positions, faces) {
  const nVerts = positions.length / 3;
  if (nVerts === 0 || faces.length === 0) return [new Int32Array(nVerts), 0];
  const q = new Float64Array(nVerts * 3);
  for (let i = 0; i < nVerts * 3; i++) q[i] = roundHalfEven(positions[i] * 1e5);
  const order = Array.from({ length: nVerts }, (_, i) => i);
  order.sort((a, b) => q[a * 3] - q[b * 3] || q[a * 3 + 1] - q[b * 3 + 1] || q[a * 3 + 2] - q[b * 3 + 2]);
  const inv = new Int32Array(nVerts);
  let nUnique = 0;
  for (let k = 0; k < nVerts; k++) {
    const i = order[k];
    if (k > 0) {
      const p = order[k - 1];
      if (q[i * 3] !== q[p * 3] || q[i * 3 + 1] !== q[p * 3 + 1] || q[i * 3 + 2] !== q[p * 3 + 2]) nUnique++;
    }
    inv[i] = nUnique;
  }
  nUnique++;
  const parent = new Int32Array(nUnique);
  for (let i = 0; i < nUnique; i++) parent[i] = i;
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  const union = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) {
      if (ra < rb) parent[rb] = ra;
      else parent[ra] = rb;
    }
  };
  const nf = faces.length / 3;
  // Join the edges (0,1) of every face, then (1,2), then (2,0).
  for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) {
    for (let f = 0; f < nf; f++) union(inv[faces[f * 3 + a]], inv[faces[f * 3 + b]]);
  }
  const compOfRoot = new Int32Array(nUnique).fill(-1);
  let nComp = 0;
  for (let i = 0; i < nUnique; i++) {
    const r = find(i);
    if (r === i) compOfRoot[i] = nComp++;
  }
  const vComp = new Int32Array(nVerts);
  for (let v = 0; v < nVerts; v++) vComp[v] = compOfRoot[find(inv[v])];
  return [vComp, nComp];
}

function bboxOf(positions, select) {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  let n = 0;
  const nv = positions.length / 3;
  for (let v = 0; v < nv; v++) {
    if (select && !select(v)) continue;
    n++;
    for (let c = 0; c < 3; c++) {
      const x = positions[v * 3 + c];
      if (x < lo[c]) lo[c] = x;
      if (x > hi[c]) hi[c] = x;
    }
  }
  return { lo, hi, n };
}

/**
 * [partsMeta, facePart (Int32Array) | null] when the variant has parts.json.
 * Per-vertex parts come from the kernel's part assignments.
 */
export async function resolveVariantParts(ctx, files, vid, glb, positions, faces) {
  const pid = variantAssetId(vid, "parts.json");
  if (!files.ids.has(pid) || positions.length === 0 || faces.length === 0) return [[], null];
  let rawBytes;
  let rawDoc;
  try {
    rawBytes = (await readAsset(ctx, files, pid)).bytes;
    rawDoc = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(rawBytes));
  } catch (e) {
    if (isCancel(e)) throw e;
    return [[], null];
  }
  const rawParts = rawDoc && typeof rawDoc === "object" && !Array.isArray(rawDoc) ? rawDoc.parts : null;
  if (!Array.isArray(rawParts) || !rawParts.length) return [[], null];
  const nVerts = positions.length / 3;

  const vparts = ctx.nd.withTemporaryArrays(() => {
    const { indices, groups, count } = ctx.kernels.geometry_component_membership({
      mesh: glb.blob, doc: rawDoc, band_frac: 0.02, tiny_frac: 0.04,
    }, { nd: true });
    if (indices.size !== nVerts) return null;
    const parts = ctx.nd.zeros([count], "int32");
    groups.forEach((group, i) => {
      if (group.length) parts.set(ctx.nd.array(group, "int32"), i);
    });
    const root = Math.max(0, rawParts.findIndex(part => part?.id === rawDoc.root));
    return rasterOutput(ctx.nd.where(indices.lt(0), root, parts.get(indices.maximum(0))).astype("int32"), Int32Array);
  });
  if (!vparts) return [[], null];

  const nf = faces.length / 3;
  const facePart = new Int32Array(nf);
  for (let f = 0; f < nf; f++) facePart[f] = vparts[faces[f * 3]];
  const partsMeta = [];
  rawParts.forEach((p, pi) => {
    if (!p || typeof p !== "object" || Array.isArray(p)) return;
    const id = String(p.id || `p${pi}`);
    const bb = bboxOf(positions, (v) => vparts[v] === pi);
    let bbox;
    if (bb.n > 0) {
      bbox = [bb.lo, bb.hi];
    } else {
      const st = p.stats && typeof p.stats === "object" && !Array.isArray(p.stats) ? p.stats : {};
      bbox = Array.isArray(st.bbox) && st.bbox.length === 2 ? st.bbox : [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    }
    const piv = p.pivot;
    partsMeta.push({
      index: pi,
      id,
      name: String(p.name || id),
      role: String(p.role || "none"),
      pivot: Array.isArray(piv) && piv.length >= 3 ? [Number(piv[0]), Number(piv[1]), Number(piv[2])] : null,
      bbox,
    });
  });
  return [partsMeta, facePart];
}

/** The GLB's own joints (unrigged meshes have none). */
export function resolveVariantJoints(parsed) {
  return parsed.joints.length ? parsed.joints : [];
}

/** UV at barycentric weights, with float32 arithmetic, wrapped into 0..1 when outside. */
function uvAt(parsed, f, b0, b1, b2) {
  const uvs = parsed.uvs;
  const faces = parsed.faces;
  const i0 = faces[f * 3] * 2, i1 = faces[f * 3 + 1] * 2, i2 = faces[f * 3 + 2] * 2;
  const fr = Math.fround;
  let u = fr(fr(fr(b0 * uvs[i0]) + fr(b1 * uvs[i1])) + fr(b2 * uvs[i2]));
  let v = fr(fr(fr(b0 * uvs[i0 + 1]) + fr(b1 * uvs[i1 + 1])) + fr(b2 * uvs[i2 + 1]));
  if (u < 0.0 || u > 1.0) u = fr(pyMod1(u));
  if (v < 0.0 || v > 1.0) v = fr(pyMod1(v));
  return [u, v];
}

function texelIndex(t, tw, th) {
  return [Math.min(Math.max(Math.trunc(Math.fround(t[0] * tw)), 0), tw - 1), Math.min(Math.max(Math.trunc(Math.fround(t[1] * th)), 0), th - 1)];
}

/**
 * (th * tw) Uint8Array, 1 = a texel no bake view saw; null if untextured.
 * Reads the variant's bake_seen.png, else estimates from four horizontal views.
 */
export async function resolveUnseenMask(ctx, files, vid, parsed) {
  const tex = parsed.tex;
  if (tex === null || !parsed.has_uvs || parsed.faces.length === 0) return null;
  const th = tex.height;
  const tw = tex.width;
  const sid = variantAssetId(vid, "bake_seen.png");
  if (files.ids.has(sid)) {
    try {
      const img = decodeRgba(ctx, (await readAsset(ctx, files, sid)).blob);
      const eh = img.height;
      const ew = img.width;
      const hid = new Uint8Array(eh * ew);
      for (let i = 0; i < eh * ew; i++) {
        const p = i * 4;
        // image-rs to_luma8, then hidden_fill::decode_mask_png's levels: UNSEEN is 64..159.
        const l = Math.floor((img.data[p] * 2126 + img.data[p + 1] * 7152 + img.data[p + 2] * 722) / 10000);
        hid[i] = l >= 64 && l < 160 ? 1 : 0;
      }
      if (eh === th && ew === tw) return hid;
      const out = new Uint8Array(th * tw);
      for (let y = 0; y < th; y++) {
        const sy = Math.min(Math.floor((y * eh) / Math.max(th, 1)), eh - 1);
        for (let x = 0; x < tw; x++) {
          const sx = Math.min(Math.floor((x * ew) / Math.max(tw, 1)), ew - 1);
          out[y * tw + x] = hid[sy * ew + sx];
        }
      }
      return out;
    } catch (e) {
      if (isCancel(e)) throw e;
    }
  }

  // Four-view horizontal bake visibility estimate when no bake_seen.png sidecar exists yet.
  const bb = bboxOf(parsed.positions);
  const center = [0.5 * (bb.lo[0] + bb.hi[0]), 0.5 * (bb.lo[1] + bb.hi[1]), 0.5 * (bb.lo[2] + bb.hi[2])];
  const span = Math.max(bb.hi[0] - bb.lo[0], bb.hi[1] - bb.lo[1], bb.hi[2] - bb.lo[2], 1e-5) * 1.15;
  const estSz = Math.max(128, Math.min(Math.max(tw, th) * 2, 512));
  const seen = new Uint8Array(th * tw);
  for (const yawDeg of [0.0, 90.0, 180.0, -90.0]) {
    const rb = rasterizeOrthographic(ctx, parsed, { yaw: yawDeg, pitch: 0.0, center, orthoScale: span, size: estSz });
    for (let p = 0; p < estSz * estSz; p++) {
      const f = rb.fid[p];
      if (f < 0) continue;
      const [tx, ty] = texelIndex(uvAt(parsed, f, rb.bary[p * 3], rb.bary[p * 3 + 1], rb.bary[p * 3 + 2]), tw, th);
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          seen[Math.min(Math.max(ty + dy, 0), th - 1) * tw + Math.min(Math.max(tx + dx, 0), tw - 1)] = 1;
        }
      }
    }
  }
  for (let i = 0; i < seen.length; i++) seen[i] = seen[i] ? 0 : 1;
  return seen;
}

// ---------------------------------------------------------------------------------------------
// Camera basis, focus framing, triangle rasterizer + exact ray picker

/**
 * Orthonormal right `r`, up `u`, and toward-camera `f` vectors in world space.
 * yaw 0, pitch 0: front +Z; yaw +90: left +X; yaw -90: right -X; yaw 180: back -Z;
 * pitch +90: top +Y; pitch -90: under -Y.
 */
export function cameraBasis(yawDeg, pitchDeg) {
  const psi = (Number(yawDeg) * Math.PI) / 180;
  const theta = (Number(pitchDeg) * Math.PI) / 180;
  const cp = Math.cos(psi), sp = Math.sin(psi);
  const ct = Math.cos(theta), st = Math.sin(theta);
  return {
    r: [cp, 0.0, -sp],
    u: [-st * sp, ct, -st * cp],
    f: [ct * sp, st, ct * cp],
  };
}

function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

export function validateAnglesAndSize(yaw, pitch, size) {
  if (!isNum(yaw)) throw badRequest("yaw must be a finite number of degrees (-180..180).");
  if (!isNum(pitch)) throw badRequest("pitch must be a finite number of degrees (-90..90).");
  if (pitch < -90.0 || pitch > 90.0) throw badRequest("pitch must be between -90 and 90 degrees.");
  if (yaw < -180.0 || yaw > 180.0) throw badRequest("yaw must be between -180 and 180 degrees.");
  if (typeof size !== "number" || !Number.isInteger(size) || size < 64 || size > 1024) {
    throw badRequest("size must be an integer between 64 and 1024.");
  }
  return [yaw, pitch, size];
}

function select(positions, pred) {
  const out = [];
  const nv = positions.length / 3;
  for (let v = 0; v < nv; v++) {
    const x = positions[v * 3], y = positions[v * 3 + 1], z = positions[v * 3 + 2];
    if (pred(x, y, z)) out.push([x, y, z]);
  }
  return out;
}

function ptsBox(pts) {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const p of pts) {
    for (let c = 0; c < 3; c++) {
      if (p[c] < lo[c]) lo[c] = p[c];
      if (p[c] > hi[c]) hi[c] = p[c];
    }
  }
  return [lo, hi];
}

const mid = (lo, hi) => [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
const maxExt = (lo, hi) => Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);

function focusBox(focus) {
  return Array.isArray(focus) && focus.length === 4 && focus.every((v) => typeof v === "number" && Number.isFinite(v));
}

/** The view's focus: [centerXyz, orthoScale] in world units. */
export function resolveFocus(positions, partsMeta, joints, focus) {
  if (positions.length === 0) {
    if (Array.isArray(focus)) {
      if (!focusBox(focus)) throw badRequest("focus box must be [cx, cy, cz, radius].");
      if (focus[3] <= 0.0) throw badRequest("focus radius must be positive.");
      return [[focus[0], focus[1], focus[2]], focus[3] * 2.0];
    }
    return [[0.0, 0.0, 0.0], 1.0];
  }

  const { lo, hi } = bboxOf(positions);
  const ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
  const fullCenter = mid(lo, hi);
  const fullSpan = Math.max(ext[0], ext[1], ext[2], 1e-5) * 1.15;

  if (focus === null || focus === undefined) return [fullCenter, fullSpan];

  if (Array.isArray(focus)) {
    if (!focusBox(focus)) throw badRequest("focus sphere must be [cx, cy, cz, radius].");
    const rad = focus[3];
    if (rad <= 0.0) throw badRequest("focus radius must be positive.");
    return [[focus[0], focus[1], focus[2]], Math.max(2.0 * rad, 1e-5)];
  }

  if (typeof focus !== "string") {
    throw badRequest("focus must be null, a region name (head, hands, torso, feet), a part_id, or [cx, cy, cz, radius].");
  }

  const key = focus.trim();
  if (!key || ["all", "whole", "model", "none"].includes(key.toLowerCase())) return [fullCenter, fullSpan];

  const low = key.toLowerCase();
  const h = Math.max(ext[1], 1e-5);
  const w = Math.max(ext[0], 1e-5);
  const torsoPts = select(positions, (x, y) => y >= lo[1] + 0.35 * h && y <= lo[1] + 0.80 * h);
  const bodyCx = torsoPts.length >= 4 ? median(torsoPts.map((p) => p[0])) : fullCenter[0];
  const jmap = new Map();
  for (const j of joints) jmap.set(j.name.toLowerCase(), j.pos.map(Number));

  if (low === "head") {
    let sub = select(positions, (x, y) => y >= lo[1] + 0.82 * h && Math.abs(x - bodyCx) <= 0.25 * h);
    if (!sub.length) sub = select(positions, (x, y) => y >= lo[1] + 0.72 * h);
    if (sub.length) {
      const [slo, shi] = ptsBox(sub);
      if (shi[2] - slo[2] > 0.28 * h) slo[2] = Math.max(slo[2], shi[2] - 0.24 * h);
      return [mid(slo, shi), Math.max(maxExt(slo, shi) * 1.25, 0.24 * h)];
    }
    if (jmap.has("head")) return [jmap.get("head"), Math.max(0.30 * h, 1e-4)];
    return [[bodyCx, lo[1] + 0.86 * h, fullCenter[2]], Math.max(0.32 * h, 1e-4)];
  }

  if (low === "torso") {
    const sub = select(positions, (x, y) => y >= lo[1] + 0.38 * h && y <= lo[1] + 0.76 * h && Math.abs(x - bodyCx) <= 0.35 * w);
    if (sub.length) {
      const [slo, shi] = ptsBox(sub);
      return [mid(slo, shi), Math.max(maxExt(slo, shi) * 1.25, 0.35 * h)];
    }
    return [[bodyCx, lo[1] + 0.56 * h, fullCenter[2]], Math.max(0.45 * h, 1e-4)];
  }

  if (low === "hands") {
    const handJoints = ["lefthand", "righthand", "leftforearm", "rightforearm"].filter((n) => jmap.has(n)).map((n) => jmap.get(n));
    if (handJoints.length) {
      const [slo, shi] = ptsBox(handJoints);
      return [mid(slo, shi), Math.max(maxExt(slo, shi) * 1.35, 0.35 * h)];
    }
    const sub = select(positions, (x, y) => y >= lo[1] + 0.35 * h && y <= lo[1] + 0.82 * h && Math.abs(x - bodyCx) >= 0.22 * w);
    if (sub.length) {
      const [slo, shi] = ptsBox(sub);
      return [mid(slo, shi), Math.max(maxExt(slo, shi) * 1.2, 0.35 * w)];
    }
    return [[bodyCx, lo[1] + 0.55 * h, fullCenter[2]], Math.max(w * 1.1, 0.4 * h)];
  }

  if (low === "feet") {
    const sub = select(positions, (x, y) => y <= lo[1] + 0.22 * h);
    if (sub.length) {
      let [slo, shi] = ptsBox(sub);
      if (shi[2] - slo[2] > 0.28 * h) {
        const zCut = shi[2] - 0.24 * h;
        const frontSub = sub.filter((p) => p[2] >= zCut);
        if (frontSub.length) [slo, shi] = ptsBox(frontSub);
      }
      return [mid(slo, shi), Math.max(maxExt(slo, shi) * 1.25, 0.24 * h)];
    }
    return [[bodyCx, lo[1] + 0.11 * h, fullCenter[2]], Math.max(0.28 * h, 1e-4)];
  }

  let matched = partsMeta.find((p) => p.id === key);
  if (matched === undefined) matched = partsMeta.find((p) => p.id.toLowerCase() === low || p.name.toLowerCase() === low);
  if (matched !== undefined) {
    const blo = matched.bbox[0].map(Number);
    const bhi = matched.bbox[1].map(Number);
    return [mid(blo, bhi), Math.max(maxExt(blo, bhi) * 1.25, fullSpan * 0.08, 1e-4)];
  }

  const avail = partsMeta.map((p) => p.id);
  const extraHint = avail.length ? ` Available part_ids: ${avail.join(", ")}.` : "";
  throw badRequest(`Unknown focus '${focus}'. Use head, hands, torso, feet, a prop part_id, or [cx, cy, cz, radius].${extraHint}`);
}

/**
 * Anatomy-aware detail/texel stamps for head (face), hands and feet,
 * grouped per region into one stroke. `named` = {region: strength}.
 */
export function namedDetailRegions(positions, named, { strokeBase = 0 } = {}) {
  if (positions.length === 0) throw badRequest("Mesh has no vertices.");
  const { lo, hi } = bboxOf(positions);
  const h = Math.max(hi[1] - lo[1], 1e-3);

  const torso = select(positions, (x, y) => y >= lo[1] + 0.35 * h && y <= lo[1] + 0.80 * h);
  let bodyCx, bodyCz, torsoZFront;
  if (torso.length >= 4) {
    bodyCx = median(torso.map((p) => p[0]));
    const core = torso.filter((p) => Math.abs(p[0] - bodyCx) <= 0.20 * h);
    const zRef = core.length >= 4 ? core : torso;
    bodyCz = median(zRef.map((p) => p[2]));
    torsoZFront = percentile(zRef.map((p) => p[2]), 90.0);
  } else {
    bodyCx = 0.5 * (lo[0] + hi[0]);
    bodyCz = 0.5 * (lo[2] + hi[2]);
    torsoZFront = hi[2];
  }

  const out = [];
  Object.entries(named).forEach(([rawName, strength], idx) => {
    const key = String(rawName || "").trim().toLowerCase();
    if (typeof strength !== "number" || !Number.isFinite(strength) || strength === 0.0) {
      throw badRequest("Each region needs pos [x, y, z], radius > 0 and a non-zero strength.");
    }
    const sVal = strength;
    const stroke = Math.trunc(strokeBase) + idx;
    const stamp = (pos, radius) => out.push({ pos, radius, strength: sVal, stroke });

    if (key === "head" || key === "face") {
      let upper = select(positions, (x, y) => y >= lo[1] + 0.85 * h && Math.abs(x - bodyCx) <= 0.25 * h);
      if (upper.length < 4) upper = select(positions, (x, y) => y >= lo[1] + 0.82 * h);
      const hx = upper.length ? median(upper.map((p) => p[0])) : bodyCx;
      let hpts = select(positions, (x, y) => y >= lo[1] + 0.82 * h && Math.abs(x - hx) <= 0.22 * h);
      if (hpts.length < 4) hpts = select(positions, (x, y) => y >= lo[1] + 0.80 * h);
      if (hpts.length) {
        const zs = hpts.map((p) => p[2]);
        const zFront = percentile(zs, 97.0);
        const zLo = percentile(zs, 3.0);
        const zBack = Math.max(zLo, zFront - 0.22 * h);
        const yFace = lo[1] + 0.88 * h;
        const zFace = 0.80 * zFront + 0.20 * zBack;
        stamp([hx, yFace, zFace], 0.18 * h);
        if (key !== "face") stamp([hx, lo[1] + 0.915 * h, 0.48 * zFront + 0.52 * zBack], 0.215 * h);
      } else {
        stamp([bodyCx, lo[1] + 0.89 * h, bodyCz], key === "face" ? 0.165 * h : 0.19 * h);
      }
    } else if (key === "hands") {
      const armBand = select(positions, (x, y) => y >= lo[1] + 0.42 * h && y <= lo[1] + 0.92 * h);
      const armFront = armBand.filter((p) => p[2] >= torsoZFront - 0.24 * h);
      for (const side of [-1.0, 1.0]) {
        const cand = armFront.length >= 8 ? armFront : armBand;
        let spts = cand.filter((p) => side * (p[0] - bodyCx) > 0.05 * h);
        if (spts.length < 3 && armBand.length) spts = armBand.filter((p) => side * (p[0] - bodyCx) > 0.05 * h);
        let hx, hy, hz;
        if (spts.length >= 3) {
          const dxs = spts.map((p) => side * (p[0] - bodyCx));
          const tipDx = percentile(dxs, 99.0);
          const hp = spts.filter((_, i) => dxs[i] >= tipDx - 0.11 * h);
          hx = median(hp.map((p) => p[0]));
          hy = median(hp.map((p) => p[1]));
          hz = median(hp.map((p) => p[2]));
        } else {
          const xExt = side > 0 ? hi[0] : lo[0];
          hx = xExt - side * 0.05 * h;
          hy = lo[1] + 0.76 * h;
          hz = bodyCz;
        }
        stamp([hx, hy, hz], 0.15 * h);
      }
    } else if (key === "feet") {
      let fband = select(positions, (x, y) => y <= lo[1] + 0.10 * h);
      if (fband.length >= 4) {
        const zfHi = percentile(fband.map((p) => p[2]), 98.0);
        const frontFeet = fband.filter((p) => p[2] >= zfHi - 0.20 * h);
        if (frontFeet.length >= 2) fband = frontFeet;
      }
      for (const side of [-1.0, 1.0]) {
        const spts = side < 0 ? fband.filter((p) => p[0] < bodyCx) : fband.filter((p) => p[0] >= bodyCx);
        if (spts.length >= 2) {
          const fx = median(spts.map((p) => p[0]));
          const fy = median(spts.map((p) => p[1]));
          const zs = spts.map((p) => p[2]);
          const z0 = percentile(zs, 30.0);
          const z1 = percentile(zs, 82.0);
          if (Math.abs(z1 - z0) >= 0.02 * h) {
            stamp([fx, fy, z0], 0.145 * h);
            stamp([fx, fy, z1], 0.145 * h);
          } else {
            stamp([fx, fy, 0.5 * (z0 + z1)], 0.145 * h);
          }
        } else {
          stamp([bodyCx + side * 0.09 * h, lo[1] + 0.045 * h, bodyCz + 0.03 * h], 0.145 * h);
        }
      }
    } else {
      throw badRequest(`Unknown named region '${rawName}' (head | face | hands | feet).`);
    }
  });
  return out;
}

/** Project a flat xyz array: {sx, sy, dz} (Float64Array each). */
export function projectVertices(points, center, orthoScale, size, cam) {
  const n = points.length / 3;
  const sx = new Float64Array(n);
  const sy = new Float64Array(n);
  const dz = new Float64Array(n);
  const inv = 1.0 / Math.max(orthoScale, 1e-8);
  const { r, u, f } = cam;
  for (let i = 0; i < n; i++) {
    const x = points[i * 3] - center[0], y = points[i * 3 + 1] - center[1], z = points[i * 3 + 2] - center[2];
    sx[i] = ((x * r[0] + y * r[1] + z * r[2]) * inv + 0.5) * size;
    sy[i] = (0.5 - (x * u[0] + y * u[1] + z * u[2]) * inv) * size;
    dz[i] = -(x * f[0] + y * f[1] + z * f[2]);
  }
  return { sx, sy, dz };
}

function cutoutPasses(parsed, f, l0, l1, l2) {
  const tex = parsed.tex;
  const faces = parsed.faces;
  const uvs = parsed.uvs;
  const i0 = faces[f * 3] * 2, i1 = faces[f * 3 + 1] * 2, i2 = faces[f * 3 + 2] * 2;
  let u = l0 * uvs[i0] + l1 * uvs[i1] + l2 * uvs[i2];
  let v = l0 * uvs[i0 + 1] + l1 * uvs[i1 + 1] + l2 * uvs[i2 + 1];
  if (u < 0.0 || u > 1.0) u = pyMod1(u);
  if (v < 0.0 || v > 1.0) v = pyMod1(v);
  const tx = Math.min(Math.max(Math.trunc(u * tex.width), 0), tex.width - 1);
  const ty = Math.min(Math.max(Math.trunc(v * tex.height), 0), tex.height - 1);
  return tex.data[(ty * tex.width + tx) * 4 + 3] >= Math.fround(parsed.face_cutoff[f] * 255.0);
}

function rasterTexels(nd, coord, extent) {
  return nd.where(coord.lt(0).or(coord.gt(1)), coord.mod(1), coord)
    .mul(extent).trunc().clip(0, extent - 1).astype("int32");
}

function rasterCutouts(nd, parsed, faces, bary, cutout, texAlpha) {
  const mask = cutout.get(faces);
  if (!mask.any()) return nd.ones(faces.size, "bool");
  const cutFaces = faces.get(mask);
  const b = bary.map(weight => weight.get(mask));
  const vertices = nd.array(parsed.faces).reshape([-1, 3]).get(cutFaces);
  const uvs = nd.array(parsed.uvs).reshape([-1, 2]);
  const corners = uvs.get(vertices);
  const uv = [0, 1, 2].map(i => corners.get(":," + i));
  const coord = uv[0].mul(b[0].reshape([-1, 1]))
    .add(uv[1].mul(b[1].reshape([-1, 1]))).add(uv[2].mul(b[2].reshape([-1, 1])));
  const { width, height } = parsed.tex;
  const texel = rasterTexels(nd, coord.get(":,1"), height).mul(width)
    .add(rasterTexels(nd, coord.get(":,0"), width));
  const cutoff = nd.array(parsed.face_cutoff).get(cutFaces).mul(255);
  const keep = nd.ones(faces.size, "bool");
  keep.set(mask, texAlpha.get(texel).ge(cutoff));
  return keep;
}

function rasterOutput(array, TypedArray) {
  const count = array.size;
  // ctx.nd caps each JS export at 16 MiB.
  const block = (16 * 1024 * 1024) / TypedArray.BYTES_PER_ELEMENT;
  if (count <= block) return array.toTyped();
  const result = new TypedArray(count);
  for (let i = 0; i < count; i += block) {
    result.set(array.get(i + ":" + Math.min(i + block, count)).toTyped(), i);
  }
  return result;
}

/**
 * Z-buffer triangle rasterizer returning {fid, bary, zbuf, cam, size}.
 * Triangles go smallest box first in chunks; inside a chunk the lowest (depth, face) wins
 * and replaces only what is strictly nearer than the earlier chunks left.
 */
export function rasterizeOrthographic({ nd }, parsed, { yaw, pitch, center, orthoScale, size }) {
  const cam = cameraBasis(yaw, pitch);
  const npix = size * size;
  const positions = parsed.positions;
  const faces = parsed.faces;
  const nf = faces.length / 3;
  const empty = () => ({
    fid: new Int32Array(npix).fill(-1), bary: new Float32Array(npix * 3),
    zbuf: new Float64Array(npix).fill(Infinity), cam, size,
  });
  if (positions.length === 0 || nf === 0) return empty();

  const { sx, sy, dz } = projectVertices(positions, center, orthoScale, size, cam);
  const cull = parsed.face_cull;
  const cand = [];
  const area = new Float64Array(nf);
  const box = new Int32Array(nf * 4);
  for (let f = 0; f < nf; f++) {
    const a = faces[f * 3], b = faces[f * 3 + 1], c = faces[f * 3 + 2];
    const x0 = sx[a], x1 = sx[b], x2 = sx[c];
    const y0 = sy[a], y1 = sy[b], y2 = sy[c];
    const ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if (!Number.isFinite(ar) || !(Math.abs(ar) > 1e-9)) continue;
    if (cull[f] && ar > 0.0) continue;
    const xmin = Math.max(Math.floor(Math.min(x0, x1, x2) - 0.5), 0.0);
    const xmax = Math.min(Math.ceil(Math.max(x0, x1, x2) - 0.5), size - 1);
    const ymin = Math.max(Math.floor(Math.min(y0, y1, y2) - 0.5), 0.0);
    const ymax = Math.min(Math.ceil(Math.max(y0, y1, y2) - 0.5), size - 1);
    if (!(xmax >= xmin && ymax >= ymin)) continue;
    area[f] = ar;
    box[f * 4] = xmin; box[f * 4 + 1] = xmax; box[f * 4 + 2] = ymin; box[f * 4 + 3] = ymax;
    cand.push(f);
  }
  if (!cand.length) return empty();
  const boxArea = (f) => (box[f * 4 + 1] - box[f * 4] + 1) * (box[f * 4 + 3] - box[f * 4 + 2] + 1);
  cand.sort((a, b) => boxArea(a) - boxArea(b) || a - b);

  return nd.withTemporaryArrays(() => {
    const faceBuffer = nd.full(npix, -1, "int32");
    const weightBuffer = nd.zeros([npix, 3], "float32");
    const depthBuffer = nd.full(npix, Infinity, "float64");
    const hasCutout = parsed.tex !== null && parsed.has_uvs && parsed.face_cutout.some(Boolean);
    const cutout = hasCutout ? nd.array(parsed.face_cutout, "bool") : null;
    const texAlpha = hasCutout ? nd.array(parsed.tex.data).get("3::4").copy() : null;
    for (let i = 0; i < cand.length;) {
      // Chunks preserve an earlier equal-depth winner across different chunks.
      let width = 0, height = 0, j = i;
      while (j < cand.length) {
        const f = cand[j];
        const w = Math.max(width, box[f * 4 + 1] - box[f * 4] + 1);
        const h = Math.max(height, box[f * 4 + 3] - box[f * 4 + 2] + 1);
        if (j > i && (j - i + 1) * w * h > RASTER_CHUNK) break;
        width = w;
        height = h;
        j++;
      }
      nd.withTemporaryArrays(() => {
        const triangles = cand.slice(i, j);
        const column = (dtype, values) => nd.array(values, dtype).reshape([-1, 1, 1]);
        const lane = (coordinates, vertex) => column("float64", triangles.map(f => coordinates[faces[f * 3 + vertex]]));
        const [x0, x1, x2] = [0, 1, 2].map(v => lane(sx, v));
        const [y0, y1, y2] = [0, 1, 2].map(v => lane(sy, v));
        const [z0, z1, z2] = [0, 1, 2].map(v => lane(dz, v).ravel());
        const [xmin, xmax, ymin, ymax] = [0, 1, 2, 3].map(k => column("int32", triangles.map(f => box[f * 4 + k])));
        const inv = column("float64", triangles.map(f => 1.0 / area[f]));
        const ids = nd.array(triangles, "int32");
        const gx = xmin.add(nd.arange(width, "int32").reshape([1, 1, width]));
        const cx = gx.astype("float64").add(0.5);
        const rows = Math.floor(RASTER_CHUNK / (triangles.length * width));
        for (let row = 0; row < height; row += rows) {
          nd.withTemporaryArrays(() => {
            const end = Math.min(height, row + rows);
            const gy = ymin.add(nd.arange(row, end, "int32").reshape([1, end - row, 1]));
            const cy = gy.astype("float64").add(0.5);
            const dx2 = x2.sub(cx), dy2 = y2.sub(cy);
            const l0 = x1.sub(cx).mul(dy2).sub(dx2.mul(y1.sub(cy))).mul(inv);
            const l1 = dx2.mul(y0.sub(cy)).sub(x0.sub(cx).mul(dy2)).mul(inv);
            const l2 = nd.sub(1, l0).sub(l1);
            const hit = gx.le(xmax).and(gy.le(ymax)).and(l0.ge(-1e-6)).and(l1.ge(-1e-6)).and(l2.ge(-1e-6));
            const hits = hit.ravel().nonzero()[0].astype("int32");
            if (!hits.size) return;
            const tile = (end - row) * width;
            const t = hits.floorDiv(tile);
            const x = xmin.ravel().get(t).add(hits.mod(width));
            const y = ymin.ravel().get(t).add(row).add(hits.mod(tile).floorDiv(width));
            const pixels = y.mul(size).add(x), faceIds = ids.get(t);
            const weights = [l0, l1, l2].map(weight => weight.get(hit));
            let depth = weights[0].mul(z0.get(t)).add(weights[1].mul(z1.get(t))).add(weights[2].mul(z2.get(t)));
            if (hasCutout) {
              const keep = rasterCutouts(nd, parsed, faceIds, weights, cutout, texAlpha);
              depth = nd.where(keep, depth, Infinity);
            }
            const groups = nd.argminAt(pixels, depth, npix, faceIds);
            const winners = groups.get(groups.ge(0));
            const unique = pixels.get(winners);
            const closest = depth.get(winners).lt(depthBuffer.get(unique));
            const points = unique.get(closest), best = winners.get(closest);
            depthBuffer.set(points, depth.get(best));
            faceBuffer.set(points, faceIds.get(best));
            weightBuffer.set(points, nd.stack(weights.map(weight => weight.get(best).astype("float32")), { axis: 1 }));
          });
        }
      });
      i = j;
    }
    return { fid: rasterOutput(faceBuffer, Int32Array), bary: rasterOutput(weightBuffer.ravel(), Float32Array),
      zbuf: rasterOutput(depthBuffer, Float64Array), cam, size };
  });
}

export function faceNormals(positions, faces) {
  const nf = faces.length / 3;
  const out = new Float64Array(nf * 3);
  for (let f = 0; f < nf; f++) {
    const a = faces[f * 3] * 3, b = faces[f * 3 + 1] * 3, c = faces[f * 3 + 2] * 3;
    const e1 = [positions[b] - positions[a], positions[b + 1] - positions[a + 1], positions[b + 2] - positions[a + 2]];
    const e2 = [positions[c] - positions[a], positions[c + 1] - positions[a + 1], positions[c + 2] - positions[a + 2]];
    const nx = e1[1] * e2[2] - e1[2] * e2[1];
    const ny = e1[2] * e2[0] - e1[0] * e2[2];
    const nz = e1[0] * e2[1] - e1[1] * e2[0];
    const len = Math.max(Math.sqrt(nx * nx + ny * ny + nz * nz), 1e-12);
    out[f * 3] = nx / len;
    out[f * 3 + 1] = ny / len;
    out[f * 3 + 2] = nz / len;
  }
  return out;
}

function u8f(x) {
  // numpy float -> uint8 after np.clip(0, 255): truncation.
  return Math.trunc(Math.min(Math.max(x, 0.0), 255.0));
}

/** Pixels on a face edge or the silhouette (left/up neighbour test). */
function edgeMask(grid, size) {
  const edge = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const p = y * size + x;
      const g = grid[p];
      const left = x > 0 ? grid[p - 1] : g;
      const up = y > 0 ? grid[p - size] : g;
      if ((g !== left || g !== up) && (g >= 0 || left >= 0 || up >= 0)) edge[p] = 1;
    }
  }
  return edge;
}

/** RGB picture of a raster buffer. */
export function shadeBuffer({ nd }, rb, parsed, { shading = "texture", wireframe = false } = {}) {
  const size = rb.size;
  const pixels = size * size;
  const data = new Uint8Array(pixels * 3);
  const edges = wireframe ? edgeMask(rb.fid, size) : null;
  nd.withTemporaryArrays(() => {
    const light = shadeLight(nd, rb.cam, parsed);
    const band = 512 * 512;
    for (let start = 0; start < pixels; start += band) {
      const end = Math.min(pixels, start + band);
      const chunk = nd.withTemporaryArrays(() => shadePixels(
        nd, parsed, light, shading, rb.fid.subarray(start, end),
        rb.bary.subarray(start * 3, end * 3), edges?.subarray(start, end),
      ));
      data.set(chunk, start * 3);
    }
  });
  return { width: size, height: size, channels: 3, data };
}

function shadeLight(nd, cam, parsed) {
  const { r, u, f } = cam;
  const ldir = r.map((v, i) => -0.35 * v + 0.55 * u[i] + f[i]);
  const ln = Math.max(Math.hypot(ldir[0], ldir[1], ldir[2]), 1e-12);
  const [lx, ly, lz] = ldir.map(v => v / ln);
  const normals = nd.array(faceNormals(parsed.positions, parsed.faces)).reshape([-1, 3]);
  return normals.get(":,0").mul(lx).add(normals.get(":,1").mul(ly)).add(normals.get(":,2").mul(lz)).abs();
}

function shadePixels(nd, parsed, light, shading, faceIds, weights, edges) {
  const img = nd.array(BG_RGB, "uint8").broadcastTo([faceIds.length, 3]).copy();
  const fid = nd.array(faceIds);
  const valid = fid.ge(0);
  const visible = fid.get(valid);
  const lambert = light.get(visible).reshape([-1, 1]);
  const tex = parsed.tex;
  if (visible.size && shading === "texture" && tex !== null && parsed.has_uvs) {
    const faces = nd.array(parsed.faces).reshape([-1, 3]).get(visible);
    const uvs = nd.array(parsed.uvs).reshape([-1, 2]);
    const bary = nd.array(weights).reshape([-1, 3]).get(valid);
    const corners = uvs.get(faces);
    const uv = [0, 1, 2].map(i => corners.get(`:,${i}`));
    const points = uv[0].mul(bary.get(":,0:1")).add(uv[1].mul(bary.get(":,1:2"))).add(uv[2].mul(bary.get(":,2:3")));
    const pixel = rasterTexels(nd, points.get(":,1"), tex.height).mul(tex.width)
      .add(rasterTexels(nd, points.get(":,0"), tex.width));
    const rgb = nd.array(tex.data).reshape([-1, 4]).get(pixel).get(":,:3");
    img.set(valid, rgb.mul(lambert.mul(0.18).add(0.82)).clip(0, 255).astype("uint8"));
  } else if (visible.size) {
    const grey = lambert.mul(0.75).add(0.25).mul(175).add(60);
    img.set(valid, grey.mul(nd.array([1.0, 0.97, 0.92])).clip(0, 255).astype("uint8"));
  }
  if (edges) {
    const edge = nd.array(edges, "bool");
    const ink = nd.array([20, 20, 24], "float32").mul(0.75);
    img.set(edge, img.get(edge).astype("float32").mul(0.25).add(ink).clip(0, 255).astype("uint8"));
  }
  return img.ravel().toTyped();
}

/** 2x2 box average (uint16 sum // 4). */
export function downsample2({ nd }, img, size) {
  const data = nd.withTemporaryArrays(() => {
    const pixels = nd.array(img.data, "uint16").reshape([size * 2, size * 2, 3]);
    return pixels.get("::2,::2").add(pixels.get("::2,1::2"))
      .add(pixels.get("1::2,::2")).add(pixels.get("1::2,1::2"))
      .floorDiv(4).astype("uint8").ravel().toTyped();
  });
  return { width: size, height: size, channels: 3, data };
}

/** One tile (e.g. "top" or "under" for render_preview) at size x size. */
export function renderAimedTile(ctx, glb, { yaw, pitch, size = 320, shading = "texture", wireframe = false, clip = null, clipFrac = 0.5, supersample = 2 }) {
  if (shading !== "texture" && shading !== "clay") {
    throw badRequest(`Unknown shading '${shading}' (use texture or clay).`);
  }
  const parsed = parseGlbScene(ctx, glb, { clip, clipFrac });
  const ss = Math.max(1, Math.min(Math.trunc(supersample), 2));
  const [center, span] = resolveFocus(parsed.positions, [], parsed.joints, null);
  const rb = rasterizeOrthographic(ctx, parsed, { yaw, pitch, center, orthoScale: span, size: size * ss });
  const raw = shadeBuffer(ctx, rb, parsed, { shading, wireframe });
  return {
    image: ss === 2 ? downsample2(ctx, raw, size) : raw,
    clips: parsed.clips,
    textured: parsed.tex !== null,
    faces: parsed.faces.length / 3,
  };
}

// ---------------------------------------------------------------------------------------------
// Overlays. The pivot / joint dots and bone lines follow PIL's ImageDraw closely (filled
// 9-pixel ellipse with a 1-pixel outline, 2-pixel lines); they aren't PIL's exact pixels.

function setPx(img, size, x, y, col) {
  if (x < 0 || y < 0 || x >= size || y >= size) return;
  const o = (y * size + x) * 3;
  img[o] = col[0];
  img[o + 1] = col[1];
  img[o + 2] = col[2];
}

function drawDot(img, size, cx, cy, fill, outline) {
  // PIL ellipse([cx-4, cy-4, cx+4, cy+4], fill, outline): pixel centres on integer coordinates.
  const rad = 4.5;
  for (let y = Math.floor(cy - 5); y <= Math.ceil(cy + 5); y++) {
    for (let x = Math.floor(cx - 5); x <= Math.ceil(cx + 5); x++) {
      const d = Math.hypot(x - cx, y - cy);
      if (d > rad) continue;
      setPx(img, size, x, y, d > rad - 1.0 ? outline : fill);
    }
  }
}

function drawLine(img, size, x0, y0, x1, y1, col, width) {
  const half = width / 2;
  const dx = x1 - x0, dy = y1 - y0;
  const len2 = dx * dx + dy * dy;
  const lo = [Math.floor(Math.min(x0, x1) - half), Math.floor(Math.min(y0, y1) - half)];
  const hi = [Math.ceil(Math.max(x0, x1) + half), Math.ceil(Math.max(y0, y1) + half)];
  for (let y = Math.max(lo[1], 0); y <= Math.min(hi[1], size - 1); y++) {
    for (let x = Math.max(lo[0], 0); x <= Math.min(hi[0], size - 1); x++) {
      const t = len2 > 0 ? Math.min(Math.max(((x - x0) * dx + (y - y0) * dy) / len2, 0), 1) : 0;
      if (Math.hypot(x - (x0 + t * dx), y - (y0 + t * dy)) <= half) setPx(img, size, x, y, col);
    }
  }
}

function blendValid(out, fid, fn) {
  for (let p = 0; p < fid.length; p++) if (fid[p] >= 0) fn(p);
}

/** Draws the chosen overlay (parts, joints, unseen texels) onto the rendered tile. */
export function applyOverlay(base, rb1, parsed, { overlay, center, orthoScale, partsMeta, facePart, joints, unseenMask }) {
  if (overlay === "none") return base;
  const out = Uint8Array.from(base.data);
  const res = { width: base.width, height: base.height, channels: 3, data: out };
  const { fid, bary, size } = rb1;
  const fr = Math.fround;
  const mix = (p, col, keep, put) => {
    for (let c = 0; c < 3; c++) out[p * 3 + c] = u8f(fr(fr(out[p * 3 + c] * keep) + fr(col[c] * put)));
  };

  if (overlay === "wireframe") {
    const edge = edgeMask(fid, size);
    const line = [28.0, 232.0, 255.0];
    for (let p = 0; p < size * size; p++) {
      const thin = fid[p] >= 0 && Math.min(bary[p * 3], bary[p * 3 + 1], bary[p * 3 + 2]) < 0.035;
      if (edge[p] || thin) mix(p, line, 0.25, 0.75);
    }
    return res;
  }

  if (overlay === "hidden") {
    if (unseenMask !== null && parsed.has_uvs) {
      // The mask has the atlas's size.
      const tw = parsed.tex.width;
      const th = parsed.tex.height;
      const mag = [255.0, 44.0, 186.0];
      blendValid(out, fid, (p) => {
        const [tx, ty] = texelIndex(uvAt(parsed, fid[p], bary[p * 3], bary[p * 3 + 1], bary[p * 3 + 2]), tw, th);
        if (unseenMask[ty * tw + tx]) {
          for (let c = 0; c < 3; c++) out[p * 3 + c] = mag[c];
        } else {
          for (let c = 0; c < 3; c++) out[p * 3 + c] = u8f(fr(out[p * 3 + c] * 0.55));
        }
      });
    }
    return res;
  }

  if (overlay === "parts") {
    let any = false;
    for (let p = 0; p < fid.length; p++) if (fid[p] >= 0) { any = true; break; }
    if (any) {
      let fPidx;
      const nf = parsed.faces.length / 3;
      if (facePart !== null && facePart.length === nf) {
        fPidx = facePart;
      } else {
        const [vComp] = weldedComponents(parsed.positions, parsed.faces);
        fPidx = new Int32Array(nf);
        for (let f = 0; f < nf; f++) fPidx[f] = vComp[parsed.faces[f * 3]];
      }
      const pGrid = new Int32Array(size * size).fill(-1);
      blendValid(out, fid, (p) => {
        pGrid[p] = fPidx[fid[p]];
        mix(p, PART_PALETTE[((pGrid[p] % PART_PALETTE.length) + PART_PALETTE.length) % PART_PALETTE.length], 0.35, 0.65);
      });
      const seam = edgeMask(pGrid, size);
      for (let p = 0; p < size * size; p++) {
        if (seam[p]) {
          out[p * 3] = 248;
          out[p * 3 + 1] = 250;
          out[p * 3 + 2] = 255;
        }
      }
      for (const pm of partsMeta) {
        if (pm.pivot === null) continue;
        const pr = projectVertices(Float32Array.from(pm.pivot), center, orthoScale, size, rb1.cam);
        const px = pr.sx[0], py = pr.sy[0];
        if (px >= 0.0 && px < size && py >= 0.0 && py < size) {
          drawDot(out, size, px, py, PART_PALETTE[pm.index % PART_PALETTE.length], [16, 18, 22]);
        }
      }
    }
    return res;
  }

  if (overlay === "joints") {
    blendValid(out, fid, (p) => {
      for (let c = 0; c < 3; c++) out[p * 3 + c] = u8f(fr(fr(out[p * 3 + c] * 0.55) + 24.0));
    });
    if (joints.length) {
      const pts = Float32Array.from(joints.flatMap((j) => j.pos));
      const { sx: jx, sy: jy } = projectVertices(pts, center, orthoScale, size, rb1.cam);
      joints.forEach((j, ji) => {
        const pidx = j.parent_idx;
        if (Number.isInteger(pidx) && pidx >= 0 && pidx < joints.length) {
          drawLine(out, size, jx[pidx], jy[pidx], jx[ji], jy[ji], [90, 220, 255], 2);
        }
      });
      for (let ji = 0; ji < joints.length; ji++) {
        const x = jx[ji], y = jy[ji];
        if (x >= -8.0 && x <= size + 8.0 && y >= -8.0 && y <= size + 8.0) drawDot(out, size, x, y, [255, 214, 64], [18, 20, 26]);
      }
    }
    return res;
  }

  if (overlay === "uv_grid") {
    const faces = parsed.faces;
    const uvs = parsed.uvs;
    blendValid(out, fid, (p) => {
      const fi = fid[p];
      const b0 = bary[p * 3], b1 = bary[p * 3 + 1], b2 = bary[p * 3 + 2];
      const i0 = faces[fi * 3] * 2, i1 = faces[fi * 3 + 1] * 2, i2 = faces[fi * 3 + 2] * 2;
      const uc = fr(pyMod1(fr(fr(fr(b0 * uvs[i0]) + fr(b1 * uvs[i1])) + fr(b2 * uvs[i2]))));
      const vc = fr(pyMod1(fr(fr(fr(b0 * uvs[i0 + 1]) + fr(b1 * uvs[i1 + 1])) + fr(b2 * uvs[i2 + 1]))));
      const cell = ((Math.floor(fr(uc * 16.0)) + Math.floor(fr(vc * 16.0))) & 1) === 0;
      const major = pyMod1(fr(uc * 8.0)) < 0.06 || pyMod1(fr(vc * 8.0)) < 0.06;
      if (major) {
        out[p * 3] = 245;
        out[p * 3 + 1] = 248;
        out[p * 3 + 2] = 255;
        return;
      }
      const checker = cell ? 1.0 : 0.72;
      const baseU = Math.min(Math.max(fr(60.0 + fr(uc * 175.0)), 0.0), 255.0);
      const baseV = Math.min(Math.max(fr(60.0 + fr(vc * 175.0)), 0.0), 255.0);
      out[p * 3] = Math.trunc(baseU * checker);
      out[p * 3 + 1] = Math.trunc(baseV * checker);
      out[p * 3 + 2] = Math.trunc(150.0 * checker);
    });
    return res;
  }

  throw badRequest(`Unknown overlay '${overlay}'. Use: ${VALID_OVERLAYS.join(", ")}.`);
}

/** The chosen variant mesh, read and parsed (shared by view_3d and pick_3d). */
async function loadVariantScene(ctx, files, variant, mesh, focus) {
  const [vid, meshKind, assetId] = chooseVariantMesh(ctx, files, variant, mesh);
  const glb = await readAsset(ctx, files, assetId);
  const parsed = parseGlbScene(ctx, glb);
  const [partsMeta, facePart] = await resolveVariantParts(ctx, files, vid, glb, parsed.positions, parsed.faces);
  const joints = resolveVariantJoints(parsed);
  const [center, orthoScale] = resolveFocus(parsed.positions, partsMeta, joints, focus);
  return { vid, meshKind, parsed, partsMeta, facePart, joints, center, orthoScale };
}

/** One aimed view of a mesh: {image, meta}. */
export async function runView3d(ctx, files, { variant = null, mesh = null, yaw = 0.0, pitch = 0.0, focus = null, size = 384, overlay = "none", shading = "texture" } = {}) {
  const [yawF, pitchF, sizeI] = validateAnglesAndSize(yaw, pitch, size);
  const ov = String(overlay || "none").trim().toLowerCase();
  if (!VALID_OVERLAYS.includes(ov)) throw badRequest(`Unknown overlay '${overlay}'. Use: ${VALID_OVERLAYS.join(", ")}.`);
  const sh = String(shading || "texture").trim().toLowerCase();
  if (sh !== "texture" && sh !== "clay") throw badRequest(`Unknown shading '${shading}' (use texture or clay).`);

  const sc = await loadVariantScene(ctx, files, variant, mesh, focus);
  const { parsed, center, orthoScale } = sc;
  const positions = parsed.positions;

  // Base picture with 2x supersampling for crisp silhouettes, plus a 1x buffer for exact overlays & metadata.
  const rb2 = rasterizeOrthographic(ctx, parsed, { yaw: yawF, pitch: pitchF, center, orthoScale, size: sizeI * 2 });
  const base = downsample2(ctx, shadeBuffer(ctx, rb2, parsed, { shading: sh, wireframe: false }), sizeI);
  const rb1 = rasterizeOrthographic(ctx, parsed, { yaw: yawF, pitch: pitchF, center, orthoScale, size: sizeI });
  const unseenMask = ov === "hidden" ? await resolveUnseenMask(ctx, files, sc.vid, parsed) : null;
  const image = applyOverlay(base, rb1, parsed, {
    overlay: ov,
    center,
    orthoScale,
    partsMeta: sc.partsMeta,
    facePart: sc.facePart,
    joints: sc.joints,
    unseenMask,
  });

  let bbox;
  if (positions.length > 0) {
    const { lo, hi } = bboxOf(positions);
    bbox = {
      min: lo.map((x) => pyRound(x, 5)),
      max: hi.map((x) => pyRound(x, 5)),
      size: [0, 1, 2].map((k) => pyRound(hi[k] - lo[k], 5)),
    };
  } else {
    bbox = { min: [0.0, 0.0, 0.0], max: [0.0, 0.0, 0.0], size: [0.0, 0.0, 0.0] };
  }

  const partsInView = [];
  if (sc.partsMeta.length && sc.facePart !== null) {
    const vis = new Set();
    for (let p = 0; p < rb1.fid.length; p++) if (rb1.fid[p] >= 0) vis.add(sc.facePart[rb1.fid[p]]);
    for (const pm of sc.partsMeta) if (vis.has(pm.index)) partsInView.push(pm.id);
  }

  const jointsInView = [];
  if (sc.joints.length) {
    const pts = Float32Array.from(sc.joints.flatMap((j) => j.pos));
    const { sx: jx, sy: jy } = projectVertices(pts, center, orthoScale, sizeI, rb1.cam);
    sc.joints.forEach((j, ji) => {
      if (jx[ji] >= 0.0 && jx[ji] < sizeI && jy[ji] >= 0.0 && jy[ji] < sizeI) jointsInView.push(j.name);
    });
  }

  return {
    image,
    meta: {
      variant: sc.vid,
      mesh_kind: sc.meshKind,
      camera: {
        yaw: pyRound(yawF, 4),
        pitch: pyRound(pitchF, 4),
        center: center.map((c) => pyRound(c, 5)),
        ortho_scale: pyRound(orthoScale, 5),
        size: sizeI,
      },
      bbox,
      faces: parsed.faces.length / 3,
      textured: parsed.tex !== null && parsed.has_uvs,
      parts_in_view: partsInView,
      joints_in_view: jointsInView,
    },
  };
}

/** The surface point under a normalized or pixel coordinate of an aimed view. */
export async function runPick3d(ctx, files, { variant = null, mesh = null, yaw = 0.0, pitch = 0.0, focus = null, x = 0.5, y = 0.5, coords = "norm", size = 384 } = {}) {
  const [yawF, pitchF, sizeI] = validateAnglesAndSize(yaw, pitch, size);
  if (!isNum(x)) throw badRequest("x must be a finite coordinate.");
  if (!isNum(y)) throw badRequest("y must be a finite coordinate.");
  const cmode = String(coords || "norm").trim().toLowerCase();
  if (!VALID_COORDS.includes(cmode)) throw badRequest("coords must be 'norm' (0.0..1.0) or 'px' (pixel coordinates).");

  let cxPx, cyPx;
  if (cmode === "px") {
    if (x < 0.0 || x >= sizeI || y < 0.0 || y >= sizeI) throw badRequest(`Pixel coordinates (x, y) must be in 0..${sizeI - 1}.`);
    cxPx = x === Math.floor(x) ? Math.floor(x) + 0.5 : x;
    cyPx = y === Math.floor(y) ? Math.floor(y) + 0.5 : y;
  } else {
    if (x < 0.0 || x > 1.0 || y < 0.0 || y > 1.0) throw badRequest("Normalized coordinates (x, y) must be between 0.0 and 1.0.");
    cxPx = x * sizeI;
    cyPx = y * sizeI;
  }

  const sc = await loadVariantScene(ctx, files, variant, mesh, focus);
  const { parsed, center, orthoScale } = sc;
  const positions = parsed.positions;
  const faces = parsed.faces;
  const miss = {
    hit: false,
    point: null,
    normal: null,
    face_index: null,
    uv: null,
    texel: null,
    color_hex: null,
    part_id: null,
    nearest_joint: null,
    unseen: false,
  };
  const nf = faces.length / 3;
  if (positions.length === 0 || nf === 0) return miss;

  const cam = cameraBasis(yawF, pitchF);
  const { sx, sy, dz } = projectVertices(positions, center, orthoScale, sizeI, cam);
  const tex = parsed.tex;
  const checkCutout = tex !== null && parsed.has_uvs;
  let best = null;
  for (let f = 0; f < nf; f++) {
    const a = faces[f * 3], b = faces[f * 3 + 1], c = faces[f * 3 + 2];
    const x0 = sx[a], x1 = sx[b], x2 = sx[c];
    const y0 = sy[a], y1 = sy[b], y2 = sy[c];
    const ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if (!Number.isFinite(ar) || !(Math.abs(ar) > 1e-9)) continue;
    if (parsed.face_cull[f] && ar > 0.0) continue;
    const inv = 1.0 / ar;
    const l0 = ((x1 - cxPx) * (y2 - cyPx) - (x2 - cxPx) * (y1 - cyPx)) * inv;
    const l1 = ((x2 - cxPx) * (y0 - cyPx) - (x0 - cxPx) * (y2 - cyPx)) * inv;
    const l2 = 1.0 - l0 - l1;
    if (!(l0 >= -1e-6 && l1 >= -1e-6 && l2 >= -1e-6)) continue;
    const zz = l0 * dz[a] + l1 * dz[b] + l2 * dz[c];
    if (checkCutout && parsed.face_cutout[f] && !cutoutPasses(parsed, f, l0, l1, l2)) continue;
    if (best === null || zz < best.zz || (zz === best.zz && f < best.f)) best = { f, zz, l0, l1, l2 };
  }
  if (best === null) return miss;

  const fi = best.f;
  const b0 = best.l0, b1 = best.l1, b2 = best.l2;
  const vi = [faces[fi * 3] * 3, faces[fi * 3 + 1] * 3, faces[fi * 3 + 2] * 3];
  const pt = [0, 1, 2].map((k) => b0 * positions[vi[0] + k] + b1 * positions[vi[1] + k] + b2 * positions[vi[2] + k]);
  const e1 = [0, 1, 2].map((k) => positions[vi[1] + k] - positions[vi[0] + k]);
  const e2 = [0, 1, 2].map((k) => positions[vi[2] + k] - positions[vi[0] + k]);
  let nrm = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  const nlen = Math.max(Math.hypot(nrm[0], nrm[1], nrm[2]), 1e-12);
  nrm = nrm.map((v) => v / nlen);

  let uvOut = null;
  let texelOut = null;
  let colorHex = "#c8c4bc";
  let unseen = false;
  if (parsed.has_uvs) {
    const uvs = parsed.uvs;
    const t0 = faces[fi * 3] * 2, t1 = faces[fi * 3 + 1] * 2, t2 = faces[fi * 3 + 2] * 2;
    let uVal = b0 * uvs[t0] + b1 * uvs[t1] + b2 * uvs[t2];
    let vVal = b0 * uvs[t0 + 1] + b1 * uvs[t1 + 1] + b2 * uvs[t2 + 1];
    if (uVal < 0.0 || uVal > 1.0) uVal = pyMod1(uVal);
    if (vVal < 0.0 || vVal > 1.0) vVal = pyMod1(vVal);
    uvOut = [pyRound(uVal, 5), pyRound(vVal, 5)];
    if (tex !== null) {
      const txI = Math.min(Math.max(Math.trunc(uVal * tex.width), 0), tex.width - 1);
      const tyI = Math.min(Math.max(Math.trunc(vVal * tex.height), 0), tex.height - 1);
      texelOut = [txI, tyI];
      const o = (tyI * tex.width + txI) * 4;
      colorHex = `#${[0, 1, 2].map((k) => tex.data[o + k].toString(16).padStart(2, "0")).join("")}`;
      const umask = await resolveUnseenMask(ctx, files, sc.vid, parsed);
      if (umask !== null) unseen = Boolean(umask[tyI * tex.width + txI]);
    }
  }

  let partId = null;
  if (sc.partsMeta.length && sc.facePart !== null && fi < sc.facePart.length) {
    const pm = sc.partsMeta.find((m) => m.index === sc.facePart[fi]);
    if (pm !== undefined) partId = pm.id;
  }

  let nearestJoint = null;
  if (sc.joints.length) {
    let bestD = Infinity;
    for (const j of sc.joints) {
      const d2 = (j.pos[0] - pt[0]) ** 2 + (j.pos[1] - pt[1]) ** 2 + (j.pos[2] - pt[2]) ** 2;
      if (d2 < bestD) {
        bestD = d2;
        nearestJoint = String(j.name);
      }
    }
  }

  return {
    hit: true,
    point: pt.map((v) => pyRound(v, 5)),
    normal: nrm.map((v) => pyRound(v, 5)),
    face_index: fi,
    uv: uvOut,
    texel: texelOut,
    color_hex: colorHex,
    part_id: partId,
    nearest_joint: nearestJoint,
    unseen,
  };
}
