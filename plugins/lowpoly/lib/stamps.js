import { clamp, readBestMeshBlob, resolveVariant } from "./common.js";
import { actionError } from "../shared-2d/common.js";

const DETAIL = "detail_stamps.json";
const DETAIL_APPLIED = "detail_applied.json";
const TEXEL = "texel_stamps.json";
const MAX_STAMPS = 20000;
const FIRST_AUTO_STROKE = 1000000;
const isNumber = (value) => typeof value === "number" && Number.isFinite(value);

function readJson(data, name) {
  if (!data.exists(name)) return null;
  try { return data.readJson(name); } catch (_) { return null; }
}

function remove(data, name) {
  if (data.exists(name)) data.remove(name);
}

export function sanitizeStamps(raw) {
  if (!Array.isArray(raw)) return [];
  let auto = FIRST_AUTO_STROKE;
  const rows = [];
  for (const item of raw.slice(0, MAX_STAMPS)) {
    let values;
    if (Array.isArray(item)) {
      if (item.length < 5) continue;
      values = [...item.slice(0, 5), item.length >= 6 ? item[5] : auto++];
    } else if (item && typeof item === "object") {
      const p = item.pos ?? item.position ?? item.center;
      const xyz = Array.isArray(p) ? p.slice(0, 3) : [item.x, item.y, item.z];
      const radius = Object.hasOwn(item, "radius") ? item.radius : item.r;
      const strength = Object.hasOwn(item, "strength") ? item.strength : item.s;
      if (xyz.length !== 3 || ![...xyz, radius, strength].every(isNumber)) continue;
      values = [...xyz, radius, strength, isNumber(item.stroke) ? item.stroke : auto++];
    } else continue;
    if (!values.every(isNumber)) continue;
    const [x, y, z, radius, strength, stroke] = values;
    if (strength === 0) continue;
    rows.push([x, y, z, clamp(radius, 0.002, 2.0), clamp(strength, -1.0, 1.0), Math.trunc(stroke)]);
  }
  return rows;
}

export function loadStamps(data, file) {
  const doc = readJson(data, file);
  return sanitizeStamps(Array.isArray(doc) ? doc : doc?.stamps);
}

function stampRows(rows) {
  return rows.map((row) => {
    const floats = row.slice(0, 5).map((n) => Math.sign(n) * Math.round(Math.abs(n) * 1e5) / 1e5);
    return [...floats, row[5]];
  });
}

// serde_json uses fixed notation for these ranges, retaining the decimal point for integral f64s.
function floatText(n) {
  if (!Number.isFinite(n)) return "null";
  if (Object.is(n, -0)) return "-0.0";
  const a = Math.abs(n);
  if (a >= 1e16) return n.toExponential().replace("e+", "e");
  return Number.isInteger(n) ? `${n}.0` : String(n);
}

function rowsText(stamps) {
  return `[${stampRows(stamps).map((row) => {
    const stroke = BigInt(row[5]);
    const min = -(1n << 63n);
    const max = (1n << 63n) - 1n;
    return `[${row.slice(0, 5).map(floatText).join(",")},${stroke < min ? min : stroke > max ? max : stroke}]`;
  }).join(",")}]`;
}

function signature(ctx, stamps) {
  if (!stamps.length) return "";
  const bytes = new TextEncoder().encode(rowsText(stamps));
  return ctx.kernels.hash_sha256({ data: bytes }).sha256.slice(0, 16);
}

function applied(data, file) {
  const state = readJson(data, file);
  if (state === null) return null;
  return typeof state.applied === "string" ? state.applied : "";
}

function saveTexel(data, rows, sig) {
  if (!rows.length && !sig) remove(data, TEXEL);
  else data.writeText(TEXEL, `{"applied":"${sig}","stamps":${rowsText(rows)},"version":1}`);
}

export function markTexelApplied(ctx, data) {
  const rows = loadStamps(data, TEXEL);
  saveTexel(data, rows, signature(ctx, rows));
}

export function markMeshStampsApplied(ctx, data) {
  const detail = signature(ctx, loadStamps(data, DETAIL));
  if (detail) data.writeJson(DETAIL_APPLIED, { applied: detail });
  else remove(data, DETAIL_APPLIED);
  markTexelApplied(ctx, data);
}

export function resetTexelApplied(data) {
  saveTexel(data, loadStamps(data, TEXEL), "");
}

export function transformSavedStamps(ctx, data, m) {
  const det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
    + m[2] * (m[4] * m[9] - m[5] * m[8]);
  const factor = Math.cbrt(Math.abs(det));
  const scale = factor <= 1e-12 ? 1 : factor;
  const transform = ([x, y, z, r, strength, stroke]) => [
    m[0] * x + m[1] * y + m[2] * z + m[3],
    m[4] * x + m[5] * y + m[6] * z + m[7],
    m[8] * x + m[9] * y + m[10] * z + m[11],
    clamp(r * scale, 0.002, 2.0), strength, stroke,
  ];
  const detail = loadStamps(data, DETAIL);
  if (detail.length) {
    const moved = detail.map(transform);
    const wasApplied = applied(data, DETAIL_APPLIED) === signature(ctx, detail);
    data.writeText(DETAIL, `{"stamps":${rowsText(moved)},"version":1}`);
    if (wasApplied) data.writeJson(DETAIL_APPLIED, { applied: signature(ctx, moved) });
  }
  const texel = loadStamps(data, TEXEL);
  if (texel.length) {
    const moved = texel.map(transform);
    const saved = applied(data, TEXEL) ?? "";
    saveTexel(data, moved, saved && saved === signature(ctx, texel) ? signature(ctx, moved) : saved);
  }
}

function summary(ctx, data, vid, file, recorded) {
  const stamps = loadStamps(data, file);
  const more = stamps.filter((row) => row[4] > 0).length;
  return {
    variant: vid, stamps: stampRows(stamps), count: stamps.length,
    strokes: new Set(stamps.map((row) => row[5])).size, more, less: stamps.length - more,
    applied: recorded === null || recorded === signature(ctx, stamps),
  };
}

function percentile(values, fraction) {
  const ordered = values.sort((a, b) => a - b);
  const n = (ordered.length - 1) * fraction;
  const i = Math.floor(n);
  return ordered[i] + (ordered[Math.ceil(n)] - ordered[i]) * (n - i);
}

function namedRegions(ctx, vid, regions) {
  if (!Object.keys(regions).length) return [];
  const files = ctx.variantData(vid);
  const mesh = readBestMeshBlob(ctx, vid, ["uv", "base"])?.blob
    || (files.exists("hp_mesh.glb") ? files.readBlob("hp_mesh.glb") : readBestMeshBlob(ctx, vid, ["textured"])?.blob);
  if (!mesh) throw actionError("Named detail regions need a mesh: generate one first.");
  const coord = new Float32Array(ctx.kernels.mesh_positions({ mesh }).data);
  if (!coord.length) throw actionError("Mesh has no vertices.");
  const points = [];
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < coord.length; i += 3) {
    const point = [coord[i], coord[i + 1], coord[i + 2]];
    point.forEach((value, axis) => {
      lo[axis] = Math.min(lo[axis], value);
      hi[axis] = Math.max(hi[axis], value);
    });
    points.push(point);
  }
  const h = Math.max(hi[1] - lo[1], 0.001);
  const y = ratio => lo[1] + ratio * h;
  const pct = (rows, axis, q = 0.5) => percentile(rows.map(p => p[axis]), q);
  const torso = points.filter(p => p[1] >= y(0.35) && p[1] <= y(0.80));
  const cx = torso.length >= 4 ? pct(torso, 0) : (lo[0] + hi[0]) / 2;
  const core = torso.filter(p => Math.abs(p[0] - cx) <= 0.20 * h);
  const body = core.length >= 4 ? core : torso;
  const cz = body.length >= 4 ? pct(body, 2) : (lo[2] + hi[2]) / 2;
  const front = body.length >= 4 ? pct(body, 2, 0.90) : hi[2];
  const result = [];
  Object.entries(regions).forEach(([name, strength], stroke) => {
    const key = name.trim().toLowerCase();
    const add = (pos, radius) => result.push({ pos, radius: radius * h, strength, stroke });
    if (key === "head" || key === "face") {
      let top = points.filter(p => p[1] >= y(0.85) && Math.abs(p[0] - cx) <= 0.25 * h);
      if (top.length < 4) top = points.filter(p => p[1] >= y(0.82));
      const hx = top.length ? pct(top, 0) : cx;
      let head = points.filter(p => p[1] >= y(0.82) && Math.abs(p[0] - hx) <= 0.22 * h);
      if (head.length < 4) head = points.filter(p => p[1] >= y(0.80));
      const zFront = pct(head, 2, 0.97);
      const zBack = Math.max(pct(head, 2, 0.03), zFront - 0.22 * h);
      add([hx, y(0.88), 0.80 * zFront + 0.20 * zBack], 0.18);
      if (key === "head") add([hx, y(0.915), 0.48 * zFront + 0.52 * zBack], 0.215);
    } else if (key === "hands") {
      const arm = points.filter(p => p[1] >= y(0.42) && p[1] <= y(0.92));
      const forward = arm.filter(p => p[2] >= front - 0.24 * h);
      for (const side of [-1, 1]) {
        const distance = p => side * (p[0] - cx);
        const candidate = p => distance(p) > 0.05 * h;
        let hand = (forward.length >= 8 ? forward : arm).filter(candidate);
        if (hand.length < 3) hand = arm.filter(candidate);
        if (hand.length >= 3) {
          const tip = percentile(hand.map(distance), 0.99) - 0.11 * h;
          const near = hand.filter(p => distance(p) >= tip);
          add([pct(near, 0), pct(near, 1), pct(near, 2)], 0.15);
        } else add([(side < 0 ? lo[0] : hi[0]) - side * 0.05 * h, y(0.76), cz], 0.15);
      }
    } else if (key === "feet") {
      let feet = points.filter(p => p[1] <= y(0.10));
      if (feet.length >= 4) {
        const tip = pct(feet, 2, 0.98) - 0.20 * h;
        const forward = feet.filter(p => p[2] >= tip);
        if (forward.length >= 2) feet = forward;
      }
      for (const side of [-1, 1]) {
        const foot = feet.filter(p => side < 0 ? p[0] < cx : p[0] >= cx);
        if (foot.length < 2) {
          add([cx + side * 0.09 * h, y(0.045), cz + 0.03 * h], 0.145);
          continue;
        }
        const x = pct(foot, 0), fy = pct(foot, 1), a = pct(foot, 2, 0.30), b = pct(foot, 2, 0.82);
        if (Math.abs(b - a) >= 0.02 * h) {
          add([x, fy, a], 0.145);
          add([x, fy, b], 0.145);
        } else add([x, fy, (a + b) / 2], 0.145);
      }
    } else throw actionError(`Unknown named region '${name}' (head | face | hands | feet).`);
  });
  return result;
}

export function buildStampActions() {
  const actions = {};
  const variant = { type: "string" };
  for (const [name, file, marker, isTexel] of [
    ["detail", DETAIL, DETAIL_APPLIED, false],
    ["texel", TEXEL, TEXEL, true],
  ]) {
    const route = `/mesh/${name}-stamps`;
    const read = (ctx, vid) => {
      const data = ctx.variantData(vid);
      const recorded = applied(data, marker);
      const result = summary(ctx, data, vid, file, isTexel ? recorded ?? "" : recorded);
      return isTexel ? { ...result, target: "texture", density_on: Boolean(recorded) } : result;
    };
    actions[`texture.${name}_stamps`] = {
      title: `Read the ${name} stamps`, effect: "read", http: `GET ${route}`,
      doc: `Read the saved ${name} stamps and whether the variant currently uses them.`,
      args: { type: "object", properties: { variant } },
      run(ctx, args) { return read(ctx, resolveVariant(ctx, args.variant)); },
    };
    actions[`texture.set_${name}_stamps`] = {
      title: `Save the ${name} stamps`, effect: "project", undo: "snapshot",
      doc: `Replace the variant's ${name} stamps.`,
      writes: ["density_stamps"], http: `POST ${route}`, pluginPerm: "projects",
      args: { type: "object", properties: { variant, stamps: {} } },
      run(ctx, args) {
        const vid = resolveVariant(ctx, args.variant);
        const data = ctx.variantData(vid);
        const rows = sanitizeStamps(args.stamps);
        const previous = applied(data, marker);
        if (isTexel) saveTexel(data, rows, previous ?? "");
        else {
          if (previous === null) data.writeJson(marker, { applied: signature(ctx, loadStamps(data, file)) });
          if (rows.length) data.writeText(file, `{"stamps":${rowsText(rows)},"version":1}`);
          else remove(data, file);
        }
        return read(ctx, vid);
      },
    };
  }
  actions.set_detail_regions = {
    http: "POST /mesh/detail-regions", title: "Paint triangle or texel density",
    doc: "Save detail brush regions by 3D position or anatomy. Rebuild the mesh or apply texel density to the saved bake.",
    effect: "project", undo: "snapshot", long: true, pluginPerm: "projects",
    writes: ["density_stamps", "base_mesh", "uv_mesh", "baked_texture", "textured_mesh"],
    args: { type: "object", properties: {
      variant, mode: { enum: ["replace", "append", "clear"] }, target: { enum: ["mesh", "texture"] },
      regions: { type: "array", items: { type: "object" } }, named: { type: "object" },
      rebuild: { type: "boolean" }, apply: { type: "boolean" }, max_faces: { type: "integer" },
    }, additionalProperties: false },
    async run(ctx, args) {
      const vid = resolveVariant(ctx, args.variant);
      const target = args.target ?? "mesh", mode = args.mode ?? "replace";
      const kind = target === "texture" ? "texel" : "detail";
      const explicit = mode === "clear" ? [] : args.regions ?? [];
      const named = mode === "clear" ? [] : namedRegions(ctx, vid, args.named ?? {});
      if (mode !== "clear" && !explicit.length && !named.length) throw actionError("Give regions or named (or mode=clear).");
      const rows = mode === "append" ? loadStamps(ctx.variantData(vid), kind === "texel" ? TEXEL : DETAIL) : [];
      let nextStroke = rows.reduce((max, row) => Math.max(max, row[5]), -1) + 1;
      for (const regions of [explicit, named]) {
        const strokes = new Map();
        for (const { pos, center, radius, strength, stroke } of regions) {
          const xyz = pos ?? center;
          if (!Array.isArray(xyz) || xyz.length !== 3 || !xyz.every(isNumber)
            || !isNumber(radius) || radius <= 0 || !isNumber(strength) || strength === 0) {
            throw actionError("Each region needs pos [x, y, z], radius > 0 and a non-zero strength.");
          }
          if (stroke != null && !isNumber(stroke)) throw actionError("stroke must be an integer.");
          const id = stroke == null ? nextStroke++ : Math.trunc(stroke);
          if (stroke != null && !strokes.has(id)) strokes.set(id, nextStroke++);
          rows.push([...xyz, radius, strength, stroke == null ? id : strokes.get(id)]);
        }
      }
      const saved = await ctx.call(`texture.set_${kind}_stamps`, { variant: vid, stamps: rows });
      const detail = { target, stamps: saved.count, strokes: saved.strokes, more: saved.more, less: saved.less, applied: saved.applied };
      if (target === "texture" && args.apply) {
        const result = await ctx.call("texture.apply_density", { variant: vid });
        return { ...result, detail: { ...detail, applied: !result.interrupted } };
      }
      if (args.rebuild) return { ...await ctx.call("mesh.redecimate", { variant: vid, max_faces: args.max_faces }), detail };
      return { variant: vid, detail };
    },
  };
  return actions;
}
