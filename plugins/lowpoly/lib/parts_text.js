import { roleLabel } from "./parts_metadata.js";

function fixed(value, digits) {
  const factor = 10 ** digits;
  const scaled = Math.abs(value) * factor;
  const lower = Math.floor(scaled);
  if (scaled - lower === 0.5 && lower % 2 === 0 && (2 * lower + 1) % (5 ** digits) === 0) {
    return (value < 0 ? "-" : "") + (lower / factor).toFixed(digits);
  }
  return Object.is(value, -0) ? "-" + (0).toFixed(digits) : value.toFixed(digits);
}

function number(value) {
  if (Object.is(value, -0)) return "-0";
  const [literal, exponent] = String(value).split("e");
  if (exponent === undefined) return literal;
  const negative = literal.startsWith("-");
  const [whole, tail = ""] = (negative ? literal.slice(1) : literal).split(".");
  const digits = whole + tail;
  const point = whole.length + Number(exponent);
  const unsigned = point <= 0 ? "0." + "0".repeat(-point) + digits
    : point >= digits.length ? digits + "0".repeat(point - digits.length)
      : digits.slice(0, point) + "." + digits.slice(point);
  return (negative ? "-" : "") + unsigned;
}

function axisName(axis) {
  let max = 0;
  if (Math.abs(axis[1]) > Math.abs(axis[max])) max = 1;
  if (Math.abs(axis[2]) > Math.abs(axis[max])) max = 2;
  if (Math.abs(axis[max]) > 0.999) return (axis[max] < 0 ? "-" : "+") + "XYZ"[max];
  return "(" + axis.map(v => fixed(v, 3)).join(", ") + ")";
}

const unitNames = new Map([
  ["1,0,0", ["RIGHT", "right"]], ["-1,0,0", ["LEFT", "left"]],
  ["0,1,0", ["UP", "up"]], ["0,-1,0", ["DOWN", "down"]],
  ["0,0,1", ["BACK", "forward"]], ["0,0,-1", ["FORWARD", "back"]],
]);

function engineAxis(axis, unity) {
  const coords = unity ? [axis[0], -axis[1], -axis[2]] : axis;
  const nearest = coords.map(Math.round);
  const name = coords.every((v, i) => Math.abs(v - nearest[i]) < 1e-6) ? unitNames.get(nearest.join(",")) : null;
  if (name) return "Vector3." + name[unity ? 1 : 0];
  return (unity ? "new Vector3(" : "Vector3(")
    + coords.map(v => fixed(v, 4) + (unity ? "f" : "")).join(", ") + ")";
}

const width = text => new TextEncoder().encode(text).length;

export function renderPartsText(doc, layout, mode, info, name) {
  const root = doc.parts.find(p => p.id === doc.root);
  const byId = new Map(doc.parts.map(p => [p.id, p]));
  const children = new Map();
  for (const part of doc.parts) {
    if (!children.has(part.parent)) children.set(part.parent, []);
    children.get(part.parent).push(part);
  }
  const title = `PARTS - ${name || "Prop"}`;
  const rig = mode === "skinned" ? "skinned (one bone per part)" : mode === "nodes" ? "node per part" : "static (no parts)";
  const lines = [title, "=".repeat(width(title)), "", `Rig: ${rig}`,
    "Space: Y up, ground at Y = 0, front faces +Z, metres. Angles in degrees, positive = the",
    "listed axis by the right-hand rule (glTF / Godot). Unity axes are converted below.",
    "", "Tree", "----", mode === "static" ? "(static: one mesh)" : "Root  (ground origin)"];
  function tree(part, depth) {
    lines.push(`${"  ".repeat(depth)}${part.name}  [${roleLabel(part.role)}]`);
    for (const child of children.get(part.id) ?? []) tree(child, depth + 1);
  }
  if (root) tree(root, 1);
  lines.push("", "Parts", "-----");
  const queue = root ? [root] : [];
  for (const part of queue) {
    queue.push(...(children.get(part.id) ?? []));
    const detail = layout.components[part.id];
    const parent = byId.get(part.parent)?.name ?? "Root";
    lines.push(part.name, `  role: ${part.role}   parent: ${parent}`,
      `  pivot: (${part.pivot.map(v => fixed(v, 3)).join(", ")})   axis: ${axisName(part.axis)} (${part.axis_preset})`);
    if (["wheel", "rotor", "track"].includes(part.role)) {
      lines.push(`  speed: ${number(part.limits.rpm)} rpm`);
    } else if (part.role !== "root") {
      lines.push(`  limits: ${number(part.limits.min)} .. ${number(part.limits.max)} deg`);
    }
    if (mode === "skinned") {
      const [bone, ...chain] = detail.bones;
      lines.push(`  bone: ${bone}` + (chain.length ? `  (+ chain: ${chain.join(", ")})` : ""));
    } else if (mode === "nodes") {
      lines.push(`  node: ${part.name}`);
    }
    const rest = detail.rest_identity ? "  (rest rotation = identity)"
      : "  (rest rotation tilts this axis onto the part axis; multiply by the rest)";
    lines.push(`  rotate about local ${axisName(detail.axis)}${rest}`);
    if (part.role === "track") {
      lines.push("  track: give the track its own material in-engine and scroll its UV offset (not baked: the atlas can't scroll)");
    }
  }
  lines.push("");
  const names = info?.animations?.filter(x => typeof x === "string") ?? [];
  const notes = info?.notes?.filter(x => typeof x === "string") ?? [];
  if (names.length) lines.push(`Clips: ${names.join(", ")}`, "");
  if (notes.length) lines.push(...notes.map(note => `Note: ${note}`), "");
  const chosen = doc.parts.find(p => p.role === "turret") ?? doc.parts.find(p => p.role !== "root") ?? doc.parts[0];
  const detail = layout.components[chosen.id];
  const path = [];
  for (let part = chosen; part; part = byId.get(part.parent)) path.unshift(part.name);
  const section = `Rotate ${chosen.name} from a script`;
  lines.push(section, "-".repeat(width(section)));
  const godot = engineAxis(detail.axis, false), unity = engineAxis(detail.axis, true);
  if (mode === "skinned") {
    lines.push("Godot 4 (GDScript, on the imported scene; Skeleton3D path may differ):",
      '  var skel := find_child("Skeleton3D") as Skeleton3D',
      `  skel.set_bone_pose_rotation(skel.find_bone("${chosen.name}"), Quaternion(${godot}, deg_to_rad(angle)))`);
  } else if (mode === "nodes") {
    lines.push("Godot 4 (GDScript):", `  var n: Node3D = find_child("${chosen.name}")`,
      `  n.quaternion = Quaternion(${godot}, deg_to_rad(angle))`);
  }
  if (mode === "static") {
    lines.push("Static export: no parts to rotate. Choose Rig: Skinned or Nodes.");
  } else {
    lines.push("Unity (C#, glTFast / UnityGLTF import):", `  var t = transform.Find("Root/${path.join("/")}");`,
      `  t.localRotation = Quaternion.AngleAxis(angle, ${unity});`);
    if (!detail.rest_identity) {
      lines.push("(This part's rest rotation isn't identity: multiply the rest rotation by the above.)");
    }
  }
  return lines.concat("").join("\n");
}
