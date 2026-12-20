const ROLE_NAMES = new Map(Object.entries({
  wheel: "Wheel", turret: "Turret", barrel: "Barrel", lid: "Lid", door: "Door",
  rotor: "Rotor", antenna: "Antenna", sway: "Antenna", hinge: "Hinge",
}));

function baseName(part, min, center, span) {
  if (part.root) return "Body";
  if (ROLE_NAMES.has(part.role)) return ROLE_NAMES.get(part.role);
  const height = (part.center[1] - min[1]) / span[1];
  const offset = Math.abs(part.center[0] - center[0]);
  const [x, y, z] = part.extent;
  const largest = Math.max(x, y, z, 1e-4);
  const slender = largest / Math.max(Math.min(x, y, z), 1e-4) > 2.6;
  if (height < 0.28 && offset > span[0] * 0.18 && y > x * 0.6) return "Wheel";
  if (slender && z === largest && height > 0.45) return "Barrel";
  if (slender && y === largest && height > 0.6) return "Antenna";
  if (height > 0.65 && offset < span[0] * 0.2) return "Top";
  return "Part";
}

function spatialSuffix([dx, dy, dz], span) {
  const lr = dx > span[0] * 0.08 ? "L" : dx < -span[0] * 0.08 ? "R" : "";
  const fb = dz > span[2] * 0.08 ? "F" : dz < -span[2] * 0.08 ? "R" : "";
  if (lr) return fb + lr;
  if (fb) return fb === "F" ? "Front" : "Back";
  if (dy > span[1] * 0.08) return "Top";
  if (dy < -span[1] * 0.08) return "Bottom";
  return "";
}

export function suggestPartNames(ctx, params, doc) {
  const { min, max, parts } = ctx.kernels.geometry_component_bounds({ ...params, doc });
  const center = min.map((low, i) => 0.5 * (low + max[i]));
  const span = min.map((low, i) => Math.max(max[i] - low, 1e-4));
  const groups = new Map();
  for (const part of parts) {
    const base = baseName(part, min, center, span);
    if (!groups.has(base)) groups.set(base, []);
    groups.get(base).push(part);
  }
  const names = [];
  const used = new Set();
  for (const [base, group] of groups) {
    for (const part of group) {
      const offset = part.center.map((value, i) => value - center[i]);
      const suffix = group.length > 1 ? spatialSuffix(offset, span)
        : base === "Door" && Math.abs(offset[0]) > span[0] * 0.12 ? (offset[0] > 0 ? "L" : "R") : "";
      const candidate = suffix ? `${base} ${suffix}` : base;
      let name = candidate;
      for (let i = 2; used.has(name); i++) name = `${candidate} ${i}`;
      used.add(name);
      names.push([part.id, name]);
    }
  }
  return Object.fromEntries(names);
}
