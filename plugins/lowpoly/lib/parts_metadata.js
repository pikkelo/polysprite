const roleRows = [
  ["root", "Root (body)", "yaw", 0, 0, 30, 1],
  ["none", "None (still)", "fixed", 0, 0, 0, 1],
  ["wheel", "Wheel", "spin_auto", 0, 0, 90, 1],
  ["track", "Track", "fixed", 0, 0, 0, 1],
  ["turret", "Turret", "yaw", -45, 45, 0, 1],
  ["barrel", "Barrel", "pitch", -5, 15, 0, 1],
  ["lid", "Lid / Hatch", "hinge_auto", 0, 105, 0, 1],
  ["door", "Door", "hinge_auto", 0, 70, 0, 1],
  ["rotor", "Rotor / Fan", "spin_auto", 0, 0, 240, 1],
  ["antenna", "Antenna / Flag", "roll", -12, 12, 0, 3],
  ["generic", "Generic", "hinge_auto", -30, 30, 0, 1],
];
export const ROLES = roleRows.map(row => row[0]);
export const AXES = ["yaw", "pitch", "roll", "spin_auto", "hinge_auto", "fixed", "custom"];
export const MODES = ["skinned", "nodes", "static"];
const roleDefaults = Object.fromEntries(roleRows.map(([id, , axis_preset, min, max, rpm, chain]) =>
  [id, { axis_preset, min, max, rpm, chain }]));
const labels = new Map(roleRows.map(([id, label]) => [id, label]));
export const roleLabel = role => labels.get(role) ?? "Generic";
const clipLibrary = [
  ["idle", "Idle", ["Idle"], "Gentle bob on the root (+ toon squash), rotors turn"],
  ["drive", "Drive", ["Drive"], "Wheels spin at their rpm, rotors turn, the body rocks"],
  ["turret_sweep", "Turret Sweep", ["Turret_Sweep"], "Turrets yaw through their limits, barrels pitch"],
  ["fire", "Fire", ["Fire"], "Barrel recoil, body kick (+ toon squash)"],
  ["open_close", "Open / Close", ["Open", "Close"], "Lids and doors swing to their limit and back (two clips)"],
  ["spin", "Spin", ["Spin"], "Pickup turntable: the whole prop spins and bobs"],
  ["wave", "Wave", ["Wave"], "Antennas / flags sway (bend along their chain bones)"],
].map(([id, label, names, hint]) => ({ id, label, names, hint }));
export const PROP_CLIPS = clipLibrary.map(clip => clip.id);
export const choices = {
  roles: roleRows.map(([id, label]) => ({ id, label })),
  axis_presets: AXES, role_defaults: roleDefaults, clip_library: clipLibrary, export_modes: MODES,
};

export function readPartsDocument(ctx, data) {
  if (!data) return null;
  let json;
  try {
    json = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(ctx.blobs.read(data)));
  } catch (error) {
    if (error.code === "cancelled" || error.code === "timeout") throw error;
    return null;
  }
  return ctx.kernels.geometry_component_document({ doc: json }).doc;
}

export function encodePartsDocument(ctx, doc) {
  return ctx.kernels.geometry_component_document({ doc, serialize: true }).blob;
}

/** Which library clips the parts can play, by clip id: each needs a part whose role moves it. */
export function availableClips(doc) {
  const roles = new Set(doc.parts.filter(p => p.axis_preset !== "fixed" || p.role === "root").map(p => p.role));
  const has = (...names) => names.some(name => roles.has(name));
  return {
    idle: true, drive: has("wheel", "rotor", "track"), turret_sweep: has("turret", "barrel"), fire: has("barrel"),
    open_close: has("lid", "door"), spin: true, wave: has("antenna"),
  };
}

export function partsPayload(doc, layout) {
  return {
    parts: doc.parts.map(({ anchors, ...part }) => {
      const rig = Object.hasOwn(layout.components, part.id) ? layout.components[part.id] : null;
      if (!rig) return part;
      const info = { bones: rig.bones, bone_axis_local: roundVector(rig.axis, 5), rest_identity: rig.rest_identity };
      if (rig.tip) info.tip = roundVector(rig.tip, 5);
      return { ...part, ...info };
    }),
    root: doc.root, clips: doc.clips, toon: doc.toon, export_mode: doc.export_mode, guess_roles: doc.guess_roles,
    model: layout.model,
    available_clips: availableClips(doc),
  };
}

function roundVector(vector, digits) {
  const factor = 10 ** digits;
  return vector.map(v => Math.sign(v) * Math.round(Math.abs(v * factor)) / factor);
}

const unchangedRole = doc => doc.guess_roles ? "generic" : "none";

export function setPartsRoot(doc, id) {
  const parts = new Map(doc.parts.map(p => [p.id, p]));
  const next = parts.get(id);
  if (!next) throw new ActionError(`Unknown part id '${id}'.`);
  if (doc.root === id) return doc;
  const chain = [];
  for (let parent = id; parent != null; parent = parts.get(parent)?.parent) {
    if (chain.includes(parent)) throw new ActionError("That would make a part its own ancestor.");
    chain.push(parent);
  }
  for (let i = 1; i < chain.length; i++) {
    const parent = parts.get(chain[i]);
    if (parent) parent.parent = chain[i - 1];
  }
  next.parent = null;
  next.role = "root";
  const old = parts.get(doc.root);
  if (old) {
    old.role = unchangedRole(doc);
    delete old.custom.role;
  }
  doc.root = id;
  return doc;
}

function fixTree(doc, parts) {
  if (!parts.has(doc.root)) doc.root = doc.parts[0]?.id ?? "";
  for (const part of doc.parts) {
    if (part.id === doc.root) {
      part.parent = null;
      part.role = "root";
    } else {
      if (!parts.has(part.parent) || part.parent === part.id) part.parent = doc.root;
      if (part.role === "root") part.role = unchangedRole(doc);
    }
  }
  const parents = new Map(doc.parts.map(p => [p.id, p.parent]));
  for (const part of doc.parts) {
    const seen = new Set();
    for (let parent = part.id; parent != null; parent = parents.get(parent)) {
      if (seen.has(parent)) {
        part.parent = doc.root;
        break;
      }
      seen.add(parent);
    }
  }
}

function sanitizeName(name, fallback) {
  const normalized = name.trim().replace(/[^a-zA-Z0-9_]+/g, "_").replace(/^_+|_+$/g, "") || fallback;
  return Array.from(/^\d/.test(normalized) ? `${fallback}_${normalized}` : normalized).slice(0, 48).join("");
}

function setParent(doc, parts, part, parent) {
  if (part.id === doc.root) {
    if (parent) throw new ActionError("The root part has no parent.");
    return;
  }
  if (!parent) throw new ActionError("Unknown parent None.");
  if (parent === part.id || !parts.has(parent)) throw new ActionError(`Unknown parent '${parent}'.`);
  const seen = new Set();
  for (let id = parent; id != null && !seen.has(id); id = parts.get(id)?.parent) {
    if (id === part.id) throw new ActionError("That would make a part its own ancestor.");
    seen.add(id);
  }
  part.parent = parent;
  part.custom.parent = true;
}

function applyLimits(part, patch) {
  for (const [field, bound] of [["min", 360], ["max", 360], ["rpm", 3000]]) {
    if (patch[field] == null) continue;
    if (!Number.isFinite(patch[field])) throw new ActionError(`limits.${field} must be finite.`);
    part.limits[field] = Math.max(-bound, Math.min(patch[field], bound));
  }
  if (part.limits.min > part.limits.max) [part.limits.min, part.limits.max] = [part.limits.max, part.limits.min];
  part.custom.limits = true;
}

export function updatePartsDocument(doc, updates) {
  const parts = new Map(doc.parts.map(p => [p.id, p]));
  const touched = [];
  for (const update of updates) {
    const part = parts.get(update.id);
    if (!part) throw new ActionError(`Unknown part id '${update.id}'.`);
    const { name, role, pivot, axis, axis_preset, limits, chain } = update;
    if (update.reset) {
      part.custom = {};
      if (part.id !== doc.root) {
        if (ROLES.includes(part.auto.role)) part.role = part.auto.role;
        if (parts.has(part.auto.parent)) part.parent = part.auto.parent;
      }
      part.axis_preset = (roleDefaults[part.role] ?? roleDefaults.generic).axis_preset;
      touched.push(part.id);
      continue;
    }
    if (name != null) {
      part.name = sanitizeName(name, part.name);
      part.custom.name = true;
    }
    if (role != null) {
      if (!ROLES.includes(role)) throw new ActionError(`Unknown role '${role}'.`);
      if (part.id === doc.root && role !== "root") {
        throw new ActionError("The root part keeps the Root role; make another part the root first.");
      }
      if (role === "root" && part.id !== doc.root) {
        setPartsRoot(doc, part.id);
      } else if (role !== part.role) {
        part.role = role;
        part.custom.role = true;
        for (const field of ["pivot", "axis", "limits", "chain"]) if (update[field] == null) delete part.custom[field];
        if (axis_preset == null) part.axis_preset = roleDefaults[role].axis_preset;
        touched.push(part.id);
      }
    }
    if (Object.hasOwn(update, "parent")) {
      setParent(doc, parts, part, update.parent);
      if (part.id !== doc.root && !part.custom.pivot) touched.push(part.id);
    }
    if (pivot != null) {
      if (!pivot.every(Number.isFinite)) throw new ActionError("pivot must be three finite numbers.");
      part.pivot = roundVector(pivot, 5);
      part.custom.pivot = true;
    } else if (update.pivot_auto) {
      delete part.custom.pivot;
      touched.push(part.id);
    }
    if (axis_preset != null) {
      if (!AXES.includes(axis_preset)) throw new ActionError(`Unknown axis preset '${axis_preset}'.`);
      part.axis_preset = axis_preset;
      if (axis_preset === "custom") {
        if (axis == null) part.custom.axis = true;
      } else {
        delete part.custom.axis;
        touched.push(part.id);
      }
    }
    if (axis != null) {
      const length = Math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2);
      if (!axis.every(Number.isFinite) || length < 1e-9) throw new ActionError("axis must be a non-zero vector of three numbers.");
      part.axis = roundVector(Number.isFinite(length) ? axis.map(x => x / length) : [0, 1, 0], 5);
      part.axis_preset = "custom";
      part.custom.axis = true;
    }
    if (limits != null) applyLimits(part, limits);
    if (chain != null) {
      part.chain = Math.max(1, Math.min(chain, 4));
      part.custom.chain = true;
    }
  }
  fixTree(doc, parts);
  return { doc, touched };
}
