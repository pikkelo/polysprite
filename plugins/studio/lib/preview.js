// The agent's look-at-results tools: render_preview, view_3d and pick_3d.
//
// The outfit argument is the kernel's variant (outfits -> variants). The character plugin's actions
// name it `variant`, so these tools take `variant` too, and view_3d answers `variant`. Messages keep
// the word "outfit" (the app's label for a variant).
//
// Images come back as `images: [{label, name, png, width, height}]` (png: the PNG bytes); the
// kernel stores each as a job file and gives the agent `{url, label}`. `name` is the file
// name for it.

import { contactSheet, encodePng, fitImage, imageEntry } from "./images.js";
import { pyFloatStr, pyListRepr, renderAimedTile, runPick3d, runView3d, MESH_KINDS } from "./aiming.js";
import {
  CONCEPT_ASSET,
  conceptAssetId,
  openProjectFiles,
  requireVariant,
  variantAssetId,
  variantFields,
  variantMeshes,
} from "./project_files.js";

export const VIEW_YAWS_DEG = {
  front: 0.0,
  three_quarter: 35.0,
  side: 90.0,
  back: 180.0,
  right: -90.0,
  three_quarter_back: 145.0,
};
export const VERTICAL_VIEW_PITCHES_DEG = { top: 90.0, under: -90.0 };

const SHOW_MODEL_ALIASES = new Set(["final", "rigged", "lp", "hp", "baked_raw", "mesh", "3d"]);

const VARIANT_DESC = "The outfit to act on; the active one when left out.";
const MESH_DESC = "Which mesh: auto (rigged, else textured, else low-poly; the default), or that mesh.";
const YAW_DESC = "Degrees, -180..180: 0 front (+Z), 90 left (+X), -90 right, 180 back.";
const PITCH_DESC = "Degrees, -90..90: 90 from the top, -90 from under.";
const FOCUS_DESC = "Frame on head, hands, torso, feet, a prop part_id, or [cx, cy, cz, radius]; default: the whole model.";
const MESH_ENUM = ["auto", "lp", "final", "rigged", "baked_raw", "hp"];

function badRequest(message) {
  return new ActionError(message, { code: "bad_request", status: 400 });
}

function notFound(message) {
  return new ActionError(message, { code: "not_found", status: 404 });
}

/** A file-name-safe slug of `text`. */
export function slugify(text, fallback, maxLen = 32) {
  const s = String(text || "").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, maxLen);
  return s || fallback;
}

/** Seconds since midnight UTC, five digits. */
function stamp5() {
  return String(Math.floor(Date.now() / 1000) % 86400).padStart(5, "0");
}

/** Normalizes the `show` argument: a string becomes a list; mesh names mean `model`; no repeats. */
export function coerceShow(v) {
  if (typeof v === "string") v = [v];
  if (!Array.isArray(v)) return v;
  const out = [];
  const seen = new Set();
  for (const item of v) {
    let s = typeof item === "string" ? item.trim().toLowerCase() : item;
    if (SHOW_MODEL_ALIASES.has(s)) s = "model";
    if (!seen.has(s)) {
      seen.add(s);
      out.push(s);
    }
  }
  return out;
}

export function normViewKey(v) {
  return String(v || "").trim().toLowerCase().replaceAll("3/4", "three_quarter").replaceAll(" ", "_").replaceAll("-", "_");
}

/** {blob, bytes} of a GLB asset; bytes only when the JavaScript side needs them. */
function glbBytes(ctx, glb) {
  if (!glb.bytes) glb.bytes = new Uint8Array(ctx.blobs.read(glb.blob));
  return glb;
}

function renderHorizontalViews(ctx, glb, views, { size, shading, wireframe, clip, clipFrac, supersample }) {
  const res = ctx.kernels.mesh_render_views({
    mesh: glb.blob,
    views: views.slice(),
    size: Math.trunc(size),
    shading,
    wireframe: Boolean(wireframe),
    clip: clip === undefined ? null : clip,
    clip_frac: Number(clipFrac),
    supersample: Math.trunc(supersample),
  });
  return {
    tiles: res.views.map((v) => ({ label: String(v.label), blob: v.blob })),
    clip: res.clip,
    clips: res.clips,
    textured: Boolean(res.textured),
    faces: Math.trunc(res.faces),
  };
}

/**
 * The kernel renders the horizontal views; "top" / "under" come from the
 * spatial aiming renderer. Tiles are [{label, blob}].
 */
export function renderViews(ctx, glb, views, { size = 320, shading = "texture", wireframe = false, clip = null, clipFrac = 0.5, supersample = 2 } = {}) {
  if (!views.length) throw badRequest("Provide at least one view name.");
  const opts = { size, shading, wireframe, clip, clipFrac, supersample };
  const normKeys = views.map(normViewKey);
  if (!normKeys.some((k) => k in VERTICAL_VIEW_PITCHES_DEG)) return renderHorizontalViews(ctx, glb, views, opts);

  const horizViews = views.filter((_, i) => !(normKeys[i] in VERTICAL_VIEW_PITCHES_DEG));
  const horizRes = horizViews.length ? renderHorizontalViews(ctx, glb, horizViews, opts) : null;
  let hi = 0;
  const tiles = [];
  let clips = horizRes !== null ? horizRes.clips : [];
  let textured = horizRes !== null ? horizRes.textured : false;
  let faces = horizRes !== null ? horizRes.faces : 0;
  for (const k of normKeys) {
    if (k in VERTICAL_VIEW_PITCHES_DEG) {
      const vres = renderAimedTile(ctx, glbBytes(ctx, glb), {
        yaw: 0.0,
        pitch: VERTICAL_VIEW_PITCHES_DEG[k],
        size: Math.max(32, Math.trunc(size)),
        shading,
        wireframe,
        clip,
        clipFrac,
        supersample,
      });
      tiles.push({ label: clip ? `${k} (${clip})` : k, blob: encodePng(ctx, vres.image) });
      if (horizRes === null) {
        clips = vres.clips;
        textured = vres.textured;
        faces = vres.faces;
      }
    } else {
      tiles.push(horizRes.tiles[hi++]);
    }
  }
  return { tiles, clip, clips, textured, faces };
}

/** A small contact sheet of a variant's mesh for a step's answer ([] on any problem). */
export async function quickSheet(ctx, files, vid, kinds, views, shading, clip, name) {
  const meshes = variantMeshes(files, vid);
  const kind = kinds.find((k) => k in meshes);
  if (kind === undefined) return [];
  let glb;
  let tiles;
  let r;
  try {
    glb = { blob: await ctx.library.readAssetBlob(files.path, meshes[kind]) };
    r = renderViews(ctx, glb, views, { size: 200, shading, wireframe: false, clip: null, clipFrac: 0.5, supersample: 2 });
  } catch (e) {
    if (e instanceof ActionError && e.code === "cancelled") throw e;
    return [];
  }
  tiles = r.tiles.map((t) => ({ label: `${kind}: ${t.label}`, blob: t.blob }));
  if (clip && r.clips && r.clips.length) {
    const picked = r.clips.includes(clip) ? clip : r.clips[0];
    try {
      const cr = renderViews(ctx, glb, ["three_quarter"], { size: 200, shading, wireframe: false, clip: picked, clipFrac: 0.5, supersample: 2 });
      tiles = tiles.concat(cr.tiles);
    } catch (e) {
      if (e instanceof ActionError && e.code === "cancelled") throw e;
    }
  }
  if (!tiles.length) return [];
  const label = `contact sheet: ${tiles.map((t) => t.label).join(", ")}`;
  try {
    const sheet = contactSheet(ctx, tiles, "", tiles.length);
    return [imageEntry(ctx, `${name}.png`, sheet.blob, label, sheet.width, sheet.height)];
  } catch (e) {
    if (e instanceof ActionError && e.code === "cancelled") throw e;
    return [];
  }
}

/** The character's name for the sheet title. */
function characterName(data) {
  const ident = data.character && typeof data.character === "object" ? data.character : {};
  return String(ident.character_name || "").trim();
}

/** The concept for an outfit: its source concept iteration, else the project concept. */
async function variantConcept(ctx, files, vid) {
  const src = variantFields(files, vid).source_concept_id;
  if (src && files.ids.has(conceptAssetId(src))) return ctx.library.readAssetBlob(files.path, conceptAssetId(src));
  if (files.ids.has(CONCEPT_ASSET)) return ctx.library.readAssetBlob(files.path, CONCEPT_ASSET);
  return null;
}

async function renderPreview(ctx, req) {
  const show = (req.show !== null && req.show !== undefined ? coerceShow(req.show) : ["concept", "tpose", "model"]).map((s) =>
    String(s).trim().toLowerCase(),
  );
  const bad = show.filter((s) => !["concept", "tpose", "model"].includes(s));
  if (bad.length) throw badRequest(`show: unknown ${pyListRepr(bad)}; use concept, tpose, model.`);

  const size = Math.min(Math.max(Math.trunc(req.size !== null && req.size !== undefined ? req.size : 320), 128), 768);
  const shading = req.shading !== null && req.shading !== undefined ? req.shading : "texture";
  const wireframe = req.wireframe !== null && req.wireframe !== undefined ? Boolean(req.wireframe) : false;
  const clipTime = req.clip_time !== null && req.clip_time !== undefined ? Number(req.clip_time) : 0.5;
  const separate = req.separate !== null && req.separate !== undefined ? Boolean(req.separate) : false;
  // A single view name works like a one-item list (as `show`), so "front" isn't refused.
  const views = req.views !== null && req.views !== undefined ? [].concat(req.views) : ["front", "side", "back", "three_quarter"];
  const clip = req.clip === undefined ? null : req.clip;

  const files = await openProjectFiles(ctx);
  const vid = requireVariant(ctx, req.variant);
  const kind = String(files.kind || "character");
  const cname = characterName(files.data) || kind;
  const isProp = kind === "prop";
  const meshes = variantMeshes(files, vid);

  const tiles = [];
  if (show.includes("concept")) {
    const conceptBlob = await variantConcept(ctx, files, vid);
    if (conceptBlob !== null) tiles.push({ label: "concept", image: fitImage(ctx, conceptBlob, size) });
  }
  const tposeId = variantAssetId(vid, "tpose.png");
  if (show.includes("tpose") && files.ids.has(tposeId)) {
    const tposeBlob = await ctx.library.readAssetBlob(files.path, tposeId);
    tiles.push({ label: isProp ? "clean view" : "T-pose", image: fitImage(ctx, tposeBlob, size) });
  }

  const info = {};
  if (show.includes("model")) {
    const want = String(req.mesh || "auto").trim().toLowerCase();
    let chosen;
    if (want === "auto") {
      chosen = ["rigged", "final", "lp"].find((k) => k in meshes) ?? null;
      if (clip !== null && "rigged" in meshes) chosen = "rigged";
    } else {
      chosen = MESH_KINDS.includes(want) && want in meshes ? want : null;
      if (chosen === null) {
        const avail = Object.keys(meshes).sort();
        throw notFound(`No '${want}' mesh on outfit '${vid}'. Available: ${avail.length ? avail.join(", ") : "none"}.`);
      }
    }

    if (chosen !== null) {
      if (clip !== null && chosen !== "rigged") {
        throw badRequest("A clip needs the rigged mesh: run auto_rig (characters) or bake_part_clips (props).");
      }
      const glb = { blob: await ctx.library.readAssetBlob(files.path, meshes[chosen]) };
      const rendered = renderViews(ctx, glb, views, {
        size,
        shading,
        wireframe,
        clip: chosen === "rigged" ? clip : null,
        clipFrac: clipTime,
        supersample: 2,
      });
      for (const t of rendered.tiles) tiles.push({ label: `${chosen}: ${t.label}`, blob: t.blob });
      info.mesh = chosen;
      info.faces = rendered.faces;
      info.textured = Boolean(rendered.textured && shading === "texture" && chosen !== "lp" && "final" in meshes);
      info.clip = rendered.clip;
      info.clips_available = rendered.clips;
    } else if (!tiles.length) {
      throw notFound("Nothing to show yet: generate a concept first.");
    }
  }

  if (!tiles.length) throw notFound("Nothing to show yet for that selection.");

  for (const t of tiles) {
    if (!t.blob) t.blob = encodePng(ctx, t.image);
  }
  const stamp = stamp5();
  const images = [];
  if (separate) {
    tiles.forEach((t, i) => {
      const slug = slugify(t.label, `tile${i}`, 32);
      images.push(imageEntry(ctx, `preview_${stamp}_${i}_${slug}.png`, t.blob, t.label, size, size));
    });
  } else {
    const cols = tiles.length === 5 ? 5 : Math.min(tiles.length, 4);
    const sheet = contactSheet(ctx, tiles, `${cname} · ${vid}`, cols);
    const label = `contact sheet: ${tiles.map((t) => t.label).join(", ")}`;
    images.push(imageEntry(ctx, `preview_${stamp}.png`, sheet.blob, label, sheet.width, sheet.height));
  }
  info.images = images;
  return info;
}

async function view3d(ctx, req) {
  const files = await openProjectFiles(ctx);
  const res = await runView3d(ctx, files, {
    variant: req.variant,
    mesh: req.mesh,
    yaw: req.yaw,
    pitch: req.pitch,
    focus: req.focus,
    size: req.size,
    overlay: req.overlay,
    shading: req.shading,
  });
  const meta = res.meta;
  const cam = meta.camera;
  const ovNote = req.overlay && req.overlay !== "none" ? `, ${req.overlay}` : "";
  const label = `${meta.mesh_kind} yaw=${pyFloatStr(cam.yaw)} pitch=${pyFloatStr(cam.pitch)}${ovNote}`;
  const img = imageEntry(ctx, `view3d_${stamp5()}.png`, encodePng(ctx, res.image), label, res.image.width, res.image.height);
  return { ...meta, images: [img] };
}

async function pick3d(ctx, req) {
  const files = await openProjectFiles(ctx);
  return runPick3d(ctx, files, {
    variant: req.variant,
    mesh: req.mesh,
    yaw: req.yaw,
    pitch: req.pitch,
    focus: req.focus,
    x: req.x,
    y: req.y,
    coords: req.coords,
    size: req.size,
  });
}

const variantArg = { type: ["string", "null"], description: VARIANT_DESC };
const meshArg = { type: ["string", "null"], enum: [...MESH_ENUM, null], description: MESH_DESC };
const focusArg = { type: ["string", "array", "null"], items: { type: "number" }, description: FOCUS_DESC };

export const previewActions = {
  render_preview: {
    title: "Render preview images",
    doc: [
      "Look at the results: one PNG contact sheet with the concept, the T-pose (Clean View for props) and",
      "the 3D model from front / side / back / 3/4 (plus top / under when listed in views; textured with nearest",
      "filtering like the app, or clay), optionally with a wireframe and optionally posed at a frame of a baked",
      "clip. Use `show` with `concept`, `tpose`, or `model` (omit `show` for all three) and `mesh` to pick a mesh",
      "variant. Rendered on the CPU, headless. Use it after every mesh / texture / rig step to check the result.",
    ].join("\n"),
    effect: "read",
    group: "agent",
    args: {
      type: "object",
      additionalProperties: false,
      properties: {
        show: {
          type: ["array", "string", "null"],
          items: { type: "string" },
          description: "What to show: any of concept, tpose, model (all three when left out).",
        },
        views: {
          type: ["array", "string", "null"],
          items: { type: "string" },
          description:
            "Model views: front, three_quarter, side, back, right, three_quarter_back, top, under; " +
            "default front, side, back, three_quarter.",
        },
        mesh: meshArg,
        shading: { type: ["string", "null"], enum: ["texture", "clay", null], description: "texture (the default) or clay." },
        wireframe: { type: ["boolean", "null"], description: "Draw the triangle edges (default false)." },
        clip: { type: ["string", "null"], description: "Pose the rigged mesh at a frame of this baked clip." },
        clip_time: { type: ["number", "null"], description: "Where in the clip, 0..1 (default 0.5)." },
        size: { type: ["integer", "null"], description: "Tile size in px, 128..768 (default 320)." },
        separate: { type: ["boolean", "null"], description: "One PNG per tile instead of one contact sheet (default false)." },
        variant: variantArg,
      },
    },
    run: renderPreview,
  },

  view_3d: {
    title: "Render 3D camera view",
    doc: [
      "Render the outfit's 3D model from any camera angle (yaw -180..180: 0 = front +Z, +90 = left +X,",
      "-90 = right -X, 180 = back -Z; pitch -90..90: +90 = top, -90 = under), framed on the whole model or",
      "`focus` (head, hands, torso, feet, a prop part_id, or [cx, cy, cz, radius]), with an optional diagnostic",
      "`overlay` (none, wireframe, hidden, parts, joints, uv_grid). Pair with pick_3d at the same yaw, pitch and",
      "focus to get exact 3D coordinates, UVs, part_id and nearest_joint before editing.",
    ].join("\n"),
    effect: "read",
    group: "agent",
    args: {
      type: "object",
      additionalProperties: false,
      properties: {
        variant: variantArg,
        mesh: meshArg,
        yaw: { type: "number", default: 0.0, description: YAW_DESC },
        pitch: { type: "number", default: 0.0, description: PITCH_DESC },
        focus: focusArg,
        size: { type: "integer", default: 384, description: "Image size in px, 64..1024." },
        overlay: {
          type: "string",
          enum: ["none", "wireframe", "hidden", "parts", "joints", "uv_grid"],
          default: "none",
          description: "A diagnostic overlay (hidden: texels no bake view saw).",
        },
        shading: { type: "string", enum: ["texture", "clay"], default: "texture", description: "texture or clay." },
      },
    },
    run: view3d,
  },

  pick_3d: {
    title: "Pick 3D surface point",
    doc: [
      "Cast an orthographic ray into the outfit's 3D model at (x, y) under the given yaw, pitch and focus",
      "(normalized 0.0..1.0 from top-left by default, or pixel coordinates when coords='px') and return the",
      "exact world point, face normal, face_index, UV, atlas texel, hex colour, prop part_id, nearest_joint",
      "and whether the texel was unseen during baking.",
    ].join("\n"),
    effect: "read",
    group: "agent",
    args: {
      type: "object",
      additionalProperties: false,
      properties: {
        variant: variantArg,
        mesh: meshArg,
        yaw: { type: "number", default: 0.0, description: `${YAW_DESC} The same as the view_3d it picks in.` },
        pitch: { type: "number", default: 0.0, description: PITCH_DESC },
        focus: focusArg,
        x: { type: "number", default: 0.5, description: "Across, from the left: 0..1, or px with coords=px." },
        y: { type: "number", default: 0.5, description: "Down, from the top: 0..1, or px with coords=px." },
        coords: {
          type: "string",
          enum: ["norm", "normalized", "px"],
          default: "norm",
          description: "norm (0..1) or px (pixels of size).",
        },
        size: { type: "integer", default: 384, description: "The view's size in px, 64..1024 (as in view_3d)." },
      },
    },
    run: pick3d,
  },
};
