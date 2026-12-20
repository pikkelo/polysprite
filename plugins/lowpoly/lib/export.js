import { getVariantMeta, glbBytes, glbParts, glbHasCutout, isGlbHeader, outfitWarnings, parseGlbJson, readProjectData, resolveVariant, slugify, validateSafeRelName } from "./common.js";
import { actionError, isBlobHandle } from "../shared-2d/common.js";
import { normalizeTexCfg } from "../shared-2d/presets.js";
import { exportClips, listUnifiedClips, readUnifiedRig } from "./rig_clips.js";
import { LOW_POLY_FILES, readFirst, rigVariant } from "./rig_files.js";
import { wiggleShader } from "./rig.js";
import { wiggleUvSets } from "./rig_shaders.js";
import { PROP_CATEGORIES } from "./prop_presets.js";
import { exportParts, MODES, propSource } from "./prop_parts.js";
import { exportPropIcons } from "./prop_icons.js";

const NO_CACHE = { "cache-control": "no-store, no-cache, must-revalidate, max-age=0", pragma: "no-cache", expires: "0" };
const SHADER_ENGINES = ["godot", "unity", "three"];
const MESH_WORDS = { rigged: "a rigged mesh", final: "a textured mesh", lp: "a mesh" };
const MESH_FIX = { tool: "generate_mesh", args: {}, needs_user_ok: true };
const CUTOUT_NOTE = "Alpha cutout: transparent touch-up texels. The GLB material is alphaMode MASK (cutoff 0.5),\n"
  + "doubleSided false (back faces culled) and the atlas PNG is RGBA with 0/255 alpha. Keep the\n"
  + "material opaque with alpha clip / scissor (not alpha blend) so depth sorting stays correct;\n"
  + "through a transparent texel you see what is behind it, or nothing where nothing is behind.";
const SAFE_ENTRY = /^[A-Za-z0-9_][A-Za-z0-9_.-]*(\/[A-Za-z0-9_][A-Za-z0-9_.-]*)*$/;
const MESH_KINDS = ["rigged", "final", "lp"];

function object(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function entryName(name) {
  if (name.length > 200 || name.includes("..") || !SAFE_ENTRY.test(name)) {
    throw new Error("'" + name + "' isn't a file name the export can hold");
  }
  return name;
}

function pluginFailure(error) {
  return actionError("A plugin changed the export so it can't be written: " + error.message + ".", "internal");
}

function fileBlob(ctx, value, name) {
  if (isBlobHandle(value)) return value;
  if (value instanceof Uint8Array || value instanceof ArrayBuffer) return ctx.blobs.create(value);
  throw new Error("'" + name + "' isn't bytes");
}

function checkedFiles(ctx, files) {
  if (!object(files)) throw new Error("files must be an object");
  return Object.fromEntries(Object.entries(files).map(([name, value]) => [entryName(name), fileBlob(ctx, value, name)]));
}

function textBlob(ctx, text) {
  return ctx.blobs.create(new TextEncoder().encode(text));
}

function strings(raw) {
  return (typeof raw === "string" ? raw.split(",") : raw ?? []).map(value => value.trim()).filter(Boolean);
}

function options(ctx, args) {
  const asked = [...new Set(strings(args.exporters))];
  const available = asked.length ? ctx.exporters.list() : [];
  const formats = asked.map(id => {
    const format = available.find(entry => entry.id === id);
    if (!format) {
      const names = available.map(entry => entry.id).sort().join(", ") || "none";
      throw actionError("No export format '" + id + "' (there are: " + names + ").", "not_found",
        { fix: { tool: "export_formats", args: {}, needs_user_ok: false } });
    }
    return format;
  });
  const extra = Object.keys(args.exporter_options ?? {}).filter(id => !asked.includes(id)).sort();
  if (extra.length) throw actionError("exporter_options names formats not asked for: " + extra.join(", ") + ".",
    "bad_request", { field: "exporter_options" });
  const ids = strings(args.variants);
  return {
    variants: ids.length ? ids : [ctx.project.activeVariant()],
    engine: args.engine?.trim().toLowerCase() || "godot",
    nearest: args.nearest ?? true, shader: args.shader ?? true, animations: args.animations ?? true, atlas: args.atlas ?? true, outline: args.outline ?? true, icons: args.icons ?? true,
    rig: args.rig ?? "static", height: args.height, merge_outfits: args.merge_outfits ?? false,
    formats, exporterOptions: args.exporter_options ?? {},
  };
}

function projectName(ctx, fallback) {
  const name = readProjectData(ctx).character?.character_name;
  return (typeof name === "string" && name.trim()) || fallback;
}

function label(rig) {
  return rig.meta.name?.trim() ? rig.meta.name : rig.id;
}

function unique(base, id, used) {
  while (used.has(base)) base += "_" + id;
  used.add(base);
  return base;
}

function thousands(number) {
  return String(number).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

function description(meta, includeAtlas, rigInfo) {
  const details = [];
  if (meta.mesh_stats?.faces > 0) details.push(thousands(meta.mesh_stats.faces) + " tris");
  const atlas = meta.atlas_info;
  if (includeAtlas && atlas?.width && atlas?.height) {
    details.push(atlas.width + "x" + atlas.height + " atlas" + (atlas.colors ? ", " + thousands(atlas.colors) + " colours" : ""));
  }
  if (rigInfo?.has_wiggle) details.push("jiggle: " + thousands(rigInfo.wiggle_active_verts) + " verts (_WIGGLE attribute)");
  return details;
}

function atlas(ctx, mesh) {
  return ctx.kernels.mesh_base_texture({ mesh }).blob;
}

function outline(ctx, mesh, tex, enabled) {
  const mode = tex?.outline ?? "none";
  if (!enabled || mode === "none") return { mesh, note: null };
  const width = tex.outline_width ?? 0.005;
  const color = tex.outline_color ?? "#141013";
  return {
    mesh: ctx.kernels.mesh_outline_hull({ mesh, mode, width, color }).blob,
    note: "3D outline (" + (mode === "color" ? color : mode) + ", inverted hull)",
  };
}

async function outfitHooks(ctx, rig, kind, base, mesh, opts) {
  try {
    const warning = await outfitWarnings(ctx, rig.id, "export");
    const response = await ctx.runHooks("export.outfit", {
      variant: rig.id, kind, base, glb: mesh, files: {}, notes: [], options: { engine: opts.engine, shader: opts.shader, atlas: opts.atlas },
    });
    if (!object(response)) throw new Error("the outfit hook must return an object");
    let glb = mesh;
    if (response.glb !== undefined) {
      glb = fileBlob(ctx, response.glb, base + ".glb");
      if (glb.$blob !== mesh.$blob && !isGlbHeader(ctx.blobs.read(glb))) throw new Error("'" + base + ".glb' isn't a GLB");
    }
    const files = checkedFiles(ctx, response.files ?? {});
    const notes = Array.isArray(response.notes) ? response.notes.filter(note => typeof note === "string") : [];
    notes.push(...warning.lost, ...warning.stale);
    return { mesh: glb, files, notes };
  } catch (e) {
    throw pluginFailure(e);
  }
}

function contributions(files, lines, entry) {
  Object.assign(files, entry.files);
  for (const note of entry.notes) lines.push("  " + note);
}

async function exporterFiles(ctx, opts, files, lines, base, meshes, info) {
  for (const format of opts.formats) {
    const kind = MESH_KINDS.find(key => meshes[key] && format.accepts.includes(key));
    if (!kind) {
      const want = format.accepts.map(key => MESH_WORDS[key] || key).join(" or ") || "a mesh";
      lines.push("  " + format.label + ": skipped (needs " + want + ")");
      continue;
    }
    try {
      const glb = meshes[kind];
      const png = atlas(ctx, glb);
      const rgba = png ? ctx.kernels.image_decode_rgba_nd({ image: png }) : null;
      const pixels = rgba ? { shape: rgba.$nd.shape, data: rgba.data } : null;
      const result = await ctx.exporters.run(format.id, { glb, kind, rig: kind === "rigged" ? info : null, atlas: pixels },
        opts.exporterOptions[format.id] ?? {});
      if (!object(result) || !Object.keys(result).length) throw new Error("it gave no files (it must return {file name: bytes})");
      for (const [name, data] of Object.entries(result)) {
        if (!name || /[\\/]/.test(name)) throw new Error("'" + name + "' isn't a plain file name");
        const entry = entryName(base + (/^[._]/.test(name) ? name : "_" + name));
        if (Object.hasOwn(files, entry)) throw new Error("it would replace " + entry);
        files[entry] = fileBlob(ctx, data, name);
        lines.push("  " + entry + ": " + format.label);
      }
    } catch (e) {
      if (e.field === "exporter_options") throw e;
      throw actionError("The " + format.label + " export failed (" + e.message + "), so nothing was saved. Export without it.",
        "internal", { exporter: format.id });
    }
  }
}

function finish(ctx, files, lines, opts, cutout, character) {
  const engine = opts.engine;
  const weighted = [];
  for (const name of opts.shader || !opts.nearest ? Object.keys(files).filter((file) => file.endsWith(".glb")) : []) {
    const bytes = ctx.blobs.read(files[name]);
    let shaped = opts.shader ? wiggleUvSets(bytes) : bytes;
    // wiggleUvSets returns the input unchanged when no primitive has _WIGGLE.
    if (shaped !== bytes) weighted.push(name);
    if (!opts.nearest) {
      const { doc, tail } = glbParts(new Uint8Array(shaped));
      for (const sampler of doc.samplers || []) {
        delete sampler.magFilter;
        delete sampler.minFilter;
      }
      if (doc.samplers?.length) shaped = glbBytes(doc, tail);
    }
    if (shaped !== bytes) files[name] = ctx.blobs.create(shaped);
  }
  if (cutout) lines.push("", CUTOUT_NOTE);
  if (opts.shader && SHADER_ENGINES.includes(engine)) {
    const shader = wiggleShader(engine, cutout);
    files["shaders/" + shader.name] = textBlob(ctx, shader.text);
    lines.push("", "Jiggle shader for " + engine + ": shaders/" + shader.name);
    lines.push(weighted.length ? "Jiggle weights in " + weighted.join(", ") : "No jiggle painted yet.");
  } else if (opts.shader && character) {
    lines.push("", "Generic glTF: no jiggle shader included (download one from Export > Single Files if needed).");
  }
  files["CONTENTS.txt"] = textBlob(ctx, lines.join("\n") + "\n");
}

function characterMeshes(rig) {
  return {
    rigged: readFirst(rig.files, ["rigged_mesh.glb"]),
    final: readFirst(rig.files, ["textured_mesh.glb"]),
    lp: readFirst(rig.files, LOW_POLY_FILES),
  };
}

async function buildCharacter(ctx, opts, variants) {
  const name = projectName(ctx, "character");
  const slug = slugify(name, "character");
  const lines = ["Polysprite export: " + name, ""];
  if (Number.isFinite(opts.height) && opts.height > 0) lines.push("Character height setting: " + opts.height.toFixed(2) + " m");
  const files = {};
  const used = new Set();
  const entries = [];
  let cutout = false;
  for (const rig of variants) {
    const meshes = characterMeshes(rig);
    const kind = MESH_KINDS.find(key => meshes[key]);
    if (!kind) {
      lines.push("- " + label(rig) + ": skipped (no mesh yet)");
      continue;
    }
    let mesh = meshes[kind];
    try {
      const result = ctx.kernels.mesh_compact({ mesh });
      if (result.stats.verts_after < result.stats.verts_before) mesh = result.blob;
    } catch {
      // Keep readable imports whose vertices cannot be compacted.
    }
    cutout ||= glbHasCutout(ctx.blobs.read(mesh));
    let names = [];
    if (kind === "rigged") ({ blob: mesh, clips: names } = exportClips(ctx, rig.id, mesh, opts.animations));
    const base = unique(slug + "_" + slugify(label(rig), rig.id), rig.id, used);
    const hooked = await outfitHooks(ctx, rig, kind, base, mesh, opts);
    const shaped = outline(ctx, hooked.mesh, rig.meta.tex_cfg, opts.outline);
    const desc = [kind === "rigged" ? names.length ? "rigged + animated" : "rigged" : kind === "final" ? "textured" : "untextured",
      ...description(rig.meta, true, kind === "rigged" ? rig.info : null)];
    if (shaped.note) desc.push(shaped.note);
    if (kind === "rigged" && rig.meta.rig_info) {
      desc.push((rig.info.bone_count || 22) + " bones (Mixamo names)");
      desc.push(names.length ? names.length + " clips (" + names.join(", ") + ")" : "0 clips");
    }
    const height = rig.meta.align_metrics?.aligned_crown_height ?? rig.meta.align_metrics?.target_height;
    if (Number.isFinite(height) && height > 0) desc.push(height.toFixed(2) + " m tall");
    meshes[kind] = shaped.mesh;
    entries.push({ ...hooked, mesh: shaped.mesh, rig, meshes, kind, base, desc });
  }
  if (!entries.length) throw actionError("None of the chosen outfits has a mesh yet.", "bad_request", { fix: MESH_FIX });
  if (opts.merge_outfits) {
    const merged = entries.length < 2 ? entries[0].mesh : ctx.kernels.mesh_merge({ meshes: entries.map(entry => entry.mesh), names: entries.map(entry => entry.base) }).blob;
    files[slug + ".glb"] = merged;
    lines.push("- " + slug + ".glb: " + entries.length + " outfits, each a mesh of its own name to show or hide:");
  }
  for (const entry of entries) {
    const { base, desc, mesh, kind, meshes, rig } = entry;
    if (opts.merge_outfits) lines.push("  * " + base + " (" + label(rig) + "): " + desc.join(" · "));
    else {
      files[base + ".glb"] = mesh;
      lines.push("- " + base + ".glb: " + desc.join(" · "));
    }
    contributions(files, lines, entry);
    if (opts.atlas && kind !== "lp") {
      const png = atlas(ctx, mesh);
      if (png) {
        files[base + "_atlas.png"] = png;
        lines.push("  " + base + "_atlas.png: texture atlas");
      }
    }
    await exporterFiles(ctx, opts, files, lines, base, meshes, rig.info);
  }
  const rigged = entries.filter(entry => entry.kind === "rigged");
  if (!opts.merge_outfits && entries.length >= 2 && (rigged.length >= 2 || rigged.some(entry => entry.rig.meta.skeleton_source === "default"))) {
    lines.push("", "Shared rig compatibility: outfits rigged with Base Rig share identical bone names, hierarchy,",
      "and inverseBindMatrices with the Default Outfit so they can attach to one shared skeleton at runtime.");
  }
  finish(ctx, files, lines, opts, cutout, true);
  return { name: slug + "_export.zip", files };
}

async function buildProp(ctx, opts, variants, persistIcons) {
  const mode = opts.rig.trim().toLowerCase() || "static";
  if (!MODES.includes(mode)) throw actionError("rig is static, skinned or nodes, not '" + opts.rig + "'.", "bad_request", { field: "rig" });
  const name = projectName(ctx, "prop");
  const slug = slugify(name, "prop");
  const category = readProjectData(ctx).character?.category;
  const lines = ["Polysprite prop export: " + name, "Category: " + (PROP_CATEGORIES[category]?.label ?? "Other"), ""];
  const files = {};
  const used = new Set();
  const single = variants.length === 1;
  let cutout = false;
  for (const rig of variants) {
    const source = propSource(rig.files);
    if (!source) {
      lines.push("- " + label(rig) + ": skipped (no mesh yet)");
      continue;
    }
    const textured = source.file === "textured_mesh.glb";
    const sourceKind = textured ? "final" : "lp";
    const kind = mode === "static" ? sourceKind : "rigged";
    const parts = mode === "static" ? null : exportParts(ctx, rig, source.blob, mode, opts.animations);
    const mesh = parts?.blob ?? source.blob;
    cutout ||= glbHasCutout(ctx.blobs.read(mesh));
    const base = unique(single ? slug : slug + "_" + slugify(label(rig), rig.id), rig.id, used);
    const hooked = await outfitHooks(ctx, rig, kind, base, mesh, opts);
    const shaped = outline(ctx, hooked.mesh, rig.meta.tex_cfg, opts.outline);
    const txtName = single ? "PARTS.txt" : base + "_PARTS.txt";
    files[base + ".glb"] = shaped.mesh;
    if (parts?.text) files[txtName] = textBlob(ctx, parts.text);
    const desc = [textured ? "textured" : "untextured", mode, ...description(rig.meta, textured, parts?.info)];
    if (shaped.note) desc.push(shaped.note);
    const dims = rig.meta.align_metrics?.dims_m;
    if (dims && [dims.length, dims.width, dims.height].every(Number.isFinite)) {
      desc.push(dims.length.toFixed(2) + " m long x " + dims.width.toFixed(2) + " m wide x "
        + dims.height.toFixed(2) + " m high, front +Z, ground Y=0");
    }
    lines.push("- " + base + ".glb: " + desc.join(" · "));
    contributions(files, lines, hooked);
    if (parts?.text) lines.push("  " + txtName + ": part tree, bone/node names, pivots, axes, limits, Godot + Unity snippet");
    if (opts.atlas && textured) {
      const png = atlas(ctx, source.blob) ?? atlas(ctx, shaped.mesh);
      if (png) {
        files[base + "_atlas.png"] = png;
        lines.push("  " + base + "_atlas.png: texture atlas");
      }
    }
    if (opts.icons) {
      try {
        const icons = exportPropIcons(ctx, rig, source, persistIcons);
        const sizes = Object.keys(icons);
        for (const size of sizes) files["icons/" + base + "_" + size + ".png"] = icons[size];
        if (sizes.length) lines.push("  icons/" + base + "_<size>.png: inventory icons (" + sizes.join(", ") + " px)");
      } catch (e) {
        lines.push("  icons skipped: " + e.message);
      }
    }
    const meshes = { [sourceKind]: source.blob };
    if (parts) meshes.rigged = shaped.mesh;
    await exporterFiles(ctx, opts, files, lines, base, meshes, rig.info);
  }
  if (!used.size) throw actionError("None of the chosen variants has a mesh yet.", "bad_request", { fix: MESH_FIX });
  finish(ctx, files, lines, opts, cutout, false);
  return { name: slug + "_export.zip", files };
}

async function bundle(ctx, args, persistIcons = false) {
  const opts = options(ctx, args);
  const variants = opts.variants.map(id => rigVariant(ctx, id, missing => `Outfit '${missing}' not found.`));
  const built = ctx.project.info()?.kind === "prop"
    ? await buildProp(ctx, opts, variants, persistIcons)
    : await buildCharacter(ctx, opts, variants);
  let files;
  try {
    files = checkedFiles(ctx, await ctx.runHooks("export.files", built.files));
    if (!Object.keys(files).length) throw new Error("it has no files left");
  } catch (e) {
    throw pluginFailure(e);
  }
  const { blob } = ctx.kernels.zip_create({ entries: files });
  return { name: built.name, blob, files: Object.keys(files) };
}

function localTimestamp() {
  const date = new Date();
  const pad = value => String(value).padStart(2, "0");
  return date.getFullYear() + pad(date.getMonth() + 1) + pad(date.getDate()) + "-"
    + pad(date.getHours()) + pad(date.getMinutes()) + pad(date.getSeconds());
}

export async function runUnifiedExport(ctx, args) {
  const built = await bundle(ctx, args, true);
  const stem = built.name.slice(0, -4) + "_" + localTimestamp();
  for (let n = 1; n <= 10000; n++) {
    const file = stem + (n === 1 ? "" : "_" + n) + ".zip";
    try {
      const saved = ctx.exports.writeNewBlob(file, built.blob);
      return { ...saved, files: built.files, exported: true };
    } catch (e) {
      if (e.code !== "conflict") throw e;
    }
  }
  throw actionError("Too many exports with the same name in this second. Try again.", "busy", { retryable: true });
}

function queryFlag(value, key) {
  if (value === undefined) return undefined;
  if (["1", "true", "on", "yes"].includes(value.toLowerCase())) return true;
  if (["0", "false", "off", "no"].includes(value.toLowerCase())) return false;
  throw actionError(key + " must be true or false.", "bad_request", { field: key });
}

export async function exportBundleRoute(ctx, req) {
  const args = Object.fromEntries(Object.entries(req.queryParams).map(([key, values]) => [key, values[0]]));
  for (const key of ["atlas", "outline", "icons", "merge_outfits", "nearest"]) args[key] = queryFlag(args[key], key);
  if (args.height !== undefined) args.height = Number(args.height);
  if (args.exporter_options !== undefined) {
    try {
      args.exporter_options = JSON.parse(args.exporter_options);
    } catch {
      throw actionError("exporter_options must be an object.", "bad_request", { field: "exporter_options" });
    }
  }
  const built = await bundle(ctx, args);
  return { status: 200, content_type: "application/zip", filename: built.name, headers: NO_CACHE, body: ctx.blobs.read(built.blob) };
}

export function buildExportActions() {
  const list = { anyOf: [{ type: "string" }, { type: "array", items: { type: "string" } }] };
  return {
    export_bundle: {
      title: "Export bundle (.zip)",
      doc: "Save a ZIP with the best mesh for each selected outfit, textures and export notes.",
      group: "agent", effect: "project", undo: "keep", long: true,
      args: { type: "object", additionalProperties: false, properties: {
        outfits: { type: "array", items: { type: "string" }, description: "Outfit IDs. Omit to export the active outfit." },
        engine: { type: "string", description: "Game engine or glTF target." },
        shader: { type: "boolean", description: "Include the jiggle shader for the engine (default true)." },
        animations: { type: "boolean", description: "Include the animation clips; the rig is exported either way (default true)." },
        atlas: { type: "boolean", description: "Include separate texture atlases." },
        outline: { type: "boolean", description: "Include the outline where supported." },
        icons: { type: "boolean", description: "Include inventory icons for props." },
        height: { type: "number", description: "Scale the exported model to this height in metres." },
        rig: { type: "string", description: "Rig or parts export mode." },
      } },
      run(ctx, { outfits, ...args }) {
        const active = ctx.project.activeVariant();
        return runUnifiedExport(ctx, { ...args, variants: outfits?.length ? outfits : [active] });
      },
    },
    "export.save": {
      doc: "Write a ZIP containing the selected meshes and their export options.",
      title: "Exporting outfits…", group: "export", http: "POST /export/save",
      effect: "project", undo: "keep", pluginPerm: "exports", long: true,
      args: { type: "object", additionalProperties: false, properties: {
        variants: list, nearest: { type: "boolean" }, engine: { type: "string" }, shader: { type: "boolean" }, animations: { type: "boolean" }, atlas: { type: "boolean" }, outline: { type: "boolean" },
        height: { type: "number" }, rig: { type: "string" }, icons: { type: "boolean" }, merge_outfits: { type: "boolean" },
        exporters: list, exporter_options: { type: "object" },
      } },
      run: runUnifiedExport,
    },
    "export.formats": {
      doc: "List the enabled plugin formats that can be added to the ZIP.",
      title: "List the extra export formats", group: "export", http: "GET /export/formats", effect: "read",
      run: ctx => ({ formats: ctx.exporters.list() }),
    },
  };
}

function libraryAsset(id, type, label, rel_path, variant = null, meta = {}) {
  return { id, type, label, rel_path, variant, url: "", meta };
}

function meshHeight(files, filename) {
  let doc;
  try {
    doc = parseGlbJson(files.read(filename));
  } catch (error) {
    if (error?.code === "cancelled") throw error;
    return null;
  }
  if (!Array.isArray(doc?.meshes)) return null;
  let bottom = Infinity;
  let top = -Infinity;
  for (const mesh of doc.meshes) {
    for (const primitive of Array.isArray(mesh?.primitives) ? mesh.primitives : []) {
      const accessor = doc.accessors?.[primitive?.attributes?.POSITION];
      if (Number.isFinite(accessor?.min?.[1]) && Number.isFinite(accessor?.max?.[1])) {
        bottom = Math.min(bottom, accessor.min[1]);
        top = Math.max(top, accessor.max[1]);
      }
    }
  }
  return top >= bottom ? Math.round((top - bottom) * 1000) / 1000 : null;
}

export function summarizeCharacter(ctx) {
  const data = readProjectData(ctx);
  const prop = ctx.project.info()?.kind === "prop";
  const stages = prop ? ["Empty", "Concept", "View", "Mesh", "Textured", "Parts"]
    : ["Empty", "Concept", "T-Pose", "Mesh", "Textured", "Rigged"];
  const assets = [];
  if (ctx.projectData.exists("thumb.png")) assets.push(libraryAsset("thumb", "image/png", "Thumbnail", "data/lowpoly/thumb.png"));
  const thumb = assets[0]?.id ?? null;
  let projectStage = 0;
  let hasRig = false;
  const variants = ctx.project.listVariants().map(id => {
    const variant = getVariantMeta(ctx, id);
    const files = ctx.variantData(id);
    const mesh = [["Rigged", "rigged_mesh.glb"], ["Textured", "textured_mesh.glb"], ["Mesh", "uv_mesh.glb"], ["Mesh", "base_mesh.glb"]]
      .find(([, file]) => files.exists(file));
    const meshStage = mesh?.[0];
    hasRig ||= meshStage === "Rigged";
    let variantStage = files.exists("tpose.png") ? 2 : 0;
    if (prop && files.exists("parts.json")) variantStage = 5;
    else if (!prop && meshStage === "Rigged") variantStage = 5;
    else if (meshStage === "Textured" || meshStage === "Rigged") variantStage = 4;
    else if (mesh || files.exists("hp_mesh.glb")) variantStage = 3;
    projectStage = Math.max(projectStage, variantStage);
    const rig = meshStage === "Rigged" ? readUnifiedRig(ctx, id) : null;
    const clips = rig ? listUnifiedClips(ctx, id) : [];
    if (mesh) {
      const [, filename] = mesh;
      const metrics = variant.align_metrics;
      assets.push(libraryAsset(
        `variant:${id}/mesh`, "mesh/glb", `${variant.name || id} (${stages[variantStage]})`,
        `variants/${id}/lowpoly/${filename}`, id,
        {
          stage: meshStage.toLowerCase(),
          height_m: metrics?.dims_m?.height ?? metrics?.aligned_crown_height ?? metrics?.target_height
            ?? meshHeight(files, filename),
          clips: clips.map(({ name, duration }) => ({ name, duration_s: duration })),
          bones: rig?.joints.map(joint => joint.name) ?? [],
        },
      ));
    }
    return { id, name: variant.name || id, meta: { stage: stages[variantStage], clip_count: clips.length, joints: rig?.joints.length ?? 0 } };
  });
  return { stage: stages[projectStage], thumb_asset_id: thumb, variants, assets, meta: {
    character_name: data.character?.character_name ?? "", has_concept: false,
    has_mesh: projectStage >= 3, has_texture: projectStage >= 4, has_rig: hasRig, finished: projectStage >= 3,
  } };
}

const TYPES = { glb: "model/gltf-binary", png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp",
  json: "application/json", npz: "application/octet-stream", txt: "text/plain; charset=utf-8" };
const MESH_DOWNLOAD_NAMES = {
  "hp_mesh.glb": "hp.glb", "uv_mesh.glb": "lp.glb", "textured_mesh.glb": "final.glb", "rigged_mesh.glb": "rigged.glb",
};
const OUTLINE_MESH_FILES = new Set(["base_mesh.glb", "uv_mesh.glb", "textured_mesh.glb", "rigged_mesh.glb"]);

export function assetRouteHandler(ctx, req) {
  const { kind, name } = req.params;
  const safe = validateSafeRelName(name, "name");
  let files = ctx.projectData;
  let path = safe;
  let filename;
  let outlineCfg;
  let animated = null;
  const asked = (option) => ["1", "true", "yes"].includes(req.queryParams[option]?.[0]?.trim().toLowerCase());
  switch (kind) {
    case "project":
      break;
    case "variant": {
      const variant = resolveVariant(ctx, req.queryParams.variant?.[0], id => `Outfit '${id}' not found.`);
      files = ctx.variantData(variant);
      if (/^[a-z0-9_]+\.glb$/.test(path)) filename = `${variant}_${MESH_DOWNLOAD_NAMES[path] ?? path}`;
      if (asked("export") && path === "rigged_mesh.glb") animated = variant;
      if (asked("outline") && OUTLINE_MESH_FILES.has(path)) outlineCfg = normalizeTexCfg(getVariantMeta(ctx, variant).tex_cfg);
      break;
    }
    default:
      throw actionError("Unknown asset kind '" + kind + "'.", "bad_request", { field: "kind" });
  }
  if (!files.exists(path)) throw actionError("Asset '" + path + "' not found.", "not_found");
  let mesh = null;
  if (animated) mesh = exportClips(ctx, animated, files.readBlob(path)).blob;
  if (outlineCfg) ({ mesh } = outline(ctx, mesh ?? files.readBlob(path), outlineCfg, true));
  const body = mesh ? ctx.blobs.read(mesh) : files.read(path);
  return { status: 200, content_type: TYPES[path.split(".").at(-1).toLowerCase()] ?? "application/octet-stream",
    filename, headers: { "cache-control": "no-store" }, body: asked("export") ? wiggleUvSets(body) : body };
}
