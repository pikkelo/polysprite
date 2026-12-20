import {words} from "../shared-agent/agent.js";

const CARD_LIMIT = 1600;

const SHELL_SLOTS = [
  {
    id: "app.drawer",
    screen: null,
    region: "drawer",
    owner: "shell",
    capabilities: [],
    doc: "App-wide collapsible drawer toggled from the top header across all screens (pair with [[drawers]] in plugin.toml).",
    example: '// ui/drawer.js\nps.mount("app.drawer", ps.ui.frame({ title: "Notes" }));',
  },
  {
    id: "screen.workbench",
    screen: null,
    region: "body",
    owner: "shell",
    capabilities: [],
    doc: "Full screen workspace body for a screen with layout: \"workbench\". Supply your own controls, toolbar, and view.",
    example: '// ui/workbench.js (the page\'s screen id is the plugin.js screens key)\nps.mount("screen.workbench", null, {\n  screen: "my_tool",\n  mount(wb) { wb.root.append(ps.ui.frame({ title: "My Tool" })); },\n});',
  },
  {
    id: "screen.view",
    screen: null,
    region: "viewport",
    owner: "shell",
    capabilities: [],
    doc: "Custom view frame inside a split or gallery screen alongside shell-managed cards.",
    example: '// ui/view.js\nps.mount("screen.view", null, {\n  draw(root, item, view) { root.textContent = String(item?.id ?? ""); },\n});',
  },
];

const GPU_DOCS = {
  "/anima/generate": {
    doc: "Anima 2D image generation with optional init image, reference image, LoRAs, alpha pass, and pixel decode.",
    args: "models { dit_path, text_path, vae_path }, prompt, negative?, width, height, steps, cfg, seed, sampler?, scheduler?, loras?, init_image_path?, denoise?, ref_image_path?, papify?, out_path",
    returns: "{ ok, elapsed_s, width, height, channels, out_path: BlobHandle }",
  },
  "/anima/alpha": {
    doc: "Return an RGBA cutout at the input size. Use pixel_alpha_tae_path for a 1x sprite or alpha_tae_path for a soft cutout.",
    args: "models, adapter_path, alpha_tae_path?, pixel_alpha_tae_path?, image_path ({ $blob_file }), steps, seed, out_path ({ $out_file: \".png\" })",
    returns: "{ ok, elapsed_s, width, height, out_path: BlobHandle }",
  },
  "/anima/mvpaint": {
    doc: "Paint six multi-view renders at once from position and normal maps using Anima.",
    args: "models, adapter_path, ref_adapter_path, prompt, res, steps, cfg, seed, ref_image_path, pos_paths, nrm_paths, out_paths",
    returns: "{ ok, elapsed_s, res, crop, out_paths }",
  },
  "/paint/hunyuan": {
    doc: "Paint six multi-view renders using Hunyuan paint.",
    args: "model_dir, res, steps, guidance_scale, seed, ref_image_path, normal_paths, position_paths, camera_info_gen, out_paths",
    returns: "{ ok, elapsed_s, n_views, res, out_paths }",
  },
  "/rig/generate": {
    doc: "Predict skin weights and skeleton with SkinTokens.",
    args: "model_dir, mesh_path ({ $blob_file }), skeleton_path, out_path, humanoid, beams?",
    returns: "{ ok, elapsed_s, out_path }",
  },
  "/hy3d/generate": {
    doc: "Generate a 3D mesh and latent from one reference image using Hunyuan3D.",
    args: "model_dir, image_path ({ $blob_file }), out_glb ({ $out_file: \".glb\" }), out_latent_bin?, octree, steps, seed, keep_loaded?",
    returns: "{ ok, elapsed_s, verts, faces, out_glb, out_latent_bin? }",
  },
  "/hy3d/remesh": {
    doc: "Rebuild a 3D mesh from its saved Hunyuan3D latent with optional knife cuts.",
    args: "model_dir, latent_bin ({ $blob_file }), out_glb ({ $out_file: \".glb\" }), octree, cuts_raw?, keep_loaded?",
    returns: "{ ok, elapsed_s, verts, faces, carved, out_glb }",
  },
  "/onnx/run": {
    doc: "Run one ONNX model inference (prefer ctx.onnx.run for automatic device fallback).",
    args: "model_path (model token), device?, inputs (tensor map)",
    returns: "{ ok, elapsed_s, outputs }",
  },
  "/onnx/generate": {
    doc: "Autoregressive token generation with an ONNX model (prefer ctx.onnx.generate).",
    args: "model_path, device?, prompt_ids, eos_token_ids, max_tokens, temperature?, top_p?, rep_penalty?",
    returns: "{ ok, elapsed_s, token_ids }",
  },
};

const GUIDE_ALIASES = {
  pages: "ui2d",
  ui: "ui2d",
  "2d": "ui2d",
  "3d": "ui3d",
  viewer: "ui3d",
  onnx: "gpu",
  toml: "manifest",
  defineplugin: "declare",
};

function cleanOwner(owner) {
  return String(owner || "kernel").replace(/^plugin:/, "");
}

function firstLine(text, max = 110) {
  const line = String(text || "").trim().split(/\r?\n/, 1)[0].replace(/\s+/g, " ");
  return line.length <= max ? line : line.slice(0, max - 3).replace(/\s+\S*$/, "") + "...";
}

function capCard(text, limit = CARD_LIMIT) {
  const normalized = String(text || "").trim();
  if (normalized.length <= limit) return normalized;
  return normalized.slice(0, limit - 16).trimEnd() + "\n... (truncated)";
}

export function parseCards(markdown) {
  const cards = new Map();
  let name = "";
  let lines = [];
  for (const rawLine of String(markdown || "").split(/\r?\n/)) {
    const match = rawLine.match(/^##\s+([a-z0-9_-]+)\s*$/i);
    if (match) {
      if (name) cards.set(name, lines.join("\n").trim());
      name = match[1].toLowerCase();
      lines = [];
    } else if (name) {
      lines.push(rawLine);
    }
  }
  if (name) cards.set(name, lines.join("\n").trim());
  return cards;
}

// The generated reference (docs/api.json, written by scripts/gen_plugin_reference.mjs): one line per member.
function renderApi(api, key) {
  const k = key.trim().toLowerCase();
  if (k === "icons") return `Drawer icon names (plugin.toml [[drawers]] icon):\n${api.drawerIcons.join(", ")}`;
  const list = k.startsWith("ctx") ? api.ctx : k.startsWith("ps") ? api.ps : null;
  if (!list) return `Unknown api '${key}'. Use api:ps, api:ctx, api:icons, or a part such as api:ps.pending, api:ps.ui, api:ctx.me.`;
  const picked = list.filter(m => m.path === k || m.path.startsWith(k + ".") || m.path.toLowerCase() === k || m.path.toLowerCase().startsWith(k + "."));
  if (!picked.length) return `No member '${key}'. Call plugin.docs({ topic: "api:${k.startsWith("ctx") ? "ctx" : "ps"}" }) for all of them.`;
  const lines = picked
    .filter((m, i) => m.params !== null || m.doc || !(picked[i + 1] && picked[i + 1].path.startsWith(m.path + ".")))
    .map(m => `- ${m.path}${m.params === null ? "" : `(${m.params})`}${m.when ? ` [only when ${m.when}]` : ""}${m.doc ? ` — ${m.doc}` : ""}`);
  const globals = k === "ctx" ? ["", "Globals in plugin code:", ...api.globals.map(g => `- ${g.path}${g.params === null ? "" : `(${g.params})`}`)] : [];
  return [`API ${k} (from the code that builds it; options and returns are in the member's note):`, ...lines, ...globals].join("\n");
}

function guideSummary(body) {
  const lines = String(body || "").split(/\r?\n/).map(l => l.trim()).filter(Boolean);
  return firstLine(lines[1] || lines[0] || "", 95);
}

function kernelPrefix(opName) {
  const idx = String(opName || "").indexOf("_");
  return idx > 0 ? opName.slice(0, idx) : String(opName || "");
}

function summarizeSchema(schema, maxProps = 8) {
  if (!schema || typeof schema !== "object") return "{}";
  const props = schema.properties && typeof schema.properties === "object" ? schema.properties : null;
  if (!props) return schema.type ? String(schema.type) : "object";
  const req = new Set(Array.isArray(schema.required) ? schema.required : []);
  const entries = Object.entries(props);
  if (!entries.length) return "{}";
  const shown = entries.slice(0, maxProps).map(([key, def]) => {
    const opt = req.has(key) ? "" : "?";
    const type = Array.isArray(def?.enum)
      ? def.enum.slice(0, 5).map(v => JSON.stringify(v)).join("|")
      : Array.isArray(def?.type) ? def.type.join("|") : (def?.type || "any");
    return `${key}${opt}: ${type}`;
  });
  if (entries.length > maxProps) shown.push(`+${entries.length - maxProps} more`);
  return `{ ${shown.join(", ")} }`;
}

function allSlots(surface) {
  const live = (surface.slots || []).filter(s => s && typeof s.id === "string");
  const seen = new Set(live.map(s => s.id));
  return [...live, ...SHELL_SLOTS.filter(s => !seen.has(s.id))];
}

function formatIndex(surface, guides) {
  const stages = surface.stages || [];
  const liveSlots = surface.slots || [];
  const artifacts = surface.artifacts || [];
  const steps = surface.steps || [];
  const methods = surface.methods || [];
  const kinds = surface.kinds || [];
  const actions = surface.actions || [];
  const exporters = surface.exporters || [];
  const kernels = surface.kernels || [];
  const gpus = surface.gpu_endpoints || [];

  const kindNames = kinds.map(k => k.id).slice(0, 6).join(", ");
  const kernelGroups = [...new Set(kernels.map(k => kernelPrefix(k.name)))].slice(0, 6).join(", ");
  const guideNames = [...guides.keys()].join(" | ");

  const lines = [
    "# Polysprite Plugin Surface",
    "Call plugin.docs({ topic }) with a category, exact ID, or search words.",
    "",
    "Live (enabled plugins):",
    `- stages (${stages.length}): hook points (ctx.runHooks)`,
    `- slots (${liveSlots.length} + ${SHELL_SLOTS.length} shell): UI frame mount points`,
    `- artifacts (${artifacts.length}): project/variant files & deps`,
    `- steps (${steps.length}${methods.length ? `, ${methods.length} methods` : ""}): pipeline steps`,
    `- kinds (${kinds.length}): project kinds${kindNames ? ` (${kindNames})` : ""}`,
    `- actions (${actions.length}): public ctx.call targets`,
    `- exporters (${exporters.length}): export formats`,
    `- kernels (${kernels.length}): CPU ops (${kernelGroups || "none"})`,
    `- gpu (${gpus.length}): ctx.gpu.call endpoints`,
    "",
    "Guides:",
    `- guide:${guideNames}`,
    "- api:ps (a page's `ps`), api:ctx (a handler's `ctx`), api:icons: every member with its signature; guides give the rules.",
    "- Writing a page (ui/)? Read guide:ui2d and guide:ux first.",
    "",
    'Examples: "stages", "kernels:palette", "stage:texture.post", "op:image_apply_outline", "guide:fork"',
  ];
  return lines.join("\n");
}

function renderStageCard(stage) {
  const owner = cleanOwner(stage.owner);
  const schema = stage.schema && typeof stage.schema === "object" ? stage.schema : null;
  const contract = [];
  if (schema?.in) contract.push(`- in: ${typeof schema.in === "string" ? schema.in : JSON.stringify(schema.in)}`);
  if (schema?.out) contract.push(`- out: ${typeof schema.out === "string" ? schema.out : JSON.stringify(schema.out)}`);
  if (!contract.length) contract.push("- payload: object passed to each hook in order; return updated payload or null/undefined to pass through.");
  contract.push(`- continueOnError: ${!!stage.continue_on_error}`);
  const example = typeof schema?.example === "string" && schema.example.trim()
    ? schema.example.trim()
    : `hooks: [{\n  stage: ${JSON.stringify(stage.id)},\n  run(ctx, payload) {\n    return payload;\n  },\n}]`;
  return capCard([
    `[stage] ${stage.id}  (owner: ${owner}, continueOnError: ${!!stage.continue_on_error})`,
    stage.doc || "Pipeline hook stage.",
    "",
    "Contract:",
    ...contract,
    "",
    "Example:",
    "```js",
    example,
    "```",
    "",
    "See: stages, guide:declare, guide:fork",
  ].join("\n"));
}

function renderSlotCard(slot) {
  const owner = cleanOwner(slot.owner);
  const caps = Array.isArray(slot.capabilities) && slot.capabilities.length ? slot.capabilities.join(", ") : "none";
  const screenText = slot.screen ? `screen: ${JSON.stringify(slot.screen)}, ` : "";
  const isViewer = Array.isArray(slot.capabilities) && slot.capabilities.includes("viewer");
  const isShell = SHELL_SLOTS.some(s => s.id === slot.id);
  const example = slot.example && slot.example.trim()
    ? slot.example.trim()
    : `// plugin.js\n` +
      `pages: [{ id: "my_tool.panel", title: "My Panel", slot: ${JSON.stringify(slot.id)},` +
      `${slot.screen ? ` screen: ${JSON.stringify(slot.screen)},` : ""} kit: "core", scripts: ["panel.js"] }]\n` +
      `// ui/panel.js: an extension slot is an ES module the shell mounts into a shadow root\n` +
      `export function mount(root, ps) {\n  root.append(ps.ui.frame({ title: "My Panel" }));\n  return () => {}; // cleanup\n}`;
  return capCard([
    `[slot] ${slot.id}  (owner: ${owner}, ${screenText}region: ${slot.region || "body"})`,
    slot.doc || "UI frame mount slot.",
    "",
    "Contract:",
    `- capabilities: [${caps}]${isViewer ? " (ps.viewer, ps.peers, ps.pending, ps.ui, ps.call)" : " (ps.ui, ps.call, ps.pending, ps.assets)"}`,
    `- page: { id, title, slot: ${JSON.stringify(slot.id)},${slot.screen ? ` screen: ${JSON.stringify(slot.screen)},` : ""} kit?: "core"|"3d", scripts: [...], styles?: [...] }`,
    isShell
      ? `- call ps.mount(${JSON.stringify(slot.id)}, el, opts) once in your ui/ script (api:ps.mount).`
      : "- export function mount(root, ps) { ...; return cleanup } from your ui/ script; do not call ps.mount.",
    "",
    "Example:",
    "```js",
    example,
    "```",
    "",
    `See: slots, ${isViewer ? "guide:ui3d, " : ""}guide:ui2d, guide:ux, guide:manifest`,
  ].join("\n"));
}

function renderArtifactCard(art) {
  const owner = cleanOwner(art.owner);
  const scope = art.scoped_to_variant ? "variant" : "project";
  const contract = [
    `- scope: ${scope} (scopedToVariant: ${!!art.scoped_to_variant})`,
  ];
  if (art.kinds?.length) contract.push(`- kinds: [${art.kinds.join(", ")}]`);
  if (art.depends_on?.length) contract.push(`- dependsOn: [${art.depends_on.join(", ")}]`);
  if (art.files?.length) contract.push(`- files: [${art.files.slice(0, 6).join(", ")}${art.files.length > 6 ? `, +${art.files.length - 6} more` : ""}]`);
  if (art.data_keys?.length) contract.push(`- dataKeys: [${art.data_keys.join(", ")}]`);
  if (art.validate_fn) contract.push("- validate: owner validates writes before commit");
  const sampleFile = art.files?.[0];
  const sampleKey = art.data_keys?.[0];
  const body = sampleFile
    ? `{ files: { ${JSON.stringify(sampleFile)}: blob } }`
    : sampleKey ? `{ data: { ${JSON.stringify(sampleKey)}: value } }` : "{ files: {}, data: {} }";
  const opts = art.scoped_to_variant ? ", { variant: ctx.project.activeVariant() }" : "";
  return capCard([
    `[artifact] ${art.id}  (owner: ${owner}, ${scope})`,
    art.doc || `${art.label || art.id} artifact.`,
    "",
    "Contract:",
    ...contract,
    "",
    "Example:",
    "```js",
    `await ctx.artifacts.write(${JSON.stringify(art.id)}, ${body}${opts});`,
    "```",
    "",
    "See: artifacts, guide:ctx, guide:declare",
  ].join("\n"));
}

function renderStepCard(step, methods) {
  const owner = cleanOwner(step.owner);
  const stepMethods = (methods || []).filter(m => m.step === step.id);
  const contract = [
    `- card: ${step.card || step.id}`,
    `- mainAction: ${step.main_action || "none"}`,
  ];
  if (step.produces?.length) contract.push(`- produces: [${step.produces.join(", ")}]`);
  if (step.needs?.length) contract.push(`- needs: [${step.needs.join(", ")}]`);
  if (step.after || step.before) contract.push(`- order: after=${step.after || "-"}, before=${step.before || "-"}`);
  if (step.kinds?.length) contract.push(`- kinds: [${step.kinds.join(", ")}]`);
  if (step.optional) contract.push("- optional: true");
  if (stepMethods.length) contract.push(`- methods: ${stepMethods.map(m => `${m.id} (${cleanOwner(m.owner)})`).join(", ")}`);
  return capCard([
    `[step] ${step.id}  (owner: ${owner})`,
    step.doc || `${step.card || step.id} pipeline step.`,
    "",
    "Contract:",
    ...contract,
    "",
    "Example:",
    "```js",
    `// Add an alternative method for this step in definePlugin:`,
    `methods: [{ step: ${JSON.stringify(step.id)}, id: "my-method", label: "My Method", run(ctx, args) { /* ... */ } }]`,
    "```",
    "",
    `See: steps${step.main_action ? `, action:${step.main_action}` : ""}${step.produces?.[0] ? `, artifact:${step.produces[0]}` : ""}, guide:declare`,
  ].join("\n"));
}

function renderKindCard(kind) {
  const owner = cleanOwner(kind.owner);
  const primary = kind.primary_screens?.length ? kind.primary_screens.join(", ") : "none";
  const contract = [
    `- label: ${kind.label} (plural: ${kind.plural || kind.label})`,
    `- primaryScreens: [${primary}] (default: ${kind.default_screen || "none"})`,
    `- usesVariants: ${!!kind.uses_variants}${kind.uses_variants && kind.variant_label ? ` (${kind.variant_label})` : ""}`,
  ];
  const prot = kind.protected_variants && Object.keys(kind.protected_variants);
  if (prot?.length) contract.push(`- protectedVariants: [${prot.join(", ")}]`);
  return capCard([
    `[kind] ${kind.id}  (owner: ${owner})`,
    kind.doc || `${kind.label || kind.id} project kind.`,
    "",
    "Contract:",
    ...contract,
    "",
    "Example:",
    "```js",
    `await ctx.projects.create({ kind: ${JSON.stringify(kind.id)}, title: "Untitled" });`,
    "```",
    "",
    "See: kinds, guide:declare, guide:fork",
  ].join("\n"));
}

function renderActionCard(action) {
  const owner = cleanOwner(action.owner);
  const perms = action.plugin_perm ? `perm: ${action.plugin_perm}` : "no extra perm";
  const flags = [`effect: ${action.effect || "read"}`, perms];
  if (action.undo) flags.push(`undo: ${action.undo}`);
  if (action.long) flags.push("long");
  const contract = [
    `- args: ${summarizeSchema(action.args_schema)}`,
  ];
  if (action.result_schema) contract.push(`- returns: ${summarizeSchema(action.result_schema)}`);
  if (action.kinds?.length) contract.push(`- kinds: [${action.kinds.join(", ")}]`);
  if (action.reads?.length) contract.push(`- reads: [${action.reads.join(", ")}]`);
  if (action.writes?.length) contract.push(`- writes: [${action.writes.join(", ")}]`);
  if (action.http?.length) contract.push(`- http: ${action.http.join(", ")}`);
  return capCard([
    `[action] ${action.id}  (owner: ${owner}, ${flags.join(", ")})`,
    action.doc || action.title || "Plugin action.",
    "",
    "Contract:",
    ...contract,
    "",
    "Example:",
    "```js",
    `const res = await ctx.call(${JSON.stringify(action.id)}, {});`,
    "```",
    "",
    `See: actions:${owner}, guide:ctx, guide:declare`,
  ].join("\n"));
}

function renderExporterCard(exp) {
  const owner = cleanOwner(exp.owner);
  const contract = [
    `- label: ${exp.label || exp.id}`,
    `- ext: ${exp.ext || "(none)"}`,
    `- accepts: [${(exp.accepts || []).join(", ")}]`,
  ];
  if (exp.options_schema) contract.push(`- options: ${summarizeSchema(exp.options_schema)}`);
  return capCard([
    `[exporter] ${exp.id}  (owner: ${owner})`,
    `Export format '${exp.label || exp.id}' (${exp.ext || ""}).`,
    "",
    "Contract:",
    ...contract,
    "",
    "Example:",
    "```js",
    `const files = await ctx.exporters.run(${JSON.stringify(exp.id)}, model, {});`,
    "```",
    "",
    "See: exporters, guide:declare, guide:fork",
  ].join("\n"));
}

function renderKernelCard(op) {
  const prefix = kernelPrefix(op.name);
  return capCard([
    `[op] ${op.name}  (ctx.kernels.${op.name}, pure CPU, no perm)`,
    `CPU kernel operation '${op.name}'.`,
    "",
    "Contract:",
    `- args: ${op.arguments || "{}"}`,
    `- returns: ${op.result || "object"}`,
    "- tip: pass { nd: true } as 2nd arg to receive native ctx.nd arrays for tensor outputs.",
    "",
    "Example:",
    "```js",
    `const out = ctx.kernels.${op.name}({ /* see args above */ });`,
    "```",
    "",
    `See: kernels:${prefix}, kernels, guide:nd`,
  ].join("\n"));
}

function renderGpuCard(endpoint) {
  const meta = GPU_DOCS[endpoint] || {
    doc: "Allowlisted GPU worker endpoint.",
    args: "JSON object using model tokens and { $blob_file } / { $out_file } handles",
    returns: "{ ok, elapsed_s, ... }",
  };
  return capCard([
    `[gpu] ${endpoint}  (ctx.gpu.call, perm: gpu)`,
    meta.doc,
    "",
    "Contract:",
    `- body: ${meta.args}`,
    `- returns: ${meta.returns}`,
    "- handles: pass blobs as { $blob_file: blob, ext } and outputs as { $out_file: \".png\" }; never pass paths.",
    "",
    "Example:",
    "```js",
    `const out = await ctx.gpu.call(${JSON.stringify(endpoint)}, { /* fields */ });`,
    "```",
    "",
    "See: gpu, guide:gpu, guide:manifest",
  ].join("\n"));
}

function listCategory(category, sub, surface, guides) {
  const cat = category.toLowerCase();
  if (cat === "stages") {
    const items = surface.stages || [];
    if (!items.length) return "No stages declared by enabled plugins.";
    return [
      `Stages (${items.length}) — call plugin.docs({ topic: "stage:<id>" }) for contract:`,
      ...items.map(s => `- stage:${s.id} (${cleanOwner(s.owner)}) — ${firstLine(s.doc || "hook stage", 80)}`),
    ].join("\n");
  }
  if (cat === "slots") {
    const items = allSlots(surface);
    return [
      `Slots (${items.length}) — call plugin.docs({ topic: "slot:<id>" }) for contract:`,
      ...items.map(s => `- slot:${s.id} (${cleanOwner(s.owner)}, ${s.screen ? `screen:${s.screen}, ` : ""}${s.region || "body"}) — ${firstLine(s.doc || "UI slot", 75)}`),
    ].join("\n");
  }
  if (cat === "artifacts") {
    const items = surface.artifacts || [];
    if (!items.length) return "No artifacts declared by enabled plugins.";
    return [
      `Artifacts (${items.length}) — call plugin.docs({ topic: "artifact:<id>" }) for files/deps:`,
      ...items.map(a => `- artifact:${a.id} (${cleanOwner(a.owner)}, ${a.scoped_to_variant ? "variant" : "project"}) — ${firstLine(a.doc || a.label || a.id, 75)}`),
    ].join("\n");
  }
  if (cat === "steps") {
    const items = surface.steps || [];
    if (!items.length) return "No pipeline steps declared by enabled plugins.";
    return [
      `Steps (${items.length}) — call plugin.docs({ topic: "step:<id>" }) for details:`,
      ...items.map(s => `- step:${s.id} (${cleanOwner(s.owner)}${s.main_action ? `, ${s.main_action}` : ""}) — ${firstLine(s.doc || s.card || s.id, 75)}`),
    ].join("\n");
  }
  if (cat === "kinds") {
    const items = surface.kinds || [];
    if (!items.length) return "No project kinds declared by enabled plugins. Enable or create a workflow plugin first.";
    return [
      `Project kinds (${items.length}) — call plugin.docs({ topic: "kind:<id>" }) for details:`,
      ...items.map(k => `- kind:${k.id} (${cleanOwner(k.owner)}, screens: ${(k.primary_screens || []).join(",") || "none"}) — ${firstLine(k.doc || k.label || k.id, 75)}`),
    ].join("\n");
  }
  if (cat === "exporters") {
    const items = surface.exporters || [];
    if (!items.length) return "No exporters declared by enabled plugins.";
    return [
      `Exporters (${items.length}) — call plugin.docs({ topic: "exporter:<id>" }) for details:`,
      ...items.map(e => `- exporter:${e.id} (${cleanOwner(e.owner)}, ${e.ext || ""}) — ${firstLine(e.label || e.id, 75)}`),
    ].join("\n");
  }
  if (cat === "gpu" || cat === "gpu_endpoints") {
    const items = surface.gpu_endpoints || [];
    return [
      `GPU worker endpoints (${items.length}) — call plugin.docs({ topic: "gpu:<endpoint>" }) or "guide:gpu":`,
      ...items.map(ep => `- gpu:${ep} — ${firstLine(GPU_DOCS[ep]?.doc || "worker endpoint", 80)}`),
    ].join("\n");
  }
  if (cat === "guides") {
    return [
      `Guides (${guides.size}) — call plugin.docs({ topic: "guide:<topic>" }):`,
      ...[...guides.entries()].map(([id, body]) => `- guide:${id} — ${guideSummary(body)}`),
    ].join("\n");
  }
  if (cat === "kernels") {
    const ops = surface.kernels || [];
    if (sub) {
      const want = sub.toLowerCase();
      const hits = ops.filter(op => op.name.toLowerCase().startsWith(want + "_") || kernelPrefix(op.name).toLowerCase() === want || op.name.toLowerCase().includes(want));
      if (!hits.length) return `No kernel ops match '${sub}'. Call plugin.docs({ topic: "kernels" }) to see groups.`;
      const shown = hits.slice(0, 30);
      return [
        `Kernels '${sub}' (${hits.length}) — call plugin.docs({ topic: "op:<name>" }) for signature:`,
        ...shown.map(op => `- op:${op.name} (${firstLine(op.arguments, 68)})`),
        ...(hits.length > shown.length ? [`... +${hits.length - shown.length} more; search with a more specific word.`] : []),
      ].join("\n");
    }
    const counts = new Map();
    for (const op of ops) {
      const p = kernelPrefix(op.name);
      counts.set(p, (counts.get(p) || 0) + 1);
    }
    const groups = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    return [
      `Kernel op groups (${ops.length} total) — call plugin.docs({ topic: "kernels:<group>" }) or search words:`,
      ...groups.map(([g, n]) => `- kernels:${g} (${n})`),
    ].join("\n");
  }
  if (cat === "actions") {
    const actions = surface.actions || [];
    if (sub) {
      const want = sub.toLowerCase();
      const hits = actions.filter(a => cleanOwner(a.owner).toLowerCase() === want || a.id.toLowerCase().startsWith(want + "."));
      if (!hits.length) return `No public actions match '${sub}'. Call plugin.docs({ topic: "actions" }) to see plugins.`;
      const shown = hits.slice(0, 30);
      return [
        `Actions for '${sub}' (${hits.length}) — call plugin.docs({ topic: "action:<id>" }) for schema:`,
        ...shown.map(a => `- action:${a.id} (${a.effect || "read"}${a.plugin_perm ? `, ${a.plugin_perm}` : ""}) — ${firstLine(a.doc || a.title, 70)}`),
        ...(hits.length > shown.length ? [`... +${hits.length - shown.length} more; search with keywords.`] : []),
      ].join("\n");
    }
    const counts = new Map();
    for (const a of actions) {
      const owner = cleanOwner(a.owner);
      counts.set(owner, (counts.get(owner) || 0) + 1);
    }
    const groups = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    return [
      `Public ctx.call actions (${actions.length} total) — call plugin.docs({ topic: "actions:<plugin>" }) or search words:`,
      ...groups.map(([owner, n]) => `- actions:${owner} (${n})`),
    ].join("\n");
  }
  return null;
}

function buildSearchItems(surface, guides) {
  const items = [];
  for (const s of surface.stages || []) {
    items.push({topic: `stage:${s.id}`, bare: s.id, text: `${s.id} stage hook ${cleanOwner(s.owner)} ${s.doc || ""}`,
      line: `stage:${s.id} (${cleanOwner(s.owner)}) — ${firstLine(s.doc || "hook stage", 75)}`, render: () => renderStageCard(s)});
  }
  for (const s of allSlots(surface)) {
    items.push({topic: `slot:${s.id}`, bare: s.id, text: `${s.id} slot ui ${s.screen || ""} ${s.region || ""} ${cleanOwner(s.owner)} ${s.doc || ""}`,
      line: `slot:${s.id} (${cleanOwner(s.owner)}) — ${firstLine(s.doc || "UI slot", 75)}`, render: () => renderSlotCard(s)});
  }
  for (const a of surface.artifacts || []) {
    items.push({topic: `artifact:${a.id}`, bare: a.id, text: `${a.id} artifact ${a.label || ""} ${cleanOwner(a.owner)} ${a.doc || ""} ${(a.files || []).join(" ")}`,
      line: `artifact:${a.id} (${cleanOwner(a.owner)}) — ${firstLine(a.doc || a.label || a.id, 75)}`, render: () => renderArtifactCard(a)});
  }
  for (const s of surface.steps || []) {
    items.push({topic: `step:${s.id}`, bare: s.id, text: `${s.id} step ${s.card || ""} ${s.main_action || ""} ${cleanOwner(s.owner)} ${s.doc || ""}`,
      line: `step:${s.id} (${cleanOwner(s.owner)}) — ${firstLine(s.doc || s.card || s.id, 75)}`, render: () => renderStepCard(s, surface.methods)});
  }
  for (const k of surface.kinds || []) {
    items.push({topic: `kind:${k.id}`, bare: k.id, text: `${k.id} kind project ${k.label || ""} ${cleanOwner(k.owner)} ${k.doc || ""}`,
      line: `kind:${k.id} (${cleanOwner(k.owner)}) — ${firstLine(k.doc || k.label || k.id, 75)}`, render: () => renderKindCard(k)});
  }
  for (const a of surface.actions || []) {
    items.push({topic: `action:${a.id}`, bare: a.id, text: `${a.id} action ${a.title || ""} ${cleanOwner(a.owner)} ${a.doc || ""}`,
      line: `action:${a.id} (${cleanOwner(a.owner)}) — ${firstLine(a.doc || a.title || a.id, 75)}`, render: () => renderActionCard(a)});
  }
  for (const e of surface.exporters || []) {
    items.push({topic: `exporter:${e.id}`, bare: e.id, text: `${e.id} exporter export ${e.label || ""} ${e.ext || ""} ${cleanOwner(e.owner)}`,
      line: `exporter:${e.id} (${cleanOwner(e.owner)}, ${e.ext || ""}) — ${firstLine(e.label || e.id, 75)}`, render: () => renderExporterCard(e)});
  }
  for (const op of surface.kernels || []) {
    items.push({topic: `op:${op.name}`, bare: op.name, text: `${op.name} kernel op ${op.arguments || ""} ${op.result || ""}`,
      line: `op:${op.name} (${firstLine(op.arguments, 68)})`, render: () => renderKernelCard(op)});
  }
  for (const ep of surface.gpu_endpoints || []) {
    const doc = GPU_DOCS[ep]?.doc || "GPU worker endpoint";
    items.push({topic: `gpu:${ep}`, bare: ep, text: `${ep} gpu worker ${doc} ${GPU_DOCS[ep]?.args || ""}`,
      line: `gpu:${ep} — ${firstLine(doc, 75)}`, render: () => renderGpuCard(ep)});
  }
  for (const [id, body] of guides.entries()) {
    items.push({topic: `guide:${id}`, bare: id, text: `${id} guide ${body.slice(0, 400)}`,
      line: `guide:${id} — ${guideSummary(body)}`, render: () => capCard(body)});
  }
  return items;
}

function lookupPrefixed(prefix, id, surface, guides) {
  const p = prefix.toLowerCase();
  const key = id.trim();
  const low = key.toLowerCase();
  if (p === "stage") {
    const s = (surface.stages || []).find(item => item.id.toLowerCase() === low);
    return s ? renderStageCard(s) : `Unknown stage '${key}'. Call plugin.docs({ topic: "stages" }).`;
  }
  if (p === "slot") {
    const s = allSlots(surface).find(item => item.id.toLowerCase() === low);
    return s ? renderSlotCard(s) : `Unknown slot '${key}'. Call plugin.docs({ topic: "slots" }).`;
  }
  if (p === "artifact") {
    const a = (surface.artifacts || []).find(item => item.id.toLowerCase() === low);
    return a ? renderArtifactCard(a) : `Unknown artifact '${key}'. Call plugin.docs({ topic: "artifacts" }).`;
  }
  if (p === "step") {
    const s = (surface.steps || []).find(item => item.id.toLowerCase() === low);
    return s ? renderStepCard(s, surface.methods) : `Unknown step '${key}'. Call plugin.docs({ topic: "steps" }).`;
  }
  if (p === "kind") {
    const k = (surface.kinds || []).find(item => item.id.toLowerCase() === low);
    return k ? renderKindCard(k) : `Unknown project kind '${key}'. Call plugin.docs({ topic: "kinds" }).`;
  }
  if (p === "action") {
    const a = (surface.actions || []).find(item => item.id.toLowerCase() === low);
    return a ? renderActionCard(a) : `Unknown action '${key}'. Call plugin.docs({ topic: "actions" }).`;
  }
  if (p === "exporter") {
    const e = (surface.exporters || []).find(item => item.id.toLowerCase() === low);
    return e ? renderExporterCard(e) : `Unknown exporter '${key}'. Call plugin.docs({ topic: "exporters" }).`;
  }
  if (p === "op" || p === "kernel") {
    const op = (surface.kernels || []).find(item => item.name.toLowerCase() === low);
    return op ? renderKernelCard(op) : `Unknown kernel op '${key}'. Call plugin.docs({ topic: "kernels" }).`;
  }
  if (p === "gpu") {
    const norm = key.startsWith("/") ? key : "/" + key;
    const ep = (surface.gpu_endpoints || []).find(item => item.toLowerCase() === norm.toLowerCase());
    return ep ? renderGpuCard(ep) : `Unknown GPU endpoint '${key}'. Call plugin.docs({ topic: "gpu" }).`;
  }
  if (p === "guide") {
    const resolved = GUIDE_ALIASES[low] || low;
    const body = guides.get(resolved);
    return body ? capCard(body) : `Unknown guide '${key}'. Available: ${[...guides.keys()].map(g => "guide:" + g).join(", ")}.`;
  }
  if (p === "kernels" || p === "actions") {
    return listCategory(p, key, surface, guides);
  }
  return null;
}

export function renderDocs(surface, cardsMarkdown, rawTopic = "", api = null) {
  const guides = parseCards(cardsMarkdown);
  const topic = String(rawTopic || "").trim();
  if (!topic) return formatIndex(surface, guides);
  if (api && /^api:/i.test(topic)) return renderApi(api, topic.slice(4));

  const low = topic.toLowerCase();
  const categoryList = listCategory(low, "", surface, guides);
  if (categoryList !== null) return categoryList;

  const colon = topic.indexOf(":");
  if (colon > 0) {
    const prefixed = lookupPrefixed(topic.slice(0, colon), topic.slice(colon + 1), surface, guides);
    if (prefixed !== null) return prefixed;
  }

  const items = buildSearchItems(surface, guides);
  const exact = items.filter(item => item.topic.toLowerCase() === low || item.bare.toLowerCase() === low);
  if (exact.length === 1) return exact[0].render();
  if (exact.length > 1) {
    return [
      `Multiple items match '${topic}'. Pick an exact ID:`,
      ...exact.map(item => `- ${item.line}`),
    ].join("\n");
  }

  // Handle "kernels <word>" or "actions <word>"
  const spaceMatch = topic.match(/^(kernels|actions)\s+(.+)$/i);
  if (spaceMatch) {
    const scoped = listCategory(spaceMatch[1], spaceMatch[2].trim(), surface, guides);
    if (scoped !== null) return scoped;
  }

  const queryWords = [...new Set(words(topic))];
  if (!queryWords.length) return formatIndex(surface, guides);
  const scored = [];
  for (const item of items) {
    const idWords = words(item.bare.replace(/[._:/-]/g, " "));
    const bodyWords = words(item.text.replace(/[._:/-]/g, " "));
    let score = 0;
    let exactCount = 0;
    for (const q of queryWords) {
      let best = 0;
      if (idWords.includes(q)) {
        best = 3;
        exactCount++;
      } else if (bodyWords.includes(q)) {
        best = 1.5;
        exactCount++;
      } else if (q.length >= 4 && idWords.some(w => w.startsWith(q) || (w.length >= 4 && q.startsWith(w)))) {
        best = 2;
      } else if (q.length >= 4 && bodyWords.some(w => w.startsWith(q) || (w.length >= 4 && q.startsWith(w)))) {
        best = 0.8;
      }
      score += best;
    }
    if (!score) continue;
    score *= 0.5 + 0.5 * exactCount / queryWords.length;
    scored.push([score, item]);
  }
  scored.sort((a, b) => b[0] - a[0] || a[1].topic.localeCompare(b[1].topic));
  if (!scored.length) {
    return `No plugin docs match '${topic}'. Call plugin.docs({ topic: "" }) for the index.`;
  }
  if (scored.length === 1) return scored[0][1].render();
  const top = scored.slice(0, 8);
  return [
    `Matches for '${topic}' (${scored.length} found) — call plugin.docs({ topic: "<id>" }) for a card:`,
    ...top.map(([, item]) => `- ${item.line}`),
  ].join("\n");
}

export async function pluginDocs(ctx, {topic = ""} = {}) {
  const surface = await ctx.call("kernel.plugin.surface", {});
  const cards = ctx.me.files.exists("docs/cards.md") ? ctx.me.files.readText("docs/cards.md") : "";
  const api = ctx.me.files.exists("docs/api.json") ? JSON.parse(ctx.me.files.readText("docs/api.json")) : null;
  return {
    topic: String(topic || "").trim(),
    content: renderDocs(surface, cards, topic, api),
  };
}

async function installedPlugin(ctx, name) {
  const target = String(name || "").trim();
  if (!target) {
    throw new ActionError("Give the plugin name.", {code: "bad_request", field: "name"});
  }
  const listed = await ctx.call("kernel.agent.call", {name: "plugins.list", args: {}});
  if (listed?.status !== "succeeded") {
    const err = listed?.error || {};
    throw new ActionError(err.detail || err.message || "Could not read plugin status.", {code: err.code || "forbidden"});
  }
  const plugin = (listed.result?.plugins || []).find(p => p.name === target);
  if (!plugin) {
    const ids = (listed.result?.plugins || []).map(p => p.name).join(", ");
    throw new ActionError(`No plugin named '${target}'. Installed plugin ids: ${ids}.`, {code: "not_found", field: "name"});
  }
  return plugin;
}

export async function pluginInspect(ctx, {name, page, click, wait_ms} = {}) {
  const plugin = await installedPlugin(ctx, name);
  if (plugin.source !== "dev") {
    throw new ActionError(`'${plugin.name}' is not a developer plugin in plugins-dev, so it can't be inspected. plugin.fork copies it there.`,
      {code: "forbidden", field: "name"});
  }
  if (plugin.approval?.permissions?.length) {
    const labels = (plugin.approval.permission_labels || plugin.approval.permissions).join("; ");
    throw new ActionError(`'${plugin.name}' is waiting for the user's approval of its permissions (${labels}), so its pages can't be mounted. The user approves it in the Plugins dialog.`,
      {code: "unavailable", field: "name"});
  }
  if (!plugin.enabled || !plugin.loaded) {
    throw new ActionError(`'${plugin.name}' isn't running, so its pages can't be mounted.` +
      (plugin.error ? ` It failed to load: ${plugin.error}` : " Ask the user to turn it on in Plugins, or fix what plugin.logs reports."),
      {code: "unavailable", field: "name"});
  }
  const out = await ctx.call("kernel.plugin.inspect", {
    name: plugin.name, page: String(page || ""), ...(click ? {click} : {}),
    ...(wait_ms == null ? {} : {wait_ms}),
  });
  const {screenshot, ...rest} = out;
  return {
    ...rest,
    images: screenshot ? [{file: "page.png", label: `${page} in ${plugin.name}`, png: {$b64: screenshot}}] : [],
  };
}

export async function pluginLogs(ctx, {name, limit = 20, since} = {}) {
  const plugin = await installedPlugin(ctx, name);
  const max = Math.max(1, Math.min(100, Math.trunc(Number(limit) || 20)));
  const state = await ctx.call("kernel.state", {});
  const owner = "plugin:" + plugin.name;
  const failedJobs = (state.jobs || [])
    .filter(job => job.owner === owner && job.status === "failed")
    .slice(-max)
    .map(job => ({
      job_id: job.job_id || job.id,
      action: job.action,
      status: job.status,
      error: job.error || null,
    }));
  const printed = await ctx.call("kernel.plugin.logs", {
    name: plugin.name, limit: max, ...(since == null ? {} : {since}),
  });
  const problems = (plugin.problems || [])
    .slice(-max)
    .map(p => ({when: p.when || "", reason: p.reason || ""}));
  const out = {
    name: plugin.name,
    state: plugin.state,
    enabled: !!plugin.enabled,
    loaded: !!plugin.loaded,
    error: plugin.error || null,
    problem: plugin.problem || "",
    problems,
    failed_jobs: failedJobs,
    lines: printed.lines,
  };
  if (!out.error && !out.problem && !problems.length && !failedJobs.length && !printed.lines.length) {
    out.note = `Nothing recorded for '${plugin.name}': no load errors, runtime problems, failed jobs, console output or page errors.`;
  }
  return out;
}

export const docActions = {
  "plugin.docs": {
    title: "Plugin API & extension docs",
    doc: "Discover extension points, kernel ops, actions, and authoring guides. Call with no topic for the index; pass a category, exact ID, or keywords for a compact card.",
    effect: "read",
    group: "plugins",
    args: {
      type: "object",
      additionalProperties: false,
      properties: {
        topic: {
          type: "string",
          default: "",
          description: "Empty for index; category (stages, slots, artifacts, steps, kinds, actions, exporters, kernels, gpu); exact ID (e.g. stage:texture.post, op:image_apply_outline, slot:3d.sidebar, guide:fork); or search words.",
        },
      },
    },
    run: pluginDocs,
  },
  "plugin.inspect": {
    title: "See a dev plugin's page",
    doc: "Mount one page of a running developer plugin off screen in the Polysprite window (same sandbox, CSP and `ps` bridge as a visible page) and return `mounted`, `errors` (what it threw or logged as warn/error while mounting), an `outline` of its controls (role, label, disabled/checked/value, list items, canvas size) and a picture (`images`). Use it after writing a page to confirm it renders and a control does what it should: `click` presses controls in order, each by its visible label or aria-label, waits `wait_ms` after each, and returns the outline after the last. Needs the window open (`no_window` otherwise) and the plugin on. The page id is the `id` of its entry in `pages`. Off screen, a page reaches only its own plugin: `ps.call` (to actions with an `http` route), `ps.jobs.enqueue` and assets work; the shell's own features (`ps.runJob` busy state, toolbars, toasts, steps) do nothing, so show state in the page itself.",
    effect: "read",
    group: "plugins",
    args: {
      type: "object",
      additionalProperties: false,
      required: ["name", "page"],
      properties: {
        name: {type: "string", description: "Developer plugin name in plugins-dev."},
        page: {type: "string", description: "Page id, as declared in the plugin's `pages`."},
        click: {type: "array", maxItems: 8, items: {type: "string", minLength: 1}, description: "Visible labels or aria-labels of the controls to click, in order, before the outline is read."},
        wait_ms: {type: "integer", default: 1000, minimum: 0, maximum: 10000, description: "How long to wait after each click for the page to settle."},
      },
    },
    run: pluginInspect,
  },
  "plugin.logs": {
    title: "Read dev plugin diagnostics",
    doc: "Read load errors, recent runtime problems, recent failed jobs, and what the plugin printed for one installed plugin. `lines` (newest first) holds its server code's console.log/info/warn/error with the function it ran in, and its pages' console output, uncaught errors, unhandled rejections and failed mounts with the page id. Pass `since` (a line's `at`) to read only newer lines.",
    effect: "read",
    group: "plugins",
    args: {
      type: "object",
      additionalProperties: false,
      required: ["name"],
      properties: {
        name: {
          type: "string",
          description: "Installed plugin name.",
        },
        limit: {
          type: "integer",
          default: 20,
          minimum: 1,
          maximum: 100,
          description: "Maximum number of recent lines, problems and failed jobs to return.",
        },
        since: {
          type: "integer",
          description: "Only lines newer than this time (the `at` of a line already seen, in milliseconds).",
        },
      },
    },
    run: pluginLogs,
  },
};
