import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {agentActions, resolveProjectKind} from "../../plugins/studio/lib/agent.js";
import {projectState, searchTools} from "../../plugins/shared-agent/agent.js";
import {docActions, parseCards, pluginDocs, pluginLogs, renderDocs} from "../../plugins/studio/lib/docs.js";
import {coerceShow, normViewKey} from "../../plugins/studio/lib/preview.js";
import {variantMeshes} from "../../plugins/studio/lib/project_files.js";
import {buildReference, serialize} from "../../scripts/gen_plugin_reference.mjs";

if (!globalThis.ActionError) {
  globalThis.ActionError = class ActionError extends Error {
    constructor(message, opts = {}) {
      super(message);
      this.name = "ActionError";
      this.code = typeof opts === "string" ? opts : (opts.code || "bad_request");
      if (opts && typeof opts === "object") Object.assign(this, opts);
    }
  };
}

const CARDS_MD = fs.readFileSync(new URL("../../plugins/studio/docs/cards.md", import.meta.url), "utf8");

const SAMPLE_SURFACE = {
  stages: [
    {
      id: "texture.post",
      owner: "plugin:character",
      doc: "Post-process a textured GLB after palette and shading passes.",
      continue_on_error: false,
      schema: {in: "{ mesh: BlobHandle, variant: string }", out: "{ ...payload, mesh: BlobHandle }"},
    },
    {
      id: "export.files",
      owner: "plugin:character",
      doc: "Transform or append files before packaging an export ZIP.",
      continue_on_error: true,
    },
  ],
  slots: [
    {
      id: "3d.sidebar",
      owner: "plugin:character",
      screen: "3d",
      region: "sidebar",
      capabilities: ["viewer"],
      doc: "Adds a step card frame inside the 3D screen sidebar.",
    },
  ],
  screens: [
    {id: "concept", label: "Concept", owner: "plugin:character", primary: true, slots: ["screen.workbench"]},
  ],
  artifacts: [
    {
      id: "concept",
      label: "Concept",
      owner: "plugin:concept",
      scoped_to_variant: false,
      files: ["data/concept/concept.png"],
      depends_on: [],
      data_keys: [],
    },
    {
      id: "textured_mesh",
      label: "Textured Mesh",
      owner: "plugin:lowpoly",
      scoped_to_variant: true,
      depends_on: ["baked_texture"],
      files: ["lowpoly/textured_mesh.glb"],
      data_keys: [],
    },
  ],
  steps: [
    {
      id: "concept",
      card: "Concept",
      owner: "plugin:character",
      produces: ["concept"],
      needs: [],
      main_action: "concept.generate",
      kinds: ["character", "prop"],
      optional: false,
    },
  ],
  methods: [],
  kinds: [
    {
      id: "character",
      label: "Character",
      plural: "Characters",
      owner: "plugin:character",
      primary_screens: ["concept", "3d"],
      default_screen: "concept",
      uses_variants: true,
      variant_label: "Outfit",
    },
    {
      id: "prop",
      label: "Prop",
      plural: "Props",
      owner: "plugin:character",
      primary_screens: ["concept", "3d"],
      default_screen: "concept",
      uses_variants: false,
      variant_label: "",
    },
  ],
  actions: [
    {
      id: "studio.quality",
      title: "Default quality",
      doc: "The default generation quality for this studio.",
      owner: "plugin:studio",
      effect: "read",
      plugin_perm: "gpu",
      args_schema: {type: "object", properties: {}},
    },
    {
      id: "character.agent_summary",
      title: "Summarize active model",
      doc: "Report current model edits and workflow readiness.",
      owner: "plugin:character",
      effect: "read",
      plugin_perm: "agent",
      kinds: ["character", "prop"],
    },
  ],
  exporters: [
    {id: "glb", label: "GLB Bundle", ext: ".zip", accepts: ["final", "rigged"], owner: "plugin:character"},
  ],
  kernels: [
    {name: "image_apply_outline", arguments: "image, outline, line_color?, darken?, solid_hex?", result: "{ blob, width, height }"},
    {name: "palette_extract", arguments: "image, max_colors?", result: "{ colors }"},
    {name: "mesh_base_texture", arguments: "mesh", result: "{ blob }"},
  ],
  gpu_endpoints: ["/anima/generate", "/hy3d/generate", "/onnx/run"],
};

const entry = (name, extra = {}) => ({
  name, action: name, title: name.replaceAll("_", " "), group: "agent", listed: true,
  description: "Inspect this part.", input_schema: {type: "object"}, ...extra,
});

test("tool search matches synonyms and omits tools for another kind", () => {
  const joint = entry("check_joint", {kinds: ["character"]});
  const part = entry("get_parts", {kinds: ["prop"]});
  const tools = [joint, part, entry("find_tools")];
  assert.deepEqual(searchTools({tools}, "skeleton", "character"), [joint]);
  assert.deepEqual(searchTools({tools}, "skeleton", "prop"), []);
});

test("preview accepts mesh aliases in show and resolves the canonical variant asset IDs", () => {
  assert.deepEqual(coerceShow("hp"), ["model"]);
  assert.deepEqual(coerceShow(["Concept", "final", "rigged", " concept "]), ["concept", "model"]);
  assert.equal(normViewKey("3/4-back"), "three_quarter_back");
  const assets = {ids: new Set([
    "variant:default/lowpoly/hp_mesh.glb",
    "variant:default/lowpoly/base_mesh.glb",
    "variant:default/lowpoly/textured_mesh.glb",
    "variant:other/lowpoly/base_mesh.glb",
    "variant:other/lowpoly/uv_mesh.glb",
  ])};
  assert.deepEqual(variantMeshes(assets, "default"), {
    hp: "variant:default/lowpoly/hp_mesh.glb",
    lp: "variant:default/lowpoly/base_mesh.glb",
    final: "variant:default/lowpoly/textured_mesh.glb",
  });
  assert.deepEqual(variantMeshes(assets, "other"), {lp: "variant:other/lowpoly/uv_mesh.glb"});
});

test("docs/api.json is what the generator reads from the code, and plugin.docs serves it", () => {
  const api = fs.readFileSync(new URL("../../plugins/studio/docs/api.json", import.meta.url), "utf8").replace(/\r\n/g, "\n");
  assert.equal(api, serialize(buildReference()), "run node scripts/gen_plugin_reference.mjs");
  const ps = renderDocs(SAMPLE_SURFACE, CARDS_MD, "api:ps.pending", JSON.parse(api));
  assert.match(ps, /ps\.pending\.add\(edit\)[^\n]*key[^\n]*action/);
  assert.match(renderDocs(SAMPLE_SURFACE, CARDS_MD, "api:ctx.me.data", JSON.parse(api)), /ctx\.me\.data\.writeJson\(name, value\)/);
  assert.match(renderDocs(SAMPLE_SURFACE, CARDS_MD, "api:icons", JSON.parse(api)), /ps-icon-bubble/);
});

test("cards.md contains all required guide topics and every section is <= 1600 chars", () => {
  const cards = parseCards(CARDS_MD);
  for (const topic of ["fork", "manifest", "declare", "ctx", "nd", "ui2d", "ui3d", "gpu", "rules"]) {
    assert.ok(cards.has(topic), `Missing guide topic '${topic}' in plugins/studio/docs/cards.md`);
  }
  for (const [topic, body] of cards.entries()) {
    assert.ok(body.length > 100, `Guide '${topic}' unexpectedly short`);
    assert.ok(body.length <= 1600, `Guide '${topic}' exceeds 1600 chars (${body.length})`);
  }
});

test("plugin.docs renders compact index, categories, exact cards, disambiguation, and search", async () => {
  assert.equal(docActions["plugin.docs"].group, "plugins");
  assert.equal(docActions["plugin.docs"].effect, "read");

  const ctx = {
    call: async op => {
      assert.equal(op, "kernel.plugin.surface");
      return SAMPLE_SURFACE;
    },
    me: {files: {exists: p => p === "docs/cards.md", readText: () => CARDS_MD}},
  };

  // Level 0 Index (~150 tokens / <= 900 chars)
  const idx = (await pluginDocs(ctx, {topic: ""})).content;
  assert.ok(idx.length <= 900, `Index too large (${idx.length} chars)`);
  assert.match(idx, /stages \(2\)/);
  assert.match(idx, /slots \(1 \+ 3 shell\)/);
  assert.match(idx, /kinds \(2\): project kinds \(character, prop\)/);
  assert.match(idx, /kernels \(3\)/);
  assert.match(idx, /gpu \(3\)/);
  assert.match(idx, /guide:fork/);
  assert.match(idx, /Read guide:ui2d and guide:ux first/);

  // Category listings
  assert.match(renderDocs(SAMPLE_SURFACE, CARDS_MD, "stages"), /stage:texture\.post/);
  assert.match(renderDocs(SAMPLE_SURFACE, CARDS_MD, "slots"), /slot:3d\.sidebar[\s\S]*slot:app\.drawer/);
  assert.match(renderDocs(SAMPLE_SURFACE, CARDS_MD, "kernels"), /kernels:image \(1\)/);
  assert.match(renderDocs(SAMPLE_SURFACE, CARDS_MD, "kernels:image"), /op:image_apply_outline/);
  assert.match(renderDocs(SAMPLE_SURFACE, CARDS_MD, "actions"), /actions:character \(1\)/);
  assert.match(renderDocs(SAMPLE_SURFACE, CARDS_MD, "actions:studio"), /action:studio\.quality/);
  assert.match(renderDocs(SAMPLE_SURFACE, CARDS_MD, "gpu"), /gpu:\/anima\/generate/);

  // Exact cards (all <= 1600 chars)
  for (const [topic, expected] of [
    ["stage:texture.post", /\[stage\] texture\.post[\s\S]*Contract:/],
    ["slot:3d.sidebar", /\[slot\] 3d\.sidebar[\s\S]*ps\.mount/],
    ["slot:app.drawer", /\[slot\] app\.drawer[\s\S]*shell/],
    ["artifact:textured_mesh", /\[artifact\] textured_mesh[\s\S]*ctx\.artifacts\.write/],
    ["step:concept", /\[step\] concept[\s\S]*concept\.generate/],
    ["kind:character", /\[kind\] character[\s\S]*usesVariants: true/],
    ["action:studio.quality", /\[action\] studio\.quality[\s\S]*perm: gpu/],
    ["exporter:glb", /\[exporter\] glb[\s\S]*\.zip/],
    ["op:image_apply_outline", /\[op\] image_apply_outline[\s\S]*ctx\.kernels\.image_apply_outline/],
    ["gpu:/anima/generate", /\[gpu\] \/anima\/generate[\s\S]*ctx\.gpu\.call/],
    ["guide:fork", /\[guide\] fork[\s\S]*new_name/],
    ["guide:pages", /\[guide\] ui2d/],
    ["guide:ux", /\[guide\] ux[\s\S]*ps\.pending[\s\S]*rounded corners/],
  ]) {
    const card = renderDocs(SAMPLE_SURFACE, CARDS_MD, topic);
    assert.match(card, expected, `Card mismatch for ${topic}`);
    assert.ok(card.length <= 1600, `Card '${topic}' exceeds 1600 chars (${card.length})`);
  }

  // Disambiguation when bare ID matches multiple categories
  const ambig = renderDocs(SAMPLE_SURFACE, CARDS_MD, "concept");
  assert.match(ambig, /Multiple items match 'concept'/);
  assert.match(ambig, /artifact:concept/);
  assert.match(ambig, /step:concept/);

  // Keyword search
  const hit = renderDocs(SAMPLE_SURFACE, CARDS_MD, "outline solid_hex");
  assert.match(hit, /image_apply_outline/);

});

test("plugin.logs returns only the requested plugin diagnostics, for any installed plugin", async () => {
  const ctx = {
    call: async (op, args) => {
      if (op === "kernel.agent.call" && args.name === "plugins.list") {
        return {
          status: "succeeded",
          result: {
            plugins: [
              {
                name: "my-dev", source: "dev", state: "stopped", enabled: true, loaded: false,
                folder: "/secret/machine/path/my-dev",
                error: "SyntaxError: Unexpected token",
                problem: "Failed to load",
                problems: [
                  {when: "2026-01-01T00:00:01Z", reason: "timed out"},
                  {when: "2026-01-01T00:00:02Z", reason: "out of memory"},
                ],
              },
              {
                name: "character", source: "bundled", state: "on", enabled: true, loaded: true,
                folder: "/secret/bundled/character", error: null, problem: "", problems: [],
              },
            ],
          },
        };
      }
      if (op === "kernel.state") {
        return {
          jobs: [
            {job_id: "j1", owner: "plugin:my-dev", action: "my_dev.run", status: "failed", error: {code: "bad_request", detail: "boom"}, args: {secret: 1}},
            {job_id: "j2", owner: "plugin:character", action: "concept.generate", status: "failed", error: {code: "bad_request", detail: "other plugin"}},
          ],
        };
      }
      if (op === "kernel.plugin.logs") {
        assert.equal(args.name, "my-dev");
        return {lines: [{at: 5, time: "2026-01-01T00:00:02.000Z", level: "error", source: "page my-dev.0", message: "boom"}]};
      }
      throw new Error("unexpected op: " + op);
    },
  };

  const out = await pluginLogs(ctx, {name: "my-dev", limit: 1});
  assert.equal(out.lines[0].message, "boom");
  assert.equal(out.name, "my-dev");
  assert.equal(out.error, "SyntaxError: Unexpected token");
  assert.equal(out.problems.length, 1);
  assert.equal(out.problems[0].reason, "out of memory");
  assert.equal(out.failed_jobs.length, 1);
  assert.equal(out.failed_jobs[0].job_id, "j1");
  assert.equal(out.folder, undefined);
  assert.equal(out.failed_jobs[0].args, undefined);
  assert.ok(!JSON.stringify(out).includes("other plugin"));

  const bundled = await pluginLogs({call: async (op, args) => op === "kernel.plugin.logs" ? {lines: []} : ctx.call(op, args)}, {name: "character"});
  assert.equal(bundled.name, "character");
  assert.equal(bundled.failed_jobs.length, 1);
  await assert.rejects(() => pluginLogs(ctx, {name: "missing"}), err => err.code === "not_found" && /Installed plugin ids: my-dev, character/.test(err.message));
});

test("new_project resolves kinds dynamically and fails cleanly when zero kinds are enabled", async () => {
  const schema = agentActions.new_project.args.properties.kind;
  assert.equal(schema.enum, undefined);
  assert.equal(schema.default, undefined);

  const makeCtx = (kinds, defaultKind = "") => ({
    call: async op => {
      assert.equal(op, "kernel.plugin.surface");
      return {kinds: kinds.map(id => ({id, owner: `plugin:${id}`}))};
    },
    me: {settings: () => ({default_project_kind: defaultKind})},
  });

  assert.equal(await resolveProjectKind(makeCtx(["voxel", "tileset"]), undefined), "voxel");
  assert.equal(await resolveProjectKind(makeCtx(["voxel", "tileset"], "tileset"), ""), "tileset");
  assert.equal(await resolveProjectKind(makeCtx(["voxel", "tileset"], "tileset"), "voxel"), "voxel");
  await assert.rejects(
    () => resolveProjectKind(makeCtx(["voxel", "tileset"]), "spaceship"),
    err => err.code === "bad_request" && /Enabled kinds: voxel, tileset/.test(err.message),
  );
  await assert.rejects(
    () => resolveProjectKind(makeCtx([]), undefined),
    err => err.code === "bad_request" && err.message === "No project kinds are enabled. Enable or create a workflow plugin first.",
  );
});

test("projectState lists all non-studio plugins uniformly and runs cleanly when character is disabled", async () => {
  const calls = [];
  const ctx = {
    call: async op => {
      calls.push(op);
      if (op === "kernel.state") {
        return {
          version: 7,
          project: {path: "World/Castle", kind: "voxel", title: "Castle", active_variant: "main", variants: ["main"]},
          artifacts: [],
          undo: null,
          jobs: [],
          plugins: [
            {name: "studio", title: "Studio", description: "Studio.", enabled: true, loaded: true},
            {name: "character", title: "Character", description: "Characters.", enabled: false, loaded: false},
            {name: "voxel", title: "Voxel Studio", description: "Build voxel blocks.", enabled: true, loaded: true},
          ],
        };
      }
      if (op === "kernel.agent.tools") {
        return {
          tools: [
            entry("voxel_carve", {owner: "plugin:voxel", kinds: ["voxel"], title: "Carve voxel"}),
          ],
          blocked: [],
        };
      }
      if (op === "kernel.plugin.surface") {
        return {
          kinds: [{id: "voxel", owner: "plugin:voxel"}],
          actions: [{id: "voxel.agent_summary", owner: "plugin:voxel", kinds: ["voxel"]}],
        };
      }
      if (op === "voxel.agent_summary") {
        return {voxel_blocks: 42};
      }
      throw new Error("unexpected call: " + op);
    },
  };

  const st = await projectState(ctx);
  assert.equal(st.voxel_blocks, 42);
  assert.deepEqual(st.plugins.on.map(p => p.plugin), ["Voxel Studio"]);
  assert.equal(st.plugins.on[0].find, "Voxel Studio");
  assert.ok(!calls.includes("character.agent_summary"));
});
