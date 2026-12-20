// Embedded QuickJS plugin runtime shim: captures host primitives, deletes raw globals,
// and builds the complete Section 3.7 `ctx` API for every declared plugin handler.

(function bootstrapStudioRuntime() {
  // Filled in by the loader from the kernel's operation list.
  const KERNEL_OPS = Object.freeze(__PS_KERNEL_OPS__);
  const hostSync = globalThis.__host;
  const hostAsync = globalThis.__hostAsync;
  const wasmHas = globalThis.__wasmHas;
  const wasmCompile = globalThis.__wasmCompile;
  const wasmCall = globalThis.__wasmCall;
  const wasmDrop = globalThis.__wasmDrop;
  const nd = globalThis.__nd;
  const origDefine = globalThis.definePlugin;

  // Hide raw bridge globals from plugin modules immediately.
  try { delete globalThis.__host; } catch (_) {}
  try { delete globalThis.__hostAsync; } catch (_) {}
  try { delete globalThis.__wasmHas; } catch (_) {}
  try { delete globalThis.__wasmCompile; } catch (_) {}
  try { delete globalThis.__wasmCall; } catch (_) {}
  try { delete globalThis.__wasmDrop; } catch (_) {}
  try { delete globalThis.__nd; } catch (_) {}

  // console as a browser has it: arguments are joined by spaces, strings as they are. The lines go to
  // the plugin's log (`plugin.logs`); printing never throws.
  function show(v) {
    if (typeof v === "string") return v;
    if (v instanceof Error) {
      const head = v.name + ": " + v.message;
      return v.stack && !v.stack.includes(head) ? head + "\n" + v.stack : head;
    }
    if (typeof v === "function") return "[function " + v.name + "]";
    if (typeof v === "bigint" || typeof v === "symbol") return String(v);
    try {
      const json = JSON.stringify(v);
      return json === undefined ? String(v) : json;
    } catch (_) {
      return String(v);
    }
  }
  function print(level) {
    return function(...args) {
      try { hostSync("runtime.log", { level, message: args.map(show).join(" ") }); } catch (_) {}
    };
  }
  globalThis.console = Object.freeze({
    log: print("log"), info: print("info"), warn: print("warn"), error: print("error"), debug: print("debug"),
  });

  function makeBrokerApi(prefix, extraArgs) {
    const base = extraArgs || {};
    return Object.freeze({
      read(name) { return hostSync(prefix + ".read", Object.assign({}, base, { name })); },
      readText(name) { return hostSync(prefix + ".readText", Object.assign({}, base, { name })); },
      readJson(name) { return hostSync(prefix + ".readJson", Object.assign({}, base, { name })); },
      readBlob(name) { return hostSync(prefix + ".readBlob", Object.assign({}, base, { name })); },
      write(name, data) { return hostSync(prefix + ".write", Object.assign({}, base, { name, data })); },
      writeText(name, text) { return hostSync(prefix + ".writeText", Object.assign({}, base, { name, text })); },
      writeJson(name, value) { return hostSync(prefix + ".writeJson", Object.assign({}, base, { name, value })); },
      writeBlob(name, blob) { return hostSync(prefix + ".writeBlob", Object.assign({}, base, { name, blob })); },
      remove(name) { return hostSync(prefix + ".remove", Object.assign({}, base, { name })); },
      exists(name) { return hostSync(prefix + ".exists", Object.assign({}, base, { name })); },
      list(sub) { return hostSync(prefix + ".list", Object.assign({}, base, { prefix: sub || "" })); },
      stat(name) { return hostSync(prefix + ".stat", Object.assign({}, base, { name })); },
    });
  }

  function buildCtx() {
    const meta = hostSync("me.info", {});

    const me = Object.freeze({
      id: meta.id,
      name: meta.name,
      title: meta.title,
      // This plugin's private stored files, kept across restarts and shared by all projects: read*/write*/remove/exists/list(prefix)/stat by name (readJson/writeJson for objects). Writing needs an action whose effect isn't "read". Not part of the project: Undo doesn't cover it.
      data: makeBrokerApi("me.data"),
      files: Object.freeze({
        list() { return hostSync("me.files.list", {}); },
        read(name) { return hostSync("me.files.read", { name }); },
        readText(name) { return hostSync("me.files.readText", { name }); },
        exists(name) { return hostSync("me.files.exists", { name }); },
      }),
      // The plugin's [settings.*] values as an object, with defaults filled in.
      settings() { return hostSync("me.settings", {}); },
      setSettings(patch) { return hostSync("me.setSettings", { patch }); },
      modelPath(id) { return hostSync("me.modelPath", { id }); },
      modelHas(id, rel) { return hostSync("me.modelHas", { id, rel: String(rel || "") }); },
      modelList(id, sub) { return hostSync("me.modelList", { id, sub: String(sub || "") }); },
      modelMetadata(id, rel) { return hostSync("me.modelMetadata", { id, rel }); },
      modelRead(id, file) { return hostSync("me.modelRead", { id, file }); },
      readModelText(id, file) { return hostSync("me.readModelText", { id: String(id), file: String(file) }); },
      ensureModel(id) { return hostSync("me.ensureModel", { id: String(id) }); },
    });

    const project = Object.freeze({
      info() { return hostSync("project.info", {}); },
      // The project's data object (for characters, data.variants holds the outfits keyed by id, each { id, name, ... }).
      data() { return hostSync("project.data", {}); },
      // Merges patch into the project's data (top-level keys replaced, null removes a key) inside the action's Undo step; the action needs effect "project" and the "projects" permission.
      setData(patch) { return hostSync("project.setData", { patch }); },
      ext() { return hostSync("project.ext", {}); },
      setExt(patch) { return hostSync("project.setExt", { patch }); },
      activeVariant() { return hostSync("project.activeVariant", {}); },
      setActiveVariant(vid) { return hostSync("project.setActiveVariant", { vid }); },
      listVariants() { return hostSync("project.listVariants", {}); },
      createVariant(vid) { return hostSync("project.createVariant", { vid }); },
      deleteVariant(vid) { return hostSync("project.deleteVariant", { vid }); },
      renameVariant(oldId, newId) { return hostSync("project.renameVariant", { old_id: oldId, new_id: newId }); },
      setTitle(title) { return hostSync("project.setTitle", { title }); },
      followTitle(title) { return hostSync("project.followTitle", { title }); },
      keepVersion(label) { return hostSync("project.keepVersion", { label }); },
    });

    const projectData = makeBrokerApi("projectData");
    const variantData = function(vid) {
      return makeBrokerApi("variantData", { vid });
    };

    const blobs = Object.freeze({
      create(bytes) { return hostSync("blobs.create", { data: bytes }); },
      read(handle) { return hostSync("blobs.read", { handle }); },
      size(handle) { return hostSync("blobs.size", { handle }); },
      drop(handle) { return hostSync("blobs.drop", { handle }); },
    });

    const projects = Object.freeze({
      list() { return hostSync("projects.list", {}); },
      info(path) { return hostSync("projects.info", { path }); },
      open(path) { return hostAsync("projects.open", { path }); },
      create(kindOrOpts, opts) {
        const payload = typeof kindOrOpts === "string"
          ? Object.assign({}, opts || {}, { kind: kindOrOpts })
          : Object.assign({}, kindOrOpts || {});
        return hostAsync("projects.create", payload);
      },
      save() { return hostSync("projects.save", {}); },
      rename(path, name) { return hostSync("projects.rename", { path, name }); },
      move(path, dest) { return hostSync("projects.move", { path, dest }); },
      duplicate(path, name) { return hostSync("projects.duplicate", { path, name }); },
      delete(path) { return hostSync("projects.delete", { path }); },
    });

    // Async: the host may run another plugin's (or this plugin's own) summarizer to answer, which
    // a synchronous call on this engine's thread could never wait for.
    const library = Object.freeze({
      projects(filter) {
        const f = filter || {};
        return hostAsync("library.projects", { kind: f.kind, asset_type: f.assetType });
      },
      info(path) { return hostAsync("library.info", { path }); },
      readAsset(path, assetId) { return hostAsync("library.readAsset", { path, asset_id: assetId }); },
      readAssetBlob(path, assetId) { return hostAsync("library.readAssetBlob", { path, asset_id: assetId }); },
    });

    const exportsApi = Object.freeze({
      read(name) { return hostSync("exports.read", { name }); },
      readBytes(name) { return hostSync("exports.read", { name }); },
      readText(name) { return hostSync("exports.readText", { name }); },
      readJson(name) { return hostSync("exports.readJson", { name }); },
      readBlob(name) { return hostSync("exports.readBlob", { name }); },
      write(name, data, options) { return hostSync("exports.write", { name, data, replace: options?.replace === true }); },
      writeText(name, text, options) { return hostSync("exports.writeText", { name, text, replace: options?.replace === true }); },
      writeNewText(name, text) { return hostSync("exports.writeNewText", { name, text }); },
      writeNewBlob(name, blob) { return hostSync("exports.writeNewBlob", { name, blob }); },
      writeJson(name, value, options) { return hostSync("exports.writeJson", { name, value, replace: options?.replace === true }); },
      writeBlob(name, blob, options) { return hostSync("exports.writeBlob", { name, blob, replace: options?.replace === true }); },
      remove(name) { return hostSync("exports.remove", { name }); },
      exists(name) { return hostSync("exports.exists", { name }); },
      list(sub) { return hostSync("exports.list", { prefix: sub || "" }); },
      stat(name) { return hostSync("exports.stat", { name }); },
    });

    const artifacts = Object.freeze({
      evaluate() { return hostSync("artifacts.evaluate", {}); },
      invalidate(ids, opts) { return hostSync("artifacts.invalidate", { ids: ids || [], variant: (opts && opts.variant) || null }); },
      // Writes an artifact's files and data inside Undo and invalidates what depends on it; resolves when done.
      write(id, { files = {}, data = {} } = {}, { variant = null } = {}) {
        return hostAsync("artifacts.write", { id, files, data, variant });
      },
    });

    const undo = Object.freeze({
      status() { return hostSync("undo.status", {}); },
      undo() { return hostSync("undo.undo", {}); },
      redo() { return hostSync("undo.redo", {}); },
      clear() { return hostSync("undo.clear", {}); },
    });

    // Exactly the kernel's operations: an unknown name is undefined, so `typeof ctx.kernels.x`
    // tells a plugin whether this app has `x`.
    const kernels = Object.freeze(Object.fromEntries(KERNEL_OPS.map(function(op) {
      return [op, function(args, options) {
        return hostSync("kernels.run", { op, args: args || {}, nd: options?.nd === true });
      }];
    })));

    const wasm = Object.freeze({
      has(name) { return wasmHas(name); },
      load(name) {
        if (!wasmHas(name)) {
          const bytes = hostSync("wasm.bytes", { name });
          wasmCompile(name, bytes);
        }
        return name;
      },
      compile(name, bytes) { wasmCompile(name, bytes); },
      call(name, exportName, inputBytes, options) {
        const opts = options === undefined ? "" : (typeof options === "string" ? options : JSON.stringify(options));
        return wasmCall(name, exportName, inputBytes, opts);
      },
      free(name) { return wasmDrop(name); },
      drop(name) { return wasmDrop(name); },
    });

    const gpu = Object.freeze({
      health() { return hostAsync("gpu.health", {}); },
      async withTurn(run) {
        if (typeof run !== "function") throw new TypeError("Give a function to run during the GPU turn.");
        const ownsTurn = await hostAsync("gpu.beginTurn", {});
        try {
          return await run();
        } finally {
          if (ownsTurn) await hostAsync("gpu.endTurn", {});
        }
      },
      call(endpoint, body) { return hostAsync("gpu.call", { endpoint, body: body || {} }); },
      lastRun() { return hostAsync("gpu.lastRun", {}); },
      vram() { return hostSync("gpu.vram", {}); },
    });

    const onnx = Object.freeze({
      run(model, inputs, opts) {
        return hostAsync("onnx.run", Object.assign({}, opts || {}, { model, inputs: inputs || {} }));
      },
      generate(model, inputs, opts) {
        return hostAsync("onnx.generate", Object.assign({}, opts || {}, { model, inputs: inputs || {} }));
      },
    });

    const llm = Object.freeze({
      available(task) { return hostSync("llm.available", {task: String(task)}); },
      async ask(task, messages, options = {}) {
        const {schema = null, temperature, maxTokens, seed, stage = "llm", check = null, repairs = 2} = options;
        let conversation = Array.isArray(messages) ? messages.slice() : messages;
        for (let tries = 1; ; tries += 1) {
          const answer = await hostAsync("llm.askOnce", {
            task: String(task), messages: conversation, schema, temperature, maxTokens, seed, stage,
          });
          const data = schema === null ? answer.text : answer.data;
          let problem = schema === null ? null : answer.shapeError;
          if (problem === null && check !== null) {
            try {
              await check(data);
            } catch (err) {
              if (err instanceof ActionError) throw err;
              problem = String(err && err.message !== undefined ? err.message : err);
            }
          }
          if (problem === null) {
            return {text: answer.text, data: schema === null && check === null ? null : data,
              source: answer.source, tries};
          }
          if (!(tries <= Number(repairs))) {
            throw new ActionError("The language model's answer didn't fit. Try again or reword it.", {code: "bad_answer"});
          }
          conversation = conversation.concat([
            {role: "assistant", content: answer.text},
            {role: "user", content: "That answer has a problem: " + problem + ". Answer again, fixed."},
          ]);
        }
      },
    });

    return Object.freeze({
      // The plugin that called this action through ctx.call, or null.
      get callerPlugin() { return hostSync("runtime.callerPlugin", {}); },
      me,
      project,
      // The gallery's result strip: list() and add(image, { label, settings }).
      results(gallery) {
        return Object.freeze({
          list() { return hostSync("results.list", { gallery }); },
          add(image, { label = "", settings = {} } = {}) {
            return hostSync("results.add", { gallery, image, label, settings });
          },
        });
      },
      projectData,
      variantData,
      blobs,
      projects,
      library,
      exports: exportsApi,
      artifacts,
      undo,
      // Waits ms milliseconds. Plugin code has no setTimeout or setInterval; a call still ends after 20 s (300 s with `long: true`).
      sleep(ms) { return hostAsync("sleep", { ms }); },
      // Runs another action (this plugin's or one that allows callers) and resolves to its result; a failure throws its ActionError.
      call(actionId, args) { return hostAsync("action.call", { action: actionId, args: args || {} }); },
      runHooks(stage, payload) { return hostAsync("hooks.run", { stage, payload: payload === undefined ? {} : payload }); },
      exporters: Object.freeze({
        list() { return hostSync("exporters.list", {}); },
        run(id, model, options) {
          return hostAsync("exporters.run", { id, model: model || {}, options: options || {} });
        },
      }),
      kernels,
      nd,
      wasm,
      gpu,
      onnx,
      llm,
      // Reports progress 0..1 with a stage label to the running job.
      progress(fraction, stage) { hostSync("runtime.progress", { fraction, stage: stage || "" }); },
      cancelled() { return hostSync("runtime.cancelled", {}); },
      // Same as console.log: the line goes to plugin.logs.
      log: print("log"),
    });
  }

  function wrapHandler(fn) {
    if (typeof fn !== "function") return fn;
    return function(...rest) {
      const ctx = buildCtx();
      return fn(ctx, ...rest);
    };
  }

  // JSON with sorted keys, so equal values print alike.
  function canon(v) {
    if (Array.isArray(v)) return "[" + v.map(canon).join(",") + "]";
    if (v && typeof v === "object") {
      return "{" + Object.keys(v).sort().map(function(k) { return JSON.stringify(k) + ":" + canon(v[k]); }).join(",") + "}";
    }
    return v === undefined ? "undefined" : JSON.stringify(v);
  }

  // A test is an exported function of tests/*.js: it gets the ctx an action gets, plus `assert` and
  // `equal`, and reports its own outcome so a failure keeps its message and stack.
  function wrapTest(fn) {
    return async function() {
      const ctx = Object.freeze(Object.assign({}, buildCtx(), {
        assert(cond, message) { if (!cond) throw new Error(message || "assert failed"); },
        equal(actual, expected, message) {
          const got = canon(actual), want = canon(expected);
          if (got !== want) throw new Error((message ? message + ": " : "") + "expected " + want + ", got " + got);
        },
      }));
      try {
        await fn(ctx);
        return { passed: true };
      } catch (e) {
        const isError = e && typeof e === "object";
        return { passed: false, message: String(isError && e.message !== undefined ? e.message : e),
          stack: isError && e.stack ? String(e.stack) : "" };
      }
    };
  }

  function wrapTests(suites) {
    const out = {};
    for (const file of Object.keys(suites)) {
      out[file] = {};
      for (const name of Object.keys(suites[file])) {
        if (typeof suites[file][name] === "function") out[file][name] = wrapTest(suites[file][name]);
      }
    }
    return out;
  }

  function wrapDeclaration(decl) {
    if (!decl || typeof decl !== "object") return decl;
    const out = Object.assign({}, decl);
    const suites = globalThis.__psTests;
    delete globalThis.__psTests;
    if (suites) out.tests = wrapTests(suites);

    if (out.actions && typeof out.actions === "object") {
      const actions = {};
      const reply = out.agentReply;
      delete out.agentReply;
      for (const k of Object.keys(out.actions)) {
        const a = Object.assign({}, out.actions[k]);
        const run = typeof a.handler === "function" ? a.handler : a.run;
        if (typeof run === "function") {
          a.run = function(args, agentEdit) {
            const result = run(buildCtx(), args);
            if (!agentEdit || typeof reply !== "function") return result;
            return Promise.resolve(result).then(value => reply(value, args));
          };
        }
        if (typeof a.asksFirst === "function") a.asksFirst = wrapHandler(a.asksFirst);
        actions[k] = a;
      }
      out.actions = actions;
    }

    if (out.routes && typeof out.routes === "object") {
      const routes = {};
      for (const k of Object.keys(out.routes)) {
        const r = out.routes[k];
        if (typeof r === "function") {
          routes[k] = { run: wrapHandler(r) };
        } else if (r && typeof r === "object") {
          const rc = Object.assign({}, r);
          if (typeof rc.run === "function") rc.run = wrapHandler(rc.run);
          if (typeof rc.handler === "function") rc.run = wrapHandler(rc.handler);
          routes[k] = rc;
        }
      }
      out.routes = routes;
    }

    if (Array.isArray(out.hooks)) {
      out.hooks = out.hooks.map(function(h) {
        const hc = Object.assign({}, h);
        if (typeof hc.run === "function") hc.run = wrapHandler(hc.run);
        return hc;
      });
    }

    if (out.steps && typeof out.steps === "object") {
      const steps = {};
      for (const k of Object.keys(out.steps)) {
        const s = Object.assign({}, out.steps[k]);
        if (typeof s.done === "function") s.done = wrapHandler(s.done);
        if (typeof s.lock === "function") s.lock = wrapHandler(s.lock);
        steps[k] = s;
      }
      out.steps = steps;
    }

    if (Array.isArray(out.methods)) {
      out.methods = out.methods.map(function(m) {
        const mc = Object.assign({}, m);
        if (typeof mc.run === "function") mc.run = wrapHandler(mc.run);
        return mc;
      });
    }

    if (out.artifacts && typeof out.artifacts === "object") {
      const arts = {};
      for (const k of Object.keys(out.artifacts)) {
        const a = Object.assign({}, out.artifacts[k]);
        if (typeof a.present === "function") a.present = wrapHandler(a.present);
        if (typeof a.validate === "function") a.validate = wrapHandler(a.validate);
        arts[k] = a;
      }
      out.artifacts = arts;
    }

    if (out.exporters && typeof out.exporters === "object") {
      const exps = {};
      for (const k of Object.keys(out.exporters)) {
        const e = Object.assign({}, out.exporters[k]);
        if (typeof e.run === "function") e.run = wrapHandler(e.run);
        exps[k] = e;
      }
      out.exporters = exps;
    }

    if (out.projectKinds && typeof out.projectKinds === "object") {
      const kinds = {};
      for (const k of Object.keys(out.projectKinds)) {
        const pk = Object.assign({}, out.projectKinds[k]);
        if (typeof pk.initData === "function") pk.initData = wrapHandler(pk.initData);
        if (typeof pk.initVariant === "function") pk.initVariant = wrapHandler(pk.initVariant);
        if (typeof pk.hydrateData === "function") pk.hydrateData = wrapHandler(pk.hydrateData);
        if (typeof pk.summarize === "function") pk.summarize = wrapHandler(pk.summarize);
        if (typeof pk.export === "function") pk.export = wrapHandler(pk.export);
        kinds[k] = pk;
      }
      out.projectKinds = kinds;
    }

    return out;
  }

  globalThis.definePlugin = function definePluginWrapped(decl) {
    return origDefine(wrapDeclaration(decl));
  };
})();
