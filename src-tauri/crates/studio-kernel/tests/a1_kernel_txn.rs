//! Project changes as one unit: the project lock, switches, Undo policies, failed and dropped
//! changes, nested calls, actors, edits, variants, versions, jobs and the library summaries.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::routing::get;
use axum::{Json, Router};
use polysprite_studio_kernel::{KernelRuntime, KernelRuntimeConfig};
use serde_json::{json, Value};

fn temp_workspace(tag: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("ps_a1_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("plugins")).unwrap();
    fs::create_dir_all(dir.join("app").join("ui")).unwrap();
    dir
}

const LAB_JS: &str = r#"
const sleep = (ms) => { const t = Date.now(); while (Date.now() - t < ms) {} };
function tryIt(f) {
  try { return { ok: true, value: f() }; }
  catch (e) { return { ok: false, code: e.code, message: String(e.message) }; }
}
async function tryAsync(f) {
  try { return { ok: true, value: await f() }; }
  catch (e) { return { ok: false, code: e.code, message: String(e.message) }; }
}
function write(ctx, name, a) {
  ctx.projectData.writeText(name, a.text || "x");
  if (a.sleep) sleep(a.sleep);
  if (a.fail) throw new ActionError("Failed on purpose.", "bad_request");
  return { wrote: a.text || "x" };
}

definePlugin({
  projectKinds: {
    note: {
      label: "Note", plural: "Notes", newLabel: "New Note",
      primaryScreens: ["desk"], defaultScreen: "desk", usesVariants: true, variantLabel: "Variant",
      async summarize(ctx, info) {
        const d = ctx.project.data();
        const library = await tryAsync(() => ctx.library.projects());
        return {
          stage: "note:" + (d.note || "none"),
          meta: {
            path: info.path,
            write: tryIt(() => ctx.projectData.writeText("s.txt", "s")).ok,
            library: library.ok ? "read" : library.code,
          },
        };
      },
    },
  },
  screens: { desk: { label: "Desk", layout: "workbench", view: "script", kinds: ["note"], order: 1 } },
  stages: { "lab.probe": { doc: "Hooks see what the caller may do." } },
  actions: {
    "lab.hooks_read": { title: "Hooks from read", http: "POST /lab/hooks-read", effect: "read",
      async run(ctx) { return await ctx.runHooks("lab.probe", {}); } },
    "lab.hooks_write": { title: "Hooks from a change", http: "POST /lab/hooks-write", effect: "project", undo: "snapshot",
      async run(ctx) { return await ctx.runHooks("lab.probe", {}); } },
    "lab.library_info": { title: "Library info", http: "POST /lab/library-info", effect: "read",
      async run(ctx, a) {
        const list = await ctx.library.projects();
        return { info: await ctx.library.info(a.path), stages: list.map((p) => p.stage) };
      } },
    "lab.race": {
      title: "Race", http: "POST /lab/race", effect: "project", undo: "snapshot",
      args: { type: "object", properties: { await: { type: "boolean" } }, additionalProperties: false },
      async run(ctx, a) {
        ctx.projectData.writeText("race.txt", "outer");
        if (a.await) return await Promise.all([ctx.call("peer.slow_write", {}), ctx.call("lab.boom", {})]);
        ctx.call("peer.slow_write", {});
        throw new ActionError("Failed on purpose.", "bad_request");
      },
    },
    "lab.boom": { title: "Boom", effect: "project", undo: "snapshot",
      run() { throw new ActionError("Boom.", "bad_request"); } },
    "lab.wait_forever": { title: "Wait forever", http: "POST /lab/wait-forever", effect: "global",
      async run() { await new Promise(() => {}); } },
    "lab.ctx_shape": { title: "Ctx shape", http: "POST /lab/ctx-shape", effect: "read",
      run(ctx) { return { call: typeof ctx.gpu.call, callRaw: typeof ctx.gpu.callRaw, unload: typeof ctx.gpu.unload }; } },
    "lab.write": {
      title: "Write note", http: "POST /lab/write", effect: "project", undo: "snapshot",
      args: {
        type: "object",
        properties: { text: { type: "string" }, fail: { type: "boolean" }, sleep: { type: "number" } },
        additionalProperties: false,
      },
      run(ctx, a) {
        ctx.project.setData({ note: a.text || "x" });
        return write(ctx, "a.txt", a);
      },
    },
    "lab.keep": { title: "Write kept", http: "POST /lab/keep", effect: "project", undo: "keep",
      run(ctx, a) { return write(ctx, "k.txt", a); } },
    "lab.clear": { title: "Write clearing", http: "POST /lab/clear", effect: "project", undo: "clear",
      run(ctx, a) { return write(ctx, "c.txt", a); } },
    "lab.stopped": {
      title: "Stopped", http: "POST /lab/stopped", effect: "project", undo: "clear",
      run(ctx, a) {
        if (a.write) ctx.projectData.writeText("c.txt", "retained");
        return { interrupted: true };
      },
    },
    "lab.user_only": { title: "User only", http: "POST /lab/user-only", effect: "project", undo: "snapshot", agent: "user only",
      run(ctx) { return write(ctx, "u.txt", {}); } },
    "lab.read_tries": {
      title: "Read tries", http: "POST /lab/read-tries", effect: "read",
      async run(ctx, a) {
        return {
          write: tryIt(() => ctx.projectData.writeText("r.txt", "r")),
          setData: tryIt(() => ctx.project.setData({ note: "read" })),
          variant: tryIt(() => ctx.project.createVariant("v9")),
          open: await tryAsync(() => ctx.projects.open(a.path || "B")),
          call: await tryAsync(() => ctx.call("lab.write", { text: "from read" })),
        };
      },
    },
    "lab.global_tries": {
      title: "Global tries", http: "POST /lab/global-tries", effect: "global",
      async run(ctx, a) {
        return {
          write: tryIt(() => ctx.projectData.writeText("g.txt", "g")),
          call: await tryAsync(() => ctx.call(a.action || "lab.write", a.args || { text: "from global" })),
        };
      },
    },
    "lab.inside": {
      title: "Inside a change", http: "POST /lab/inside", effect: "project", undo: "snapshot",
      async run(ctx, a) {
        ctx.projectData.writeText("i.txt", "i");
        return {
          open: await tryAsync(() => ctx.projects.open(a.path)),
          clear: tryIt(() => ctx.undo.clear()),
        };
      },
    },
    "lab.undo_it": {
      title: "Undo from a plugin", http: "POST /lab/undo-it", effect: "project", undo: "keep",
      run(ctx) { ctx.undo.undo(); return { note: ctx.project.data().note }; },
    },
    "lab.list_projects": {
      title: "List projects", http: "POST /lab/list-projects", effect: "read", pluginPerm: "projects",
      run(ctx) { return ctx.projects.list(); },
    },
    "lab.list_plain": {
      title: "List projects plainly", http: "POST /lab/list-plain", effect: "read",
      run(ctx) { return tryIt(() => ctx.projects.list()); },
    },
    "lab.blob_pass": {
      title: "Pass a blob", http: "POST /lab/blob-pass", effect: "read",
      async run(ctx) {
        const mine = ctx.blobs.create(new Uint8Array([1, 2, 3]));
        const out = await ctx.call("peer.blob_size", { blob: mine });
        return { size: out.size, made: ctx.blobs.size(out.made), mine: ctx.blobs.size(mine) };
      },
    },
  },
  routes: {
    "POST /lab/route-keep": { effect: "project", undo: "keep",
      run(ctx) { ctx.projectData.writeText("rk.txt", "rk"); return { ok: true }; } },
    "POST /lab/route-snap": { effect: "project", undo: "snapshot",
      run(ctx) { ctx.projectData.writeText("rs.txt", "rs"); return { ok: true }; } },
    "POST /lab/route-clear-fail": { effect: "project", undo: "clear",
      run(ctx) { ctx.projectData.writeText("rc.txt", "rc"); return { status: 500, body: { detail: "half done" } }; } },
  },
});
"#;

const PEER_JS: &str = r#"
function tryIt(f) {
  try { return { ok: true, value: f() }; }
  catch (e) { return { ok: false, code: e.code, message: String(e.message) }; }
}
async function tryAsync(f) {
  try { return { ok: true, value: await f() }; }
  catch (e) { return { ok: false, code: e.code, message: String(e.message) }; }
}
definePlugin({
  hooks: [
    {
      stage: "lab.probe",
      run(ctx, p) {
        return {
          project: tryIt(() => ctx.projectData.writeText("h.txt", "h")).ok,
          mine: tryIt(() => ctx.me.data.writeText("h.txt", "h")).ok,
        };
      },
    },
  ],
  actions: {
    "peer.own": { title: "Peer own", http: "POST /peer/own", effect: "read", run() { return { ok: true }; } },
    "peer.slow_write": {
      title: "Slow write", effect: "project", undo: "snapshot",
      run(ctx) {
        const t = Date.now();
        while (Date.now() - t < 1500) {}
        ctx.projectData.writeText("late.txt", "late");
        return { ok: true };
      },
    },
    "peer.calls": {
      title: "Peer calls", http: "POST /peer/calls", effect: "read",
      async run(ctx) {
        return {
          perm: await tryAsync(() => ctx.call("lab.list_projects", {})),
          ceiling: await tryAsync(() => ctx.call("lab.list_plain", {})),
        };
      },
    },
    "peer.set_data": {
      title: "Peer data", http: "POST /peer/set-data", effect: "project", undo: "snapshot",
      run(ctx) {
        return {
          note: tryIt(() => ctx.project.setData({ note: "peer" })),
          results: tryIt(() => ctx.project.setData({ results: { "peer/one": 1 } })),
        };
      },
    },
    "peer.blob_size": {
      title: "Blob size", effect: "read",
      run(ctx, a) {
        const made = ctx.blobs.create(new Uint8Array([7, 7, 7, 7, 7]));
        return { size: ctx.blobs.size(a.blob), made };
      },
    },
  },
});
"#;

const PEER_TOML: &str = r#"permissions = []
[sources]
fixture = ["https://huggingface.co/x/y/resolve/0123456789abcdef0123456789abcdef01234567"]

[models.tiny]
label = "Tiny net"
license = "MIT"
files = [{ path = "net.onnx", from = "fixture:net.onnx", sha256 = "0000000000000000000000000000000000000000000000000000000000000000", size_bytes = 4 }]
"#;

struct Lab {
    root: PathBuf,
    rt: Arc<KernelRuntime>,
    base: String,
    client: reqwest::Client,
}

async fn lab(tag: &str) -> Lab {
    let root = temp_workspace(tag);
    write_plugin(&root, "lab", r#"permissions = ["projects", "library"]"#, LAB_JS);
    write_plugin(&root, "peer", PEER_TOML, PEER_JS);
    let rt = start(&root).await;
    let base = serve(rt.router()).await;
    Lab { root, rt, base, client: reqwest::Client::new() }
}

fn write_plugin(root: &Path, name: &str, perms: &str, js: &str) {
    let dir = root.join("plugins").join(name);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("plugin.toml"),
        format!("api = \"1\"\ndefault = \"on\"\nname = \"{name}\"\ntitle = \"{name}\"\nversion = \"0.1.0\"\nmain = \"index.js\"\n{perms}\n"),
    )
    .unwrap();
    fs::write(dir.join("index.js"), js).unwrap();
}

async fn start(root: &Path) -> Arc<KernelRuntime> {
    let cfg = KernelRuntimeConfig::from_root(root.to_path_buf());
    let rt = KernelRuntime::new(cfg, None, tokio::runtime::Handle::current());
    for p in rt.plugins.load_all().unwrap() {
        assert!(p.loaded, "plugin error: {:?}", p.error);
    }
    rt
}

async fn serve(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

impl Lab {
    async fn send(&self, method: &str, path: &str, body: Value, headers: &[(&str, &str)]) -> (u16, Value) {
        let url = format!("{}{}", self.base, path);
        let mut req = match method {
            "GET" => self.client.get(url),
            _ => self.client.post(url).json(&body),
        };
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        let resp = req.send().await.unwrap();
        let status = resp.status().as_u16();
        (status, resp.json().await.unwrap_or(Value::Null))
    }

    async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        self.send("POST", path, body, &[]).await
    }

    async fn get(&self, path: &str) -> Value {
        self.send("GET", path, Value::Null, &[]).await.1
    }

    async fn create(&self, title: &str) -> String {
        let (s, out) = self.post("/api/lite/projects/create", json!({ "kind": "note", "title": title })).await;
        assert_eq!(s, 200, "{out}");
        out["path"].as_str().unwrap().to_string()
    }

    async fn open(&self, path: &str) {
        let (s, out) = self.post("/api/lite/projects/open", json!({ "path": path })).await;
        assert_eq!(s, 200, "{out}");
    }

    fn open_path(&self) -> Option<String> {
        self.rt.state.current_project().map(|o| o.rel_path)
    }

    fn data_file(&self, name: &str) -> Option<String> {
        let open = self.rt.state.current_project()?;
        fs::read_to_string(open.dir.join("data").join("lab").join(name)).ok()
    }

    fn version(&self) -> u64 {
        self.rt.state.state_version()
    }

    async fn can_undo(&self) -> bool {
        self.get("/api/lite/history").await["can_undo"].as_bool().unwrap()
    }

    async fn job(&self, action: &str, args: Value, headers: &[(&str, &str)]) -> String {
        let (s, out) = self
            .send(
                "POST",
                "/api/lite/jobs?wait=0",
                json!({ "tool": "call_action", "args": { "name": action, "args": args } }),
                headers,
            )
            .await;
        assert_eq!(s, 200, "{out}");
        out["id"].as_str().unwrap().to_string()
    }

    async fn wait_job(&self, id: &str) -> Value {
        for _ in 0..100 {
            let job = self.get(&format!("/api/lite/jobs/{id}?wait=5")).await;
            if matches!(job["status"].as_str(), Some("succeeded" | "failed" | "cancelled")) {
                return job;
            }
        }
        panic!("job {id} never finished");
    }
}

impl Drop for Lab {
    fn drop(&mut self) {
        self.rt.shutdown();
        let _ = fs::remove_dir_all(&self.root);
    }
}

// -------------------------------------------------------------------------------------------------
// #1 Switching the open project

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn switches_wait_briefly_for_a_change_and_never_happen_inside_one() {
    let lab = lab("switch").await;
    let b = lab.create("B").await;
    let a = lab.create("A").await;

    // From inside a change: refused, and Undo can't be cleared while it is recorded.
    let (s, out) = lab.post("/api/plugins/lab/lab/inside", json!({ "path": b })).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out["open"]["code"], "busy", "{out}");
    assert_eq!(out["clear"]["ok"], false, "{out}");
    assert_eq!(lab.open_path().as_deref(), Some(a.as_str()));
    assert!(lab.can_undo().await, "the change itself was recorded");

    // While a change runs, a switch answers busy after a short wait instead of queueing.
    let job = lab.job("lab.write", json!({ "text": "slow", "sleep": 2500 }), &[]).await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    let t0 = Instant::now();
    let (s, out) = lab.post("/api/lite/projects/open", json!({ "path": b })).await;
    assert_eq!(s, 409, "{out}");
    assert_eq!(out["code"], "busy");
    assert_eq!(out["retryable"], true);
    assert!(out["detail"].as_str().unwrap().contains("Wait for"), "{out}");
    assert!(t0.elapsed() < Duration::from_millis(1900), "the switch waited for the whole change");
    assert_eq!(lab.wait_job(&job).await["status"], "succeeded");
    assert_eq!(lab.data_file("a.txt").as_deref(), Some("slow"));

    // Folder operations take the lock and the open project follows them.
    lab.post("/api/lite/folders/create", json!({ "name": "F" })).await;
    let (s, out) = lab.post("/api/lite/projects/move", json!({ "path": a, "dest": "F" })).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(lab.open_path().as_deref(), Some("F/A"));
    let (s, out) = lab.post("/api/lite/folders/rename", json!({ "path": "F", "name": "G" })).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(lab.open_path().as_deref(), Some("G/A"));
    let (s, out) = lab.post("/api/plugins/lab/lab/write", json!({ "text": "moved" })).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(
        fs::read_to_string(lab.root.join("projects/G/A/data/lab/a.txt")).unwrap(),
        "moved"
    );
    assert!(lab.can_undo().await, "Undo follows the project");
    let (s, out) = lab.post("/api/lite/folders/delete", json!({ "path": "G" })).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(lab.open_path().as_deref(), Some(b.as_str()), "deleting the open project's folder opens the newest remaining project");
}

// -------------------------------------------------------------------------------------------------
// #2 Read and Global code can't change the project

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_and_global_code_cannot_change_the_project() {
    let lab = lab("effects").await;
    lab.create("B").await;
    lab.create("A").await;
    let v0 = lab.version();
    let (s, out) = lab.post("/api/plugins/lab/lab/read-tries", json!({})).await;
    assert_eq!(s, 200, "{out}");
    for key in ["write", "setData", "variant", "open", "call"] {
        assert_eq!(out[key]["ok"], false, "{key}: {out}");
        assert_eq!(out[key]["code"], "forbidden", "{key}: {out}");
    }
    assert!(out["call"]["message"].as_str().unwrap().contains("read-only"), "{out}");
    assert_eq!(lab.version(), v0, "a read changes nothing");
    assert_eq!(lab.data_file("r.txt"), None);
    assert!(!lab.can_undo().await);

    // A global action can't write the project either, but the project action it calls is a
    // change of its own: one Undo step.
    let (s, out) = lab.post("/api/plugins/lab/lab/global-tries", json!({})).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out["write"]["code"], "forbidden", "{out}");
    assert_eq!(out["call"]["ok"], true, "{out}");
    assert_eq!(lab.data_file("a.txt").as_deref(), Some("from global"));
    let hist = lab.get("/api/lite/history").await;
    assert_eq!(hist["can_undo"], true, "{hist}");
    assert!(lab.version() > v0);
}

// -------------------------------------------------------------------------------------------------
// #3 A dropped request doesn't orphan its Undo transaction

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_change_settles_even_when_its_client_goes_away() {
    let lab = lab("drop").await;
    let b = lab.create("B").await;
    lab.create("A").await;
    let short = reqwest::Client::builder().timeout(Duration::from_millis(300)).build().unwrap();
    let gone = short
        .post(format!("{}/api/plugins/lab/lab/write", lab.base))
        .json(&json!({ "text": "late", "sleep": 1200 }))
        .send()
        .await;
    assert!(gone.is_err(), "the client gave up");
    tokio::time::sleep(Duration::from_millis(2000)).await;
    assert_eq!(lab.data_file("a.txt").as_deref(), Some("late"));
    let hist = lab.get("/api/lite/history").await;
    assert_eq!(hist["can_undo"], true, "the change was committed: {hist}");
    assert!(!lab.rt.state.undo.lock().unwrap().as_ref().unwrap().is_transaction_open());
    lab.open(&b).await;
}

// -------------------------------------------------------------------------------------------------
// #5 Versions

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restoring_a_version_keeps_before_restore_and_drops_undo() {
    let lab = lab("versions").await;
    let b = lab.create("B").await;
    let a = lab.create("A").await;
    lab.post("/api/plugins/lab/lab/write", json!({ "text": "one" })).await;
    let (s, kept) = lab.post("/api/lite/versions/keep", json!({ "label": "First" })).await;
    assert_eq!(s, 200, "{kept}");
    lab.post("/api/plugins/lab/lab/write", json!({ "text": "two" })).await;
    assert!(lab.can_undo().await);
    let list = lab.get("/api/lite/versions").await;
    let first = list["versions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["label"] == "First")
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let v0 = lab.version();
    let (s, out) = lab.post("/api/lite/versions/restore", json!({ "id": first })).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(lab.data_file("a.txt").as_deref(), Some("one"));
    assert_eq!(lab.rt.state.current_project().unwrap().doc.data["note"], "one");
    assert!(lab.version() > v0);
    assert!(!lab.can_undo().await, "restoring drops Undo");
    let list = lab.get("/api/lite/versions").await;
    assert_eq!(list["versions"][0]["label"], "Before restore", "{list}");
    assert_eq!(list["path"], a);

    // Open a version as a copy; the open project stays open.
    let (s, out) = lab.post("/api/lite/versions/copy", json!({ "id": first })).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out["path"], "A (First)");
    assert_eq!(
        fs::read_to_string(lab.root.join("projects/A (First)/data/lab/a.txt")).unwrap(),
        "one"
    );
    assert_eq!(lab.open_path().as_deref(), Some(a.as_str()));

    // Another project's versions, by path.
    let other = lab.get(&format!("/api/lite/versions?project={b}")).await;
    assert_eq!(other["open"], false, "{other}");
    assert_eq!(other["path"], b);
}

// -------------------------------------------------------------------------------------------------
// #6, #8 Undo policies of actions and routes; failed and stopped changes (the mutation contract)

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn undo_policies_and_failed_changes_follow_the_mutation_contract() {
    let lab = lab("policies").await;
    lab.create("A").await;
    let r = |p: &str| format!("/api/plugins/lab/lab/{p}");

    // Routes keep their policy: keep records nothing, the default records a step.
    lab.post(&r("route-keep"), json!({})).await;
    assert!(!lab.can_undo().await, "an undo: keep route is no step");
    lab.post(&r("route-snap"), json!({})).await;
    assert!(lab.can_undo().await);

    // A snapshot action that fails is rolled back and leaves the history alone.
    let v0 = lab.version();
    let (s, _) = lab.post(&r("write"), json!({ "text": "bad", "fail": true })).await;
    assert_eq!(s, 400);
    assert_eq!(lab.data_file("a.txt"), None, "rolled back");
    assert!(lab.can_undo().await);
    assert!(lab.version() > v0, "it wrote before failing, so readers refresh");

    // A failed keep action leaves its write in place and clears older Undo.
    let (s, _) = lab.post(&r("keep"), json!({ "text": "half", "fail": true })).await;
    assert_eq!(s, 400);
    assert_eq!(lab.data_file("k.txt").as_deref(), Some("half"));
    assert!(!lab.can_undo().await);

    // A stop before any output changes nothing: no version, history kept.
    lab.post(&r("route-snap"), json!({})).await;
    assert!(lab.can_undo().await);
    let v1 = lab.version();
    let (s, out) = lab.post(&r("stopped"), json!({})).await;
    assert_eq!((s, &out["interrupted"]), (200, &json!(true)));
    assert_eq!(lab.version(), v1);
    assert!(lab.can_undo().await);

    // A stop after real output (undo: clear) bumps the version and drops history.
    lab.post(&r("stopped"), json!({ "write": true })).await;
    assert!(lab.version() > v1);
    assert!(!lab.can_undo().await);

    // A failed change that retains its write drops the history (directly and nested).
    for nested in [false, true] {
        lab.post(&r("route-snap"), json!({})).await;
        assert!(lab.can_undo().await);
        let v = lab.version();
        if nested {
            let (_, out) = lab
                .post(&r("global-tries"), json!({ "action": "lab.clear", "args": { "text": "kept", "fail": true } }))
                .await;
            assert_eq!(out["call"]["ok"], false, "{out}");
        } else {
            let (s, _) = lab.post(&r("clear"), json!({ "text": "kept", "fail": true })).await;
            assert_eq!(s, 400);
        }
        assert_eq!(lab.data_file("c.txt").as_deref(), Some("kept"));
        assert!(!lab.can_undo().await, "nested={nested}");
        assert!(lab.version() > v);
    }

    // A route answering an error after a write counts as failed.
    lab.post(&r("route-snap"), json!({})).await;
    let (s, _) = lab.post(&r("route-clear-fail"), json!({})).await;
    assert_eq!(s, 500);
    assert!(!lab.can_undo().await);

    // If-Match: a stale version changes nothing.
    lab.post(&r("route-snap"), json!({})).await;
    let stale = (lab.version() - 1).to_string();
    let (s, out) = lab
        .send("POST", &r("clear"), json!({ "text": "never" }), &[("if-match", stale.as_str())])
        .await;
    assert_eq!((s, out["code"].as_str()), (409, Some("stale")));
    assert_eq!(lab.data_file("c.txt").as_deref(), Some("kept"));
    assert!(lab.can_undo().await);
}

// -------------------------------------------------------------------------------------------------
// #9 Apply edits

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stop_during_apply_rolls_back_saved_edits() {
    let lab = lab("stop_apply").await;
    lab.create("A").await;
    let apply = lab.post("/api/lite/edits/apply", json!({ "edits": [
        { "action": "lab.write", "plugin": "lab", "args": { "text": "first" } },
        { "action": "lab.keep", "plugin": "lab", "args": { "text": "last", "sleep": 2500 } }
    ] }));
    let stop = async {
        while lab.data_file("k.txt").is_none() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(lab.data_file("a.txt").as_deref(), Some("first"));
        assert_eq!(lab.post("/api/lite/jobs/stop", json!({})).await.0, 200);
    };
    let ((status, out), ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(apply, stop)
    }).await.unwrap();
    assert_eq!(status, 200, "{out}");
    assert_eq!(out["interrupted"], true);
    assert_eq!(lab.data_file("a.txt"), None);
    assert_eq!(lab.data_file("k.txt"), None);
    assert!(!lab.can_undo().await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn applying_edits_checks_every_item_first_and_is_one_step() {
    let lab = lab("edits").await;
    lab.create("A").await;
    let apply = |edits: Value| json!({ "edits": edits });
    let write = json!({ "action": "lab.write", "plugin": "lab", "args": { "text": "e1" } });

    let (s, out) = lab
        .post("/api/lite/edits/apply", apply(json!([write, { "action": "lab.read_tries", "plugin": "lab" }])))
        .await;
    assert_eq!(s, 400, "{out}");
    assert!(out["detail"].as_str().unwrap().contains("can't be an edit"), "{out}");
    let (s, out) = lab
        .post("/api/lite/edits/apply", apply(json!([write, { "action": "lab.write", "plugin": "lab", "args": { "nope": 1 } }])))
        .await;
    assert_eq!(s, 400, "{out}");
    // A plugin's action must say which plugin queued it, and the plugin must own it.
    let (s, out) = lab
        .post("/api/lite/edits/apply", apply(json!([{ "action": "lab.write", "args": { "text": "e1" } }])))
        .await;
    assert_eq!(s, 403, "{out}");
    assert_eq!(out["detail"], "The edit 'lab.write' doesn't say which plugin queued it.", "{out}");
    let (s, out) = lab
        .post("/api/lite/edits/apply", apply(json!([{ "action": "lab.write", "plugin": "peer", "args": { "text": "e1" } }])))
        .await;
    assert_eq!(s, 403, "{out}");
    assert_eq!(out["detail"], "This edit names an action that isn't peer's.", "{out}");
    let (s, out) = lab
        .send("POST", "/api/lite/edits/apply", apply(json!([{ "action": "lab.user_only", "plugin": "lab" }])), &[("x-polysprite-actor", "agent")])
        .await;
    assert_eq!(s, 403, "{out}");
    let (s, out) = lab
        .send("POST", "/api/lite/edits/apply", apply(json!([write])), &[("x-polysprite-actor", "plugin:peer")])
        .await;
    assert_eq!(s, 403, "{out}");
    assert_eq!(lab.data_file("a.txt"), None, "nothing ran");
    assert!(!lab.can_undo().await);

    let (s, out) = lab
        .post(
            "/api/lite/edits/apply",
            apply(json!([write, { "action": "lab.keep", "plugin": "lab", "args": { "text": "e2" } }])),
        )
        .await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out["version"].as_u64(), Some(lab.version()));
    let hist = lab.get("/api/lite/history").await;
    assert_eq!(hist["undo_count"], 1, "one step: {hist}");
    assert_eq!(hist["undo_label"], "Apply edits", "{hist}");

    let (s, _) = lab
        .post(
            "/api/lite/edits/apply",
            apply(json!([{ "action": "lab.write", "plugin": "lab", "args": { "text": "e3" } }, { "action": "lab.keep", "plugin": "lab", "args": { "text": "e4", "fail": true } }])),
        )
        .await;
    assert_eq!(s, 400);
    assert_eq!(lab.data_file("a.txt").as_deref(), Some("e1"), "all rolled back");
    assert_eq!(lab.data_file("k.txt").as_deref(), Some("e2"));
}

// -------------------------------------------------------------------------------------------------
// #10 Actors

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_actor_header_only_narrows_what_a_request_may_do() {
    let lab = lab("actors").await;
    lab.create("A").await;
    let peer = [("x-polysprite-actor", "plugin:peer")];
    let (s, out) = lab.send("POST", "/api/plugins/lab/lab/write", json!({}), &peer).await;
    assert_eq!(s, 403, "{out}");
    assert!(out["detail"].as_str().unwrap().contains("only its own actions"), "{out}");
    let (s, _) = lab.send("POST", "/api/plugins/peer/peer/own", json!({}), &peer).await;
    assert_eq!(s, 200);
    let (s, _) = lab.send("GET", "/api/lite/settings", Value::Null, &peer).await;
    assert_eq!(s, 403);
    let (s, _) = lab.send("POST", "/api/lite/projects/open", json!({ "path": "A" }), &peer).await;
    assert_eq!(s, 403);
    let (s, _) = lab.send("POST", "/api/plugins/lab/lab/route-snap", json!({}), &peer).await;
    assert_eq!(s, 403, "another plugin's route");
    let (s, _) = lab
        .send("POST", "/api/lite/jobs", json!({ "tool": "call_action", "args": { "name": "lab.write", "args": {} } }), &peer)
        .await;
    assert_eq!(s, 403);
    let (s, _) = lab
        .send("POST", "/api/lite/jobs", json!({ "tool": "call_action", "args": { "name": "peer.own", "args": {} } }), &peer)
        .await;
    assert_eq!(s, 200);

    // User-only actions: agents can't, whatever they claim.
    let (s, _) = lab
        .send("POST", "/api/plugins/lab/lab/user-only", json!({}), &[("x-polysprite-actor", "agent")])
        .await;
    assert_eq!(s, 403);
    let (s, _) = lab
        .send("POST", "/api/lite/tools/call", json!({ "name": "lab.user_only", "arguments": {} }), &[("x-polysprite-actor", "ui")])
        .await;
    assert_eq!(s, 403);
    let (s, _) = lab
        .send("POST", "/api/lite/jobs", json!({ "tool": "lab.user_only", "args": {} }), &[("x-polysprite-actor", "ui")])
        .await;
    assert_eq!(s, 403, "a tool name is an agent's call");
    let (s, _) = lab.post("/api/plugins/lab/lab/user-only", json!({})).await;
    assert_eq!(s, 200);
}

// -------------------------------------------------------------------------------------------------
// #11, #15 ctx.call: permissions, data ownership, plugin Undo, blob handles

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plugins_never_borrow_permissions_or_blobs_through_ctx_call() {
    let lab = lab("ceiling").await;
    lab.create("A").await;
    let (s, out) = lab.post("/api/plugins/peer/peer/calls", json!({})).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out["perm"]["code"], "forbidden", "{out}");
    assert_eq!(out["ceiling"]["ok"], true, "{out}");
    assert_eq!(out["ceiling"]["value"]["ok"], false, "{out}");
    assert!(out["ceiling"]["value"]["message"].as_str().unwrap().contains("doesn't have it"), "{out}");
    let (s, out) = lab.post("/api/plugins/lab/lab/list-plain", json!({})).await;
    assert_eq!((s, &out["ok"]), (200, &json!(true)), "{out}");

    // Shared data requires projects permission. Each plugin can update its own results.
    let (s, out) = lab.post("/api/plugins/peer/peer/set-data", json!({})).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out["note"]["code"], "forbidden", "{out}");
    assert_eq!(out["results"]["ok"], true, "{out}");

    // Undo from a plugin reloads the project and readers see it.
    lab.post("/api/plugins/lab/lab/write", json!({ "text": "one" })).await;
    lab.post("/api/plugins/lab/lab/write", json!({ "text": "two" })).await;
    let v = lab.version();
    let (s, out) = lab.post("/api/plugins/lab/lab/undo-it", json!({})).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out["note"], "one");
    assert_eq!(lab.rt.state.current_project().unwrap().doc.data["note"], "one");
    assert!(lab.version() > v);

    // Blob handles move across the call: the callee sees the caller's bytes, not its own blob.
    let (s, out) = lab.post("/api/plugins/lab/lab/blob-pass", json!({})).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out, json!({ "size": 3, "made": 5, "mine": 3 }));
}

// -------------------------------------------------------------------------------------------------
// #12 Variants

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deleting_a_variant_is_an_undo_step_and_checks_if_match() {
    let lab = lab("variants").await;
    lab.create("A").await;
    let (s, out) = lab.post("/api/lite/variants/create", json!({ "id": "red" })).await;
    assert_eq!(s, 200, "{out}");
    let dir = lab.rt.state.current_project().unwrap().dir.join("variants").join("red");
    fs::write(dir.join("paint.txt"), "red").unwrap();
    let stale = (lab.version() - 1).to_string();
    let (s, _) = lab
        .send("POST", "/api/lite/variants/delete", json!({ "id": "red" }), &[("if-match", stale.as_str())])
        .await;
    assert_eq!(s, 409);
    assert!(dir.is_dir());
    let (s, out) = lab.post("/api/lite/variants/delete", json!({ "id": "red" })).await;
    assert_eq!(s, 200, "{out}");
    assert!(!dir.exists());
    let (s, out) = lab.post("/api/lite/undo", json!({})).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(fs::read_to_string(dir.join("paint.txt")).unwrap(), "red");
    let variants = lab.get("/api/lite/variants").await;
    assert!(variants["variants"].as_array().unwrap().contains(&json!("red")), "{variants}");
}

// -------------------------------------------------------------------------------------------------
// #13, #14 Jobs keep their project and their request

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_queued_job_never_runs_on_another_project_and_keeps_its_request() {
    let lab = lab("jobs").await;
    let b = lab.create("B").await;
    lab.create("A").await;
    let mut events = lab.rt.events.subscribe();
    let client = [("x-polysprite-client", "tab-7")];

    let first = lab.job("lab.write", json!({ "text": "first", "sleep": 1200 }), &client).await;
    let second = lab.job("lab.write", json!({ "text": "second" }), &client).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    // Waits behind the first job, then opens B before the second job starts.
    let (s, out) = lab.post("/api/lite/projects/open", json!({ "path": b })).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(lab.wait_job(&first).await["status"], "succeeded");
    let second = lab.wait_job(&second).await;
    assert_eq!(second["status"], "failed", "{second}");
    assert!(second.to_string().contains("Another project was opened"), "{second}");
    assert_eq!(lab.open_path().as_deref(), Some(b.as_str()));
    assert_eq!(lab.data_file("a.txt"), None, "B was never written");
    assert_eq!(
        fs::read_to_string(lab.root.join("projects/A/data/lab/a.txt")).unwrap(),
        "first"
    );

    // The first job's state event names the request that queued it.
    let mut seen = None;
    while let Ok(ev) = events.try_recv() {
        if ev.kind == "state" && ev.data["path"] == "action:lab.write" {
            seen = Some(ev.data.clone());
            break;
        }
    }
    let seen = seen.expect("no state event for the job");
    assert_eq!(seen["client"], "tab-7", "{seen}");
}

// -------------------------------------------------------------------------------------------------
// #17 Library summaries

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn library_summaries_come_from_the_kind_and_read_the_summarized_project() {
    let lab = lab("library").await;
    let a = lab.create("A").await;
    lab.post("/api/plugins/lab/lab/write", json!({ "text": "alpha" })).await;
    lab.create("B").await;
    lab.post("/api/plugins/lab/lab/write", json!({ "text": "beta" })).await;
    let info = tokio::time::timeout(Duration::from_secs(20), lab.get(&format!("/api/lite/library/info?project={a}")))
        .await
        .expect("a summary never starts another library listing");
    assert_eq!(info["stage"], "note:alpha", "{info}");
    assert_eq!(info["meta"]["path"], a);
    assert_eq!(info["meta"]["write"], false, "a summary can't write");
    assert_eq!(info["meta"]["library"], "forbidden", "a summary can't list the library: {info}");
    let list = lab.get("/api/lite/library/projects").await;
    let stages: Vec<&str> = list["projects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["stage"].as_str().unwrap())
        .collect();
    assert!(stages.contains(&"note:alpha") && stages.contains(&"note:beta"), "{list}");
}

// -------------------------------------------------------------------------------------------------
// #18 The saved LLM key only goes to the saved address

#[derive(Default)]
struct Seen(Mutex<Vec<String>>);

async fn models(State(seen): State<Arc<Seen>>, headers: HeaderMap) -> Json<Value> {
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    seen.0.lock().unwrap().push(auth);
    Json(json!({ "data": [] }))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn testing_another_llm_address_never_sends_the_saved_key() {
    let lab = lab("llmkey").await;
    let saved = Arc::new(Seen::default());
    let other = Arc::new(Seen::default());
    let saved_url = serve(Router::new().route("/v1/models", get(models)).with_state(Arc::clone(&saved))).await;
    let other_url = serve(Router::new().route("/v1/models", get(models)).with_state(Arc::clone(&other))).await;
    use polysprite_studio_kernel::settings::SettingSpec;
    let declare = |name: &str, kind: &str, default: Value, secret| {
        lab.rt.settings.register_spec(SettingSpec {
            key: format!("studio.{name}"), owner: "plugin:studio".into(), kind: kind.into(),
            title: name.into(), description: String::new(), default, choices: vec![],
            min: None, max: None, secret, heuristic: false, applies: String::new(),
        }).unwrap();
    };
    declare("llm", "object", json!({"default": "off", "tasks": {},
        "endpoint": {"endpoint": "", "endpoint_type": "llama_cpp", "models": [], "vision": true,
        "local_llm_evict": "auto"}}), false);
    declare("llm_api_key", "string", json!(""), true);
    declare("llm_api_key_endpoint", "string", json!(""), true);
    let (status, config) = lab.post("/api/lite/settings/llm", json!({
        "endpoint_type": "openai_compatible", "endpoint": saved_url, "api_key": "sk-saved"
    })).await;
    assert_eq!(status, 200, "{config}");
    assert_eq!(config["endpoint"]["has_api_key"], true, "{config}");
    assert!(!config.to_string().contains("sk-saved"));

    lab.post("/api/lite/settings/llm/test", json!({ "endpoint": other_url })).await;
    lab.post("/api/lite/settings/llm/test", json!({})).await;
    assert_eq!(other.0.lock().unwrap().as_slice(), &[String::new()]);
    assert_eq!(saved.0.lock().unwrap().as_slice(), &["Bearer sk-saved".to_string()]);
}

// -------------------------------------------------------------------------------------------------
// #19 The last open project comes back after a restart

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_last_open_project_is_open_again_after_a_restart() {
    let root = temp_workspace("restart");
    write_plugin(&root, "lab", r#"permissions = ["projects", "library"]"#, LAB_JS);
    {
        let rt = start(&root).await;
        let a = rt.state.project_store.create("note", true, Some("A"), "").unwrap();
        rt.state.set_open_project(a.rel_path, a.dir, a.doc).unwrap();
        let b = rt.state.project_store.create("note", true, Some("B"), "").unwrap();
        rt.state.set_open_project(b.rel_path, b.dir, b.doc).unwrap();
        rt.shutdown();
    }
    {
        let rt = start(&root).await;
        assert_eq!(rt.state.current_project().map(|o| o.rel_path).as_deref(), Some("B"));
        rt.state.delete_project("B").unwrap();
        assert_eq!(rt.state.current_project().map(|o| o.rel_path).as_deref(), Some("A"));
        rt.shutdown();
    }
    let rt = start(&root).await;
    assert_eq!(rt.state.current_project().map(|o| o.rel_path).as_deref(), Some("A"));
    assert!(rt.state.project_store.project_folder("B").is_err(), "a deleted project doesn't come back");
    rt.shutdown();
    let _ = fs::remove_dir_all(&root);
}

// -------------------------------------------------------------------------------------------------
// Wiring: call environments, ctx.library summaries, model downloads, data brokers

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hooks_run_with_what_their_caller_may_do() {
    let lab = lab("hooks_env").await;
    lab.create("A").await;
    let (s, out) = lab.post("/api/plugins/lab/lab/hooks-read", json!({})).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out, json!({ "project": false, "mine": false }), "a read-only caller's hooks write nothing");
    let (s, out) = lab.post("/api/plugins/lab/lab/hooks-write", json!({})).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out, json!({ "project": true, "mine": true }), "a change's hooks are part of it");
    assert!(lab.can_undo().await, "the hook's write is in the change's Undo step");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ctx_library_answers_with_the_kinds_summaries() {
    let lab = lab("ctx_library").await;
    let a = lab.create("A").await;
    lab.post("/api/plugins/lab/lab/write", json!({ "text": "alpha" })).await;
    let (s, out) = lab.post("/api/plugins/lab/lab/library-info", json!({ "path": a })).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out["info"]["stage"], "note:alpha", "{out}");
    assert_eq!(out["info"]["meta"]["write"], false, "a summary can't write");
    assert_eq!(out["stages"], json!(["note:alpha"]), "{out}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plugins_reach_no_raw_worker_calls_or_unload() {
    let lab = lab("ctx_gpu").await;
    let (s, out) = lab.post("/api/plugins/lab/lab/ctx-shape", json!({})).await;
    assert_eq!(s, 200, "{out}");
    assert_eq!(out, json!({ "call": "function", "callRaw": "undefined", "unload": "undefined" }));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn model_downloads_need_the_plugin_on_and_the_user() {
    let lab = lab("model_download").await;
    let body = json!({ "owner": "plugin:peer", "id": "tiny" });
    let (s, out) = lab
        .send("POST", "/api/lite/models/download", body.clone(), &[("x-polysprite-actor", "agent")])
        .await;
    assert_eq!(s, 403, "{out}");
    assert!(out.to_string().contains("Only the user can download models for peer"), "{out}");

    lab.rt.plugins.disable("peer").await.unwrap();
    let (s, out) = lab.post("/api/lite/models/download", body).await;
    assert_eq!(s, 403, "{out}");
    assert!(out.to_string().contains("Turn on peer first"), "{out}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_plugin_reload_makes_the_data_brokers_again() {
    let lab = lab("broker_reload").await;
    let make = || polysprite_studio_kernel::storage::Broker::plugin_data(&lab.root.join("data"), "lab");
    let before = lab.rt.state.brokers.get_or_create(make).unwrap();
    assert!(Arc::ptr_eq(&before, &lab.rt.state.brokers.get_or_create(make).unwrap()));
    lab.rt.plugins.load_all().unwrap();
    assert!(!Arc::ptr_eq(&before, &lab.rt.state.brokers.get_or_create(make).unwrap()));
}

// -------------------------------------------------------------------------------------------------
// Nothing a plugin's call starts outlives it

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn host_work_never_outlives_the_call_that_started_it() {
    let lab = lab("outlive").await;
    lab.create("A").await;
    let dir = lab.rt.state.current_project().unwrap().dir;
    // Awaited with Promise.all next to a call that fails, and not awaited at all: either way the
    // slow write is stopped when the change fails, and never writes after it was rolled back.
    for awaited in [true, false] {
        let t = Instant::now();
        let (s, out) = lab.post("/api/plugins/lab/lab/race", json!({ "await": awaited })).await;
        assert_eq!(s, 400, "{out}");
        assert!(t.elapsed() < Duration::from_millis(1400), "the slow write was waited for: {:?}", t.elapsed());
        tokio::time::sleep(Duration::from_millis(2000)).await;
        assert!(!dir.join("data/peer/late.txt").exists(), "a nested call wrote after its change ended");
        assert_eq!(lab.data_file("race.txt"), None, "the change was rolled back");
        assert!(!lab.can_undo().await);
        assert!(!lab.rt.state.undo_guard().as_ref().unwrap().is_transaction_open());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_read_or_global_call_stays_supervised_when_its_client_goes_away() {
    let lab = lab("supervised").await;
    lab.rt.plugins.set_limits(polysprite_studio_kernel::plugins::loader::PluginLimits {
        wait_action: Duration::from_millis(500),
        ..Default::default()
    });
    let short = reqwest::Client::builder().timeout(Duration::from_millis(200)).build().unwrap();
    let gone = short.post(format!("{}/api/plugins/lab/lab/wait-forever", lab.base)).json(&json!({})).send().await;
    assert!(gone.is_err(), "the client gave up");
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let list = lab.rt.plugins.list();
    let problems: Vec<&str> = list
        .iter()
        .find(|p| p.name == "lab")
        .unwrap()
        .problems
        .iter()
        .map(|p| p.reason.as_str())
        .collect();
    assert_eq!(problems, ["it waited more than 0.5 s for something that never came"], "the call ran on to its wait limit");
}
