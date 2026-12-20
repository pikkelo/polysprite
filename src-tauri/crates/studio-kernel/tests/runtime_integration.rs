//! End-to-end integration tests for the pure-Rust Studio Kernel runtime:
//! real QuickJS plugins, Axum HTTP, library streaming, MCP, Host-pinned Frame CSP,
//! LLM backends, and ONNX.

use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::future::BoxFuture;
use futures_util::StreamExt;
use image::{ImageFormat, Rgba, RgbaImage};
use polysprite_plugin_engine::{NdBuffer, ALL_DTYPES};
use polysprite_studio_kernel::errors::{KernelError, KernelResult};
use polysprite_studio_kernel::gpu::{
    nd_to_onnx_tensor, onnx_run, CancelToken, GpuTransport, ProgressFn, RawWorkerResponse,
};
use polysprite_studio_kernel::{KernelRuntime, KernelRuntimeConfig};
use serde_json::{json, Value};

fn temp_workspace(tag: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("ps_rt_int_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("plugins")).unwrap();
    fs::create_dir_all(dir.join("app").join("ui").join("js").join("frame")).unwrap();
    fs::create_dir_all(dir.join("app").join("ui").join("css")).unwrap();
    fs::create_dir_all(dir.join("app").join("ui").join("vendor")).unwrap();
    fs::create_dir_all(dir.join("data").join("models").join("llm")).unwrap();
    fs::write(dir.join("app/ui/js/ps_ui.js"), "// ps_ui").unwrap();
    fs::write(dir.join("app/ui/js/frame/ps_frame.js"), "// ps_frame").unwrap();
    fs::write(dir.join("app/ui/css/frame.css"), "body { margin: 0; }").unwrap();
    fs::write(dir.join("app/ui/vendor/three.min.js"), "// three").unwrap();
    dir
}

fn make_tiny_png(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
    let img = RgbaImage::from_pixel(w, h, Rgba(rgba));
    let mut cur = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut cur, ImageFormat::Png)
        .unwrap();
    cur.into_inner()
}

async fn spawn_router(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{}", addr), handle)
}

// -------------------------------------------------------------------------------------------------
// 1. Real QuickJS definePlugin + Axum HTTP + Effect Isolation + Library Streaming + MCP + Frames

#[tokio::test]
async fn full_plugin_http_mcp_frames_library_and_effect_integration() {
    let root = temp_workspace("full");
    install_agent_plugins(&root);
    let plug_dir = root.join("plugins").join("tile-lab");
    fs::create_dir_all(plug_dir.join("ui")).unwrap();
    fs::write(plug_dir.join("ui").join("panel.js"), "console.log('panel');").unwrap();
    fs::write(
        plug_dir.join("ui").join("imports.css"),
        "@import url('https://evil.invalid/x.css');",
    )
    .unwrap();

    fs::write(
        plug_dir.join("plugin.toml"),
        r#"
api = "1"
default = "on"
name = "tile-lab"
title = "Tile Lab"
version = "0.1.0"
main = "index.js"
permissions = ["library", "projects"]

[[pages]]
id = "tile-lab.panel"
title = "Tile Panel"
slot = "canvas.panel"
kit = "core"
scripts = ["panel.js"]
"#,
    )
    .unwrap();

    fs::write(
        plug_dir.join("index.js"),
        r#"
definePlugin({
  projectKinds: {
    tilemap: {
      label: "Tilemap",
      plural: "Tilemaps",
      newLabel: "New Tilemap",
      primaryScreens: ["canvas"],
      defaultScreen: "canvas",
      usesVariants: true,
      variantLabel: "Layer",
    }
  },
  screens: {
    canvas: {
      label: "Canvas",
      layout: "workbench",
      view: "script",
      kinds: ["tilemap"],
      order: 10,
      slots: ["canvas.panel"],
    }
  },
  slots: {
    "canvas.panel": {
      screen: "canvas",
      region: "right",
      capabilities: ["panel"],
    }
  },
  actions: {
    "tile.inspect": {
      title: "Inspect Sandbox",
      doc: "Check sandbox globals and read project state.",
      http: "GET /tile/inspect",
      effect: "read",
      run(ctx) {
        return {
          host_hidden: typeof globalThis.__host === "undefined" && typeof globalThis.__hostAsync === "undefined",
          project: ctx.project.info(),
          me: ctx.me.name,
        };
      }
    },
    "tile.read_illegal_write": {
      title: "Illegal Write in Read",
      http: "POST /tile/illegal-write",
      effect: "read",
      run(ctx) {
        ctx.me.data.writeText("note.txt", "should fail");
        return { ok: true };
      }
    },
    "tile.no_perm_exports": {
      title: "Needs Exports Perm",
      http: "GET /tile/no-perm-exports",
      effect: "read",
      run(ctx) {
        return ctx.exports.list();
      }
    },
    "tile.global_ping": {
      title: "Global Ping",
      http: "POST /tile/global-ping",
      effect: "global",
      run(ctx, args) {
        ctx.me.data.writeText("ping.txt", args.msg || "pong");
        return { saved: ctx.me.data.readText("ping.txt") };
      }
    },
    "tile.save_blob": {
      title: "Save Blob & Run Kernels",
      doc: "Create an image blob, run kernels, and persist to projectData & variantData.",
      http: "POST /tile/save-blob",
      effect: "project",
      undo: "snapshot",
      args: {
        type: "object",
        properties: {
          png_b64: { type: "string" },
          tag: { type: "string", default: "base" }
        },
        required: ["png_b64"]
      },
      run(ctx, args) {
        const b = ctx.blobs.create({ $b64: args.png_b64 });
        const sz = ctx.blobs.size(b);
        const info = ctx.kernels.image_info({ image: b });
        const resized = ctx.kernels.image_resize({ image: b, width: 16, height: 16, filter: "nearest" });
        const pal = ctx.kernels.palette_extract({ image: resized.blob, colors: 4 });
        const digest = ctx.kernels.hash_sha256({ data: resized.blob });
        ctx.projectData.writeBlob("tile.png", resized.blob);
        ctx.variantData("default").writeJson("meta.json", { tag: args.tag, sha: digest.sha256 });
        ctx.project.setData({ last_tag: args.tag });
        const dropped = ctx.blobs.drop(b);
        return {
          orig_bytes: sz,
          orig_w: info.width,
          resized_w: resized.width,
          palette_len: pal.colors.length,
          dropped,
          files: ctx.projectData.list(),
        };
      }
    },
    "tile.fail_edit": {
      title: "Failing Project Edit",
      http: "POST /tile/fail-edit",
      effect: "project",
      undo: "snapshot",
      run(ctx) {
        ctx.project.setData({ corrupted: true });
        throw new ActionError("Simulated edit failure", { code: "bad_request", status: 400 });
      }
    },
    "tile.call_chain": {
      title: "Cross-Action Call",
      http: "POST /tile/call-chain",
      effect: "read",
      async run(ctx) {
        const inner = await ctx.call("tile.inspect", {});
        return { via_call: true, inner };
      }
    },
    "tile.recurse": {
      title: "Recursive Call",
      http: "POST /tile/recurse",
      effect: "read",
      async run(ctx) {
        return await ctx.call("tile.recurse", {});
      }
    },
    "tile.user_only": {
      title: "User Only Action",
      http: "POST /tile/user-only",
      effect: "read",
      agent: "user only",
      run() { return { secret: true }; }
    }
  },
  routes: {
    "GET /tile/query-echo": {
      effect: "read",
      run(ctx, req) {
        return { qp: req.queryParams };
      }
    },
    "GET /tile/script-attack": {
      effect: "read",
      run() {
        return { content_type: "application/javascript", filename: "x.js", body: "alert(1)" };
      }
    },
    "GET /tile/html-inline": {
      effect: "read",
      run() {
        return { content_type: "text/html", body: "<h1>nope</h1>" };
      }
    },
    "GET /tile/html-attach": {
      effect: "read",
      run() {
        return { content_type: "text/html", filename: "report.html", body: "<h1>ok</h1>" };
      }
    }
  }
});
"#,
    )
    .unwrap();

    let cfg = KernelRuntimeConfig::from_root(root.clone());
    let rt = KernelRuntime::new(cfg, None, tokio::runtime::Handle::current());
    let loaded = rt.plugins.load_all().unwrap();
    assert_eq!(loaded.len(), 4);
    assert!(loaded.iter().all(|plugin| plugin.loaded), "{loaded:?}");

    let (base, server_handle) = spawn_router(rt.router()).await;
    let client = reqwest::Client::new();

    // 1. Manifest check
    let manifest: Value = client
        .get(format!("{base}/api/lite/ui/manifest"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(manifest["api"], "1.0");
    assert_eq!(manifest["kinds"][0]["id"], "tilemap");
    assert_eq!(manifest["screens"][0]["id"], "canvas");
    let pages = manifest["pages"].as_array().unwrap();
    let tile_panel = pages.iter().find(|page| page["id"] == "tile-lab.panel").unwrap();
    let drawer = pages.iter().find(|page| page["slot"] == "app.drawer").unwrap();
    assert_eq!(drawer["drawer"], json!({"id":"language","title":"Language","icon":"ps-icon-camera","page":"language.language"}));
    let frame_url = tile_panel["url"].as_str().unwrap().to_string();

    // 2. Create project
    let created: Value = client
        .post(format!("{base}/api/lite/projects/create"))
        .json(&json!({ "kind": "tilemap", "title": "Dungeon" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(created["kind"], "tilemap");
    assert_eq!(created["active_variant"], "default");

    let v0 = rt.state.state_version();

    // 3. Effect::Read & Effect::Global NEVER bump state_version!
    assert_eq!(manifest["actions"]["tile.inspect"]["path"], "/api/plugins/tile-lab/tile/inspect");
    let inspect: Value = client
        .get(format!("{base}/api/plugins/tile-lab/tile/inspect"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(inspect["host_hidden"], true);
    assert_eq!(inspect["me"], "tile-lab");
    assert_eq!(rt.state.state_version(), v0);

    let gping: Value = client
        .post(format!("{base}/api/plugins/tile-lab/tile/global-ping"))
        .json(&json!({ "msg": "hello-global" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(gping["saved"], "hello-global");
    assert_eq!(rt.state.state_version(), v0);

    // 4. Read-only write guard & permission enforcement
    let illegal = client
        .post(format!("{base}/api/plugins/tile-lab/tile/illegal-write"))
        .send()
        .await
        .unwrap();
    assert_eq!(illegal.status(), StatusCode::FORBIDDEN);

    let no_perm = client
        .get(format!("{base}/api/plugins/tile-lab/tile/no-perm-exports"))
        .send()
        .await
        .unwrap();
    assert_eq!(no_perm.status(), StatusCode::FORBIDDEN);

    // 5. Effect::Project If-Match stale check + blobs + kernels + variantData + undo!
    let png = make_tiny_png(8, 8, [220, 80, 40, 255]);
    use base64::Engine as _;
    let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png);

    let stale = client
        .post(format!("{base}/api/plugins/tile-lab/tile/save-blob"))
        .json(&json!({ "png_b64": png_b64, "if_version": v0 - 1 }))
        .send()
        .await
        .unwrap();
    assert_eq!(stale.status(), StatusCode::CONFLICT);
    assert_eq!(rt.state.state_version(), v0);

    // Passing exact `if_version` succeeds (and is stripped before strict additionalProperties: false check!)
    let saved: Value = client
        .post(format!("{base}/api/plugins/tile-lab/tile/save-blob"))
        .json(&json!({ "png_b64": png_b64, "tag": "v1", "if_version": v0 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(saved["orig_w"], 8);
    assert_eq!(saved["resized_w"], 16);
    assert_eq!(saved["dropped"], true);
    assert!(rt.state.state_version() > v0);

    // Undo restores previous state, Redo brings back `last_tag: "v1"`
    let u_resp = client.post(format!("{base}/api/lite/undo")).send().await.unwrap();
    assert_eq!(u_resp.status(), StatusCode::OK);
    assert!(rt.state.current_project().unwrap().doc.data.get("last_tag").is_none());

    let r_resp = client.post(format!("{base}/api/lite/redo")).send().await.unwrap();
    assert_eq!(r_resp.status(), StatusCode::OK);
    assert_eq!(rt.state.current_project().unwrap().doc.data["last_tag"], "v1");

    // 6. Atomic edits/apply rollback when second edit fails!
    let batch_fail = client
        .post(format!("{base}/api/lite/edits/apply"))
        .json(&json!({
            "label": "Two-Step",
            "edits": [
                { "action": "tile.save_blob", "plugin": "tile-lab", "args": { "png_b64": png_b64, "tag": "v2" } },
                { "action": "tile.fail_edit", "plugin": "tile-lab", "args": {} }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(batch_fail.status(), StatusCode::BAD_REQUEST);
    // Rolled back completely to "v1" (neither "v2" nor "corrupted" persists)!
    assert_eq!(rt.state.current_project().unwrap().doc.data["last_tag"], "v1");
    assert!(rt.state.current_project().unwrap().doc.data.get("corrupted").is_none());

    // 7. Cross-action ctx.call + recursion depth limit
    let chain: Value = client
        .post(format!("{base}/api/plugins/tile-lab/tile/call-chain"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(chain["via_call"], true);
    assert_eq!(chain["inner"]["me"], "tile-lab");

    let rec = client
        .post(format!("{base}/api/plugins/tile-lab/tile/recurse"))
        .send()
        .await
        .unwrap();
    assert_eq!(rec.status(), StatusCode::BAD_REQUEST);

    // 8. Custom plugin routes: queryParams multi-value + security headers
    let qresp = client
        .get(format!("{base}/api/plugins/tile-lab/tile/query-echo?tag=alpha&tag=beta&mode=fast"))
        .send()
        .await
        .unwrap();
    assert_eq!(qresp.headers().get("x-content-type-options").unwrap(), "nosniff");
    assert_eq!(qresp.headers().get("content-security-policy").unwrap(), "sandbox");
    let qjson: Value = qresp.json().await.unwrap();
    assert_eq!(qjson["qp"]["tag"], json!(["alpha", "beta"]));
    assert_eq!(qjson["qp"]["mode"], json!(["fast"]));

    for route in ["script-attack", "html-inline"] {
        let refused = client.get(format!("{base}/api/plugins/tile-lab/tile/{route}")).send().await.unwrap();
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST, "{route}");
        let refused: Value = refused.json().await.unwrap();
        assert!(refused["detail"].as_str().unwrap().contains("can't answer script"), "{route}: {refused}");
    }
    let attach = client.get(format!("{base}/api/plugins/tile-lab/tile/html-attach")).send().await.unwrap();
    assert_eq!(attach.status(), StatusCode::OK);
    assert!(attach
        .headers()
        .get("content-disposition")
        .unwrap()
        .to_str()
        .unwrap()
        .contains("attachment; filename=\"report.html\""));

    // 9. Library asset streaming: write a >128 KiB file into project data, test ETag + 304 + Range 206 + full chunked body
    let big_bytes: Vec<u8> = (0..150_000usize).map(|i| (i % 251) as u8).collect();
    let proj_dir = rt.state.current_project().unwrap().dir;
    fs::write(proj_dir.join("data").join("tile-lab").join("big.bin"), &big_bytes).unwrap();

    let lib_info: Value = client
        .get(format!("{base}/api/lite/library/info?path=Dungeon"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let asset_id = lib_info["assets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["rel_path"].as_str().unwrap().ends_with("big.bin"))
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let full_resp = client
        .get(format!("{base}/api/lite/library/asset?path=Dungeon&id={asset_id}"))
        .send()
        .await
        .unwrap();
    assert_eq!(full_resp.status(), StatusCode::OK);
    let etag = full_resp.headers().get(header::ETAG).unwrap().to_str().unwrap().to_string();
    assert_eq!(full_resp.headers().get(header::ACCEPT_RANGES).unwrap(), "bytes");
    let got_full = full_resp.bytes().await.unwrap();
    assert_eq!(got_full.as_ref(), big_bytes.as_slice());

    // ETag 304
    let not_mod = client
        .get(format!("{base}/api/lite/library/asset?path=Dungeon&id={asset_id}"))
        .header(header::IF_NONE_MATCH, &etag)
        .send()
        .await
        .unwrap();
    assert_eq!(not_mod.status(), StatusCode::NOT_MODIFIED);

    // Range 206 Partial Content
    let partial = client
        .get(format!("{base}/api/lite/library/asset?path=Dungeon&id={asset_id}"))
        .header(header::RANGE, "bytes=1000-70999")
        .send()
        .await
        .unwrap();
    assert_eq!(partial.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        partial.headers().get(header::CONTENT_RANGE).unwrap(),
        "bytes 1000-70999/150000"
    );
    let got_range = partial.bytes().await.unwrap();
    assert_eq!(got_range.as_ref(), &big_bytes[1000..=70999]);

    // 10. MCP dynamic tools catalogue & execution
    let mcp_cat: Value = client
        .get(format!("{base}/api/lite/tools"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tool_names: Vec<&str> = mcp_cat["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(tool_names.contains(&"find_tools"));
    assert!(!tool_names.contains(&"tile_inspect"));
    assert!(!tool_names.contains(&"tile_user_only"));
    assert!(mcp_cat["instructions"].as_str().unwrap().contains("any plugin"));
    let info: Value = client.get(format!("{base}/api/lite/tools/tile_inspect"))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(info["name"], "tile_inspect");
    assert!(info["description"].as_str().unwrap().starts_with("[Plugin Tile Lab]"));

    let mcp_ok: Value = client
        .post(format!("{base}/api/lite/tools/call"))
        .json(&json!({ "name": "tile_inspect", "arguments": {} }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_ok["me"], "tile-lab");

    let mcp_denied = client
        .post(format!("{base}/api/lite/tools/call"))
        .json(&json!({ "name": "tile.user_only", "arguments": {} }))
        .send()
        .await
        .unwrap();
    assert_eq!(mcp_denied.status(), StatusCode::FORBIDDEN);

    // 11. Host-pinned Frame CSP (also what confines CSS @import)
    let frame_resp = client
        .get(format!("{base}{frame_url}"))
        .send()
        .await
        .unwrap();
    assert_eq!(frame_resp.status(), StatusCode::OK);
    let csp = frame_resp
        .headers()
        .get(header::CONTENT_SECURITY_POLICY)
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let host_only = base.strip_prefix("http://").unwrap();
    let tok = frame_url
        .strip_prefix("/api/lite/ui/f/")
        .unwrap()
        .split('/')
        .next()
        .unwrap();
    assert!(
        csp.contains(&format!("script-src http://{host_only}/api/lite/ui/f/{tok}/ 'wasm-unsafe-eval'")),
        "unexpected CSP: {csp}"
    );

    // A stylesheet with `@import` is served: the frame CSP's style-src (its own token prefix only) is what
    // keeps the import from loading anything from another origin or frame.
    let css = client
        .get(format!("{base}/api/lite/ui/f/{tok}/imports.css"))
        .send()
        .await
        .unwrap();
    assert_eq!(css.status(), StatusCode::OK);
    let css_csp = css.headers().get(header::CONTENT_SECURITY_POLICY).unwrap().to_str().unwrap().to_string();
    // Assets carry the locked-down file policy; the frame document's CSP governs what the page may load
    // (a CSP header on a stylesheet response never applies to the page).
    assert_eq!(css_csp, polysprite_studio_kernel::frames::FILE_CSP, "unexpected CSP: {css_csp}");

    // 12. SSE /api/lite/events receives hello + bye on shutdown
    let sse_resp = client
        .get(format!("{base}/api/lite/events"))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let mut sse_stream = sse_resp.bytes_stream();
    let first_chunk = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        sse_stream.next(),
    )
    .await
    .unwrap()
    .unwrap()
    .unwrap();
    assert!(String::from_utf8_lossy(&first_chunk).contains("event: hello"));

    rt.shutdown();
    let bye_chunk = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        sse_stream.next(),
    )
    .await
    .unwrap()
    .unwrap()
    .unwrap();
    assert!(String::from_utf8_lossy(&bye_chunk).contains("event: bye"));

    server_handle.abort();
    let _ = fs::remove_dir_all(&root);
}

// -------------------------------------------------------------------------------------------------
// 2. LLM Transport (llama_cpp vs openai_compatible + evict)

#[derive(Default)]
struct MockLlmServerState {
    received_paths: Mutex<Vec<String>>,
}

fn install_agent_plugins(root: &std::path::Path) {
    // Read when the test runs: test binaries are shared between checkouts, so a compile-time path
    // can name another checkout, or one that no longer exists.
    let plugins = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../../plugins");
    for source in [plugins.join("shared-agent"), plugins.join("studio"), plugins.join("../tests/fixtures/language")] {
        let name = source.file_name().unwrap();
        let dest = root.join("plugins").join(name);
        for dir in ["", "lib", "ui", "docs"] {
            if !source.join(dir).is_dir() {
                continue;
            }
            fs::create_dir_all(dest.join(dir)).unwrap();
            for file in fs::read_dir(source.join(dir)).unwrap().flatten() {
                if file.path().is_file() {
                    fs::copy(file.path(), dest.join(dir).join(file.file_name())).unwrap();
                }
            }
        }
    }
    let manifest = root.join("plugins/language/plugin.toml");
    let text = fs::read_to_string(&manifest).unwrap();
    fs::write(manifest, text.replace(r#"default = "off""#, r#"default = "on""#)).unwrap();
}

#[tokio::test]
async fn workshop_agent_asks_before_delete_and_remembers_allow() {
    let root = temp_workspace("agent_ask");
    install_agent_plugins(&root);
    let rt = KernelRuntime::new(KernelRuntimeConfig::from_root(root.clone()), None, tokio::runtime::Handle::current());
    rt.plugins.reload().await.unwrap();
    let target = rt.state.project_store.create("sheet", false, Some("Tiles"), "").unwrap();
    let (base, handle) = spawn_router(rt.router()).await;
    let client = reqwest::Client::new();
    let submit = |path: &str| {
        client.post(format!("{base}/api/lite/jobs?wait=0")).header("X-Polysprite-Actor", "agent")
            .json(&json!({"tool": "delete_project", "args": {"project": path}}))
    };
    let read_job = |id: &str| client.get(format!("{base}/api/lite/jobs/{id}?wait=2"));
    let job: Value = submit(&target.rel_path).send().await.unwrap().json().await.unwrap();
    let job: Value = read_job(job["id"].as_str().unwrap()).send().await.unwrap().json().await.unwrap();
    assert_eq!(job["error"]["code"], "no_window", "{job}");
    assert!(target.dir.is_dir());

    let asks = format!("{base}/api/lite/agent/asks");
    let initial: Value = client.get(&asks).send().await.unwrap().json().await.unwrap();
    assert_eq!(initial["asks"], json!([]));
    for allow in [false, true] {
        let job: Value = submit(&target.rel_path).send().await.unwrap().json().await.unwrap();
        let ask = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let waiting: Value = client.get(&asks).send().await.unwrap().json().await.unwrap();
                if waiting["asks"][0]["id"].is_string() {
                    return waiting["asks"][0].clone();
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        }).await.unwrap();
        assert_eq!(ask["text"], "The agent wants to delete Tiles");
        assert!(target.dir.is_dir());
        let answer = json!({"id": ask["id"], "allow": allow, "dont_ask_again": true});
        let refused = client.post(format!("{asks}/answer")).header("X-Polysprite-Actor", "agent")
            .json(&answer).send().await.unwrap();
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);
        let resolved: Value = client.post(format!("{asks}/answer")).json(&answer).send().await.unwrap().json().await.unwrap();
        assert_eq!(resolved["without_asking"], allow);
        let job: Value = read_job(job["id"].as_str().unwrap()).send().await.unwrap().json().await.unwrap();
        if allow {
            assert_eq!(job["status"], "succeeded", "{job}");
            assert!(!target.dir.exists());
        } else {
            assert_eq!(job["error"]["code"], "declined", "{job}");
            assert!(target.dir.is_dir());
        }
    }
    let second = rt.state.project_store.create("sheet", false, Some("More tiles"), "").unwrap();
    let job: Value = submit(&second.rel_path).send().await.unwrap().json().await.unwrap();
    let job: Value = read_job(job["id"].as_str().unwrap()).send().await.unwrap().json().await.unwrap();
    assert_eq!(job["status"], "succeeded", "{job}");
    assert!(!second.dir.exists());
    handle.abort();
}

#[tokio::test]
async fn free_gpu_memory_leaves_llm_servers_loaded() {
    let root = temp_workspace("unload");
    install_agent_plugins(&root);
    let cfg = KernelRuntimeConfig::from_root(root.clone());
    let rt = KernelRuntime::new(cfg, None, tokio::runtime::Handle::current());

    rt.plugins.reload().await.unwrap();
    let mock_state = Arc::new(MockLlmServerState::default());
    let mock_router = Router::new()
        .route(
            "/models/unload",
            post(|State(st): State<Arc<MockLlmServerState>>| async move {
                st.received_paths.lock().unwrap().push("/models/unload".into());
                Json(json!({ "ok": true }))
            }),
        )
        .route(
            "/slots/0",
            post(|State(st): State<Arc<MockLlmServerState>>| async move {
                st.received_paths.lock().unwrap().push("/slots/0".into());
                Json(json!({ "ok": true }))
            }),
        )
        .route(
            "/v1/models",
            get(|_headers: HeaderMap| async { Json(json!({ "data": [{ "id": "mock-7b" }] })) }),
        )
        .with_state(Arc::clone(&mock_state));

    let (mock_url, mock_handle) = spawn_router(mock_router).await;

    // Free GPU memory (`/unload`) frees only the worker's engines: it never
    // asks an external language model server to unload, whatever its type.
    let (base, server_handle) = spawn_router(rt.router()).await;
    let client = reqwest::Client::new();
    for endpoint_type in ["llama_cpp", "openai_compatible"] {
        let cfg: Value = client.post(format!("{base}/api/lite/settings/llm")).json(&json!({
            "default": "e:mock-7b", "endpoint": mock_url, "endpoint_type": endpoint_type
        })).send().await.unwrap().json().await.unwrap();
        assert_eq!(cfg["endpoint"]["endpoint_type"], endpoint_type, "{cfg}");
        let unloaded: Value = client.post(format!("{base}/api/lite/unload")).send().await.unwrap().json().await.unwrap();
        assert_eq!(unloaded["ok"], true);
        assert!(!unloaded["freed"].as_array().unwrap().iter().any(|v| v == "llm"), "{unloaded}");
    }
    assert!(mock_state.received_paths.lock().unwrap().is_empty());
    server_handle.abort();
    mock_handle.abort();
    let _ = fs::remove_dir_all(&root);
}

// -------------------------------------------------------------------------------------------------
// 3. Built-in LLM plus the plugin's repair loop + ONNX all-11-dtype roundtrip via Mock GpuTransport

struct MockGpu {
    models_root: PathBuf,
    llm_attempt: AtomicUsize,
}

impl GpuTransport for MockGpu {
    fn health(&self) -> BoxFuture<'_, KernelResult<Value>> {
        Box::pin(async { Ok(json!({ "ready": true })) })
    }

    fn call_json(
        &self,
        endpoint: &str,
        body: Value,
        _cancel: CancelToken,
        _progress: Option<ProgressFn>,
    ) -> BoxFuture<'_, KernelResult<Value>> {
        let ep = endpoint.to_string();
        Box::pin(async move {
            if ep == "/onnx/run" {
                // Echo all input tensors straight back as outputs to test all 11 dtypes end-to-end.
                return Ok(json!({ "outputs": body["inputs"] }));
            }
            Ok(json!({ "ok": true }))
        })
    }

    fn call_raw(
        &self,
        endpoint: &str,
        _body: Value,
        _cancel: CancelToken,
        _progress: Option<ProgressFn>,
    ) -> BoxFuture<'_, KernelResult<RawWorkerResponse>> {
        let ep = endpoint.to_string();
        let attempt = self.llm_attempt.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if ep == "/llm/generate" {
                // First attempt returns malformed JSON to exercise ask_json repair retry!
                let sse = if attempt == 0 {
                    "event: phase\ndata: {\"type\":\"phase\",\"detail\":\"Writing\",\"fraction\":0.0}\n\nevent: delta\ndata: {\"type\":\"delta\",\"delta\":\"not json\"}\n\nevent: done\ndata: {\"type\":\"done\",\"ok\":true,\"text\":\"not json\",\"thinking\":\"\",\"tool_calls\":[],\"stats\":{\"prompt_tokens\":5,\"reused_tokens\":0,\"generated_tokens\":3},\"finished\":true}\n\n"
                } else {
                    "event: thinking\ndata: {\"type\":\"thinking\",\"delta\":\"checking\"}\n\nevent: delta\ndata: {\"type\":\"delta\",\"delta\":\"{\\\"score\\\": 42}\"}\n\nevent: done\ndata: {\"type\":\"done\",\"ok\":true,\"text\":\"{\\\"score\\\": 42}\",\"thinking\":\"checking\",\"tool_calls\":[],\"stats\":{\"prompt_tokens\":9,\"reused_tokens\":5,\"generated_tokens\":6},\"finished\":true}\n\n"
                };
                return Ok(RawWorkerResponse::from_bytes(
                    200,
                    "text/event-stream",
                    sse.as_bytes().to_vec(),
                ));
            }
            Err(KernelError::not_found("unknown endpoint"))
        })
    }

    fn models_root(&self) -> PathBuf {
        self.models_root.clone()
    }
}

#[tokio::test]
async fn builtin_llm_repair_and_onnx_all_11_dtypes_roundtrip() {
    let root = temp_workspace("gpu_onnx");
    install_agent_plugins(&root);
    let probe = root.join("plugins/probe");
    fs::create_dir_all(&probe).unwrap();
    fs::write(probe.join("plugin.toml"), r#"
name = "probe"
version = "1"
api = "1"
default = "on"
main = "plugin.js"
permissions = ["llm"]
[llm.score]
label = "Score"
"#).unwrap();
    fs::write(probe.join("plugin.js"), r#"
definePlugin({actions: {
  "probe.score": {
    effect: "read",
    run(ctx) {
      const schema = {type: "object", properties: {score: {type: "integer"}}, required: ["score"]};
      return ctx.llm.ask("score", [{role: "user", content: "Give score"}], {schema});
    },
  },
}});
"#).unwrap();
    let models_root = root.join("data").join("models");
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend(0u64.to_le_bytes());
    header.extend(1u64.to_le_bytes());
    header.extend(20u64.to_le_bytes());
    header.extend(b"general.architecture");
    header.extend(8u32.to_le_bytes());
    header.extend(6u64.to_le_bytes());
    header.extend(b"gemma4");
    fs::write(models_root.join("llm").join("small-q4.gguf"), header).unwrap();
    fs::create_dir_all(models_root.join("onnx")).unwrap();
    fs::write(models_root.join("onnx").join("echo.onnx"), b"onnx").unwrap();

    let gpu: Arc<dyn GpuTransport> = Arc::new(MockGpu {
        models_root: models_root.clone(),
        llm_attempt: AtomicUsize::new(0),
    });
    let cfg = KernelRuntimeConfig::from_root(root.clone());
    let rt = KernelRuntime::new(cfg, Some(Arc::clone(&gpu)), tokio::runtime::Handle::current());

    #[cfg(feature = "llm")]
    {
        // The model task is declared by the real plugin. The fixture worker returns one bad reply,
        // then a score that fits its schema.
        rt.plugins.reload().await.unwrap();
        let mut llm = rt.settings.get("llm.config").unwrap();
        llm["tasks"]["probe.score"] = json!("b:small-q4.gguf");
        rt.settings.update(serde_json::Map::from_iter([("llm.config".into(), llm)])).unwrap();
        let reply = rt.execute_tool("probe.score", json!({}), None, Arc::new(AtomicBool::new(false))).await.unwrap();
        assert_eq!(reply["data"]["score"], 42);
        assert_eq!(reply["tries"], 2);
        assert_eq!(reply["source"], "builtin");
    }

    // 2. ONNX all-11-dtype roundtrip + path escape refusal
    let mut inputs = HashMap::new();
    for (idx, &dtype) in ALL_DTYPES.iter().enumerate() {
        let raw: Vec<u8> = (0..(4 * dtype.item_size()))
            .map(|i| ((i + idx) as u8).wrapping_mul(13))
            .collect();
        let buf = NdBuffer::new(dtype, vec![2, 2], raw).unwrap();
        assert_eq!(nd_to_onnx_tensor(&buf)["dtype"], dtype.as_str());
        inputs.insert(format!("t_{}", dtype.as_str()), buf);
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let outputs = onnx_run(
        gpu.as_ref(),
        "onnx/echo.onnx",
        &inputs,
        None,
        None,
        Arc::clone(&cancel),
        None,
    )
    .await
    .unwrap();
    assert_eq!(outputs, inputs);

    // Path traversal outside models_root MUST fail!
    assert!(
        onnx_run(gpu.as_ref(), "../escape.onnx", &inputs, None, None, cancel, None)
            .await
            .is_err()
    );

    let _ = fs::remove_dir_all(&root);
}

// -------------------------------------------------------------------------------------------------
// 4. Contract Fixes Integration: A1 (?project=), A2 (direct $blob), A5 (ctx.runHooks + blobs),
//    A7 (pages[].kinds & plugins[].kinds), Jobs API (POST /jobs + call_action + /files/),
//    Folders/Unload/SetupInfo, $b64 <-> $buf Binary Bridge, Frame worker-src blob: CSP.

#[tokio::test]
async fn contract_fixes_hooks_library_jobs_kinds_and_binary_wire_integration() {
    let root = temp_workspace("contract_fixes");

    // Plugin A ("alpha-kit"): declares kind "alpha_kind", stage "pipeline.step", pages with kinds,
    // actions exercising library.readAssetBlob, ctx.runHooks with $blob transfer, and binary flip.
    let alpha_dir = root.join("plugins").join("alpha-kit");
    fs::create_dir_all(alpha_dir.join("ui")).unwrap();
    fs::write(alpha_dir.join("ui").join("p.js"), "// p").unwrap();
    fs::write(
        alpha_dir.join("plugin.toml"),
        r#"
api = "1"
default = "on"
name = "alpha-kit"
title = "Alpha Kit"
version = "0.1.0"
main = "index.js"
kinds = ["alpha_kind"]
permissions = ["library"]

[[pages]]
id = "alpha.inherited"
title = "Inherited Kind Page"
slot = "stage.side"
kit = "core"
scripts = ["p.js"]

[[pages]]
id = "alpha.override"
title = "Override Kind Page"
slot = "stage.side"
kinds = ["beta_kind"]
kit = "core"
scripts = ["p.js"]
"#,
    )
    .unwrap();
    fs::write(
        alpha_dir.join("index.js"),
        r#"
definePlugin({
  projectKinds: {
    alpha_kind: {
      label: "Alpha",
      plural: "Alphas",
      newLabel: "New Alpha",
      primaryScreens: ["stage"],
      defaultScreen: "stage",
      usesVariants: false,
    },
    beta_kind: {
      label: "Beta",
      plural: "Betas",
      newLabel: "New Beta",
      primaryScreens: ["stage"],
      defaultScreen: "stage",
      usesVariants: false,
    },
  },
  screens: {
    stage: {
      label: "Stage",
      layout: "workbench",
      view: "script",
      order: 10,
      slots: ["stage.side"],
    },
  },
  slots: {
    "stage.side": { screen: "stage", region: "sidebar", capabilities: [] },
  },
  stages: {
    "pipeline.step": { doc: "Cross-plugin transform hook stage." },
    "pipeline.loop": { doc: "Recursion guard test stage." },
  },
  pages: [
    {
      id: "alpha.js_page",
      title: "JS Page",
      slot: "stage.side",
      kit: "core",
      scripts: ["p.js"],
    },
  ],
  hooks: [
    {
      stage: "pipeline.loop",
      async run(ctx, payload) {
        return await ctx.runHooks("pipeline.loop", payload);
      },
    },
  ],
  actions: {
    "alpha.read_lib_blob": {
      title: "Read Library Blob",
      http: "POST /read-lib-blob",
      effect: "read",
      args: {
        type: "object",
        properties: {
          project: { type: "string" },
          asset_id: { type: "string" },
        },
        required: ["project", "asset_id"],
      },
      async run(ctx, args) {
        const handle = await ctx.library.readAssetBlob(args.project, args.asset_id);
        const hasDirectBlob = Boolean(handle && typeof handle.$blob === "string" && handle.$blob.length > 0 && !("blob" in handle));
        const size = ctx.blobs.size(handle);
        const bytes = new Uint8Array(ctx.blobs.read(handle));
        let text = "";
        for (let i = 0; i < bytes.length; i++) text += String.fromCharCode(bytes[i]);
        return { has_direct_blob: hasDirectBlob, size, text };
      },
    },
    "alpha.run_hook_chain": {
      title: "Run Hook Chain",
      http: "POST /run-hooks",
      effect: "read",
      async run(ctx) {
        ctx.progress(0.25, "starting");
        const initBlob = ctx.blobs.create("RAW");
        const out = await ctx.runHooks("pipeline.step", {
          order: [],
          blob: initBlob,
        });
        const bytes = new Uint8Array(ctx.blobs.read(out.blob));
        let text = "";
        for (let i = 0; i < bytes.length; i++) text += String.fromCharCode(bytes[i]);
        ctx.progress(0.9, "finishing");
        return { order: out.order, blob_text: text, orig_size: ctx.blobs.size(initBlob) };
      },
    },
    "alpha.run_hook_loop": {
      title: "Run Hook Loop",
      http: "POST /run-hook-loop",
      effect: "read",
      async run(ctx) {
        return await ctx.runHooks("pipeline.loop", {});
      },
    },
    "alpha.flip_bytes": {
      title: "Flip Binary Bytes",
      http: "POST /flip-bytes",
      effect: "read",
      args: {
        type: "object",
        properties: {
          data: { format: "binary" },
        },
        required: ["data"],
      },
      run(_ctx, args) {
        const u = new Uint8Array(args.data);
        const rev = new Uint8Array(u.length);
        for (let i = 0; i < u.length; i++) rev[i] = u[u.length - 1 - i];
        return {
          len: u.length,
          is_ab: args.data instanceof ArrayBuffer,
          back: rev.buffer,
          head: rev.subarray(0, 2),
        };
      },
    },
  },
});
"#,
    )
    .unwrap();

    // Plugin B ("hook-first"): runs BEFORE plugin:hook-second, appends "+FIRST" into a NEW $blob.
    let first_dir = root.join("plugins").join("hook-first");
    fs::create_dir_all(&first_dir).unwrap();
    fs::write(
        first_dir.join("plugin.toml"),
        "api = \"1\"\ndefault = \"on\"\nname = \"hook-first\"\ntitle = \"Hook First\"\nversion = \"0.1.0\"\nmain = \"index.js\"\n",
    )
    .unwrap();
    fs::write(
        first_dir.join("index.js"),
        r#"
definePlugin({
  hooks: [
    {
      stage: "pipeline.step",
      before: ["plugin:hook-second"],
      run(ctx, payload) {
        const bytes = new Uint8Array(ctx.blobs.read(payload.blob));
        let s = "";
        for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
        const nextBlob = ctx.blobs.create(s + "+FIRST");
        return {
          order: [...(payload.order || []), "first"],
          blob: nextBlob,
        };
      },
    },
  ],
});
"#,
    )
    .unwrap();

    // Plugin C ("hook-second"): runs AFTER plugin:hook-first, reads Hook 1's $blob and appends "+SECOND".
    let second_dir = root.join("plugins").join("hook-second");
    fs::create_dir_all(&second_dir).unwrap();
    fs::write(
        second_dir.join("plugin.toml"),
        "api = \"1\"\ndefault = \"on\"\nname = \"hook-second\"\ntitle = \"Hook Second\"\nversion = \"0.1.0\"\nmain = \"index.js\"\n",
    )
    .unwrap();
    fs::write(
        second_dir.join("index.js"),
        r#"
definePlugin({
  hooks: [
    {
      stage: "pipeline.step",
      after: ["plugin:hook-first"],
      run(ctx, payload) {
        const bytes = new Uint8Array(ctx.blobs.read(payload.blob));
        let s = "";
        for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
        const nextBlob = ctx.blobs.create(s + "+SECOND");
        return {
          order: [...(payload.order || []), "second"],
          blob: nextBlob,
        };
      },
    },
  ],
});
"#,
    )
    .unwrap();

    let cfg = KernelRuntimeConfig::from_root(root.clone());
    let rt = KernelRuntime::new(cfg, None, tokio::runtime::Handle::current());
    let loaded = rt.plugins.load_all().unwrap();
    assert_eq!(loaded.len(), 3);
    assert!(loaded.iter().all(|p| p.loaded), "load errors: {loaded:?}");

    let (base, server_handle) = spawn_router(rt.router()).await;
    let client = reqwest::Client::new();

    // A7: Manifest pages[].kinds AND GET /api/lite/plugins[].kinds
    let manifest: Value = client
        .get(format!("{base}/api/lite/ui/manifest"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let pages = manifest["pages"].as_array().unwrap();
    let p_inh = pages.iter().find(|p| p["id"] == "alpha.inherited").unwrap();
    let p_ovr = pages.iter().find(|p| p["id"] == "alpha.override").unwrap();
    let p_js = pages.iter().find(|p| p["id"] == "alpha.js_page").unwrap();
    assert_eq!(p_inh["kinds"], json!(["alpha_kind"]));
    assert_eq!(p_ovr["kinds"], json!(["beta_kind"]));
    assert_eq!(p_js["kinds"], json!(["alpha_kind"]));

    // Frame CSP includes worker-src blob: while keeping connect-src 'none' and no unsafe-eval.
    let frame_resp = client
        .get(format!("{base}{}", p_inh["url"].as_str().unwrap()))
        .send()
        .await
        .unwrap();
    let frame_csp = frame_resp
        .headers()
        .get(header::CONTENT_SECURITY_POLICY)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(frame_csp.contains("connect-src 'none'"), "csp={frame_csp}");
    assert!(frame_csp.contains("worker-src blob:"), "csp={frame_csp}");
    assert!(frame_csp.contains("'wasm-unsafe-eval'"), "csp={frame_csp}");
    assert!(!frame_csp.contains("'unsafe-eval'"), "csp={frame_csp}");

    let plugins_resp: Value = client
        .get(format!("{base}/api/lite/plugins"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let alpha_info = plugins_resp["plugins"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "alpha-kit")
        .unwrap();
    assert_eq!(alpha_info["kinds"], json!(["alpha_kind"]));

    // Addendum 2 #5: Empty folder appears in GET /api/lite/projects "folders"
    let mk_folder = client
        .post(format!("{base}/api/lite/folders/create"))
        .json(&json!({ "name": "EmptyGroup", "parent": "" }))
        .send()
        .await
        .unwrap();
    assert_eq!(mk_folder.status(), StatusCode::OK);
    let proj_list: Value = client
        .get(format!("{base}/api/lite/projects"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(proj_list["folders"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f == "EmptyGroup"));

    // Create a project and write a data asset to test A1 (?project=) and A2 (direct $blob)
    let created: Value = client
        .post(format!("{base}/api/lite/projects/create"))
        .json(&json!({ "kind": "alpha_kind", "title": "AssetProj" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(created["path"], "AssetProj");
    let proj_dir = rt.state.current_project().unwrap().dir;
    fs::create_dir_all(proj_dir.join("data").join("alpha-kit")).unwrap();
    fs::write(proj_dir.join("data/alpha-kit/note.txt"), b"HELLO-LIB").unwrap();

    // A1: library/info?project=... and library/asset?project=...&id=...
    let lib_info: Value = client
        .get(format!("{base}/api/lite/library/info?project=AssetProj"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let asset = lib_info["assets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["rel_path"] == "data/alpha-kit/note.txt")
        .unwrap();
    let asset_url = asset["url"].as_str().unwrap();
    assert!(asset_url.contains("?project="), "unexpected asset_url: {asset_url}");
    let asset_resp = client.get(format!("{base}{asset_url}")).send().await.unwrap();
    assert_eq!(asset_resp.status(), StatusCode::OK);
    assert_eq!(asset_resp.bytes().await.unwrap().as_ref(), b"HELLO-LIB");

    // A2: ctx.library.readAssetBlob returns direct {"$blob": id}
    let lib_blob_res: Value = client
        .post(format!("{base}/api/plugins/alpha-kit/read-lib-blob"))
        .json(&json!({
            "project": "AssetProj",
            "asset_id": asset["id"],
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(lib_blob_res["has_direct_blob"], true);
    assert_eq!(lib_blob_res["size"], 9);
    assert_eq!(lib_blob_res["text"], "HELLO-LIB");

    // A5: Cross-plugin ctx.runHooks with topological order + zero-copy $blob transfer
    let hook_res: Value = client
        .post(format!("{base}/api/plugins/alpha-kit/run-hooks"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hook_res["order"], json!(["first", "second"]));
    assert_eq!(hook_res["blob_text"], "RAW+FIRST+SECOND");
    assert_eq!(hook_res["orig_size"], 3);

    // A5: Recursive hook chain hits MAX_CALL_DEPTH guard cleanly.
    let loop_resp = client
        .post(format!("{base}/api/plugins/alpha-kit/run-hook-loop"))
        .send()
        .await
        .unwrap();
    assert_eq!(loop_resp.status(), StatusCode::BAD_REQUEST);

    // #11: $b64 <-> $buf binary wire bridge on HTTP action
    use base64::Engine as _;
    let b64_in = base64::engine::general_purpose::STANDARD.encode([10u8, 20, 30, 40]);
    let flip_res: Value = client
        .post(format!("{base}/api/plugins/alpha-kit/flip-bytes"))
        .json(&json!({ "data": { "$b64": b64_in } }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(flip_res["len"], 4);
    assert_eq!(flip_res["is_ab"], true);
    let back_bytes = base64::engine::general_purpose::STANDARD
        .decode(flip_res["back"]["$b64"].as_str().unwrap())
        .unwrap();
    assert_eq!(back_bytes, vec![40, 30, 20, 10]);
    let head_bytes = base64::engine::general_purpose::STANDARD
        .decode(flip_res["head"]["$b64"].as_str().unwrap())
        .unwrap();
    assert_eq!(head_bytes, vec![40, 30]);

    // Addendum 1 #1: POST /api/lite/jobs (both direct tool and UI call_action) + GET /jobs/{id}?wait=
    let job_submit: Value = client
        .post(format!("{base}/api/lite/jobs"))
        .json(&json!({ "tool": "alpha_run_hook_chain", "args": {} }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let jid = job_submit["job_id"].as_str().unwrap().to_string();
    assert_eq!(job_submit["id"], jid);
    assert_eq!(job_submit["tool"], "alpha_run_hook_chain");
    assert_eq!(job_submit["action"], "alpha.run_hook_chain");
    assert!(job_submit["progress"].is_object());

    let job_done: Value = client
        .get(format!("{base}/api/lite/jobs/{jid}?wait=5"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(job_done["status"], "succeeded");
    assert_eq!(job_done["result"]["blob_text"], "RAW+FIRST+SECOND");
    assert_eq!(job_done["progress"]["fraction"], 1.0);

    // UI call_action wrapper + binary args via POST /api/lite/jobs?wait=5
    let ui_job: Value = client
        .post(format!("{base}/api/lite/jobs?wait=5"))
        .header("X-Polysprite-Actor", "ui")
        .json(&json!({
            "tool": "call_action",
            "args": {
                "name": "alpha.flip_bytes",
                "args": { "data": { "$b64": b64_in } }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ui_job["status"], "succeeded");
    assert_eq!(ui_job["result"]["len"], 4);

    // Job artefact files served under BOTH /jobs/{id}/file/{name} AND /jobs/{id}/files/{name}
    let tiny_png = make_tiny_png(2, 2, [255, 0, 0, 255]);
    rt.jobs.store_job_file(&jid, "preview.png", &tiny_png).unwrap();
    for seg in ["file", "files"] {
        let f_resp = client
            .get(format!("{base}/api/lite/jobs/{jid}/{seg}/preview.png"))
            .send()
            .await
            .unwrap();
        assert_eq!(f_resp.status(), StatusCode::OK);
        assert_eq!(f_resp.headers().get(header::CONTENT_TYPE).unwrap(), "image/png");
        assert_eq!(f_resp.bytes().await.unwrap().as_ref(), tiny_png.as_slice());
    }

    // Addendum 2 #6 & #7: POST /api/lite/unload & GET /api/lite/setup/info models_root
    let unload_res: Value = client
        .post(format!("{base}/api/lite/unload"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(unload_res["ok"], true);

    let setup_res: Value = client
        .get(format!("{base}/api/lite/setup/info"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        setup_res["models_root"].as_str().unwrap(),
        rt.state.paths.models_dir.to_string_lossy()
    );

    // #13: Restarting KernelRuntime restores last open project from last_project.txt,
    // and deleting the active project clears last_project.txt cleanly.
    assert_eq!(
        fs::read_to_string(rt.state.last_project_file()).unwrap().trim(),
        "AssetProj"
    );
    rt.shutdown();
    server_handle.abort();

    let rt_restarted = KernelRuntime::new(
        KernelRuntimeConfig::from_root(root.clone()),
        None,
        tokio::runtime::Handle::current(),
    );
    let restored = rt_restarted
        .state
        .current_project()
        .expect("expected last open project to restore on restart");
    assert_eq!(restored.rel_path, "AssetProj");
    rt_restarted.state.clear_open_project();
    assert!(!rt_restarted.state.last_project_file().exists());
    rt_restarted.shutdown();

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn plugin_lifecycle_zip_and_stoppable_direct_action() {
    use std::io::Write;
    let root = temp_workspace("lifecycle");
    let rt = KernelRuntime::new(
        KernelRuntimeConfig::from_root(root.clone()), None, tokio::runtime::Handle::current()
    );
    rt.plugins.load_all().unwrap();
    let (base, server) = spawn_router(rt.router()).await;
    let client = reqwest::Client::new();
    let plugin_url = format!("{base}/api/lite/plugins");
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts = zip::write::SimpleFileOptions::default();
    zip.start_file("package/plugin.toml", opts).unwrap();
    zip.write_all(br#"
api = "1"
name = "floor-plan"
title = "Floor Plan"
version = "0.1.0"
main = "plugin.js"
[settings.count]
label = "Count"
type = "int"
default = 2
min = 0
max = 6
"#).unwrap();
    zip.start_file("package/plugin.js", opts).unwrap();
    zip.write_all(br#"
definePlugin({
  actions: {
    "plan.wait": {
      title: "Wait",
      http: "POST /plan/wait",
      effect: "global",
      long: true,
      run(ctx) {
        ctx.progress(0.25, "Waiting");
        while (!ctx.cancelled()) {}
        return { stopped: true };
      }
    }
  }
});
"#).unwrap();
    let bytes = zip.finish().unwrap().into_inner();
    let uploaded = client.post(format!("{plugin_url}/upload")).body(bytes.clone()).send().await.unwrap();
    assert_eq!(uploaded.status(), StatusCode::OK);
    let info: Value = uploaded.json().await.unwrap();
    assert_eq!(info["source"], "user");
    assert_eq!(info["state"], "off");
    assert_eq!(info["settings"][0]["value"], 2);
    assert_eq!(client.post(format!("{plugin_url}/upload")).body(bytes).send().await.unwrap().status(), StatusCode::CONFLICT);

    let choice = json!({"name": "floor-plan"});
    let saved = client.post(format!("{plugin_url}/settings"))
        .json(&json!({"name": "floor-plan", "key": "count", "value": 5})).send().await.unwrap();
    assert_eq!(saved.status(), StatusCode::OK);
    assert_eq!(saved.json::<Value>().await.unwrap()["settings"][0]["value"], 5);
    let forbidden = client.post(format!("{plugin_url}/enable"))
        .header("X-Polysprite-Actor", "agent").json(&choice).send().await.unwrap();
    assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);
    let enabled = client.post(format!("{plugin_url}/enable")).json(&choice).send().await.unwrap();
    assert_eq!(enabled.status(), StatusCode::OK);
    assert_eq!(enabled.json::<Value>().await.unwrap()["settings"][0]["value"], 5);

    let action = client.post(format!("{base}/api/plugins/floor-plan/plan/wait")).json(&json!({}));
    let pending = tokio::spawn(action.send());
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if let Some(job) = rt.jobs.list().into_iter().find(|job| job.action == "plan.wait") {
                if job.progress.fraction == 0.25 {
                    break;
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }).await.expect("direct action reported job progress");
    let stop = client.post(format!("{base}/api/lite/jobs/stop")).send().await.unwrap();
    assert_eq!(stop.status(), StatusCode::OK);
    let response = tokio::time::timeout(std::time::Duration::from_secs(5), pending).await
        .expect("Stop completed the direct HTTP request").unwrap().unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.json::<Value>().await.unwrap()["interrupted"], true);

    for (on, state) in [(true, "safe_mode"), (false, "on")] {
        let response = client.post(format!("{plugin_url}/safe-mode")).json(&json!({"on": on})).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["safe_mode"]["on"], on);
        assert_eq!(body["plugins"][0]["state"], state);
    }
    let remove = client.post(format!("{plugin_url}/remove"));
    assert_eq!(remove.try_clone().unwrap().json(&choice).send().await.unwrap().status(), StatusCode::CONFLICT);
    assert_eq!(remove.json(&json!({"name": "floor-plan", "confirm": true})).send().await.unwrap().status(), StatusCode::OK);
    assert!(!root.join("data/plugins/floor-plan").exists());
    server.abort();
    rt.plugins.close_all();
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn platform_plugin_contracts_initialize_projects_and_protect_exports() {
    use std::io::Write;
    use polysprite_studio_kernel::project::read_doc;

    let root = temp_workspace("platform");
    let folder = root.join("plugins/platform-fixture");
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("plugin.toml"), r#"
api = "1"
name = "platform-fixture"
title = "Platform fixture"
version = "0.1.0"
default = "on"
main = "plugin.js"
permissions = ["projects", "exports"]
"#).unwrap();
    fs::write(folder.join("plugin.js"), r#"
definePlugin({
  projectKinds: {
    tilemap: {
      label: "Tilemap", plural: "Tilemaps", newLabel: "New Tilemap",
      primaryScreens: ["canvas"], defaultScreen: "canvas",
      initData(ctx, kind) { return { declaredKind: kind, initializedBy: ctx.me.name }; },
    },
    broken: {
      label: "Broken", plural: "Broken", newLabel: "New Broken",
      primaryScreens: ["canvas"], defaultScreen: "canvas",
      initData(ctx) { ctx.exports.writeNewText("unexpected.txt", "read only"); },
    },
  },
  screens: { canvas: { label: "Canvas", layout: "workbench", view: "script" } },
  actions: {
    "platform.create": {
      title: "Create", http: "POST /new", effect: "global",
      args: { type: "object", properties: { kind: { type: "string" } }, required: ["kind"] },
      async run(ctx, { kind }) { return await ctx.projects.create(kind, { title: "Plugin Tilemap" }); },
    },
    "platform.text": {
      title: "Export text", http: "POST /text", effect: "global",
      run(ctx) { return ctx.exports.writeNewText("competing.txt", "text"); },
    },
    "platform.blob": {
      title: "Export blob", http: "POST /blob", effect: "global",
      args: { type: "object", properties: { archive: { format: "binary" } } },
      run(ctx, { archive }) {
        if (archive) return ctx.exports.writeNewBlob("archive.zip", ctx.blobs.create(archive));
        return ctx.exports.writeNewBlob("competing.txt", ctx.blobs.create(new Uint8Array([98, 108, 111, 98])));
      },
    },
  },
});
"#).unwrap();
    let rt = KernelRuntime::new(
        KernelRuntimeConfig::from_root(root.clone()), None, tokio::runtime::Handle::current(),
    );
    rt.plugins.load_all().unwrap();
    let fixture = rt.plugins.info("platform-fixture").unwrap();
    assert!(fixture.loaded, "{:?}", fixture.error);
    let (base, server) = spawn_router(rt.router()).await;
    let client = reqwest::Client::new();
    let projects = format!("{base}/api/lite/projects/create");
    let plugin = format!("{base}/api/plugins/platform-fixture");
    let nested_create = |kind| client.post(format!("{plugin}/new")).json(&json!({ "kind": kind }));
    for request in [
        client.post(&projects).json(&json!({ "kind": "tilemap", "title": "HTTP Tilemap" })),
        nested_create("tilemap"),
    ] {
        let response = request.send().await.unwrap();
        let status = response.status();
        let body: Value = response.json().await.unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        let open = rt.state.current_project().unwrap();
        let doc = read_doc(&open.dir).unwrap();
        assert_eq!(doc.data["declaredKind"], "tilemap");
        assert_eq!(doc.data["initializedBy"], "platform-fixture");
    }
    let open = rt.state.current_project().unwrap().rel_path;
    for request in [
        client.post(&projects).json(&json!({ "kind": "broken", "title": "Failed Init" })),
        nested_create("broken"),
    ] {
        assert!(request.send().await.unwrap().status().is_client_error());
        assert_eq!(rt.state.current_project().unwrap().rel_path, open);
    }
    assert_eq!(rt.state.project_store.walk().len(), 2);
    let exports = &rt.state.paths.exports_dir;
    assert!(!exports.join("unexpected.txt").exists());
    let text = || client.post(format!("{plugin}/text")).send();
    let blob = || client.post(format!("{plugin}/blob")).send();
    let (text, blob) = tokio::join!(text(), blob());
    let (text, blob) = (text.unwrap(), blob.unwrap());
    let (saved, refused, contents) = if text.status().is_success() {
        (text, blob, "text")
    } else {
        (blob, text, "blob")
    };
    assert_eq!(saved.status(), StatusCode::OK);
    assert_eq!(refused.status(), StatusCode::CONFLICT);
    assert_eq!(refused.json::<Value>().await.unwrap()["code"], "conflict");
    let saved: Value = saved.json().await.unwrap();
    assert_eq!(saved["file"], "competing.txt");
    assert_eq!(saved["bytes"], contents.len());
    assert_eq!(saved["folder"], polysprite_studio_kernel::project::to_posix_string(exports));
    assert_eq!(saved["path"], polysprite_studio_kernel::project::to_posix_string(&exports.join("competing.txt")));
    assert_eq!(fs::read_to_string(exports.join("competing.txt")).unwrap(), contents);

    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    zip.start_file("notes.txt", zip::write::SimpleFileOptions::default()).unwrap();
    zip.write_all(b"notes").unwrap();
    let bytes = zip.finish().unwrap().into_inner();
    let encoded = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, bytes);
    let saved: Value = client.post(format!("{plugin}/blob"))
        .json(&json!({ "archive": { "$b64": encoded } })).send().await.unwrap().json().await.unwrap();
    let archive = exports.join("archive.zip");
    assert_eq!(saved["file"], "archive.zip", "{saved}");
    assert_eq!(saved["bytes"], fs::metadata(&archive).unwrap().len());
    let mut archive = zip::ZipArchive::new(std::fs::File::open(archive).unwrap()).unwrap();
    assert!(archive.by_name("notes.txt").is_ok());
    drop(archive);

    server.abort();
    rt.plugins.close_all();
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn plugin_binary_uploads_keep_the_shared_body_cap() {
    let root = temp_workspace("uploads");
    let folder = root.join("plugins/upload-fixture");
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("plugin.toml"), r#"
api = "1"
name = "upload-fixture"
title = "Upload fixture"
version = "0.1.0"
default = "on"
main = "plugin.js"
"#).unwrap();
    fs::write(folder.join("plugin.js"), r#"
definePlugin({
  routes: {
    "POST /raw": { run(ctx, req) {
      if (req.bodyBytes == null) return { size: 0 };
      return { size: ctx.blobs.size(ctx.blobs.create(req.bodyBytes)) };
    }},
  },
  actions: {
    "upload.measure": {
      title: "Measure upload",
      http: "POST /measure",
      effect: "read",
      args: { type: "object", properties: { image: { format: "binary" } }, required: ["image"] },
      run(_ctx, { image }) { return { size: image.byteLength }; },
    },
  },
});
"#).unwrap();
    let rt = KernelRuntime::new(
        KernelRuntimeConfig::from_root(root.clone()), None, tokio::runtime::Handle::current(),
    );
    rt.plugins.load_all().unwrap();
    let fixture = rt.plugins.info("upload-fixture").unwrap();
    assert!(fixture.loaded, "{:?}", fixture.error);
    // The desktop router applies this limit around both kernel mounts.
    let app = rt.router().layer(axum::extract::DefaultBodyLimit::max(256 * 1024 * 1024));
    let (base, server) = spawn_router(app).await;
    let client = reqwest::Client::new();
    let endpoints = format!("{base}/api/plugins/upload-fixture");
    let raw = || client.post(format!("{endpoints}/raw"));
    let empty: Value = raw().send().await.unwrap().json().await.unwrap();
    assert_eq!(empty["size"], 0, "{empty}");

    for size in [32 * 1024 * 1024, 64 * 1024 * 1024] {
        let response = raw().header("Content-Type", "application/octet-stream")
            .body(vec![0; size]).send().await.unwrap();
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["size"], size, "{body}");
    }
    for size in [32 * 1024 * 1024, 64 * 1024 * 1024] {
        let mut multipart = b"--wire-test\r\nContent-Disposition: form-data; name=\"file\"; filename=\"image.png\"\r\n\r\n".to_vec();
        multipart.resize(multipart.len() + size, 0);
        multipart.extend_from_slice(b"\r\n--wire-test--\r\n");
        let expected = multipart.len();
        let got: Value = raw().header("Content-Type", "multipart/form-data; boundary=wire-test")
            .body(multipart).send().await.unwrap().json().await.unwrap();
        assert_eq!(got["size"], expected);
    }

    let binary_action = |encoded: String| client.post(format!("{endpoints}/measure"))
        .header("X-Polysprite-Actor", "ui")
        .json(&json!({ "image": { "$b64": encoded } }));
    for size in [0, 32 * 1024 * 1024, 64 * 1024 * 1024] {
        let encoded = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, vec![0; size]);
        let got: Value = binary_action(encoded).send().await.unwrap().json().await.unwrap();
        assert_eq!(got["size"], size, "{got}");
    }
    let malformed: Value = binary_action("!!!!".into()).send().await.unwrap().json().await.unwrap();
    assert!(malformed["detail"].to_string().contains("Invalid base64 in $b64 argument"), "{malformed}");
    let oversized = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, vec![0; 64 * 1024 * 1024 + 1]);
    let refused: Value = binary_action(oversized).send().await.unwrap().json().await.unwrap();
    assert!(refused["detail"].to_string().contains("exceed 64 MiB limit"), "{refused}");

    server.abort();
    rt.plugins.close_all();
    let _ = fs::remove_dir_all(root);
}
