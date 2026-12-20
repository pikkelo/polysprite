//! Artifact changes follow the named variant and participate in Undo.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use polysprite_studio_kernel::{KernelRuntime, KernelRuntimeConfig};
use serde_json::{json, Value};

fn temp_workspace(tag: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("ps_inv_{tag}_{}_{n}", std::process::id()));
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

async fn spawn_router(app: axum::Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{}", addr), handle)
}

#[tokio::test]
async fn invalidating_a_named_variant_leaves_the_active_one() {
    let root = temp_workspace("named");
    let dir = root.join("plugins").join("layer-kit");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("plugin.toml"),
        r#"
api = "1"
name = "layer-kit"
default = "on"
title = "Layer Kit"
version = "0.1.0"
main = "index.js"
kinds = ["layered"]
permissions = ["projects"]
"#,
    )
    .unwrap();
    fs::write(
        dir.join("index.js"),
        r#"
definePlugin({
  projectKinds: {
    layered: { label: "Layered", plural: "Layered", newLabel: "New Layered", primaryScreens: ["main"],
               defaultScreen: "main", usesVariants: true, variantLabel: "Layer" }
  },
  screens: { main: { label: "Main", layout: "workbench", view: "script", kinds: ["layered"], order: 10, slots: [] } },
  artifacts: {
    shape: {
      label: "Shape", scopedToVariant: true, files: ["layer-kit/shape.bin"], dataKeys: ["shape_version"],
      async validate(ctx, {variant, files}) {
        if (variant !== "alt") return "Use the other layer.";
        if (!files["layer-kit/shape.bin"]) return "Supply the source file.";
        if (new Uint8Array(ctx.blobs.read(files["layer-kit/shape.bin"]))[0] === 0) return "Invalid source.";
        return null;
      },
    },
    paint: { label: "Paint", scopedToVariant: true, dependsOn: ["shape"], files: ["layer-kit/paint.bin", "layer-kit/views/*.png"] }
  },
  actions: {
    "kit.fill": {
      http: "POST /kit/fill", effect: "project", undo: "snapshot", writes: ["shape", "paint"],
      run(ctx, args) {
        const d = ctx.variantData(args.variant);
        d.write("shape.bin", new Uint8Array([1]));
        d.write("paint.bin", new Uint8Array([2]));
        d.write("views/v0.png", new Uint8Array([3]));
        ctx.project.setData({variants: {...ctx.project.data().variants, [args.variant]: {}}});
        return { ok: true };
      }
    },
    "kit.drop": {
      http: "POST /kit/drop", effect: "project", undo: "snapshot", writes: ["shape", "paint"],
      run(ctx, args) {
        return { reports: ctx.artifacts.invalidate(["shape"], { variant: args.variant }) };
      }
    }
  }
});
"#,
    )
    .unwrap();

    for (name, permissions) in [("writer", "[\"projects\"]"), ("guest", "[]")] {
        let dir = root.join("plugins").join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("plugin.toml"),
            format!("api = \"1\"\nname = \"{name}\"\ndefault = \"on\"\ntitle = \"{name}\"\nversion = \"0.1.0\"\nmain = \"plugin.js\"\npermissions = {permissions}\n"),
        )
        .unwrap();
        fs::write(dir.join("plugin.js"), r#"
const write = (ctx, args) => ctx.artifacts.write("shape", {
  files: { [args.file || "layer-kit/shape.bin"]: ctx.blobs.create(new Uint8Array([args.byte ?? 9])) },
  data: { [args.key || "shape_version"]: 1 },
}, { variant: args.variant || "alt" });
definePlugin({ actions: {
  "plugin_name.replace": { http: "POST /replace", effect: "project", undo: "snapshot", writes: ["shape"], run: write },
  "plugin_name.inspect": { http: "POST /inspect", effect: "read", run: write },
  "plugin_name.patch": { http: "POST /patch", effect: "project", undo: "snapshot", writes: ["shape"], run(ctx, args) {
    const variants = ctx.project.data().variants;
    if (args.change) variants.alt = { ...variants.alt, shape_version: 2 };
    ctx.project.setData({variants});
    return { ok: true };
  } },
}});
"#.replace("plugin_name", name)).unwrap();
    }

    let cfg = KernelRuntimeConfig::from_root(root.clone());
    let rt = KernelRuntime::new(cfg, None, tokio::runtime::Handle::current());
    let loaded = rt.plugins.load_all().unwrap();
    assert!(loaded.iter().all(|p| p.loaded), "plugin error: {:?}", loaded);
    let (base, server) = spawn_router(rt.router()).await;
    let client = reqwest::Client::new();

    let created: Value = client
        .post(format!("{base}/api/lite/projects/create"))
        .json(&json!({ "kind": "layered", "title": "Two Layers" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(created["active_variant"], "default");
    let made = client
        .post(format!("{base}/api/lite/variants/create"))
        .json(&json!({ "id": "alt" }))
        .send()
        .await
        .unwrap();
    assert!(made.status().is_success(), "{}", made.text().await.unwrap());

    for vid in ["default", "alt"] {
        let r = client
            .post(format!("{base}/api/plugins/layer-kit/kit/fill"))
            .json(&json!({ "variant": vid }))
            .send()
            .await
            .unwrap();
        assert!(r.status().is_success(), "{}", r.text().await.unwrap());
    }
    // The one project folder: the parent of `variants/alt/layer-kit/shape.bin`.
    let shape = walk(&root)
        .into_iter()
        .find(|p| p.ends_with(std::path::Path::new("variants/alt/layer-kit/shape.bin")))
        .expect("the alt variant's shape file");
    let project_dir = shape.ancestors().nth(4).unwrap().to_path_buf();
    let file = |vid: &str, name: &str| project_dir.join("variants").join(vid).join("layer-kit").join(name);
    assert!(file("alt", "shape.bin").is_file());
    assert!(file("default", "shape.bin").is_file());

    for (plugin, route, body, status, detail) in [
        ("writer", "replace", json!({"file": "layer-kit/paint.bin"}), 400, "isn't a file"),
        ("writer", "replace", json!({"key": "paint"}), 400, "isn't a data key"),
        ("writer", "replace", json!({"byte": 0}), 400, "Invalid source"),
        ("writer", "replace", json!({"variant": "default"}), 400, "Use the other layer"),
        ("writer", "inspect", json!({}), 403, "effect"),
        ("guest", "replace", json!({}), 403, "projects"),
    ] {
        let response = client.post(format!("{base}/api/plugins/{plugin}/{route}"))
            .json(&body).send().await.unwrap();
        assert_eq!(response.status().as_u16(), status, "{plugin}/{route}");
        assert!(response.text().await.unwrap().contains(detail), "{plugin}/{route}: {detail}");
        assert_eq!(fs::read(file("alt", "shape.bin")).unwrap(), [1]);
        assert!(file("alt", "paint.bin").is_file());
    }
    let response = client.post(format!("{base}/api/plugins/writer/replace"))
        .json(&json!({})).send().await.unwrap();
    assert!(response.status().is_success(), "{}", response.text().await.unwrap());
    assert_eq!(fs::read(file("alt", "shape.bin")).unwrap(), [9]);
    assert!(!file("alt", "paint.bin").exists());
    assert!(file("default", "paint.bin").is_file());
    assert_eq!(rt.state.current_project().unwrap().doc.data["variants"]["alt"]["shape_version"], 1);
    let response = client.post(format!("{base}/api/lite/undo")).json(&json!({}))
        .send().await.unwrap();
    assert!(response.status().is_success(), "{}", response.text().await.unwrap());
    assert_eq!(fs::read(file("alt", "shape.bin")).unwrap(), [1]);
    assert!(file("alt", "paint.bin").is_file());
    assert!(rt.state.current_project().unwrap().doc.data["variants"]["alt"]["shape_version"].is_null());

    for change in [false, true] {
        let response = client.post(format!("{base}/api/plugins/writer/patch"))
            .json(&json!({"change": change})).send().await.unwrap();
        assert!(response.status().is_success(), "{}", response.text().await.unwrap());
        assert_eq!(file("alt", "paint.bin").is_file(), !change);
        assert!(file("default", "paint.bin").is_file());
        assert!(file("alt", "shape.bin").is_file());
    }

    let dropped = client
        .post(format!("{base}/api/plugins/layer-kit/kit/drop"))
        .json(&json!({ "variant": "alt" }))
        .send()
        .await
        .unwrap();
    assert!(dropped.status().is_success(), "{}", dropped.text().await.unwrap());

    for name in ["shape.bin", "paint.bin", "views/v0.png"] {
        assert!(!file("alt", name).exists(), "alt {name} should be gone");
        assert!(file("default", name).is_file(), "default {name} must stay");
    }
    assert!(project_dir.join("variants/alt").is_dir());

    server.abort();
    let _ = fs::remove_dir_all(&root);
}

fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walk(&p));
            } else {
                out.push(p);
            }
        }
    }
    out
}
