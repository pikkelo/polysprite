//! Plugin manifest and engine-file fixtures from main.

use polysprite_studio_kernel::plugins::manifest::{
    load_manifest, permission_line, scan_plugin_files, ALLOWED_PERMISSIONS, MAX_ENGINE_FILES,
    MAX_TOTAL_CODE_BYTES,
};
use polysprite_studio_kernel::{plugins::host::CallEnv, registry::Effect};
use polysprite_studio_kernel::{KernelRuntime, KernelRuntimeConfig};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::{atomic::AtomicBool, Arc};

const GOOD: &str = r#"
name = "png-tool"
version = "1.0.0"
api = "1"
main = "plugin.js"
title = "PNG tool"
description = "Makes small PNGs."
author = "Someone"
kinds = ["character"]
permissions = ["exports", "gpu"]
[settings.level]
label = "Level"
default = 3
min = 1
max = 6
[llm.name]
label = "Naming"
"#;

struct Fixture(PathBuf);

impl Fixture {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir()
            .join(format!("f2b-manifest-{}-{tag}", std::process::id()))
            .join("png-tool");
        fs::create_dir_all(&root).unwrap();
        let fixture = Self(root);
        fixture.write("plugin.toml", GOOD.as_bytes());
        fixture.write(
            "plugin.js",
            b"export default definePlugin({\n  projectKinds: {\n    character: { label: \"Character\", plural: \"Characters\", newLabel: \"New Character\",\n      primaryScreens: [\"desk\"], defaultScreen: \"desk\", usesVariants: false },\n  },\n  screens: { desk: { label: \"Desk\", layout: \"workbench\", view: \"script\", kinds: [\"character\"], order: 1, slots: [] } },\n});\n",
        );
        fixture
    }

    fn write(&self, relative: &str, bytes: &[u8]) {
        let path = self.0.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    async fn runtime(&self) -> Arc<KernelRuntime> {
        let root = self.0.parent().unwrap();
        let mut config = KernelRuntimeConfig::from_root(root.join("runtime"));
        config.plugin_dirs = vec![root.to_path_buf()];
        config.dev_watch = false;
        let runtime = KernelRuntime::new(config, None, tokio::runtime::Handle::current());
        runtime.plugins.reload().await.unwrap();
        runtime
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(self.0.parent().unwrap()).unwrap();
    }
}

#[test]
fn test_a_good_manifest() {
    let fixture = Fixture::new("good");
    let manifest = load_manifest(&fixture.0, true).unwrap();
    assert_eq!(
        (
            &*manifest.name,
            &*manifest.version,
            &*manifest.api,
            &*manifest.title,
            &*manifest.author
        ),
        ("png-tool", "1.0.0", "1", "PNG tool", "Someone")
    );
    assert_eq!(manifest.kinds.unwrap(), ["character"]);
    assert_eq!(manifest.main, "plugin.js");
    assert!(!manifest.default_on);
    assert_eq!(manifest.permissions, ["exports", "gpu"]);
    assert_eq!(manifest.settings[0].default, json!(3));
    assert_eq!(
        manifest.llm.keys().map(String::as_str).collect::<Vec<_>>(),
        ["name"]
    );
    assert_eq!(manifest.llm["name"]["label"], "Naming");
    assert_eq!(permission_line("gpu"), "Uses the graphics card");
    assert_eq!(
        permission_line("exports"),
        "Saves files to your exports folder"
    );
}

#[test]
fn test_permission_descriptions() {
    // Public project writes and acting as an agent are owner decisions 9 and 15.
    let permissions = [
        ("library", "Reads your other projects"),
        (
            "projects",
            "Changes your projects (any step's results) and can start new ones",
        ),
        ("gpu", "Uses the graphics card"),
        ("llm", "Uses the language model"),
        ("exports", "Saves files to your exports folder"),
        (
            "agent",
            "Act as the agent: run any agent tool and ask you first, as an agent would",
        ),
    ];
    assert_eq!(
        ALLOWED_PERMISSIONS
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>(),
        permissions.iter().map(|(name, _)| *name).collect()
    );
    for (name, description) in permissions {
        assert_eq!(permission_line(name), description, "{name}");
    }
}

#[tokio::test]
async fn test_a_built_in_js_plugin_can_start_on() {
    let fixture = Fixture::new("on");
    fixture.write(
        "plugin.toml",
        format!("default = \"on\"\n{GOOD}").as_bytes(),
    );
    assert!(load_manifest(&fixture.0, true).unwrap().default_on);
    let runtime = fixture.runtime().await;
    let listed = runtime.plugins.list();
    assert_eq!(
        listed
            .iter()
            .filter(|item| item.enabled)
            .map(|item| item.name.as_str())
            .collect::<Vec<_>>(),
        ["png-tool"]
    );
    let info = runtime.plugins.info("png-tool").unwrap();
    assert!(info.loaded, "{}", info.problem);
    runtime.shutdown();
}

#[test]
fn test_engine_files_read_js_and_json_outside_ui_and_hash_them() {
    let fixture = Fixture::new("scan");
    for (name, data) in [
        ("plugin.js", "import './lib/a.js';\n"),
        ("lib/a.js", "export const a = 1;\n"),
        ("data/x.json", "{}"),
        ("ui/page.js", "page();\n"),
        ("notes.md", "hi"),
        ("lib/sub/b.js", "export const b = 'é';\n"),
        (".git/hooks.js", "nope"),
    ] {
        fixture.write(name, data.as_bytes());
    }
    let manifest = load_manifest(&fixture.0, true).unwrap();
    let initial = scan_plugin_files(&manifest).unwrap().js_files;
    let mut names: Vec<_> = initial.keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        ["data/x.json", "lib/a.js", "lib/sub/b.js", "plugin.js"]
    );
    assert_eq!(initial["lib/sub/b.js"], "export const b = 'é';\n");
    assert_eq!(scan_plugin_files(&manifest).unwrap().js_files, initial);

    // The digest takes the scanned engine files. A page edit changes only its
    // frame revision, so none of these engine inputs may change.
    fixture.write("ui/page.js", b"changed();\n");
    assert_eq!(scan_plugin_files(&manifest).unwrap().js_files, initial);
    fixture.write("lib/a.js", b"export const a = 2;\n");
    let edited = scan_plugin_files(&manifest).unwrap().js_files;
    assert_ne!(edited, initial);
    assert_eq!(edited["lib/a.js"], "export const a = 2;\n");
}

#[tokio::test]
async fn test_engine_digest_reuses_the_engine_only_for_unchanged_sources() {
    let fixture = Fixture::new("digest");
    fixture.write(
        "plugin.toml",
        format!("default = \"on\"\n{GOOD}").as_bytes(),
    );
    fixture.write(
        "plugin.js",
        br#"
import { value } from "./lib/a.js";
let count = 0;
definePlugin({
  projectKinds: {
    character: { label: "Character", plural: "Characters", newLabel: "New Character",
      primaryScreens: ["desk"], defaultScreen: "desk", usesVariants: false },
  },
  screens: { desk: { label: "Desk", layout: "workbench", view: "script", kinds: ["character"], order: 1, slots: [] } },
  actions: {"png_tool.read": {
    effect: "read", run() { return {count: ++count, value}; },
}}});
"#,
    );
    fixture.write("lib/a.js", b"export const value = 1;");
    fixture.write("ui/panel.js", b"// panel");
    let wasm = b"\0asm\x01\0\0\0";
    fixture.write("compute/module.wasm", wasm);
    let runtime = fixture.runtime().await;
    let call = || async {
        let (owner, handler) = {
            let registry = runtime.state.registry.read().unwrap();
            let action = &registry.actions["png_tool.read"];
            (action.owner.clone(), action.handler_fn.clone().unwrap())
        };
        runtime
            .plugins
            .invoke_fn(
                &owner,
                &handler,
                vec![json!({})],
                Vec::new(),
                CallEnv::top(Effect::Read, None),
                0,
                Arc::new(AtomicBool::new(false)),
                None,
            )
            .await
            .unwrap()
            .0
    };
    assert_eq!(call().await, json!({"count": 1, "value": 1}));
    runtime.plugins.reload().await.unwrap();
    assert_eq!(call().await, json!({"count": 2, "value": 1}));
    fixture.write("ui/panel.js", b"// changed panel");
    runtime.plugins.reload().await.unwrap();
    assert_eq!(call().await, json!({"count": 3, "value": 1}));
    fixture.write("lib/a.js", b"export const value = 2;");
    runtime.plugins.reload().await.unwrap();
    assert_eq!(call().await, json!({"count": 1, "value": 2}));
    // Both files are valid empty Wasm modules. Only the custom section differs.
    fixture.write("compute/module.wasm", b"\0asm\x01\0\0\0\0\x02\x01x");
    runtime.plugins.reload().await.unwrap();
    assert_eq!(call().await, json!({"count": 1, "value": 2}));
    runtime.shutdown();
}

#[test]
fn test_engine_files_refusals() {
    let reserved = Fixture::new("reserved");
    reserved.write("__ps/runtime.js", b"");
    let manifest = load_manifest(&reserved.0, true).unwrap();
    assert!(scan_plugin_files(&manifest)
        .unwrap_err()
        .message
        .contains("under __ps/"));

    let utf8 = Fixture::new("utf8");
    utf8.write("bad.js", b"\xff\xfe");
    let manifest = load_manifest(&utf8.0, true).unwrap();
    assert!(scan_plugin_files(&manifest)
        .unwrap_err()
        .message
        .contains("isn't UTF-8"));

    // The native caps are constants. Exercise their real thresholds rather
    // than replacing the two configuration values.
    let bytes = Fixture::new("bytes");
    bytes.write("large.js", &vec![b' '; MAX_TOTAL_CODE_BYTES as usize]);
    let manifest = load_manifest(&bytes.0, true).unwrap();
    assert!(scan_plugin_files(&manifest)
        .unwrap_err()
        .message
        .contains("more than"));

    let files = Fixture::new("files");
    for n in 0..MAX_ENGINE_FILES {
        files.write(&format!("extra-{n}.js"), b"");
    }
    let manifest = load_manifest(&files.0, true).unwrap();
    assert!(scan_plugin_files(&manifest)
        .unwrap_err()
        .message
        .contains(&format!("more than {MAX_ENGINE_FILES}")));
}

#[test]
fn test_a_plugins_folder_holds_only_its_file_types_and_data_doesnt_count() {
    let fixture = Fixture::new("types");
    for name in [
        "art/sheet.png",
        "models/crate.glb",
        "sfx/hit.ogg",
        "ui/page.html",
        "ui/page.wasm",
        "ui/icon.svg",
        "shaders/a.wgsl",
        "page.html",
        "x.dat",
        "LICENSE",
        "src/lib.rs",
    ] {
        fixture.write(name, &vec![b'x'; 400]);
    }
    let manifest = load_manifest(&fixture.0, true).unwrap();
    let scan = scan_plugin_files(&manifest).unwrap();
    assert_eq!(
        scan.js_files.keys().map(String::as_str).collect::<Vec<_>>(),
        ["plugin.js"]
    );
    assert!(scan.wasm_files.is_empty());
    for name in [
        "tool.exe",
        "lib/run.bat",
        "helper.py",
        "ui/run.ps1",
        "lib/native.so",
        "addon.node",
    ] {
        fixture.write(name, b"x");
        assert!(
            scan_plugin_files(&manifest)
                .unwrap_err()
                .message
                .contains("type of file a plugin can't hold"),
            "{name}"
        );
        fs::remove_file(fixture.0.join(name)).unwrap();
    }
}

fn with_manifest_change(change: &str) -> String {
    if change.starts_with('[') {
        return format!("{GOOD}{change}\n");
    }
    let key = change.split_once(' ').unwrap().0;
    let (main, tables) = GOOD.split_once("[settings.level]").unwrap();
    let mut lines: Vec<_> = main
        .lines()
        .filter(|line| {
            !line
                .split_once(" = ")
                .is_some_and(|(field, _)| field == key)
        })
        .collect();
    lines.push(change);
    format!("{}\n[settings.level]{tables}", lines.join("\n"))
}

#[test]
fn test_refusals_in_plain_words() {
    let fixture = Fixture::new("refusals");
    for (change, words) in [
        (r#"provides = ["actions"]"#, "unknown keys: provides"),
        ("[process]\nmodule = \"x\"", "unknown keys: process"),
        (r#"colour = "red""#, "unknown keys: colour"),
        (r#"default = "yes""#, "default is \"on\" or \"off\""),
        (
            r#"main = "../evil.js""#,
            "must be a .js file inside its folder",
        ),
        (
            r#"main = "C:/evil.js""#,
            "must be a .js file inside its folder",
        ),
        (
            r#"main = "plugin.ts""#,
            "must be a .js file inside its folder",
        ),
        (r#"main = "ui/page.js""#, "can't be under ui/"),
        (r#"main = "__ps/boot.js""#, "can't be under __ps/"),
        (r#"main = "missing.js""#, "'missing.js' is missing"),
    ] {
        fixture.write("plugin.toml", with_manifest_change(change).as_bytes());
        let msg = load_manifest(&fixture.0, true).unwrap_err().message;
        assert!(msg.contains(words), "{change}: {msg}");
    }
    let mut current = Vec::new();
    for (change, native) in [
        (
            r#"permissions = ["network"]"#,
            "plugin.toml requests unknown permission 'network'.",
        ),
        (
            r#"permissions = ["gpu", "gpu"]"#,
            "plugin.toml lists permission 'gpu' more than once.",
        ),
    ] {
        fixture.write("plugin.toml", with_manifest_change(change).as_bytes());
        let msg = load_manifest(&fixture.0, true).unwrap_err().message;
        if msg == native {
            current.push(msg);
        } else {
            assert!(msg.contains("permissions is a list"), "{change}: {msg}");
        }
    }
    fixture.write("plugin.toml", with_manifest_change("kinds = []").as_bytes());
    match load_manifest(&fixture.0, true) {
        Ok(manifest) if manifest.kinds == Some(Vec::new()) && current.len() == 2 => {
            panic!("F2B-026: empty kinds were accepted and both permission diagnostics differ")
        }
        Err(error) => assert!(error.message.contains("kinds is a list"), "{error:?}"),
        Ok(manifest) => panic!("unexpectedly accepted kinds {:?}", manifest.kinds),
    }
    assert!(current.is_empty(), "{current:?}");
}

#[test]
fn test_python_caches_left_in_an_old_checkout_dont_stop_a_plugin() {
    let fixture = Fixture::new("old-caches");
    fixture.write("lib/a.js", b"export const a = 1;\n");
    let manifest = load_manifest(&fixture.0, true).unwrap();
    let caches = ["__pycache__", "png_tool/__pycache__", "lib/__pycache__"];
    for cache in caches {
        fixture.write(&format!("{cache}/store.cpython-312.pyc"), b"\x00\x01");
    }
    let loaded = scan_plugin_files(&manifest);
    if let Ok(scan) = &loaded {
        let mut names: Vec<_> = scan.js_files.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, ["lib/a.js", "plugin.js"]);
    }
    for cache in caches {
        fs::remove_dir_all(fixture.0.join(cache)).unwrap();
    }
    fixture.write("png_tool/old.pyc", b"\x00");
    assert!(scan_plugin_files(&manifest)
        .unwrap_err()
        .message
        .contains("can't hold"));
    if let Err(error) = loaded {
        let msg = error.message;
        if msg.contains("can't hold") && msg.contains("store.cpython-312.pyc") {
            panic!("F2B-027: standard Python cache directories are refused: {msg}");
        }
        panic!("unexpected scan refusal: {msg}");
    }
}
