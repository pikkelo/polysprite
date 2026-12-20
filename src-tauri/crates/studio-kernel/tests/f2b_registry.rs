//! Enumerate the registry populated by the plugins shipped with the app.

use polysprite_studio_kernel::{
    blobs::BlobStore,
    errors::ErrorCode,
    plugins::{host::CallEnv, loader::PluginLimits, CallScope},
    project::{write_doc, ProjectDoc},
    registry::{tool_name, Effect},
    KernelRuntime, KernelRuntimeConfig,
};
use serde_json::json;
use std::{
    collections::BTreeSet,
    path::Path,
    sync::{atomic::AtomicBool, Arc},
    time::Duration,
};

struct RuntimeFixture {
    runtime: std::sync::Arc<KernelRuntime>,
    sandbox: std::path::PathBuf,
}

impl RuntimeFixture {
    async fn start(case: &str, extra: Option<&str>) -> Self {
        let sandbox =
            std::env::temp_dir().join(format!("f2b-registry-{}-{case}", std::process::id()));
        let mut settings = KernelRuntimeConfig::from_root(sandbox.clone());
        // Read when the test runs: test binaries are shared between checkouts, so a compile-time path
        // can name another checkout, or one that no longer exists.
        let crate_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let checkout = Path::new(&crate_dir).ancestors().nth(3).unwrap();
        settings.plugin_dirs = vec![checkout.join("plugins")];
        if let Some(source) = extra {
            let user_plugins = sandbox.join("extensions");
            let plugin = user_plugins.join("lod-lab");
            std::fs::create_dir_all(&plugin).unwrap();
            std::fs::write(
                plugin.join("plugin.toml"),
                "name = \"lod-lab\"\nversion = \"1.0.0\"\napi = \"1\"\nmain = \"plugin.js\"\ndefault = \"on\"\n",
            ).unwrap();
            std::fs::write(plugin.join("plugin.js"), source).unwrap();
            settings.plugin_dirs.push(user_plugins);
        }
        settings.dev_watch = false;
        let runtime = KernelRuntime::new(settings, None, tokio::runtime::Handle::current());
        runtime.plugins.reload().await.unwrap();
        Self { runtime, sandbox }
    }
}

impl Drop for RuntimeFixture {
    fn drop(&mut self) {
        self.runtime.shutdown();
        if self.sandbox.exists() {
            std::fs::remove_dir_all(&self.sandbox).unwrap();
        }
    }
}

#[tokio::test]
async fn test_all_registered_actions_have_valid_tool_names() {
    let fixture = RuntimeFixture::start("tools", None).await;
    {
        let registry = fixture.runtime.state.registry.read().unwrap();
        let actions = &registry.actions;
        assert!(
            actions.contains_key("mesh.generate"),
            "built-in mesh action missing"
        );
        assert!(!actions.keys().any(|id| id.starts_with("rust.")));
        assert_eq!(tool_name("mesh.generate"), "mesh_generate");
        for (id, action) in actions {
            let name = action.tool_name();
            assert!(
                (1..=64).contains(&name.len())
                    && name
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'),
                "{id}: {name}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_a_hook_past_its_time_limit_fails_the_call_and_its_plugin_stays_on() {
    let fixture = RuntimeFixture::start(
        "hook-time",
        Some(
            r#"
definePlugin({hooks: [{stage: "outfit.warnings", async run(ctx, payload) {
  if (payload.change === "mesh") await new Promise(() => {});
  return payload;
}}]});
"#,
        ),
    )
    .await;
    let runtime = &fixture.runtime;
    let dir = fixture.sandbox.join("projects/Hook fixture");
    std::fs::create_dir_all(&dir).unwrap();
    let mut doc = ProjectDoc::new("character", "Hook fixture", false, false);
    // Character projects always carry their protected default outfit.
    doc.data.insert("variants".into(), json!({"default": {"name": "Default Outfit"}}));
    write_doc(&dir, &mut doc).unwrap();
    runtime
        .state
        .set_open_project("Hook fixture".into(), dir, doc)
        .unwrap();
    runtime.plugins.set_limits(PluginLimits {
        wait_hook: Duration::from_millis(80),
        stop_grace: Duration::from_millis(60),
        ..PluginLimits::default()
    });
    let env = CallEnv::top(Effect::Read, None);
    let scope = || {
        CallScope::new(
            0,
            "",
            env.clone(),
            0,
            Arc::new(AtomicBool::new(false)),
            None,
            BlobStore::new(),
        )
    };
    let payload = json!({"variant": "default", "change": "mesh", "lost": [], "stale": []});
    let failure = runtime
        .plugins
        .run_hooks_with_scope(
            "outfit.warnings",
            payload.clone(),
            Vec::new(),
            scope(),
            env.clone(),
        )
        .await
        .unwrap_err();
    assert_eq!(failure.code, ErrorCode::TooLong, "{failure:?}");
    let plugin = runtime.plugins.info("lod-lab").unwrap();
    assert!(plugin.enabled && plugin.loaded, "{plugin:?}");
    assert_eq!(plugin.problems.len(), 1);
    assert!(plugin.problems[0].reason.contains("waited"), "{plugin:?}");
    let mut next = payload;
    next["change"] = json!("texture");
    let (answer, _) = runtime
        .plugins
        .run_hooks_with_scope(
            "outfit.warnings",
            next.clone(),
            Vec::new(),
            scope(),
            env.clone(),
        )
        .await
        .unwrap();
    assert_eq!(answer, next);
}

#[tokio::test]
#[should_panic(expected = "T-pose has no dependency path")]
async fn test_artifact_graph_gives_what_goes_stale() {
    let fixture = RuntimeFixture::start("artifacts", None).await;
    let registry = fixture.runtime.state.registry.read().unwrap();
    let affected = |items: BTreeSet<String>| {
        let mut groups = BTreeSet::new();
        for item in items {
            match item.as_str() {
                "base_mesh" | "mesh_edits" | "uv_mesh" => {
                    groups.insert("mesh");
                }
                "paint_views" | "baked_texture" | "textured_mesh" => {
                    groups.insert("texture");
                }
                "rigged_mesh" => {
                    groups.insert("rig");
                }
                _ => {}
            }
        }
        groups
    };
    let expected = BTreeSet::from(["mesh", "rig", "texture"]);
    assert_eq!(
        affected(registry.affected(&registry.actions["mesh.generate"])),
        expected
    );
    let downstream = affected(registry.downstream(&["tpose"]));
    if downstream.is_empty() {
        panic!("T-pose has no dependency path to mesh, texture or rig");
    }
    assert_eq!(downstream, expected);
}

#[tokio::test]
async fn test_a_plugin_step_and_method_slot_in() {
    let fixture = RuntimeFixture::start("extension", Some(r#"
definePlugin({
  artifacts: {lod: {label: "LOD", dependsOn: ["base_mesh"]}},
  actions: {"lod.generate": {effect: "project", undo: "snapshot", writes: ["lod"], run() { return {}; }}},
  steps: {lod: {card: "LOD", produces: ["lod"], needs: ["base_mesh"], after: "rig", before: "export", mainAction: "lod.generate"}},
  methods: [{step: "rig", id: "skintokens", label: "SkinTokens", needs: {gpu: "cuda", vram_gb: 10}, run() { return {}; }}],
});
"#)).await;
    let info = fixture.runtime.plugins.info("lod-lab").unwrap();
    assert!(info.loaded, "{info:?}");
    let registry = fixture.runtime.state.registry.read().unwrap();
    let steps = registry.steps_in_order(Some("character")).unwrap();
    let ids: Vec<_> = steps.iter().map(|step| step.id.as_str()).collect();
    assert_eq!(
        ids,
        ["concept", "tpose", "mesh", "uv", "texture", "rig", "lod", "export"]
    );
    assert_eq!(registry.steps["lod"].after.as_deref(), Some("rig"));
    assert_eq!(registry.steps["lod"].before.as_deref(), Some("export"));
    assert!(registry.downstream(&["base_mesh"]).contains("lod"));
    let builtin = registry.steps["rig"].main_action.as_ref().unwrap();
    assert!(registry.actions.contains_key(builtin));
    for (gpu, vram, expected) in [
        ("cuda", 24, &["skintokens"][..]),
        ("vulkan", 24, &[][..]),
        ("cuda", 8, &[][..]),
    ] {
        let caps = serde_json::json!({"gpu": gpu, "vram_gb": vram});
        let methods = registry.methods_for("rig", caps.as_object().unwrap());
        assert_eq!(
            methods
                .iter()
                .map(|method| method.id.as_str())
                .collect::<Vec<_>>(),
            expected
        );
    }
}
