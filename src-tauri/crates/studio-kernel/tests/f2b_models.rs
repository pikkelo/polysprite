//! Pinned model download and address validation cases with an offline mirror.

use polysprite_studio_kernel::errors::ErrorCode;
use polysprite_studio_kernel::jobs::JobStatus;
use polysprite_studio_kernel::model_sources::{FileSource, ModelSources};
use polysprite_studio_kernel::models::{
    is_blocked_ip, sha256_bytes, validate_download_url, DownloadOptions, ModelFile, ModelItem,
    ModelRegistry,
};
use polysprite_studio_kernel::{
    errors::KernelError, registry::Effect, KernelRuntime, KernelRuntimeConfig,
};
use serde_json::json;
use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

#[test]
fn test_plugin_models_https_allowlist_and_dns_ip_guard() {
    let bundled: serde_json::Value = serde_json::from_str(include_str!("../../../../app/model_sources.json")).unwrap();
    let hosts: Vec<String> = serde_json::from_value(bundled["allowed_hosts"].clone()).unwrap();
    for url in [
        "https://huggingface.co/org/repo/resolve/abcdef1/config.json",
        "https://cdn-lfs.hf.co/repos/abc/file.onnx",
        "https://cas-bridge.xethub.hf.co/xet/blob",
        "https://github.com/org/repo/releases/download/v1/model.onnx",
        "https://objects.githubusercontent.com/bucket/model.onnx",
    ] {
        assert_eq!(
            validate_download_url(url, &hosts, false).unwrap().as_str(),
            url
        );
    }
    for url in [
        "http://huggingface.co/org/repo/resolve/abcdef1/config.json",
        "file:///model.onnx",
        "https://model.example.invalid/model.onnx",
        "https://not-hf.co/model.onnx",
        "https://user:pass@huggingface.co/org/repo/file.bin",
    ] {
        assert_eq!(
            validate_download_url(url, &hosts, false)
                .unwrap_err()
                .status,
            403,
            "{url}"
        );
    }
    // These are the addresses the production resolver checks after DNS resolution.
    for ip in [
        "127.0.0.1",
        "10.0.0.5",
        "192.168.1.10",
        "169.254.169.254",
        "224.0.0.1",
        "0.0.0.0",
        "::1",
        "::ffff:127.0.0.1",
    ] {
        assert!(is_blocked_ip(ip.parse().unwrap()), "{ip}");
    }
    assert!(!is_blocked_ip("93.184.216.34".parse().unwrap()));
    assert!(!is_blocked_ip("198.18.0.7".parse().unwrap()));
}

struct Mirror(PathBuf);

impl Mirror {
    fn new(case: &str) -> Self {
        let root = std::env::temp_dir().join(format!("f2b-model-{}-{case}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn registry(&self) -> ModelRegistry {
        ModelRegistry::new(self.0.join("models"))
    }

    fn options(&self, only: &[&str]) -> DownloadOptions {
        let root = self.0.join("mirror");
        fs::create_dir_all(&root).unwrap();
        DownloadOptions {
            mirror_dir: Some(root),
            only_files: Some(only.iter().map(|name| (*name).into()).collect()),
            ..DownloadOptions::default()
        }
    }

    fn pin(&self, path: &str, content: &[u8]) -> ModelFile {
        let target = self.0.join("mirror").join(path);
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::write(target, content).unwrap();
        ModelFile {
            rel_path: path.into(),
            from: Some(FileSource {
                name: "fixture".into(),
                path: path.into(),
                bases: vec![format!("https://huggingface.co/fixture/models/resolve/{}", "1".repeat(40))],
            }),
            size_bytes: Some(content.len() as u64),
            sha256: sha256_bytes(content),
            ..ModelFile::default()
        }
    }
}

impl Drop for Mirror {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn model(id: &str, folder: &str, files: Vec<ModelFile>) -> ModelItem {
    ModelItem {
        owner: "core".into(),
        id: id.into(),
        dir: folder.into(),
        label: id.into(),
        license: "MIT".into(),
        files,
        ..ModelItem::default()
    }
}

async fn download(registry: &ModelRegistry, fixture: &Mirror, id: &str, files: &[&str]) -> PathBuf {
    registry
        .download(
            "core",
            id,
            &fixture.options(files),
            Arc::new(AtomicBool::new(false)),
            |_| {},
        )
        .await
        .unwrap()
}

#[test]
fn test_plugin_model_manifest_checks_the_exact_supported_format_matrix() {
    let fixture = Mirror::new("model-types");
    let mut registry = fixture.registry();
    for (index, name) in [
        "model.safetensors",
        "w.GGUF",
        "onnx/model_q4.onnx",
        "onnx/model.onnx_data",
        "model.onnx.data",
        "config.json",
        "merges.txt",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("model{index}");
        registry
            .register(model(&id, &id, vec![fixture.pin(name, b"fixture")]))
            .unwrap();
        assert_eq!(registry.get("core", &id).unwrap().files[0].rel_path, name);
    }
    for name in [
        "pytorch_model.bin",
        "model.ckpt",
        "model.pt",
        "model.pth",
        "state.pkl",
        "weights",
        "model.safetensors.zip",
        "x.npz",
    ] {
        let error = registry
            .register(model(
                "blocked",
                "blocked",
                vec![fixture.pin(name, b"fixture")],
            ))
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::BadRequest, "{name}: {error:?}");
        assert!(error.message.contains(name), "{name}: {error:?}");
        assert!(registry.get("core", "blocked").is_none());
    }
}

#[tokio::test]
async fn test_catalogue_selects_only_pinned_downloads() {
    let fixture = Mirror::new("selection");
    let vae = "vae/qwen_image_vae.safetensors";
    let mut file = fixture.pin(vae, b"pinned VAE");
    file.from.as_mut().unwrap().path = "split_files/vae/qwen_image_vae.safetensors".into();
    let mut registry = fixture.registry();
    registry
        .register(model(
            "anima",
            "anima",
            vec![file, fixture.pin("text.gguf", b"text")],
        ))
        .unwrap();
    let item = registry.get("core", "anima").unwrap();
    let pinned = &item.files[0];
    assert_eq!(pinned.expected_bytes(), Some(10));
    assert_eq!(pinned.sha256, sha256_bytes(b"pinned VAE"));
    assert_eq!(ModelSources::default().urls(pinned.from.as_ref().unwrap())[0].as_str(), format!("https://huggingface.co/fixture/models/resolve/{}/split_files/vae/qwen_image_vae.safetensors", "1".repeat(40)));

    let options = fixture.options(&["unknown"]);
    let err = registry
        .download(
            "core",
            "anima",
            &options,
            Arc::new(AtomicBool::new(false)),
            |_| {},
        )
        .await
        .unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("has no file 'unknown'"));
    let root = download(&registry, &fixture, "anima", &[vae]).await;
    assert_eq!(fs::read(root.join(vae)).unwrap(), b"pinned VAE");
    assert!(!root.join("text.gguf").exists());
}

#[tokio::test]
async fn test_optional_rigging_models_accept_explicit_download_selection() {
    let fixture = Mirror::new("optional-rig");
    let rig_files = ["mesh-encoder.gguf", "tokenrig.gguf", "skin-vae.gguf"];
    let files = rig_files
        .iter()
        .map(|name| fixture.pin(name, name.as_bytes()))
        .collect();
    let mut registry = fixture.registry();
    registry
        .register(model("skintokens", "skintokens", files))
        .unwrap();
    let item = registry.get("core", "skintokens").unwrap();
    assert!(!item.required);
    for (file, name) in item.files.iter().zip(rig_files) {
        let urls = ModelSources::default().urls(file.from.as_ref().unwrap());
        assert!(urls[0].as_str().ends_with(&format!("/resolve/{}/{name}", "1".repeat(40))));
    }
    let root = download(&registry, &fixture, "skintokens", &rig_files[..1]).await;
    assert_eq!(root, fixture.0.join("models/skintokens"));
    assert!(root.join(rig_files[0]).is_file());
    assert!(!root.join(rig_files[1]).exists());
    assert!(!root.join(rig_files[2]).exists());
    download(&registry, &fixture, "skintokens", &rig_files[1..]).await;
    for name in rig_files {
        assert_eq!(fs::read(root.join(name)).unwrap(), name.as_bytes());
    }
    assert_eq!(fs::read_dir(&root).unwrap().count(), rig_files.len());
}

#[tokio::test]
async fn test_cancel_or_short_download_preserves_the_previous_file() {
    let fixture = Mirror::new("preserve-old");
    let first = fixture.pin("companion.gguf", b"companion contents");
    let second = fixture.pin("vocab.txt", b"new intact vocabulary");
    let mut registry = fixture.registry();
    registry
        .register(model("repair", "repair", vec![first, second]))
        .unwrap();
    let root = registry.model_dir("core", "repair").unwrap();
    fs::create_dir_all(&root).unwrap();
    let target = root.join("vocab.txt");
    fs::write(&target, b"old content").unwrap();

    let cancel = Arc::new(AtomicBool::new(false));
    let options = fixture.options(&["companion.gguf", "vocab.txt"]);
    let mut updates = Vec::new();
    let error = registry
        .download(
            "core",
            "repair",
            &options,
            Arc::clone(&cancel),
            |progress| {
                assert_eq!(progress.file, "companion.gguf");
                assert_eq!(progress.file_bytes, b"companion contents".len() as u64);
                assert_eq!(
                    progress.total_bytes,
                    (b"companion contents".len() + b"new intact vocabulary".len()) as u64
                );
                assert!(progress.fraction > 0.0 && progress.fraction < 1.0);
                updates.push(progress.fraction);
                cancel.store(true, Ordering::Relaxed);
            },
        )
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Cancelled);
    assert_eq!(updates.len(), 1);
    assert_eq!(fs::read(&target).unwrap(), b"old content");
    assert!(!root.join("vocab.txt.part").exists());

    fs::write(fixture.0.join("mirror/vocab.txt"), b"truncated").unwrap();
    let error = registry
        .download(
            "core",
            "repair",
            &options,
            Arc::new(AtomicBool::new(false)),
            |_| {},
        )
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Unavailable);
    assert!(error.message.contains("vocab.txt"));
    assert_eq!(fs::read(&target).unwrap(), b"old content");
    assert!(!root.join("vocab.txt.part").exists());
    assert_eq!(
        fs::read(root.join("companion.gguf")).unwrap(),
        b"companion contents"
    );
}

#[tokio::test]
async fn test_models_root_refuses_an_active_download_and_keeps_its_job_through_reload() {
    let fixture = Mirror::new("download-job");
    let mut config = KernelRuntimeConfig::from_root(fixture.0.clone());
    config.dev_watch = false;
    let runtime = KernelRuntime::new(config, None, tokio::runtime::Handle::current());
    let original = runtime.state.models.read().unwrap().models_root.clone();
    let target = fixture.0.join("next-models");
    let (started, entered) = tokio::sync::oneshot::channel();
    let (release, wait) = tokio::sync::oneshot::channel();
    let active = runtime.jobs.start(
        "models.download:core:qwen",
        "core",
        Effect::Global,
        None,
        Box::new(move |ctx| {
            Box::pin(async move {
                ctx.set_progress(0.25, "Downloading");
                started.send(()).unwrap();
                wait.await.unwrap();
                Err(KernelError::cancelled("Download stopped."))
            })
        }),
    );
    entered.await.unwrap();
    let before = runtime.jobs.get(&active.id).unwrap();
    assert_eq!(before.status, JobStatus::Running);
    runtime.plugins.reload().await.unwrap();
    let after = runtime.jobs.get(&active.id).unwrap();
    assert_eq!(after.status, JobStatus::Running);
    assert_eq!(after.progress.stage, "Downloading");
    assert_eq!(after.progress.fraction, 0.25);
    let blocked = runtime
        .plugins
        .relocate_models(|| Ok(target.clone()))
        .unwrap_err();
    assert_eq!(blocked.code, ErrorCode::Busy);
    assert_eq!(blocked.status, 409);
    assert!(
        blocked.message.contains("while a download runs"),
        "{blocked:?}"
    );
    assert_eq!(runtime.state.models.read().unwrap().models_root, original);
    runtime.jobs.cancel(&active.id).unwrap();
    release.send(()).unwrap();
    let done = runtime.jobs.wait(&active.id).await.unwrap();
    assert_eq!(done.status, JobStatus::Cancelled);
    runtime
        .plugins
        .relocate_models(|| Ok(target.clone()))
        .unwrap();
    assert_eq!(runtime.state.models.read().unwrap().models_root, target);
    runtime.shutdown();
    let error = blocked.to_json(None);
    assert_eq!(error["fix"]["tool"], json!("setup_download_cancel"));
}

#[tokio::test]
async fn test_repair_replaces_damaged_core_shape_and_paint_files_and_keeps_alternatives() {
    let fixture = Mirror::new("repair");
    let mut registry = fixture.registry();
    let mut dit = fixture.pin("dit_turbo.onnx", b"original");
    dit.alt = vec!["dit_turbo_int8.onnx".into()];
    for (id, folder, files) in [
        (
            "anima",
            "anima",
            vec![fixture.pin("vae/qwen_image_vae.safetensors", b"good")],
        ),
        (
            "shape",
            "hy3d_onnx",
            vec![dit, fixture.pin("vae_query.onnx", b"good")],
        ),
        (
            "paint",
            "hy3d_paint",
            vec![fixture.pin("vae/config.json", b"good")],
        ),
    ] {
        let name = files.last().unwrap().rel_path.clone();
        registry.register(model(id, folder, files)).unwrap();
        let root = registry.model_dir("core", id).unwrap();
        let damaged = root.join(&name);
        fs::create_dir_all(damaged.parent().unwrap()).unwrap();
        fs::write(&damaged, b"hal").unwrap();
        if id == "shape" {
            fs::write(root.join("dit_turbo_int8.onnx"), b"custom").unwrap();
        }
        let selected: Vec<&str> = if id == "shape" {
            vec!["dit_turbo.onnx", &name]
        } else {
            vec![&name]
        };
        assert!(
            registry
                .status("core", id)
                .unwrap()
                .files
                .last()
                .unwrap()
                .damaged
        );
        assert_eq!(download(&registry, &fixture, id, &selected).await, root);
        assert_eq!(fs::read(damaged).unwrap(), b"good");
        assert!(registry.status("core", id).unwrap().installed);
        if id == "shape" {
            assert_eq!(
                fs::read(root.join("dit_turbo_int8.onnx")).unwrap(),
                b"custom"
            );
            assert!(!root.join("dit_turbo.onnx").exists());
        }
    }
}

#[tokio::test]
async fn test_a_failed_download_names_the_file_that_failed() {
    let fixture = Mirror::new("failed");
    let name = "vae/qwen_image_vae.safetensors";
    let pin = fixture.pin(name, b"pinned");
    let mut registry = fixture.registry();
    registry
        .register(model("anima", "anima", vec![pin]))
        .unwrap();
    let options = fixture.options(&[name]);
    fs::write(options.mirror_dir.as_ref().unwrap().join(name), b"broken").unwrap();
    let mut progress = Vec::new();
    let err = registry
        .download(
            "core",
            "anima",
            &options,
            Arc::new(AtomicBool::new(false)),
            |e| progress.push(e),
        )
        .await
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::Unavailable);
    assert!(
        err.message.contains(name) && err.message.contains("pinned sha256"),
        "{err:?}"
    );
    let target = registry.model_dir("core", "anima").unwrap().join(name);
    assert!(!target.exists());
    assert!(!target.with_extension("safetensors.part").exists());
    assert!(progress.is_empty());
}
