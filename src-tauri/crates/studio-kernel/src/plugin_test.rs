//! `plugin.test`: a dev plugin's `tests/*.js` run in a throwaway runtime, so the tests call the
//! plugin's own actions on a scratch project and touch nothing of the user's.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

use serde_json::{json, Value};

use crate::errors::{KernelError, KernelResult};
use crate::gpu::CancelToken;
use crate::plugins::host::CallEnv;
use crate::plugins::loader::copy_dev_tree;
use crate::plugins::logs::MAX_LINES;
use crate::registry::Effect;
use crate::{KernelRuntime, KernelRuntimeConfig};

static RUNS: AtomicU64 = AtomicU64::new(1);

impl KernelRuntime {
    pub(crate) async fn dev_test(&self, name: &str, file: Option<&str>, kind: Option<&str>) -> KernelResult<Value> {
        let (folder, files) = self.plugins.dev_test_files(name, file)?;
        let root = self.state.paths.data_dir.join("tmp")
            .join(format!("plugin-test-{}-{}", std::process::id(), RUNS.fetch_add(1, Ordering::Relaxed)));
        let result = self.run_dev_tests(&root, &folder, name, &files, kind).await;
        if root.exists() {
            let _ = std::fs::remove_dir_all(&root);
        }
        result
    }

    async fn run_dev_tests(&self, root: &Path, folder: &Path, name: &str, files: &[String], kind: Option<&str>) -> KernelResult<Value> {
        let io = |error: std::io::Error| KernelError::from_io(&error, Some(root), None);
        let dev_dir = root.join("data").join("plugins-dev");
        std::fs::create_dir_all(&dev_dir).map_err(io)?;
        copy_dev_tree(folder, &dev_dir.join(name), name)?;

        let mut config = KernelRuntimeConfig::from_root(root.to_owned());
        config.ui_root = self.frames.ui_root().to_owned();
        config.dev_watch = false;
        let shipped = self.plugins.plugin_dirs();
        config.plugin_dirs = vec![shipped[0].clone(), shipped[1].clone(), dev_dir];
        let scratch = KernelRuntime::new(config, None, tokio::runtime::Handle::current());
        let result = scratch.run_tests(name, files, kind, self.plugins.limits()).await;
        scratch.shutdown();
        result
    }

    async fn run_tests(self: &Arc<Self>, name: &str, files: &[String], kind: Option<&str>, limits: crate::plugins::loader::PluginLimits) -> KernelResult<Value> {
        self.plugins.set_limits(limits);
        self.plugins.set_test_target(name);
        // The scratch state is fresh: a plugin the live studio turned on is on here whatever its manifest default says.
        self.plugins.reload().await?;
        self.plugins.enable(name, true).await?;
        let info = self.plugins.info(name)?;
        if !info.loaded {
            let why = info.error.unwrap_or_else(|| "it stayed off".to_owned());
            return Err(KernelError::bad_request(format!("'{name}' didn't load for its tests: {}. plugin.check shows where.", why.trim_end_matches('.'))));
        }
        let owner = format!("plugin:{name}");
        // The plugin's own kind unless one is asked for; a plugin with neither is tested with no project open.
        let kind = kind.map(str::to_owned).or_else(|| {
            let registry = self.state.registry.read().unwrap();
            registry.kinds.values().find(|kind| kind.owner == owner).map(|kind| kind.id.clone())
        });
        if let Some(kind) = &kind {
            self.create_initialized_project(json!({"kind": kind, "title": "plugin-test"}), None).await?;
        }

        let mut results = Vec::new();
        for (file, test, func) in self.plugins.test_refs(name).into_iter().filter(|(file, ..)| files.contains(file)) {
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
            let env = CallEnv::top(Effect::Global, None);
            let outcome = self.plugins.invoke_fn(&owner, &func, Vec::new(), Vec::new(), env, 0, CancelToken::default(), None).await;
            let mut entry = json!({"file": file, "name": test, "passed": false});
            match outcome {
                Ok((answer, _)) if answer["passed"] == true => entry["passed"] = json!(true),
                Ok((answer, _)) => {
                    entry["error"] = answer["message"].clone();
                    if let Some(at) = answer["stack"].as_str().and_then(stack_line) {
                        entry["at"] = json!(at);
                    }
                }
                Err(error) => entry["error"] = json!(error.message),
            }
            let lines = self.plugins.logs(name, MAX_LINES, Some(started.saturating_sub(1)))?;
            let console: Vec<String> = lines.iter().rev().map(|line| {
                let (level, text) = (line["level"].as_str().unwrap_or("log"), line["message"].as_str().unwrap_or(""));
                if level == "log" { text.to_owned() } else { format!("{level}: {text}") }
            }).collect();
            if !console.is_empty() {
                entry["console"] = json!(console);
            }
            results.push(entry);
        }
        let failed = results.iter().filter(|r| r["passed"] != true).count();
        Ok(json!({"ok": failed == 0, "name": name, "project_kind": kind, "passed": results.len() - failed,
            "failed": failed, "tests": results}))
    }
}

/// The first `file.js:line` of a stack that is in the plugin's own files.
fn stack_line(stack: &str) -> Option<String> {
    static LOCATION: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"([A-Za-z0-9_./-]+\.js):(\d+)").unwrap());
    LOCATION.captures_iter(stack).find(|p| !p[1].trim_start_matches("./").starts_with("__ps"))
        .map(|p| format!("{}:{}", p[1].trim_start_matches("./"), &p[2]))
}

