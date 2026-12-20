//! Plugin discovery, loading, declaration registration, enable/disable, and invocation.
//!
//! **Reload.** `load_all` builds the next set of plugins apart (a staging registry, model registry,
//! pages, settings and language tasks), registering each plugin into it only when all of its
//! declaration registers, then swaps it in under the write locks. Requests during a reload see the
//! old set or the new one, never an empty one; frame tokens of pages that stay keep working
//! (`FrameManager::replace_all`). An engine is kept across reloads when its plugin's files and
//! manifest are unchanged; replaced engines drain their outstanding calls after the swap.
//!
//! **Limits**: a call's JavaScript time (`call_ms`, `long_ms` for an
//! action declared `long`), apart from it its time in sync host functions, the heap
//! (`memory_bytes`), and the call's wall-clock time apart from the async host work it waits on
//! (`wait_*`: a promise nothing settles). Stop (the call's `CancelToken`) interrupts its
//! JavaScript and WebAssembly. Going past a time limit fails the call with `too_long`. Running out of
//! memory, an engine that dies, and a call that doesn't end within `stop_grace` of being asked to
//! stop fail the call with `plugin_failed`; the engine is closed and made again on the next call.
//! No plugin is ever turned off for this: each such problem is kept (the last few, in memory) in
//! its status, and the user decides. A plain JavaScript throw fails only that call.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

use polysprite_plugin_engine::{Buffers, Engine, EngineError};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::blobs::{transfer_back, transfer_forward, BlobStore};
use crate::errors::{ErrorCode, KernelError, KernelResult};
use crate::events::EventBus;
use crate::frames::{validate_rel_asset_path, FrameKit, FrameManager, PageDecl};
use crate::gpu::{CancelToken, ProgressFn};
use crate::jobs::JobManager;
use crate::models::ModelRegistry;
use crate::plugins::host::{
    scrub_paths, ActionDispatchFn, CallEnv, CallScope, HookDispatchFn, HostServices,
    PluginHostImpl, PluginLogSink, MAX_CALL_DEPTH,
};
use polysprite_kernels::plugin_ops::OPERATIONS;
use crate::plugins::manifest::{load_manifest, permission_line, scan_plugin_files, PluginManifest};
use crate::project::{atomic_write_bytes, atomic_write_json, is_link, retry_rename, safe_rel_posix, unique_tmp_path, utc_now_iso};
use crate::registry::{
    ActionDecl, AgentPolicy, Artifact, Effect, Exporter, Gallery, Hook, Method, ProjectKind,
    Registry, RouteDecl, Screen, ScreenCard, ScreenLayout, ScreenView, Slot, Stage, Step,
    UndoPolicy,
};
use crate::settings::SettingSpec;

const RUNTIME_SHIM_JS: &str = include_str!("runtime.js");
const RUNTIME_SHIM_MODULE: &str = "__ps_runtime_shim.js";
const RUNTIME_WRAPPER_ENTRY: &str = "__ps_runtime_entry.js";
/// Imports the plugin's `tests/*.js` before its main file, only in a test run's throwaway runtime.
const TESTS_MODULE: &str = "__ps_tests.js";
/// Replaced in the runtime shim by the JSON list of `ctx.kernels` operations.
const KERNEL_OPS_MARKER: &str = "__PS_KERNEL_OPS__";
const PLUGIN_STATE_FILE: &str = "plugins_state.json";
/// Longest message a plugin's error carries to people and agents.
const MAX_MESSAGE: usize = 2000;
/// How often a waiting call checks Stop and its wait limit.
const POLL: Duration = Duration::from_millis(100);

/// The plugin runtime's limits. `Default` holds the shipped values; tests shorten them.
#[derive(Clone, Debug, PartialEq)]
pub struct PluginLimits {
    /// Heap of one plugin's engine.
    pub memory_bytes: usize,
    /// Native arrays held by one plugin across its active calls.
    pub nd_bytes: usize,
    /// JavaScript time of one call (and, apart, its time in sync host functions).
    pub call_ms: u64,
    /// JavaScript time of an action declared `long: true`.
    pub long_ms: u64,
    /// Wall-clock time of a call apart from the async host work it waits on: actions, routes, methods.
    pub wait_action: Duration,
    /// The same for hooks and exporters.
    pub wait_hook: Duration,
    /// The same for actions declared `long`.
    pub wait_long: Duration,
    /// A call asked to stop (Stop, or a limit) that hasn't ended after this: its engine is closed.
    pub stop_grace: Duration,
}

impl Default for PluginLimits {
    fn default() -> Self {
        Self {
            memory_bytes: 256 * 1024 * 1024,
            nd_bytes: polysprite_plugin_engine::DEFAULT_ND_BYTES,
            call_ms: 20_000,
            long_ms: 300_000,
            wait_action: Duration::from_secs(300),
            wait_hook: Duration::from_secs(60),
            wait_long: Duration::from_secs(600),
            stop_grace: Duration::from_secs(30),
        }
    }
}

/// Public status summary for one discovered plugin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PluginInfo {
    pub name: String,
    pub title: String,
    pub version: String,
    pub description: String,
    pub author: String,
    pub enabled: bool,
    pub state: String,
    pub problem: String,
    pub source_label: String,
    pub folder: PathBuf,
    pub removable: bool,
    /// Code other plugins import (`library = true`); it adds nothing to the app by itself.
    #[serde(default)]
    pub library: bool,
    pub api: String,
    pub adds: Vec<String>,
    #[serde(default)]
    pub shares: Vec<String>,
    pub settings: Vec<Value>,
    pub models: Vec<Value>,
    pub llm_tasks: Vec<Value>,
    pub download_words: String,
    pub snapshot_count: usize,
    pub approval: Option<Value>,
    pub loaded: bool,
    /// Where its folder is. Only where the files live differs by source, never how it runs.
    pub source: PluginSource,
    /// Sources of same-named plugins this one hides (a developer copy hides a shipped or added one).
    #[serde(default)]
    pub hides: Vec<PluginSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<String>>,
    pub permissions: Vec<String>,
    /// Why the plugin isn't loaded: it couldn't start (its manifest or its code).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Its latest problems since the app started (time limits, memory, a dead or stuck engine),
    /// oldest first. None of them turns the plugin off.
    #[serde(default)]
    pub problems: Vec<PluginProblem>,
}

/// Where a plugin's folder is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PluginSource {
    /// `plugins/` next to the app: shipped with Polysprite.
    Bundled,
    /// `data/plugins`: added by the user.
    User,
    /// `data/plugins-dev`, in developer mode only.
    Dev,
}

/// A plugin folder found, and the same-named folders it hides.
#[derive(Clone, Debug)]
struct Found {
    folder: PathBuf,
    source: PluginSource,
    hides: Vec<PluginSource>,
    manifest: Result<PluginManifest, KernelError>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct PluginState {
    on: BTreeSet<String>,
    off: BTreeSet<String>,
    safe_mode: bool,
    ai_editing: bool,
    authoring: BTreeMap<String, AuthoringState>,
    deferred: BTreeMap<String, String>,
}

/// Saved independently of the editable tree. The active copy lets a pending or invalid draft
/// survive a restart without replacing the code that was serving before it.
#[derive(Clone, Default, Deserialize, Serialize)]
struct AuthoringState {
    permissions: Vec<String>,
    approved: Option<String>,
    active: Option<String>,
    active_agent: bool,
}

impl PluginState {
    fn enabled(&self, name: &str, found: &Found) -> bool {
        !self.off.contains(name)
            && (self.on.contains(name)
                || found.manifest.as_ref().is_ok_and(|manifest| manifest.default_on))
    }

    fn choose(&mut self, name: &str, on: bool) {
        let (add, remove) = if on { (&mut self.on, &mut self.off) } else { (&mut self.off, &mut self.on) };
        remove.remove(name);
        add.insert(name.to_owned());
    }
}

/// One problem a plugin's call had.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PluginProblem {
    /// UTC, ISO 8601.
    pub when: String,
    /// In plain words, e.g. "it needed more than 256 MB of memory".
    pub reason: String,
}

/// Problems kept per plugin.
const MAX_PROBLEMS: usize = 5;

pub(crate) struct LoadedPlugin {
    manifest: PluginManifest,
    /// Hash of the manifest and every file the engine and host get: same digest, same engine.
    digest: String,
    pub(crate) agent_authored: bool,
    revision: Option<String>,
    decl: Value,
    ui_dir: PathBuf,
    files: HashMap<String, String>,
    wasm_files: HashMap<String, Vec<u8>>,
    /// The engine and its own host; both made again when the engine dies.
    live: RwLock<Live>,
    /// Set when this plugin is turned off or shut down: never revived then.
    closed: AtomicBool,
    revive: Mutex<()>,
    /// Calls running in it now.
    in_flight: AtomicUsize,
}

/// One engine of a plugin and the host that serves only it.
#[derive(Clone)]
struct Live {
    engine: Arc<Engine>,
    host: Arc<PluginHostImpl>,
}

impl LoadedPlugin {
    fn live(&self) -> Live {
        self.live.read().unwrap().clone()
    }

    fn engine(&self) -> Arc<Engine> {
        self.live().engine
    }

    /// Closes its engine. With calls running it doesn't wait for the engine's thread (one may be
    /// stuck in a host function), so turning a plugin off or reloading answers at once.
    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let engine = self.engine();
        if self.in_flight.load(Ordering::SeqCst) > 0 {
            engine.close_without_waiting();
        } else {
            engine.close();
        }
    }
}

impl std::fmt::Debug for LoadedPlugin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("LoadedPlugin").field(&self.manifest.name).field(&self.digest).finish()
    }
}

/// The end of one call into a plugin, however `call_plugin` ends (its future dropped too): the
/// call's scope ends, its host work is stopped, the engine call is cancelled when it still runs,
/// and the scope goes.
struct CallEnd {
    lp: Arc<LoadedPlugin>,
    live: Live,
    scope: Arc<CallScope>,
    /// The engine call hasn't returned.
    running: bool,
}

impl CallEnd {
    fn new(lp: &Arc<LoadedPlugin>, live: &Live, scope: &Arc<CallScope>) -> Self {
        lp.in_flight.fetch_add(1, Ordering::SeqCst);
        live.host.register_scope(Arc::clone(scope));
        Self { lp: Arc::clone(lp), live: live.clone(), scope: Arc::clone(scope), running: true }
    }

    /// Ends the scope and waits for its host work, which is asked to stop, up to `grace`; work
    /// still running then is aborted. Nothing the call started outlives it.
    async fn settle(&self, grace: Duration) {
        let deadline = Instant::now() + grace;
        for mut task in self.scope.end() {
            let left = deadline.saturating_duration_since(Instant::now());
            if tokio::time::timeout(left, &mut task).await.is_err() {
                task.abort();
            }
        }
    }
}

impl Drop for CallEnd {
    fn drop(&mut self) {
        for task in self.scope.end() {
            task.abort();
        }
        if self.running {
            self.live.engine.cancel(self.scope.call_id);
        }
        self.live.host.remove_scope(self.scope.call_id);
        self.lp.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Everything a reload registers, built apart from the live state and swapped in at once.
#[derive(Clone)]
struct Staging {
    registry: Registry,
    models: ModelRegistry,
    pages: Vec<PageDecl>,
    settings: Vec<SettingSpec>,
}

struct PluginStoreInner {
    discovered: BTreeMap<String, Found>,
    /// Added plugins under a shipped plugin's name: listed, never loaded.
    refused: Vec<(String, PathBuf)>,
    /// The user's own choice: the only plugin state saved.
    state: PluginState,
    loaded: HashMap<String, Arc<LoadedPlugin>>,
    retiring: Vec<Weak<LoadedPlugin>>,
    approvals: HashMap<String, Value>,
    errors: HashMap<String, String>,
}

/// Why a call was asked to stop.
#[derive(Clone, Copy, PartialEq)]
enum StopAsked {
    Cancelled,
    WaitLimit,
}

/// Manages lifecycle, declarations, and execution of all QuickJS-sandboxed plugins.
pub struct PluginManager {
    me: Weak<PluginManager>,
    /// The shipped plugins folder, the user's, then the developer folder.
    plugin_dirs: Vec<PathBuf>,
    dev_mode: bool,
    state_file: PathBuf,
    services: HostServices,
    frames: Arc<FrameManager>,
    jobs: Arc<JobManager>,
    events: Arc<EventBus>,
    next_call_id: AtomicU64,
    inner: RwLock<PluginStoreInner>,
    reload_lock: Mutex<()>,
    lifecycle_lock: tokio::sync::Mutex<()>,
    forced_safe_mode: bool,
    limits: RwLock<PluginLimits>,
    /// Each plugin's latest problems, by name: in memory only.
    problems: Mutex<HashMap<String, Vec<PluginProblem>>>,
    /// The plugin whose `tests/*.js` this runtime exposes: only a test run's throwaway runtime sets it.
    test_target: RwLock<Option<String>>,
}

impl PluginManager {
    pub fn new(
        plugin_dirs: Vec<PathBuf>,
        dev_mode: bool,
        services: HostServices,
        frames: Arc<FrameManager>,
        jobs: Arc<JobManager>,
        events: Arc<EventBus>,
    ) -> Arc<Self> {
        let state_file = services.state.paths.data_dir.join(PLUGIN_STATE_FILE);
        let state = read_plugin_state(&state_file);
        let forced_safe_mode = std::env::args().any(|arg| arg == "--safe-mode")
            || std::env::var("POLYSPRITE_SAFE_MODE").is_ok_and(|raw| {
            !matches!(raw.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "no")
        });
        Arc::new_cyclic(|me| Self {
            me: me.clone(),
            plugin_dirs,
            dev_mode,
            state_file,
            services,
            frames,
            jobs,
            events,
            next_call_id: AtomicU64::new(1),
            inner: RwLock::new(PluginStoreInner {
                discovered: BTreeMap::new(),
                refused: Vec::new(),
                state,
                loaded: HashMap::new(),
                retiring: Vec::new(),
                approvals: HashMap::new(),
                errors: HashMap::new(),
            }),
            reload_lock: Mutex::new(()),
            lifecycle_lock: tokio::sync::Mutex::new(()),
            forced_safe_mode,
            limits: RwLock::new(PluginLimits::default()),
            problems: Mutex::new(HashMap::new()),
            test_target: RwLock::new(None),
        })
    }

    pub fn plugin_dirs(&self) -> &[PathBuf] {
        &self.plugin_dirs
    }

    pub fn relocate_models(&self, save: impl FnOnce() -> KernelResult<PathBuf>) -> KernelResult<()> {
        let _reload = self.reload_lock.lock().unwrap();
        let mut models = self.services.state.models.write().unwrap();
        if self.jobs.list().iter().any(|job| job.action.starts_with("models.download:")
            && matches!(job.status, crate::jobs::JobStatus::Queued | crate::jobs::JobStatus::Running))
        {
            return Err(KernelError::busy("Can't change the models folder while a download runs. Cancel the download first.")
                .with_tool_fix("setup_download_cancel", json!({}), true));
        }
        models.models_root = save()?;
        Ok(())
    }

    pub fn set_action_dispatch(&self, dispatch: ActionDispatchFn) {
        *self.services.action_dispatch.write().unwrap() = Some(dispatch);
    }

    pub fn set_log_sink(&self, sink: PluginLogSink) {
        *self.services.log_sink.write().unwrap() = Some(sink);
    }

    pub(crate) fn log_message(&self, owner: &str, message: &str) {
        let sink = *self.services.log_sink.read().unwrap();
        if let Some(sink) = sink {
            sink(owner, message);
        }
    }

    pub fn set_hook_dispatch(&self, dispatch: HookDispatchFn) {
        *self.services.hook_dispatch.write().unwrap() = Some(dispatch);
    }

    pub fn set_exporter_dispatch(&self, dispatch: HookDispatchFn) {
        *self.services.exporter_dispatch.write().unwrap() = Some(dispatch);
    }

    pub fn limits(&self) -> PluginLimits {
        self.limits.read().unwrap().clone()
    }

    pub(crate) fn model_requirement(&self, owner: &str, id: &str) -> Option<(String, String)> {
        let name = owner.strip_prefix("plugin:")?;
        self.inner.read().unwrap().loaded.get(name)?.manifest.model_requirements.get(id).cloned()
    }

    /// Replace the runtime's limits (tests shorten them). Engines made after this get the new heap
    /// and call time; calls started after this get the new wait limits.
    pub fn set_limits(&self, limits: PluginLimits) {
        *self.limits.write().unwrap() = limits;
    }

    /// `load_all` off the async runtime's worker threads (it reads files, evaluates plugins and
    /// joins closed engines).
    pub async fn reload(&self) -> KernelResult<Vec<PluginInfo>> {
        let me = self.arc()?;
        tokio::task::spawn_blocking(move || me.load_all())
            .await
            .map_err(|e| KernelError::internal(format!("Reloading the plugins failed: {e}")))?
    }

    /// Discover all plugin folders, load the enabled ones into a staging set, and swap it in. Blocks:
    /// call [`reload`](Self::reload) from async code. Always emits `plugins` (the status changed even
    /// when a plugin failed); a declaration that conflicts across plugins turns away the plugin that
    /// causes it (its status says why).
    pub fn load_all(&self) -> KernelResult<Vec<PluginInfo>> {
        let _guard = self.reload_lock.lock().unwrap();
        let (discovered, refused) = discover_plugin_folders(&self.plugin_dirs);
        let (state, live) = {
            let inner = self.inner.read().unwrap();
            (inner.state.clone(), inner.loaded.clone())
        };
        let limits = self.limits();

        // 1. Engines: kept when the plugin is unchanged and alive, else made and loaded anew.
        let mut errors: HashMap<String, String> = HashMap::new();
        let mut approvals = HashMap::new();
        let mut prepared: Vec<Arc<LoadedPlugin>> = Vec::new();
        // Libraries first: the plugins that require one are made with its modules.
        let is_library = |found: &Found| found.manifest.as_ref().is_ok_and(|m| m.library);
        let in_order = discovered.iter().filter(|(_, f)| is_library(f)).chain(discovered.iter().filter(|(_, f)| !is_library(f)));
        for (name, found) in in_order {
            let previous = live.get(name);
            let libs = libraries(&prepared);
            let authoring = state.authoring.get(name).filter(|_| found.source == PluginSource::Dev);
            let candidate = (|| {
                let manifest = found.manifest.as_ref().map_err(Clone::clone)?;
                if found.source == PluginSource::Dev {
                    let enabled = !self.forced_safe_mode && !state.safe_mode && state.enabled(name, found);
                    if !enabled && authoring.is_none() {
                        return Ok(None);
                    }
                    let (revision, path) = cache_dev_revision(&found.folder, name, &found.folder)?;
                    let manifest = load_manifest(&path, false)?;
                    if manifest.name != *name {
                        return Err(KernelError::bad_request("The manifest name must still match the plugin's folder."));
                    }
                    let mut agent_authored = false;
                    if let Some(authoring) = authoring {
                        let permissions = added_permissions(&manifest, authoring);
                        agent_authored = authoring.approved.as_deref() != Some(&revision);
                        if agent_authored {
                            let labels = permissions.iter().map(|permission| permission_line(permission)).collect::<Vec<_>>();
                            approvals.insert(name.clone(), json!({"snapshot": revision, "permissions": permissions, "permission_labels": labels}));
                        }
                        if !permissions.is_empty() {
                            return Ok(None);
                        }
                    }
                    if !enabled || (previous.is_some() || authoring.is_some()) && state.deferred.get(name) == Some(&revision) {
                        return Ok(None);
                    }
                    let candidate = self.prepare_revision(&manifest, previous, &limits, Some(revision), agent_authored, &libs)?;
                    self.validate_dev_actions(&candidate, &libs)?;
                    return Ok(Some(candidate));
                }
                if self.forced_safe_mode || state.safe_mode || !state.enabled(name, found) {
                    return Ok(None);
                }
                self.prepare_plugin(manifest, previous, &limits, &libs).map(Some)
            })();
            match candidate {
                Ok(Some(lp)) => {
                    prepared.push(lp);
                    continue;
                }
                Ok(None) => {}
                Err(err) => {
                    errors.insert(name.clone(), err.message);
                }
            }
            if self.forced_safe_mode || state.safe_mode || state.off.contains(name)
                || (!state.enabled(name, found) && !(found.manifest.is_err() && previous.is_some())) {
                continue;
            }
            if let Some(lp) = previous {
                prepared.push(Arc::clone(lp));
            } else if let Some((authoring, revision)) = authoring.and_then(|a| a.active.as_ref().map(|id| (a, id))) {
                let fallback = dev_cache_root(&found.folder).and_then(|root| {
                    let path = revision_path(&root, revision)?;
                    if dev_revision(&path)? != *revision {
                        return Err(bad_plugin("the active revision no longer matches its saved contents."));
                    }
                    let manifest = load_manifest(&path, false)?;
                    self.prepare_revision(&manifest, None, &limits, Some(revision.clone()), authoring.active_agent, &libs)
                });
                if let Ok(lp) = fallback {
                    prepared.push(lp);
                }
            }
        }

        // 2. Declarations: each plugin registers whole or not at all.
        prepared.sort_by_key(|lp| (lp.revision.is_some(), lp.manifest.name.clone()));
        let (mut staging, mut staged) = self.stage(&prepared, &mut errors);
        // A plugin that failed registration can keep its previous declaration.
        if staged.len() != prepared.len() {
            let registered: HashSet<_> = staged.iter().map(|lp| lp.manifest.name.as_str()).collect();
            let fallback = prepared.iter().map(|lp| {
                if !registered.contains(lp.manifest.name.as_str()) {
                    live.get(&lp.manifest.name).unwrap_or(lp).clone()
                } else {
                    lp.clone()
                }
            }).collect::<Vec<_>>();
            (staging, staged) = self.stage(&fallback, &mut errors);
        }

        // Check plugin dependencies (`requires`) after all enabled plugins have registered,
        // cascading cleanly if a dependency is missing, disabled, or failed to load.
        loop {
            let loaded_names: HashSet<&str> = staged.iter().map(|lp| lp.manifest.name.as_str()).collect();
            let valid: Vec<_> = staged.iter().filter(|lp| {
                let missing = lp.manifest.requires.iter()
                    .find(|req| !loaded_names.contains(req.as_str()));
                if let Some(req) = missing {
                    errors.insert(lp.manifest.name.clone(), format!(
                        "Requires plugin '{req}', which is not enabled."
                    ));
                }
                missing.is_none()
            }).cloned().collect();
            if valid.len() == staged.len() {
                break;
            }
            (staging, staged) = self.stage(&valid, &mut errors);
        }

        // 3. Cross-plugin validation: the plugin whose leaving makes the set valid is turned away.
        if let Err(err) = staging.registry.validate() {
            let mut fixed = false;
            let candidates = staged.clone();
            for culprit in candidates.iter().rev() {
                let rest: Vec<Arc<LoadedPlugin>> = candidates.iter().filter_map(|lp| {
                    if Arc::ptr_eq(lp, culprit) {
                        live.get(&lp.manifest.name).filter(|old| !Arc::ptr_eq(old, lp)).cloned()
                    } else {
                        Some(lp.clone())
                    }
                }).collect();
                let mut probe_errors = HashMap::new();
                let (probe, probe_staged) = self.stage(&rest, &mut probe_errors);
                if probe.registry.validate().is_ok() && probe_staged.len() == rest.len() {
                    errors.insert(culprit.manifest.name.clone(), err.message.clone());
                    staging = probe;
                    staged = probe_staged;
                    fixed = true;
                    break;
                }
            }
            if !fixed {
                // No single plugin explains it: keep serving the current set, say why everywhere.
                let mut inner = self.inner.write().unwrap();
                inner.discovered = discovered;
                inner.refused = refused;
                for lp in &prepared {
                    errors.insert(lp.manifest.name.clone(), err.message.clone());
                }
                inner.errors = errors;
                drop(inner);
                for lp in prepared.iter().filter(|lp| !is_live(lp, &live)) {
                    lp.close();
                }
                self.emit_changed();
                return Err(err);
            }
        }

        // 4. Swap: registry and loaded plugins together, then the rest.
        let loaded: HashMap<String, Arc<LoadedPlugin>> = staged
            .iter()
            .map(|lp| (lp.manifest.name.clone(), Arc::clone(lp)))
            .collect();
        {
            let mut reg = self.services.state.registry.write().unwrap();
            let mut inner = self.inner.write().unwrap();
            let active_updates: Vec<_> = loaded.iter().filter_map(|(name, lp)| {
                let revision = lp.revision.as_ref()?;
                let entry = inner.state.authoring.get(name)?;
                (entry.active.as_ref() != Some(revision) || entry.active_agent != lp.agent_authored)
                    .then(|| (name.clone(), revision.clone(), lp.agent_authored))
            }).collect();
            if !active_updates.is_empty() {
                self.save_state(&mut inner, |state| {
                    for (name, revision, agent) in active_updates {
                        let entry = state.authoring.get_mut(&name).unwrap();
                        entry.active = Some(revision);
                        entry.active_agent = agent;
                    }
                })?;
            }
            *reg = staging.registry;
            inner.discovered = discovered;
            inner.refused = refused;
            inner.loaded = loaded;
            inner.errors = errors;
            inner.approvals = approvals;
            inner.retiring.retain(|lp| lp.strong_count() > 0);
            let retiring: Vec<_> = live.values().filter(|lp| !is_live(lp, &inner.loaded)).map(Arc::downgrade).collect();
            inner.retiring.extend(retiring);
        }
        *self.services.state.models.write().unwrap() = staging.models;
        // Extra data types may have changed: brokers are made again on next use.
        self.services.state.brokers.clear();
        self.frames.replace_all(staging.pages)?;
        self.swap_settings(staging.settings);

        // 5. In-flight calls hold their previous engine. Turning a plugin off still stops all
        // generations, including those already draining.
        let inner = self.inner.read().unwrap();
        for lp in inner.retiring.iter().filter_map(Weak::upgrade) {
            if self.forced_safe_mode || state.safe_mode || state.off.contains(&lp.manifest.name) {
                lp.close();
            }
        }
        let mut kept: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (name, state) in &inner.state.authoring {
            if let Some(revision) = &state.active {
                kept.entry(name.clone()).or_default().insert(revision.clone());
            }
        }
        for lp in inner.loaded.values().cloned().chain(inner.retiring.iter().filter_map(Weak::upgrade)) {
            if let Some(revision) = &lp.revision {
                kept.entry(lp.manifest.name.clone()).or_default().insert(revision.clone());
            }
        }
        drop(inner);
        if let Some(root) = self.plugin_dirs.get(2) {
            prune_dev_cache(root, &kept);
        }
        self.emit_changed();
        Ok(self.list())
    }

    fn arc(&self) -> KernelResult<Arc<Self>> {
        self.me
            .upgrade()
            .ok_or_else(|| KernelError::unavailable("Studio runtime has shut down."))
    }

    fn emit_changed(&self) {
        let v = self.services.state.bump_version();
        self.events.emit_plugins_changed(v);
    }

    /// The plugin's runtime: the live one when its files are unchanged and its engine alive, else a
    /// new engine with its declaration loaded.
    fn prepare_plugin(
        &self,
        manifest: &PluginManifest,
        live: Option<&Arc<LoadedPlugin>>,
        limits: &PluginLimits,
        libs: &HashMap<String, Arc<LoadedPlugin>>,
    ) -> KernelResult<Arc<LoadedPlugin>> {
        self.prepare_revision(manifest, live, limits, None, false, libs)
    }

    fn prepare_revision(
        &self, manifest: &PluginManifest, live: Option<&Arc<LoadedPlugin>>, limits: &PluginLimits,
        revision: Option<String>, agent_authored: bool, libs: &HashMap<String, Arc<LoadedPlugin>>,
    ) -> KernelResult<Arc<LoadedPlugin>> {
        let scanned = scan_plugin_files(manifest)?;
        let (js_files, library_agent) = with_libraries(manifest, scanned.js_files, libs)?;
        // Code an agent wrote in a library runs as the agent in every plugin that requires it.
        let agent_authored = agent_authored || library_agent;
        let digest = plugin_digest(manifest, &js_files, &scanned.wasm_files);
        if let Some(lp) = live {
            if lp.digest == digest && lp.revision == revision && lp.agent_authored == agent_authored
                && !lp.engine().is_dead() && !lp.closed.load(Ordering::SeqCst) {
                return Ok(Arc::clone(lp));
            }
        }

        // The runtime shim is a module imported BEFORE manifest.main, so ES module import hoisting
        // evaluates it first (deleting raw globals and wrapping definePlugin).
        let mut files = js_files;
        let mut entry = if manifest.library {
            // A library's own load runs each of its modules, so a broken one fails where it is written.
            let mut modules: Vec<&String> = files.keys().filter(|name| name.ends_with(".js") || name.ends_with(".mjs")).collect();
            modules.sort();
            let imports: String = modules.iter().map(|name| format!("import './{name}';\n")).collect();
            format!("import './{RUNTIME_SHIM_MODULE}';\n{imports}definePlugin({{}});\n")
        } else {
            format!("import './{RUNTIME_SHIM_MODULE}';\nimport './{}';\n", manifest.main)
        };
        files.insert(RUNTIME_SHIM_MODULE.to_string(), runtime_shim());
        if self.test_target.read().unwrap().as_deref() == Some(manifest.name.as_str()) {
            files.insert(TESTS_MODULE.to_string(), tests_module(&files));
            entry = entry.replacen('\n', &format!("\nimport './{TESTS_MODULE}';\n"), 1);
        }
        files.insert(RUNTIME_WRAPPER_ENTRY.to_string(), entry);
        let (live, decl) = start_engine(manifest, &files, &scanned.wasm_files, &self.services, limits)?;
        Ok(Arc::new(LoadedPlugin {
            manifest: manifest.clone(),
            digest,
            revision,
            agent_authored,
            decl,
            ui_dir: scanned.ui_dir,
            files,
            wasm_files: scanned.wasm_files,
            live: RwLock::new(live),
            closed: AtomicBool::new(false),
            revive: Mutex::new(()),
            in_flight: AtomicUsize::new(0),
        }))
    }

    /// Register `plugins` (in order) into a fresh staging set. A plugin whose declaration fails is
    /// left out whole, its error kept in `errors`. Returns the staging and the plugins in it.
    fn stage(
        &self,
        plugins: &[Arc<LoadedPlugin>],
        errors: &mut HashMap<String, String>,
    ) -> (Staging, Vec<Arc<LoadedPlugin>>) {
        let core_settings: HashMap<String, String> = self
            .services
            .settings
            .specs()
            .into_iter()
            .filter(|s| !s.owner.starts_with("plugin:"))
            .map(|s| (s.key, s.owner))
            .collect();
        let mut staging = Staging {
            registry: Registry::with_agent_tools(),
            models: ModelRegistry::new(self.services.state.models.read().unwrap().models_root.clone()),
            pages: Vec::new(),
            settings: Vec::new(),
        };
        crate::http::register_authoring_tools(&mut staging.registry);
        let library_pages: HashMap<&str, &Path> = plugins.iter().filter(|lp| lp.manifest.library)
            .map(|lp| (lp.manifest.name.as_str(), lp.ui_dir.as_path())).collect();
        let mut staged = Vec::new();
        for lp in plugins {
            let mut trial = staging.clone();
            match register_plugin(&mut trial, &lp.manifest, &lp.ui_dir, &lp.decl, &core_settings) {
                Ok(()) => {
                    let libraries: Vec<(String, PathBuf)> = lp.manifest.requires.iter()
                        .filter_map(|name| library_pages.get(name.as_str()).map(|dir| (name.clone(), dir.to_path_buf())))
                        .collect();
                    let owner = lp.manifest.owner();
                    for page in trial.pages.iter_mut().filter(|page| page.owner == owner) {
                        page.libraries = libraries.clone();
                    }
                    staging = trial;
                    staged.push(Arc::clone(lp));
                }
                Err(err) => {
                    errors.insert(lp.manifest.name.clone(), err.message);
                }
            }
        }
        (staging, staged)
    }

    /// Manifest settings stay editable while a plugin is off. JS declarations exist only while on.
    fn swap_settings(&self, mut specs: Vec<SettingSpec>) {
        let settings = &self.services.settings;
        for spec in settings.specs() {
            if spec.owner.starts_with("plugin:") {
                settings.unregister_owner(&spec.owner);
            }
        }
        let inner = self.inner.read().unwrap();
        for (name, found) in &inner.discovered {
            if !inner.loaded.contains_key(name) {
                if let Ok(manifest) = &found.manifest {
                    specs.extend(manifest.settings.iter().cloned());
                }
            }
        }
        for spec in specs {
            let _ = settings.register_spec(spec);
        }
    }

    fn describe_settings(&self, manifest: &PluginManifest) -> Vec<Value> {
        let values = self.services.settings.plugin_settings(&manifest.name);
        let prefix = format!("{}.", manifest.name);
        let mut specs = self.services.settings.specs();
        specs.sort_by(|a, b| a.key.cmp(&b.key));
        specs.into_iter().filter(|spec| spec.owner == manifest.owner()).map(|spec| {
            let key = spec.key.strip_prefix(&prefix).unwrap_or(&spec.key);
            let kind = match spec.kind.as_str() {
                "boolean" => "bool",
                "integer" => "int",
                "number" => "float",
                "enum" => "choice",
                "string" => "text",
                other => other,
            };
            json!({
                "key": key, "label": spec.title, "type": kind,
                "value": values.get(key).unwrap_or(&spec.default), "default": spec.default,
                "min": spec.min, "max": spec.max, "choices": spec.choices,
                "secret": spec.secret,
            })
        }).collect()
    }

    /// The approval message of a plugin that is waiting for the user's OK and owns this action id or tool name
    /// (its actions start with the plugin name, dashes as underscores, then `.` or `_`).
    pub fn waiting_owner(&self, name_or_id: &str) -> Option<String> {
        self.list().iter().find_map(|info| {
            let prefix = info.name.replace('-', "_");
            let owns = name_or_id.strip_prefix(&prefix).is_some_and(|rest| rest.starts_with(['.', '_']));
            if !owns { return None; }
            approval_answer(info).and_then(|approval| approval["ask"].as_str().map(str::to_owned))
        })
    }

    pub fn list(&self) -> Vec<PluginInfo> {
        let reg = self.services.state.registry.read().unwrap();
        let inner = self.inner.read().unwrap();
        let pages = self.frames.manifest_pages();
        let problems = self.problems.lock().unwrap();
        let safe_mode = self.forced_safe_mode || inner.state.safe_mode;
        let mut out = Vec::with_capacity(inner.discovered.len() + inner.refused.len());
        for (name, found) in &inner.discovered {
            let enabled = !safe_mode && inner.state.enabled(name, found);
            let manifest_error = found.manifest.as_ref().err();
            let incompatible = manifest_error.is_some_and(|error| {
                error.extra.get("needs_update").and_then(Value::as_bool) == Some(true)
            });
            let error = if incompatible {
                Some("it requires a different plugin API".to_owned())
            } else {
                manifest_error.map(|error| error.message.clone()).or_else(|| inner.errors.get(name).cloned())
            };
            let loaded = inner.loaded.contains_key(name);
            let state = if incompatible {
                "needs_update"
            } else if found.manifest.is_err() {
                "broken"
            } else if safe_mode {
                "safe_mode"
            } else if loaded {
                "on"
            } else if enabled {
                "stopped"
            } else {
                "off"
            };
            let manifest = found.manifest.as_ref().ok();
            let mut info = plugin_info(name, &found.folder, found.source, manifest, state, error);
            if let Some(title) = manifest_error.and_then(|error| error.extra.get("title").and_then(Value::as_str)) {
                info.title = title.to_owned();
            }
            info.enabled = enabled;
            info.loaded = loaded;
            info.hides = found.hides.clone();
            if info.source == PluginSource::Dev {
                info.snapshot_count = dev_snapshots(&found.folder).len();
                info.approval = inner.approvals.get(name).cloned();
            }
            info.problems = problems.get(name).cloned().unwrap_or_default();
            if let Some(manifest) = manifest {
                let owner = manifest.owner();
                info.settings = self.describe_settings(manifest);
                info.adds = reg.actions.values().filter(|a| a.owner == owner)
                    .map(|a| format!("New action: {}", a.title)).collect();
                info.adds.extend(reg.exporters.values().filter(|e| e.owner == owner)
                    .map(|e| format!("New export format: {} (.{})", e.label, e.ext)));
                info.adds.extend(reg.screens.values().filter(|s| s.owner == owner &&
                    !s.primary && !reg.kinds.values().any(|kind| kind.primary_screens.contains(&s.id)))
                    .map(|s| format!("New screen under Extras: {}", s.label)));
                if pages.iter().any(|page| page["owner"] == owner) {
                    info.adds.push("Adds to the window".into());
                }
                if manifest.library {
                    let mut users = inner.discovered.values().filter_map(|found| found.manifest.as_ref().ok())
                        .filter(|user| user.requires.iter().any(|req| req == name))
                        .map(|user| user.title.clone()).collect::<Vec<_>>();
                    users.sort();
                    if !users.is_empty() {
                        info.adds.push(format!("Code used by {}", users.join(", ")));
                    }
                }
                for stage in reg.stages.values() {
                    let hooks = reg.hooks_for(&stage.id);
                    let Some(index) = hooks.iter().position(|hook| hook.owner == owner) else { continue };
                    let mut seen = HashSet::new();
                    let activity = stage.doc.trim().trim_end_matches('.');
                    for (position, hook) in hooks.into_iter().enumerate() {
                        if hook.owner == owner || !seen.insert(hook.owner.clone()) {
                            continue;
                        }
                        let name = hook.owner.strip_prefix("plugin:").unwrap_or(&hook.owner);
                        let title = inner.discovered.get(name).and_then(|found| found.manifest.as_ref().ok())
                            .map_or(name, |manifest| manifest.title.as_str());
                        let when = if position < index { "after" } else { "before" };
                        let activity = if activity.is_empty() { format!("uses {}", stage.id) } else { activity.to_owned() };
                        info.shares.push(format!("{title} also {activity}; this one runs {when} it."));
                    }
                }
                info.shares.sort();
                let mut models = ModelRegistry::new(self.services.state.models.read().unwrap().models_root.clone());
                for model in &manifest.models {
                    let _ = models.register(model.clone());
                }
                let sources = crate::model_sources::ModelSources::load(
                    &self.services.state.paths.root_dir, &self.services.state.paths.data_dir,
                );
                let statuses = match sources {
                    Ok(sources) => models.statuses_with_sources(&sources),
                    Err(_) => models.all_statuses(),
                };
                info.models = statuses.into_iter()
                    .map(|status| {
                        let mut model = serde_json::to_value(&status).unwrap_or_default();
                        if let Some(item) = models.get(&owner, &status.id) {
                            let bytes: u64 = item.files.iter().map(|file| file.expected_bytes().unwrap_or(0)).sum();
                            model["size_bytes"] = json!(bytes);
                            model["size_mb"] = json!(bytes as f64 / 1_048_576.0);
                            model["license"] = json!(item.license);
                            model["repo"] = json!(status.files.iter().find_map(|f| f.source.as_ref())
                                .map(|source| source.repo.as_str()).unwrap_or_default());
                        }
                        model
                    }).collect();
                info.llm_tasks = manifest.llm.iter().map(|(key, task)| {
                    json!({"task": format!("{name}.{key}"), "label": task.get("label").and_then(Value::as_str).unwrap_or(key)})
                }).collect();
                if !manifest.models.is_empty() {
                    info.download_words = manifest.models.iter().map(|model| {
                        format!("{} ({:.1} MB)", model.label, model.total_size_mb())
                    }).collect::<Vec<_>>().join(", ");
                }
            }
            out.push(info);
        }
        for (name, folder) in &inner.refused {
            let error = format!("A plugin named {name} already comes with Polysprite; this copy isn't loaded.");
            let manifest = load_manifest(folder, true).ok();
            out.push(plugin_info(name, folder, PluginSource::User, manifest.as_ref(), "broken", Some(error)));
        }
        out
    }

    pub(crate) fn declares_llm_task(&self, name: &str, task: &str) -> bool {
        self.inner.read().unwrap().loaded.get(name)
            .is_some_and(|plugin| plugin.manifest.llm.contains_key(task))
    }

    pub fn listing(&self) -> Value {
        let plugins = self.list();
        let inner = self.inner.read().unwrap();
        json!({
            "plugins": plugins,
            "safe_mode": {
                "on": self.forced_safe_mode || inner.state.safe_mode,
                "forced": self.forced_safe_mode,
                "chosen": inner.state.safe_mode,
            },
            "folders": { "user": self.plugin_dirs.get(1), "dev": self.plugin_dirs.get(2..) },
            "dev_mode": self.dev_mode(),
            "ai_editing": inner.state.ai_editing,
        })
    }

    pub fn ai_editing(&self) -> bool {
        self.inner.read().unwrap().state.ai_editing
    }

    pub fn dev_mode(&self) -> bool {
        self.dev_mode
    }

    pub(crate) fn pin(&self, owner: &str) -> Option<Arc<LoadedPlugin>> {
        let name = owner.strip_prefix("plugin:").unwrap_or(owner);
        self.inner.read().unwrap().loaded.get(name).cloned()
    }

    pub fn info(&self, name: &str) -> KernelResult<PluginInfo> {
        self.list().into_iter().find(|p| p.name == name).ok_or_else(|| self.unknown_plugin(name))
    }

    /// The answer for a name that isn't installed: the ids that are, since a title isn't an id.
    fn unknown_plugin(&self, name: &str) -> KernelError {
        let ids = self.inner.read().unwrap().discovered.keys().cloned().collect::<Vec<_>>().join(", ");
        KernelError::not_found(format!("No plugin named '{name}'. Installed plugin ids: {ids}."))
    }

    /// What `name`'s code and pages printed or threw, newest first.
    pub fn logs(&self, name: &str, limit: usize, since: Option<u64>) -> KernelResult<Vec<Value>> {
        self.info(name)?;
        Ok(self.services.plugin_logs.read(name, limit, since))
    }

    /// A line from one of `name`'s pages (its console, an uncaught error, a failed mount).
    pub fn log_page(&self, name: &str, page: &str, level: &str, message: &str) -> KernelResult<()> {
        self.info(name)?;
        self.services.plugin_logs.push(name, level, &format!("page {page}"), message);
        Ok(())
    }

    pub fn set_setting(&self, name: &str, key: &str, value: Value) -> KernelResult<Vec<Value>> {
        let plugin = self.info(name)?;
        let Some(definition) = plugin.settings.iter().find(|s| s["key"] == key) else {
            let keys = plugin.settings.iter().filter_map(|s| s["key"].as_str()).collect::<Vec<_>>().join(", ");
            let keys = if keys.is_empty() { "none" } else { &keys };
            return Err(KernelError::bad_request(format!("{} has no setting '{key}'. It has: {keys}.", plugin.title)));
        };
        let value = validate_dialog_setting(definition, value)?;
        self.services.settings.update(Map::from_iter([(format!("{name}.{key}"), value)]))?;
        Ok(self.info(name)?.settings)
    }

    pub fn permissions_map(&self) -> Map<String, Value> {
        let inner = self.inner.read().unwrap();
        let mut out = Map::new();
        for (name, lp) in &inner.loaded {
            out.insert(name.clone(), json!(lp.manifest.permissions));
        }
        out
    }


    /// Turn a plugin on and reload.
    pub async fn enable(&self, name: &str, user: bool) -> KernelResult<Vec<PluginInfo>> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        {
            let mut inner = self.inner.write().unwrap();
            let found = inner.discovered.get(name)
                .ok_or_else(|| KernelError::not_found(format!("No plugin named '{name}'.")))?;
            let manifest = found.manifest.as_ref()
                .map_err(|error| {
                    if error.extra.get("needs_update").and_then(Value::as_bool) == Some(true) {
                        let title = error.extra.get("title").and_then(Value::as_str).unwrap_or(name);
                        KernelError::bad_request(format!("{title} needs an update: it requires a different plugin API."))
                    } else {
                        KernelError::bad_request(format!("{name} can't be turned on: {}", error.message))
                    }
                })?;
            if self.forced_safe_mode {
                return Err(KernelError::needs_confirm("Polysprite started in safe mode. Restart it normally first."));
            }
            if inner.state.safe_mode {
                return Err(KernelError::needs_confirm("Safe mode is on: every plugin stays off. Leave safe mode first."));
            }
            if !user && !(found.source == PluginSource::Dev && inner.state.ai_editing) {
                return Err(KernelError::forbidden(format!(
                    "Only the user can turn on a plugin. Ask them to turn on {} in Plugins.", manifest.title
                )));
            }
            self.save_state(&mut inner, |state| state.choose(name, true))?;
        }
        self.reload().await
    }

    /// Turn a plugin off (its jobs are cancelled) and reload.
    pub async fn disable(&self, name: &str) -> KernelResult<Vec<PluginInfo>> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        {
            let mut inner = self.inner.write().unwrap();
            if !inner.discovered.contains_key(name) {
                return Err(KernelError::not_found(format!("No plugin named '{name}'.")));
            }
            let safe_mode = self.forced_safe_mode || inner.state.safe_mode;
            if !safe_mode {
                let mut dependents: Vec<String> = inner.discovered.iter()
                    .filter(|(other, found)| {
                        other.as_str() != name
                            && inner.state.enabled(other, found)
                            && found.manifest.as_ref().is_ok_and(|m| m.requires.iter().any(|r| r == name))
                    })
                    .map(|(other, _)| other.clone())
                    .collect();
                dependents.sort();
                if !dependents.is_empty() {
                    return Err(KernelError::new(
                        ErrorCode::Conflict,
                        format!("Turn off {} first; it requires '{name}'.", dependents.join(", ")),
                    ));
                }
            }
            self.save_state(&mut inner, |state| state.choose(name, false))?;
        }
        self.jobs.cancel_owner(&format!("plugin:{name}"));
        self.reload().await
    }

    pub async fn set_safe_mode(&self, on: bool) -> KernelResult<()> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        if !on && self.forced_safe_mode {
            return Err(KernelError::needs_confirm("Polysprite started in safe mode. Restart it normally to leave it."));
        }
        {
            let mut inner = self.inner.write().unwrap();
            self.save_state(&mut inner, |state| state.safe_mode = on)?;
            if on {
                for name in inner.loaded.keys() {
                    self.jobs.cancel_owner(&format!("plugin:{name}"));
                }
            }
        }
        self.reload().await?;
        Ok(())
    }

    pub fn set_ai_editing(&self, on: bool) -> KernelResult<()> {
        let mut inner = self.inner.write().unwrap();
        self.save_state(&mut inner, |state| state.ai_editing = on)?;
        drop(inner);
        self.emit_changed();
        Ok(())
    }

    pub async fn install(&self, input: InstallInput, replace: bool, user: bool) -> KernelResult<PluginInfo> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        if !user && !self.dev_mode() {
            return Err(KernelError::forbidden("Only the user can do this."));
        }
        let me = self.arc()?;
        tokio::task::spawn_blocking(move || me.install_blocking(input, replace, user)).await
            .map_err(|e| KernelError::internal(format!("Adding the plugin failed: {e}")))?
    }

    fn install_blocking(&self, input: InstallInput, replace: bool, user: bool) -> KernelResult<PluginInfo> {
        let staging_root = self.plugin_dirs.get(1)
            .ok_or_else(|| KernelError::unavailable("The added plugins folder isn't available."))?;
        let stage = new_plugin_stage(staging_root)?;
        let result = (|| {
            match input {
                InstallInput::Zip(bytes) => unpack_plugin_zip(&bytes, &stage)?,
                InstallInput::Path(path) => {
                    let raw = path.to_string_lossy();
                    if raw.starts_with("//") || raw.starts_with(r"\\") {
                        return Err(KernelError::bad_request("Choose a plugin on this PC.").with_field("path"));
                    }
                    if path.is_dir() {
                        copy_plugin_folder(&path, &stage)?;
                    } else if path.is_file() && !is_link(&path) {
                        if fs::metadata(&path).map_err(plugin_io)?.len() > MAX_PLUGIN_TOTAL {
                            return Err(KernelError::bad_request("This plugin is too large."));
                        }
                        unpack_plugin_zip(&fs::read(&path).map_err(plugin_io)?, &stage)?;
                    } else {
                        return Err(KernelError::not_found(format!("There's no file or folder at {}.", path.display())));
                    }
                }
            }
            let m = load_manifest(&stage, false).map_err(|e| bad_plugin(e.message))?;
            let name = &m.name;
            let (found, _) = discover_plugin_folders(&self.plugin_dirs);
            if let Some(plugin) = found.get(name).filter(|p| p.source != PluginSource::User) {
                let title = plugin.manifest.as_ref().map(|m| &m.title).unwrap_or(name);
                let place = if plugin.source == PluginSource::Bundled {
                    "comes with Polysprite"
                } else {
                    "is in your developer folder"
                };
                return Err(KernelError::bad_request(format!("{title} {place}, so another plugin can't be added as '{name}'.")));
            }
            let dest = staging_root.join(name);
            let existing = dest.exists() || is_link(&dest);
            if existing && (!replace || !user) {
                return Err(KernelError::needs_confirm(format!(
                    "{} is already added. Add it again with replace to update it.", m.title
                )));
            }
            // The watcher must see the agent's off choice together with the new folder.
            let reload = self.reload_lock.lock().unwrap();
            let backup = publish_plugin(&stage, &dest, existing)?;
            let state_result = if !user {
                let mut inner = self.inner.write().unwrap();
                self.save_state(&mut inner, |state| state.choose(name, false))
            } else {
                Ok(())
            };
            if let Err(error) = state_result {
                retry_rename(&dest, &stage)?;
                if let Some(backup) = backup {
                    retry_rename(&backup, &dest)?;
                }
                return Err(error);
            }
            if let Some(backup) = backup {
                retire_plugin_folder(&backup);
            }
            drop(reload);
            self.load_all()?;
            self.info(name)
        })();
        retire_plugin_folder(&stage);
        result
    }

    pub async fn remove(&self, name: &str, confirm: bool, keep_data: bool) -> KernelResult<Value> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        let me = self.arc()?;
        let name = name.to_owned();
        tokio::task::spawn_blocking(move || {
            let plugin = me.info(&name)?;
            match plugin.source {
                PluginSource::Bundled => return Err(KernelError::bad_request(format!(
                    "{} comes with Polysprite: turn it off instead.", plugin.title
                ))),
                PluginSource::Dev => return Err(KernelError::bad_request(format!(
                    "{} is in your developer folder: delete it there.", plugin.title
                ))),
                PluginSource::User => {}
            }
            if !confirm {
                let data = if keep_data { "" } else { ", settings and data" };
                return Err(KernelError::needs_confirm(format!("Remove {}? Its files{data} are deleted.", plugin.title)));
            }
            let root = me.plugin_dirs.get(1).ok_or_else(|| KernelError::unavailable("The added plugins folder isn't available."))?;
            let folder = root.join(&name);
            let aside = unique_tmp_path(&root.join(".del"));
            if is_link(root) || is_link(&folder) || folder != plugin.folder {
                return Err(bad_plugin("the plugin folder is a link."));
            }
            retry_rename(&folder, &aside)?;
            let remove_state = (|| {
                if !keep_data {
                    let patch = plugin.settings.iter().filter_map(|s| s["key"].as_str())
                        .map(|key| (format!("{name}.{key}"), Value::Null)).collect();
                    me.services.settings.update(patch)?;
                }
                let mut inner = me.inner.write().unwrap();
                me.save_state(&mut inner, |state| {
                    state.on.remove(&name);
                    state.off.remove(&name);
                })
            })();
            if let Err(error) = remove_state {
                retry_rename(&aside, &folder)?;
                return Err(error);
            }
            me.jobs.cancel_owner(&format!("plugin:{name}"));
            me.load_all()?;
            retire_plugin_folder(&aside);
            if !keep_data {
                let root = me.services.state.paths.data_dir.join("plugin-data");
                if !is_link(&root) {
                    retire_plugin_folder(&root.join(&name));
                }
            }
            Ok(json!({"removed": name, "title": plugin.title}))
        }).await.map_err(|e| KernelError::internal(format!("Removing the plugin failed: {e}")))?
    }

    pub async fn dev_fork(
        &self,
        name: &str,
        new_name: Option<&str>,
        title: Option<&str>,
        enable: bool,
        user: bool,
    ) -> KernelResult<Value> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        self.authoring_gate(user)?;
        let me = self.arc()?;
        let source_name = dev_name(name)?.to_owned();
        let target_name = match new_name.map(str::trim).filter(|s| !s.is_empty()) {
            Some(target) => dev_name(target)?.to_owned(),
            None => source_name.clone(),
        };
        let title = title.map(|t| t.trim().to_owned()).filter(|t| !t.is_empty());
        let renamed = target_name != source_name;
        tokio::task::spawn_blocking(move || {
            let _reload = me.reload_lock.lock().unwrap();
            let dest = me.dev_folder(&target_name, false)?;
            if dest.exists() || (renamed && discover_plugin_folders(&me.plugin_dirs).0.contains_key(&target_name)) {
                return Err(dev_conflict(&target_name));
            }
            let (originals, _) = discover_plugin_folders(&me.plugin_dirs[..2]);
            let source = originals.get(&source_name).ok_or_else(|| {
                KernelError::not_found(format!("No bundled or user plugin '{source_name}' to fork."))
            })?;
            let stage = new_plugin_stage(dest.parent().unwrap())?;
            let result = (|| {
                copy_plugin_folder(&source.folder, &stage)?;
                if renamed {
                    rewrite_fork_identity(&stage, &source_name, &target_name, title.as_deref())?;
                }
                let files = check_dev_budget(&stage, &target_name)?.into_keys().collect::<Vec<_>>();
                let enabled = !renamed && me.inner.read().unwrap().state.enabled(&source_name, source);
                me.publish_dev_edit(&target_name, &stage, &dest, false, || {
                    if !user {
                        let baseline = (!renamed).then_some(source.folder.as_path());
                        me.record_agent_write(&target_name, &dest, baseline, None)?;
                    }
                    if renamed {
                        let mut inner = me.inner.write().unwrap();
                        me.save_state(&mut inner, |state| state.choose(&target_name, enable))?;
                    } else if enabled || enable {
                        let mut inner = me.inner.write().unwrap();
                        me.save_state(&mut inner, |state| state.choose(&target_name, true))?;
                    }
                    Ok(())
                })?;
                Ok(files)
            })();
            retire_plugin_folder(&stage);
            let files = result?;
            drop(_reload);
            me.load_all()?;
            let info = me.info(&target_name)?;
            let registry = me.services.state.registry.read().unwrap();
            let screens: Vec<_> = registry.screens.values().filter(|screen| screen.owner == format!("plugin:{target_name}"))
                .map(|screen| &screen.id).collect();
            let mut answer = json!({"ok": true, "name": target_name, "from_source": source.source, "folder": dest,
                "files": files, "enabled": info.enabled, "reloaded": info.loaded, "screens": screens});
            if renamed {
                answer["from_name"] = json!(source_name);
            }
            if let Some(approval) = approval_answer(&info) {
                answer["approval"] = approval;
            }
            Ok(answer)
        }).await.map_err(|e| KernelError::internal(format!("Updating the developer copy failed: {e}")))?
    }

    pub async fn dev_unfork(&self, name: &str) -> KernelResult<Value> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        self.authoring_gate(true)?;
        let me = self.arc()?;
        let name = dev_name(name)?.to_owned();
        tokio::task::spawn_blocking(move || {
            let reload = me.reload_lock.lock().unwrap();
            let dest = me.dev_folder(&name, true)?;
            let (originals, _) = discover_plugin_folders(&me.plugin_dirs[..2]);
            let source = originals.get(&name).ok_or_else(|| {
                KernelError::bad_request(format!("Plugin '{name}' has no built-in or added copy to restore."))
            })?.source;
            let aside = unique_tmp_path(&dest.with_file_name(".del"));
            rename_dev(&dest, &aside)?;
            let saved = {
                let mut inner = me.inner.write().unwrap();
                me.save_state(&mut inner, |state| {
                    state.authoring.remove(&name);
                    state.deferred.remove(&name);
                })
            };
            if let Err(error) = saved {
                rename_dev(&aside, &dest)?;
                return Err(error);
            }
            retire_plugin_folder(&aside);
            if let Ok(snapshots) = dev_snapshot_root(&dest) {
                retire_plugin_folder(&snapshots);
            }
            drop(reload);
            me.load_all()?;
            Ok(json!({"ok": true, "name": name, "restored_source": source, "reloaded": me.info(&name)?.loaded}))
        }).await.map_err(|e| KernelError::internal(format!("Restoring the original plugin failed: {e}")))?
    }

    pub(crate) fn authoring_gate(&self, user: bool) -> KernelResult<()> {
        if !user && !self.inner.read().unwrap().state.ai_editing {
            return Err(KernelError::forbidden(
                AI_EDITING_OFF
            ));
        }
        Ok(())
    }

    /// A test run's throwaway runtime exposes this plugin's tests (see `tests_module`).
    pub fn set_test_target(&self, name: &str) {
        *self.test_target.write().unwrap() = Some(name.to_owned());
    }

    /// The dev plugin's folder and the `tests/*.js` a run covers: `file` (with or without `tests/`)
    /// or all of them.
    pub fn dev_test_files(&self, name: &str, file: Option<&str>) -> KernelResult<(PathBuf, Vec<String>)> {
        self.authoring_gate(false)?;
        let folder = self.dev_folder(name, true)?;
        let all = test_file_names(&dev_files(&folder)?.into_keys().collect::<Vec<_>>());
        if all.is_empty() {
            return Err(KernelError::bad_request(format!(
                "'{name}' has no tests/*.js. A test file is a module that exports functions: `export async function adds(ctx) {{ ... }}`; guide:tools says more."
            )));
        }
        let Some(file) = file.map(str::trim).filter(|f| !f.is_empty()) else { return Ok((folder, all)) };
        let wanted = if file.starts_with("tests/") { file.to_owned() } else { format!("tests/{file}") };
        if !all.contains(&wanted) {
            return Err(KernelError::not_found(format!("'{name}' has no {wanted}. Its test files: {}.", all.join(", "))));
        }
        Ok((folder, vec![wanted]))
    }

    /// Every test the loaded plugin exposes as `(file, test name, function ref)`.
    pub fn test_refs(&self, name: &str) -> Vec<(String, String, String)> {
        let Some(lp) = self.pin(name) else { return Vec::new() };
        let Some(files) = lp.decl["tests"].as_object() else { return Vec::new() };
        files.iter().flat_map(|(file, tests)| tests.as_object().into_iter().flatten()
            .filter_map(move |(test, func)| fn_ref(Some(func)).map(|r| (file.clone(), test.clone(), r)))).collect()
    }

    fn dev_folder(&self, name: &str, must_exist: bool) -> KernelResult<PathBuf> {
        let root = &self.plugin_dirs[2];
        let folder = root.join(dev_name(name)?);
        if is_link(root) {
            return Err(KernelError::bad_request("Developer plugins folder cannot be a link."));
        }
        if is_link(&folder) {
            return Err(KernelError::bad_request(format!("Plugin '{name}' cannot be a link.")));
        }
        if must_exist && !folder.is_dir() {
            return Err(KernelError::not_found(format!(
                "'{name}' isn't in plugins-dev. plugin.create makes a new plugin; plugin.fork copies an installed one there to edit it. Installed plugin ids: {}.",
                self.inner.read().unwrap().discovered.keys().cloned().collect::<Vec<_>>().join(", "),
            )));
        }
        Ok(folder)
    }

    /// What `plugin.read_file` and `plugin.search` can reach: an installed plugin (its developer copy
    /// when there is one) or the `sdk` files that plugin code and pages call. Only dev plugins are
    /// writable; nothing else on disk is reachable.
    fn readable(&self, name: &str) -> KernelResult<Readable> {
        if name.trim() == SDK_NAME {
            return Ok(Readable::Sdk(self.sdk_files()));
        }
        let name = dev_name(name)?;
        let dev = self.dev_folder(name, false)?;
        if dev.is_dir() {
            return Ok(Readable::Folder { folder: dev, dev: true });
        }
        let inner = self.inner.read().unwrap();
        inner.discovered.get(name).filter(|found| !is_link(&found.folder))
            .map(|found| Readable::Folder { folder: found.folder.clone(), dev: false })
            .ok_or_else(|| self.unknown_plugin(name))
    }

    /// The scripts a plugin's pages load and the engine runs, as they are on disk.
    fn sdk_files(&self) -> BTreeMap<String, String> {
        let mut files = BTreeMap::new();
        files.insert("engine/prelude.js".to_owned(), polysprite_plugin_engine::PRELUDE_SOURCE.to_owned());
        files.insert("engine/runtime.js".to_owned(), RUNTIME_SHIM_JS.to_owned());
        for script in crate::frames::KIT_SCRIPTS_3D.iter().filter_map(|script| script.strip_prefix("js/")) {
            if let Ok(text) = fs::read_to_string(self.frames.ui_root().join("js").join(script)) {
                files.insert(script.to_owned(), text);
            }
        }
        files
    }

    pub fn dev_file(&self, name: &str, path: Option<&str>, start: Option<i64>, limit: Option<i64>) -> KernelResult<Value> {
        self.authoring_gate(false)?;
        let _reload = self.reload_lock.lock().unwrap();
        let readable = self.readable(name)?;
        let name = name.trim();
        let Some(path) = path.filter(|p| !p.trim().is_empty()) else {
            let files: Vec<_> = readable.files()?.into_iter().map(|(path, bytes)| {
                let lines = (is_text_path(&path) && bytes <= DEV_FILE_BYTES).then(|| readable.text(name, &path).ok()).flatten().map(|content| dev_lines(&content).len());
                json!({"path": path, "bytes": bytes, "lines": lines})
            }).collect();
            let mut answer = json!({"name": name, "writable": readable.writable(), "files": files});
            if let Readable::Folder { folder, dev: true } = &readable {
                answer["snapshots"] = json!(dev_snapshots(folder).into_iter().filter_map(|snapshot| {
                    let meta = snapshot.join(DEV_SNAPSHOT_META);
                    if is_link(&meta) {
                        return None;
                    }
                    fs::read(meta).ok().and_then(|data| serde_json::from_slice::<Value>(&data).ok())
                        .or_else(|| Some(json!({"id": snapshot.file_name(), "when": "", "reason": "",
                            "files": dev_files(&snapshot).ok()?.into_keys().collect::<Vec<_>>()})))
                }).collect::<Vec<_>>());
            }
            return Ok(answer);
        };
        let path = readable.checked_path(path)?;
        if path.to_ascii_lowercase().ends_with(".png") {
            let bytes = readable.bytes(name, &path)?;
            return Ok(json!({"name": name, "path": path, "bytes": bytes.len(), "encoding": "base64",
                "content": base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &bytes)}));
        }
        let content = readable.text(name, &path)?;
        let lines = dev_lines(&content);
        let total = lines.len();
        let start = start.unwrap_or(1);
        if start < 1 {
            return Err(KernelError::bad_request("start_line must be at least 1."));
        }
        let limit = limit.unwrap_or(DEV_READ_LINES);
        if limit < 1 {
            return Err(KernelError::bad_request("limit must be at least 1."));
        }
        if start as usize > total.max(1) {
            return Err(KernelError::bad_request(format!("start_line {start} is past the end: '{path}' has {total} lines.")));
        }
        let from = start as usize - 1;
        let to = from.saturating_add(limit.min(DEV_READ_MAX_LINES) as usize).min(total);
        let numbered: String = lines[from..to].iter().enumerate().map(|(i, line)| numbered_line(from + i + 1, line)).collect();
        let mut answer = json!({"name": name, "path": path, "content": numbered, "bytes": content.len(),
            "start_line": start, "end_line": to, "total_lines": total});
        if to < total {
            answer["next_start_line"] = json!(to + 1);
            answer["note"] = json!(format!("Lines {start} to {to} of {total}. Read on with start_line={}.", to + 1));
        }
        Ok(answer)
    }

    pub fn dev_search(
        &self, name: Option<&str>, query: &str, path: Option<&str>, regex: bool, max_matches: i64, before: i64, after: i64,
    ) -> KernelResult<Value> {
        self.authoring_gate(false)?;
        let _reload = self.reload_lock.lock().unwrap();
        if query.trim().is_empty() {
            return Err(KernelError::bad_request("Search query cannot be empty."));
        }
        let pattern = if regex {
            Some(regex::Regex::new(query).map_err(|err| KernelError::bad_request(format!("Invalid regular expression: {err}")))?)
        } else {
            None
        };
        let path = path.map(str::trim).filter(|p| !p.is_empty()).map(|p| p.replace('\\', "/"));
        let names: Vec<String> = match name.map(str::trim).filter(|n| !n.is_empty()) {
            Some(name) => vec![name.to_owned()],
            None => self.inner.read().unwrap().discovered.keys().cloned().collect(),
        };
        let one = names.len() == 1 && name.is_some();
        let limit = max_matches.clamp(1, 100) as usize;
        let (before, after) = (before.clamp(0, 10) as usize, after.clamp(0, 10) as usize);
        let mut matches = Vec::new();
        let mut truncated = false;
        'plugins: for plugin in &names {
            let readable = self.readable(plugin)?;
            let mut files: Vec<(String, u64)> = readable.files()?.into_iter().filter(|(file, bytes)| {
                is_text_path(file) && *bytes <= DEV_FILE_BYTES && !file.split('/').any(|part| part.starts_with('.'))
                    && path.as_ref().map_or(true, |p| file == p || file.strip_prefix(p.trim_end_matches('/')).is_some_and(|rest| rest.starts_with('/')))
            }).collect();
            if one && files.is_empty() {
                if let Some(path) = &path {
                    return Err(no_dev_file(plugin, path));
                }
            }
            files.sort();
            for (file, _) in files {
                let Ok(content) = readable.text(plugin, &file) else { continue };
                let lines = dev_lines(&content);
                for (index, text) in lines.iter().enumerate() {
                    if pattern.as_ref().map_or_else(|| text.contains(query), |re| re.is_match(text)) {
                        if matches.len() == limit {
                            truncated = true;
                            break 'plugins;
                        }
                        let mut found = json!({"plugin": plugin, "file": file, "line": index + 1, "text": clipped_line(text)});
                        let around = |range: std::ops::Range<usize>| range.map(|i| numbered_line(i + 1, &clipped_line(lines[i]))).collect::<Vec<_>>();
                        if before > 0 {
                            found["before"] = json!(around(index.saturating_sub(before)..index));
                        }
                        if after > 0 {
                            found["after"] = json!(around(index + 1..(index + 1 + after).min(lines.len())));
                        }
                        matches.push(found);
                    }
                }
            }
        }
        Ok(json!({"query": query, "matches": matches, "truncated": truncated}))
    }

    /// A unified diff of a developer plugin (or one file of it) against a snapshot, the latest by default.
    pub fn dev_diff(&self, name: &str, path: Option<&str>, snapshot_id: Option<&str>) -> KernelResult<Value> {
        self.authoring_gate(false)?;
        let _reload = self.reload_lock.lock().unwrap();
        let name = dev_name(name)?;
        let folder = self.dev_folder(name, true)?;
        let snapshot = pick_snapshot(&folder, name, snapshot_id)?;
        let tree = snapshot.join("files");
        let source = if tree.is_dir() { tree } else { snapshot.clone() };
        let before = dev_files(&source)?;
        let after = dev_files(&folder)?;
        let only = path.map(str::trim).filter(|p| !p.is_empty()).map(|p| p.replace('\\', "/"));
        let paths: BTreeSet<&String> = before.keys().chain(after.keys())
            .filter(|file| !file.split('/').any(|part| part.starts_with('.')) && only.as_ref().map_or(true, |p| *file == p)).collect();
        let (mut files, mut diff) = (Vec::new(), String::new());
        for file in paths {
            let old = fs::read(source.join(file)).ok();
            let new = fs::read(folder.join(file)).ok();
            if old == new {
                continue;
            }
            let status = match (&old, &new) { (None, _) => "added", (_, None) => "removed", _ => "modified" };
            let texts = (old.as_deref().map_or(Some(String::new()), |b| String::from_utf8(b.to_vec()).ok()),
                new.as_deref().map_or(Some(String::new()), |b| String::from_utf8(b.to_vec()).ok()));
            match texts {
                (Some(old), Some(new)) if is_text_path(file) => {
                    files.push(json!({"path": file, "status": status}));
                    diff.push_str(&unified_diff(file, &old, &new, status));
                }
                _ => files.push(json!({"path": file, "status": status, "binary": true})),
            }
        }
        let truncated = diff.len() > DEV_DIFF_CHARS;
        if truncated {
            let mut end = DEV_DIFF_CHARS;
            while !diff.is_char_boundary(end) {
                end -= 1;
            }
            diff.truncate(end);
        }
        let meta = fs::read(snapshot.join(DEV_SNAPSHOT_META)).ok().and_then(|data| serde_json::from_slice::<Value>(&data).ok());
        Ok(json!({"name": name, "snapshot_id": snapshot.file_name().and_then(|part| part.to_str()),
            "snapshot_reason": meta.as_ref().map(|m| m["reason"].clone()), "files": files, "diff": diff, "truncated": truncated}))
    }

    pub async fn dev_create(
        &self, name: String, title: Option<String>, description: String, template: String, enable: bool, user: bool,
    ) -> KernelResult<Value> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        self.authoring_gate(false)?;
        let name = dev_name(&name)?.to_owned();
        let me = self.arc()?;
        tokio::task::spawn_blocking(move || {
            let reload = me.reload_lock.lock().unwrap();
            let dest = me.dev_folder(&name, false)?;
            if dest.exists() || discover_plugin_folders(&me.plugin_dirs).0.contains_key(&name) {
                return Err(dev_conflict(&name));
            }
            let stage = new_plugin_stage(dest.parent().unwrap())?;
            let result = (|| {
                let files = dev_starter(&name, title, description, &template)?;
                for (path, text) in files {
                    atomic_write_bytes(&stage.join(path), text.as_bytes())?;
                }
                let files = check_dev_budget(&stage, &name)?.into_keys().collect::<Vec<_>>();
                let check = me.check_dev_draft(&name, &stage)?;
                if check["ok"] != true {
                    return Err(KernelError::bad_request(check["errors"][0]["message"].as_str().unwrap_or("Plugin check failed.")));
                }
                let title = load_manifest(&stage, false)?.title;
                me.publish_dev_edit(&name, &stage, &dest, false, || {
                    if !user {
                        me.record_agent_write(&name, &dest, None, None)?;
                    }
                    let mut inner = me.inner.write().unwrap();
                    me.save_state(&mut inner, |state| state.choose(&name, enable))
                })?;
                drop(reload);
                me.load_all()?;
                let info = me.info(&name)?;
                let mut answer = json!({"ok": true, "name": name, "title": title, "template": template, "folder": dest,
                    "files": files, "enabled": info.enabled, "loaded": info.loaded, "check": check});
                if let Some(approval) = approval_answer(&info) {
                    // Its choice is saved, but it stays off until the user approves.
                    answer["enabled"] = json!(false);
                    answer["approval"] = approval;
                }
                Ok(answer)
            })();
            retire_plugin_folder(&stage);
            result
        }).await.map_err(|e| KernelError::internal(format!("Creating the developer plugin failed: {e}")))?
    }

    /// Apply `edits` in order to a copy of the plugin, check the copy once, and publish it only if the
    /// check passes. A failed check or edit leaves the plugin as it was.
    pub(crate) async fn dev_write(
        &self, name: String, edits: Vec<(String, DevEdit)>, reload: bool, user: bool,
    ) -> KernelResult<Value> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        self.authoring_gate(false)?;
        let me = self.arc()?;
        tokio::task::spawn_blocking(move || {
            let guard = me.reload_lock.lock().unwrap();
            let name = dev_name(&name)?;
            let current = me.dev_folder(name, true)?;
            if edits.is_empty() {
                return Err(KernelError::bad_request("Give at least one file."));
            }
            let reason = match edits.as_slice() {
                [(path, DevEdit::Delete)] => format!("before delete {path}"),
                [(path, _)] => format!("before write {path}"),
                many => format!("before changing {} files", many.len()),
            };
            let draft = new_plugin_stage(current.parent().unwrap())?;
            let result = (|| {
                copy_dev_tree(&current, &draft, name)?;
                let mut files = Vec::new();
                let (mut pages, mut engine, mut structural) = (Vec::new(), false, false);
                for (path, edit) in edits {
                    let (path, target) = dev_target(&draft, &path)?;
                    if target.is_dir() {
                        return Err(KernelError::bad_request(format!("'{path}' is a folder.")));
                    }
                    let ext = dev_extension(&path);
                    let page_edit = ext == "css" || (ext == "js" && path.starts_with("ui/"));
                    let engine_edit = ext == "toml" || (!path.starts_with("ui/") && matches!(ext.as_str(), "js" | "json"));
                    let mut entry = json!({"path": path});
                    let bytes = match edit {
                        DevEdit::Write(content) => dev_content(&path, &content)?,
                        DevEdit::Delete => {
                            if !target.is_file() {
                                return Err(no_dev_file(name, &path));
                            }
                            fs::remove_file(&target).map_err(plugin_io)?;
                            entry["deleted"] = json!(true);
                            files.push(entry);
                            structural = true;
                            continue;
                        }
                        DevEdit::Move { to } => {
                            let (to, to_target) = dev_target(&draft, &to)?;
                            if !target.is_file() {
                                return Err(no_dev_file(name, &path));
                            }
                            if to_target.exists() {
                                return Err(KernelError::new(ErrorCode::Conflict, format!("'{to}' already exists in '{name}'.")));
                            }
                            if let Some(parent) = to_target.parent() {
                                fs::create_dir_all(parent).map_err(plugin_io)?;
                            }
                            fs::rename(&target, &to_target).map_err(plugin_io)?;
                            entry["moved_to"] = json!(to);
                            files.push(entry);
                            structural = true;
                            continue;
                        }
                        DevEdit::Patch(patches) => {
                            if ext == "png" {
                                return Err(KernelError::bad_request(format!("'{path}' is an image: write it again instead of patching it.")));
                            }
                            let mut content = read_dev_text(name, &path, &target)?;
                            let mut counts = Vec::new();
                            for (index, patch) in patches.iter().enumerate() {
                                let at = |message: String| format!("Edit {}: {message}", index + 1);
                                if patch.target.is_empty() {
                                    return Err(KernelError::bad_request(at("Target text cannot be empty.".into())));
                                }
                                let count = content.matches(&patch.target).count();
                                if count == 0 {
                                    return Err(KernelError::not_found(at(format!("Target text not found in '{path}'."))));
                                }
                                if count > 1 && !patch.all {
                                    return Err(KernelError::new(ErrorCode::Conflict, at(format!(
                                        "Target text matched {count} times in '{path}'. Provide more context or set replace_all=True."
                                    ))));
                                }
                                // Bound the result before allocating it (many short matches can expand enormously).
                                let size = (content.len() - count * patch.target.len()).saturating_add(count.saturating_mul(patch.replacement.len()));
                                if size as u64 > DEV_FILE_BYTES {
                                    return Err(dev_size_error(&path));
                                }
                                content = content.replace(&patch.target, &patch.replacement);
                                counts.push(count);
                            }
                            entry["replacements"] = json!(counts);
                            content.into_bytes()
                        }
                    };
                    if bytes.len() as u64 > DEV_FILE_BYTES {
                        return Err(dev_size_error(&path));
                    }
                    atomic_write_bytes(&target, &bytes)?;
                    entry["bytes"] = json!(bytes.len());
                    entry["written"] = json!(true);
                    files.push(entry);
                    if page_edit {
                        pages.push(path);
                    } else if engine_edit {
                        engine = true;
                    }
                }
                check_dev_budget(&draft, name)?;
                let snapshot = snapshot_dev(&current, &reason)?;
                // The answer carries the same check as plugin.check: a deleted or moved file can still be named
                // by the manifest or a page, and a page edit can change what the plugin offers.
                let check = if reload { me.check_dev_draft(name, &draft)? } else { Value::Null };
                let rolled_back = check["ok"] == false;
                let paths = files.iter().filter_map(|file| file["path"].as_str()).collect::<Vec<_>>().join(", ");
                // `files` is what changed in the plugin: nothing when the check refused the edit.
                let changed = if rolled_back { Vec::new() } else { files };
                let mut answer = json!({"ok": !rolled_back, "name": name, "path": paths, "files": changed,
                    "reloaded": false, "rolled_back": rolled_back, "snapshot_id": snapshot, "check": check});
                if rolled_back {
                    answer["error"] = check["errors"][0]["message"].clone();
                    me.emit_changed();
                    return Ok(answer);
                }
                let deferred = (!reload).then_some(draft.as_path());
                me.publish_dev_edit(name, &draft, &current, true, || {
                    if user { me.set_deferred(name, deferred) } else { me.record_agent_write(name, &current, Some(&current), deferred) }
                })?;
                drop(guard);
                if reload || !user {
                    me.load_all()?;
                    let info = me.info(name)?;
                    let waiting = info.approval.as_ref().is_some_and(|p| p["permissions"].as_array().is_some_and(|p| !p.is_empty()));
                    answer["reloaded"] = json!(reload && !waiting && (!pages.is_empty() || structural || (engine && info.loaded)));
                    if let Some(approval) = approval_answer(&info).filter(|_| waiting) {
                        answer["approval"] = approval;
                    }
                } else {
                    me.emit_changed();
                }
                Ok(answer)
            })();
            retire_plugin_folder(&draft);
            result
        }).await.map_err(|e| KernelError::internal(format!("Writing the developer file failed: {e}")))?
    }

    pub async fn dev_revert(&self, name: String, snapshot_id: Option<String>, user: bool) -> KernelResult<Value> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        self.authoring_gate(user)?;
        let me = self.arc()?;
        tokio::task::spawn_blocking(move || {
            let guard = me.reload_lock.lock().unwrap();
            let name = dev_name(&name)?;
            let current = me.dev_folder(name, false)?;
            let snapshot = pick_snapshot(&current, name, snapshot_id.as_deref())?;
            let draft = new_plugin_stage(current.parent().unwrap())?;
            let result = (|| {
                let tree = snapshot.join("files");
                let source = if tree.is_dir() { tree.as_path() } else { snapshot.as_path() };
                copy_dev_tree(source, &draft, name)?;
                let files = check_dev_budget(&draft, name)?.into_keys().collect::<Vec<_>>();
                me.keep_library_users(name, Some(&draft))?;
                me.publish_dev_edit(name, &draft, &current, current.is_dir(), || {
                    if user { me.set_deferred(name, None) } else { me.record_agent_write(name, &current, Some(&current), None) }
                })?;
                retire_plugin_folder(&snapshot);
                drop(guard);
                me.load_all()?;
                let info = me.info(name)?;
                let pending = info.approval.as_ref().is_some_and(|p| p["permissions"].as_array().is_some_and(|p| !p.is_empty()));
                let mut answer = json!({"ok": true, "name": name, "reverted_to": snapshot.file_name().and_then(|name| name.to_str()),
                    "reloaded": info.loaded && !pending, "snapshots_remaining": info.snapshot_count, "files": files});
                if let Some(approval) = approval_answer(&info) {
                    answer["approval"] = approval;
                }
                Ok(answer)
            })();
            retire_plugin_folder(&draft);
            result
        }).await.map_err(|e| KernelError::internal(format!("Reverting the developer plugin failed: {e}")))?
    }

    /// Delete a developer plugin. A snapshot goes first so `dev_revert` can bring it back.
    pub async fn dev_remove(&self, name: &str, user: bool) -> KernelResult<Value> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        self.authoring_gate(user)?;
        let me = self.arc()?;
        let name = dev_name(name)?.to_owned();
        tokio::task::spawn_blocking(move || {
            let reload = me.reload_lock.lock().unwrap();
            let dest = me.dev_folder(&name, true)?;
            let (originals, _) = discover_plugin_folders(&me.plugin_dirs[..2]);
            if originals.contains_key(&name) {
                return Err(KernelError::bad_request(format!(
                    "'{name}' is a copy of a bundled or added plugin. Only the user can restore the original in Plugins."
                )));
            }
            me.keep_library_users(&name, None)?;
            let snapshot = snapshot_dev(&dest, "before remove")?;
            let aside = unique_tmp_path(&dest.with_file_name(".del"));
            rename_dev(&dest, &aside)?;
            retire_plugin_folder(&aside);
            drop(reload);
            me.jobs.cancel_owner(&format!("plugin:{name}"));
            me.load_all()?;
            Ok(json!({"ok": true, "name": name, "removed": true, "snapshot_id": snapshot,
                "undo": "plugin.revert brings it back"}))
        }).await.map_err(|e| KernelError::internal(format!("Removing the developer plugin failed: {e}")))?
    }

    pub async fn approve_dev(&self, name: String, snapshot: String) -> KernelResult<Value> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        self.authoring_gate(true)?;
        let me = self.arc()?;
        tokio::task::spawn_blocking(move || {
            let guard = me.reload_lock.lock().unwrap();
            let name = dev_name(&name)?;
            let folder = me.dev_folder(name, true)?;
            let (revision, cache) = cache_dev_revision(&folder, name, &folder)?;
            if revision != snapshot {
                return Err(KernelError::stale("This plugin changed. Review the current snapshot in Plugins."));
            }
            let check = me.check_dev_draft(name, &cache)?;
            if check["ok"] != true {
                return Err(KernelError::bad_request(check["errors"][0]["message"].as_str().unwrap_or("Plugin check failed.")));
            }
            let manifest = load_manifest(&cache, false)?;
            {
                let mut inner = me.inner.write().unwrap();
                if !inner.state.authoring.contains_key(name) {
                    return Err(KernelError::not_found("This plugin has no AI edits to approve."));
                }
                me.save_state(&mut inner, |state| {
                    let authoring = state.authoring.get_mut(name).unwrap();
                    authoring.approved = Some(revision);
                    authoring.permissions = manifest.permissions;
                    state.deferred.remove(name);
                })?;
            }
            drop(guard);
            me.load_all()?;
            Ok(me.listing())
        }).await.map_err(|e| KernelError::internal(format!("Approving the developer plugin failed: {e}")))?
    }

    fn set_deferred(&self, name: &str, draft: Option<&Path>) -> KernelResult<()> {
        let revision = draft.map(dev_revision).transpose()?;
        let mut inner = self.inner.write().unwrap();
        if inner.state.deferred.get(name) != revision.as_ref() {
            self.save_state(&mut inner, |state| set_deferred_revision(state, name, revision))?;
        }
        Ok(())
    }

    /// Persist provenance before publishing the tree. A concurrent reload or a restart must never
    /// see agent-written files without their policy. Restore the previous state on a failed rename.
    fn publish_dev_edit(
        &self, name: &str, draft: &Path, dest: &Path, replace: bool,
        configure: impl FnOnce() -> KernelResult<()>,
    ) -> KernelResult<()> {
        let before = self.inner.read().unwrap().state.clone();
        match configure().and_then(|()| publish_dev(draft, dest, replace)) {
            Ok(saved) => {
                if let Some(saved) = saved {
                    retire_plugin_folder(&saved);
                }
                Ok(())
            }
            Err(error) => {
                let mut inner = self.inner.write().unwrap();
                self.save_state(&mut inner, |state| {
                    state.on = before.on;
                    state.off = before.off;
                    state.authoring = before.authoring;
                    set_deferred_revision(state, name, before.deferred.get(name).cloned());
                })?;
                Err(error)
            }
        }
    }

    fn record_agent_write(&self, name: &str, folder: &Path, baseline: Option<&Path>, deferred: Option<&Path>) -> KernelResult<()> {
        let mut inner = self.inner.write().unwrap();
        let mut entry = if let Some(entry) = inner.state.authoring.get(name) {
            entry.clone()
        } else {
            let mut entry = AuthoringState::default();
            let live = inner.loaded.get(name);
            if let Some(baseline) = live.map(|lp| lp.manifest.folder.as_path()).or(baseline).filter(|p| p.is_dir()) {
                let (revision, cache) = cache_dev_revision(folder, name, baseline)?;
                if let Ok(manifest) = load_manifest(&cache, false) {
                    entry.permissions = manifest.permissions;
                    if live.is_some() {
                        entry.active = Some(revision);
                    }
                }
            }
            if let Some(live) = live {
                entry.permissions = live.manifest.permissions.clone();
            }
            entry
        };
        entry.approved = None;
        let deferred = deferred.map(dev_revision).transpose()?;
        self.save_state(&mut inner, |state| {
            state.authoring.insert(name.to_owned(), entry);
            set_deferred_revision(state, name, deferred);
        })
    }

    pub fn dev_check(&self, name: &str) -> KernelResult<Value> {
        self.authoring_gate(false)?;
        let _reload = self.reload_lock.lock().unwrap();
        let name = dev_name(name)?;
        self.check_dev_draft(name, &self.dev_folder(name, true)?)
    }

    fn check_dev_draft(&self, name: &str, draft: &Path) -> KernelResult<Value> {
        let mut errors = Vec::new();
        let mut warnings = Vec::new();
        let mut actions = Vec::new();
        let mut screens = Vec::new();
        let mut hooks = Vec::new();
        let mut structure = None;
        let mut lint_input = None;
        let manifest = load_manifest(draft, false).and_then(|manifest| {
            if manifest.name != name {
                return Err(KernelError::bad_request("The manifest name must still match the plugin's folder."));
            }
            Ok(manifest)
        });
        match manifest {
            Err(error) => errors.push(dev_diagnostic("plugin.toml", None, &error.message)),
            Ok(manifest) => {
                let files: Vec<String> = check_dev_budget(draft, name)?.into_keys().collect();
                for rel in &files {
                    check_dev_source(draft, rel, &mut errors, &mut warnings)?;
                }
                lint_input = Some((files, manifest.drawers.clone()));
                let libs = libraries(self.inner.read().unwrap().loaded.values());
                let entry = if manifest.library { "plugin.toml" } else { manifest.main.as_str() };
                match self.prepare_plugin(&manifest, None, &self.limits(), &libs) {
                    Err(error) => errors.push(dev_diagnostic(error.extra.get("file").and_then(Value::as_str).unwrap_or(entry),
                        error.extra.get("line").and_then(Value::as_u64),
                        error.message.lines().next().unwrap_or(&error.message))),
                    Ok(candidate) => {
                        let action_error = self.validate_dev_actions(&candidate, &libs)
                            .and_then(|()| self.check_library_users(&candidate)).err();
                        let mut plugins = self.inner.read().unwrap().loaded.values()
                            .filter(|plugin| plugin.manifest.name != name).cloned().collect::<Vec<_>>();
                        plugins.push(Arc::clone(&candidate));
                        plugins.sort_by(|a, b| a.manifest.name.cmp(&b.manifest.name));
                        let mut stage_errors = HashMap::new();
                        let (stage, _) = self.stage(&plugins, &mut stage_errors);
                        candidate.close();
                        // A library's pages are the pages that load its files.
                        let missing = stage.pages.iter().filter(|page| page.owner == manifest.owner()
                                || (manifest.library && page.libraries.iter().any(|(library, _)| library == name)))
                            .flat_map(|page| page.scripts.iter().chain(&page.styles).map(move |file| (page, file)))
                            .find(|(page, file)| !self.frames.page_file_exists(page, file));
                        let missing_req = manifest.requires.iter()
                            .find(|req| !plugins.iter().any(|p| p.manifest.name == **req));
                        let error = action_error.map(|err| err.message)
                            .or_else(|| missing_req.map(|req| format!("Requires plugin '{req}', which is not enabled.")))
                            .or_else(|| stage_errors.remove(name))
                            .or_else(|| stage_errors.into_iter().min_by(|a, b| a.0.cmp(&b.0))
                                .map(|(owner, reason)| format!("This plugin conflicts with '{owner}': {reason}")))
                            .or_else(|| missing.map(|(page, file)| if page.plugin == name {
                                format!("Page file '{file}' is missing.")
                            } else {
                                format!("A page of '{}' loads '{file}', which this change leaves missing.", page.plugin)
                            }))
                            .or_else(|| stage.registry.validate().err().map(|err| err.message));
                        if let Some(error) = error {
                            errors.push(dev_diagnostic(entry, None, &error));
                        } else {
                            let owner = manifest.owner();
                            structure = Some(super::lint::Structure {
                                pages: stage.pages.iter().filter(|page| page.owner == owner).map(|page| super::lint::PageFacts {
                                    id: page.id.clone(), slot: page.slot.clone(),
                                    scripts: page.scripts.clone(), styles: page.styles.clone(),
                                }).collect(),
                                actions: stage.registry.actions.values().filter(|a| a.owner == owner)
                                    .map(|a| (a.id.clone(), !a.http.is_empty())).collect(),
                                library: manifest.library,
                            });
                            actions = stage.registry.actions.values().filter(|a| a.owner == owner).map(|a| a.id.clone()).collect();
                            screens = stage.registry.screens.values().filter(|s| s.owner == owner).map(|s| s.id.clone()).collect();
                            hooks = stage.registry.hooks.iter().filter(|(_, hs)| hs.iter().any(|h| h.owner == owner))
                                .map(|(id, _)| id.clone()).collect();
                        }
                    }
                }
            }
        }
        if let Some((files, drawers)) = lint_input {
            super::lint::check(draft, &files, structure.as_ref(), &drawers, &mut errors, &mut warnings);
        }
        actions.sort();
        screens.sort();
        hooks.sort();
        Ok(json!({"ok": errors.is_empty(), "name": name, "errors": errors, "warnings": warnings,
            "actions": actions, "screens": screens, "hooks": hooks}))
    }

    /// `libs` are the libraries the candidate loads with; at startup none are in `loaded` yet.
    fn validate_dev_actions(&self, candidate: &LoadedPlugin, libs: &HashMap<String, Arc<LoadedPlugin>>) -> KernelResult<()> {
        let name = &candidate.manifest.name;
        let prefix = format!("{}.", name.replace('-', "_"));
        let Some(actions) = candidate.decl["actions"].as_object() else { return Ok(()); };
        let mut outside = actions.keys().filter(|id| !id.starts_with(&prefix)).peekable();
        if outside.peek().is_some() {
            // A fork keeps the original plugin's existing action IDs, including actions whose
            // public names predate this namespace. New IDs follow the same rule in every draft.
            let (originals, _) = discover_plugin_folders(&self.plugin_dirs[..2]);
            let original = originals.get(name).and_then(|found| found.manifest.as_ref().ok())
                .and_then(|manifest| self.prepare_plugin(manifest, None, &self.limits(), libs).ok());
            for id in outside {
                if !original.as_ref().and_then(|lp| lp.decl["actions"].as_object()).is_some_and(|a| a.contains_key(id)) {
                    return Err(KernelError::bad_request(format!("its action '{id}' must start with '{prefix}'")));
                }
            }
        }
        if let Some((id, _)) = actions.iter().find(|(_, action)| fn_ref(action.get("run")).is_none()) {
            return Err(KernelError::bad_request(format!("its action '{id}' needs a run function.")));
        }
        Ok(())
    }

    /// Refuse to undo or remove a library that loaded plugins require, when they would no longer load:
    /// `draft` is what it would become (`None` when removed).
    fn keep_library_users(&self, name: &str, draft: Option<&Path>) -> KernelResult<()> {
        let mut users = {
            let inner = self.inner.read().unwrap();
            if !inner.loaded.get(name).is_some_and(|lp| lp.manifest.library) {
                return Ok(());
            }
            inner.loaded.values().filter(|lp| lp.manifest.requires.iter().any(|req| req == name))
                .map(|lp| format!("'{}'", lp.manifest.name)).collect::<Vec<_>>()
        };
        if users.is_empty() {
            return Ok(());
        }
        users.sort();
        match draft.filter(|draft| load_manifest(draft, false).is_ok_and(|manifest| manifest.library)) {
            None => Err(KernelError::bad_request(format!("{} {} the library '{name}'.", users.join(", "),
                if users.len() == 1 { "requires" } else { "require" }))),
            Some(draft) => {
                let check = self.check_dev_draft(name, draft)?;
                match check["ok"] == false {
                    true => Err(KernelError::bad_request(check["errors"][0]["message"].as_str().unwrap_or("A plugin that requires it no longer loads.").to_owned())),
                    false => Ok(()),
                }
            }
        }
    }

    /// Every loaded plugin that requires `library` still loads with this version of it.
    fn check_library_users(&self, library: &Arc<LoadedPlugin>) -> KernelResult<()> {
        if !library.manifest.library {
            return Ok(());
        }
        let loaded = self.inner.read().unwrap().loaded.clone();
        let mut libs = libraries(loaded.values());
        libs.insert(library.manifest.name.clone(), Arc::clone(library));
        let mut users: Vec<_> = loaded.values().filter(|lp| lp.manifest.requires.contains(&library.manifest.name)).collect();
        users.sort_by(|a, b| a.manifest.name.cmp(&b.manifest.name));
        for user in users {
            let candidate = self.prepare_revision(&user.manifest, None, &self.limits(), user.revision.clone(), user.agent_authored, &libs)
                .map_err(|err| KernelError::bad_request(format!(
                    "'{}' doesn't load with this change: {}", user.manifest.name, err.message.lines().next().unwrap_or(&err.message)
                )))?;
            candidate.close();
        }
        Ok(())
    }

    fn save_state(&self, inner: &mut PluginStoreInner, edit: impl FnOnce(&mut PluginState)) -> KernelResult<()> {
        let mut state = inner.state.clone();
        edit(&mut state);
        atomic_write_json(&self.state_file, &json!(state))?;
        inner.state = state;
        Ok(())
    }

    /// Invoke a declared JS function inside `owner`'s QuickJS engine with a fresh per-call
    /// `BlobStore`, cleared and dropped as soon as the call finishes.
    #[allow(clippy::too_many_arguments)]
    pub async fn invoke_fn(
        &self,
        owner: &str,
        fn_ref: &str,
        args: Vec<Value>,
        buffers: Buffers,
        env: CallEnv,
        depth: usize,
        cancel: CancelToken,
        progress: Option<ProgressFn>,
    ) -> KernelResult<(Value, Buffers)> {
        let (val, bufs, blobs) = self
            .call_plugin(owner, fn_ref, args, buffers, env, depth, cancel, progress, BlobStore::new())
            .await?;
        drop(blobs);
        Ok((val, bufs))
    }

    /// Invoke a declared JS function for a call already running in a plugin (`ctx.call`, hooks):
    /// blob handles in `args` move from the caller's store into the callee's own (under the
    /// callee's ids), and handles in the answer move back into the caller's store (under the
    /// caller's ids: a handle the caller passed comes back as the caller's own id). The callee
    /// shares the caller's Stop and progress.
    #[allow(clippy::too_many_arguments)]
    pub async fn invoke_fn_scoped(
        &self,
        owner: &str,
        fn_ref: &str,
        args: Vec<Value>,
        buffers: Buffers,
        env: CallEnv,
        depth: usize,
        caller: &Arc<CallScope>,
    ) -> KernelResult<(Value, Buffers)> {
        let mut args = Value::Array(args);
        let mut child = BlobStore::new();
        let mut forward = HashMap::new();
        let mut reverse = HashMap::new();
        {
            let parent = caller.blobs.lock().unwrap();
            transfer_forward(&mut args, &parent, &mut child, &mut forward, &mut reverse)?;
        }
        let Value::Array(args) = args else { unreachable!() };
        let (mut val, bufs, child) = self
            .call_plugin(
                owner,
                fn_ref,
                args,
                buffers,
                env,
                depth,
                Arc::clone(&caller.cancel),
                caller.progress.clone(),
                child,
            )
            .await?;
        {
            let mut parent = caller.blobs.lock().unwrap();
            transfer_back(&mut val, &child, &mut parent, &reverse)?;
        }
        Ok((val, bufs))
    }

    /// One call into a plugin, with its limits, Stop and failure handling.
    #[allow(clippy::too_many_arguments)]
    /// Resolve plugin presence predicates before entering an engine. Synchronous
    /// artifact reads can then consume the same project snapshot without re-entering QuickJS.
    pub(crate) fn artifact_presence<'a>(
        &'a self, project: &'a crate::OpenProject, variant: Option<&'a str>, caller: &'a CallEnv,
        depth: usize, cancel: CancelToken,
    ) -> futures_util::future::BoxFuture<'a, HashMap<String, bool>> {
        Box::pin(async move {
            let predicates = {
                let registry = self.services.state.registry.read().unwrap();
                registry.artifacts.values().filter_map(|artifact| {
                    let applies = artifact.kinds.as_ref().is_none_or(|kinds| kinds.contains(&project.doc.kind));
                    let callback = artifact.present_fn.as_ref()?;
                    applies.then(|| (artifact.id.clone(), artifact.owner.clone(), callback.clone()))
                }).collect::<Vec<_>>()
            };
            let mut presence = HashMap::new();
            for (id, owner, callback) in predicates {
                if cancel.load(Ordering::SeqCst) || depth > MAX_CALL_DEPTH {
                    break;
                }
                let mut env = CallEnv::reading(project.clone());
                env.perms = caller.perms.clone();
                env.meta = caller.meta.clone();
                env.authored_chain = caller.authored_chain;
                env.artifact_presence = Some(Arc::new(HashMap::new()));
                let result = self.invoke_fn(&owner, &callback, vec![json!(variant)], Vec::new(),
                    env, depth, Arc::clone(&cancel), None).await;
                let present = match result {
                    Ok((Value::Bool(value), _)) => value,
                    Ok(_) => {
                        self.log_message(&owner, &format!("Artifact '{id}' presence must return true or false."));
                        false
                    }
                    Err(error) => {
                        self.log_message(&owner, &format!("Artifact '{id}' presence failed: {error}"));
                        false
                    }
                };
                presence.insert(id, present);
            }
            presence
        })
    }

    async fn call_plugin(
        &self,
        owner: &str,
        fn_ref: &str,
        args: Vec<Value>,
        buffers: Buffers,
        mut env: CallEnv,
        depth: usize,
        cancel: CancelToken,
        progress: Option<ProgressFn>,
        blobs: BlobStore,
    ) -> KernelResult<(Value, Buffers, BlobStore)> {
        let plugin_name = owner.strip_prefix("plugin:").unwrap_or(owner).to_string();
        let lp = env.plugin.take().or_else(|| self.pin(owner)).ok_or_else(|| {
            KernelError::unavailable(format!("Plugin '{plugin_name}' is not loaded."))
        })?;
        if lp.closed.load(Ordering::SeqCst) {
            return Err(KernelError::unavailable(format!("{} was turned off.", lp.manifest.title)));
        }
        if lp.agent_authored {
            env.as_agent();
        }
        if cancel.load(Ordering::SeqCst) {
            return Err(stopped());
        }
        if env.artifact_presence.is_none() {
            if let Some(project) = env.project.clone().or_else(|| self.services.state.current_project()) {
                let presence = self.artifact_presence(&project, project.doc.active_variant.as_deref(),
                    &env, depth + 1, Arc::clone(&cancel)).await;
                env.artifact_presence = Some(Arc::new(presence));
            }
        }
        let limits = self.limits();
        let (budget_ms, wait_limit) = self.call_limits(owner, fn_ref, &limits);
        let live = self.live_engine(&lp, &limits).await?;
        let engine = Arc::clone(&live.engine);

        let call_id = self.next_call_id.fetch_add(1, Ordering::SeqCst);
        // The call's own Stop: the caller's Stop reaches it at the next poll, and it is set when the
        // call ends, so the host work it started (nested calls, GPU, LLM) stops with it.
        let scope = CallScope::new(call_id, fn_ref, env, depth, Arc::new(AtomicBool::new(false)), progress, blobs);
        let mut end = CallEnd::new(&lp, &live, &scope);
        // Its host work may run that long after the call asked it to stop.
        let grace = limits.stop_grace + Duration::from_secs(1);

        let args_json = Value::Array(args).to_string();
        let fn_ref_owned = fn_ref.to_string();
        let call_engine = Arc::clone(&engine);
        // The blocking Engine::call runs on tokio's blocking pool so async host calls can progress.
        let mut handle = tokio::task::spawn_blocking(move || {
            call_engine.call(&fn_ref_owned, &args_json, buffers, call_id, Some(budget_ms))
        });

        let mut ticker = tokio::time::interval(POLL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut own = Duration::ZERO;
        let mut last = Instant::now();
        let mut asked: Option<(StopAsked, Instant)> = None;
        let joined = loop {
            tokio::select! {
                joined = &mut handle => break joined,
                _ = ticker.tick() => {
                    let now = Instant::now();
                    let dt = now - last;
                    last = now;
                    if cancel.load(Ordering::SeqCst) {
                        scope.cancel.store(true, Ordering::SeqCst);
                    }
                    match asked {
                        None if cancel.load(Ordering::SeqCst) => {
                            engine.cancel(call_id);
                            asked = Some((StopAsked::Cancelled, now));
                        }
                        None => {
                            if !engine.waiting_on_host(call_id) || scope.sleeping.load(Ordering::SeqCst) > 0 {
                                own += dt;
                            }
                            if own > wait_limit {
                                engine.cancel(call_id);
                                scope.cancel.store(true, Ordering::SeqCst);
                                asked = Some((StopAsked::WaitLimit, now));
                            }
                        }
                        Some((_, since)) if now - since > limits.stop_grace => {
                            // It doesn't answer Stop (a sync host function keeps it): its engine is
                            // closed without waiting for that, and made again on the next call.
                            engine.close_without_waiting();
                            end.settle(grace).await;
                            return Err(self.problem(&lp, ErrorCode::PluginFailed, "it stopped responding to Stop"));
                        }
                        Some(_) => {}
                    }
                }
            }
        };
        end.running = false;
        end.settle(grace).await;
        let returned_blobs = live.host.take_scope_blobs(call_id);
        let result = joined.map_err(|e| KernelError::internal(format!("Plugin task failed: {e}")))?;

        let err = match result {
            Ok((json_str, out_bufs)) => {
                let val: Value = serde_json::from_str(&json_str).unwrap_or(Value::Null);
                return Ok((val, out_bufs, returned_blobs));
            }
            Err(e) => e,
        };
        drop(returned_blobs);
        let title = lp.manifest.title.clone();
        // Engines left dead by any of these are made again on the next call (`live_engine`).
        Err(match err {
            EngineError::Cancelled => match asked {
                Some((StopAsked::WaitLimit, _)) if !cancel.load(Ordering::SeqCst) => self.problem(
                    &lp,
                    ErrorCode::TooLong,
                    &format!("it waited more than {} s for something that never came", secs(wait_limit)),
                ),
                _ => stopped(),
            },
            EngineError::TimeLimit => self.problem(
                &lp,
                ErrorCode::TooLong,
                &format!("it ran for more than {} s", secs(Duration::from_millis(budget_ms))),
            ),
            EngineError::Memory => self.problem(
                &lp,
                ErrorCode::PluginFailed,
                &format!("it needed more than {} MB of memory", limits.memory_bytes / (1024 * 1024)),
            ),
            EngineError::Dead if lp.closed.load(Ordering::SeqCst) => {
                KernelError::unavailable(format!("{title} was turned off."))
            }
            EngineError::Dead => self.problem(&lp, ErrorCode::PluginFailed, "its engine stopped working"),
            EngineError::Thrown { json: Some(raw), message, .. } => {
                match serde_json::from_str::<Map<String, Value>>(&raw) {
                    Ok(fields) => {
                        let window = depth == 0 && scope.env.meta.as_ref().is_some_and(|meta| {
                            meta.actor.as_deref().is_some_and(|actor| actor.eq_ignore_ascii_case("ui"))
                                || (meta.actor.is_none() && meta.path.as_deref().is_some_and(|path| {
                                    path.starts_with("/api/plugins/") || path.starts_with("/api/lite/plugins/")
                                }))
                        });
                        let reg = self.services.state.registry.read().unwrap();
                        let exporter = fields.get("exporter").and_then(Value::as_str)
                            .filter(|id| reg.exporters.contains_key(*id));
                        plugin_action_error(&fields, window, exporter)
                    }
                    Err(_) => plugin_code_error(&title, &message),
                }
            }
            EngineError::Thrown { message, .. } => plugin_code_error(&title, &message),
            EngineError::Reentrant => plugin_code_error(&title, &EngineError::Reentrant.to_string()),
        })
    }

    /// JavaScript budget and wait limit of a call, from what it calls: an action (declared `long`
    /// or not), a route, a method, a hook or an exporter.
    fn call_limits(&self, owner: &str, fn_ref: &str, limits: &PluginLimits) -> (u64, Duration) {
        let section = fn_ref.trim_start_matches('/').split('/').next().unwrap_or("");
        match section {
            "actions" => {
                let long = self
                    .services
                    .state
                    .registry
                    .read()
                    .unwrap()
                    .actions
                    .values()
                    .any(|a| a.long && a.owner == owner && a.handler_fn.as_deref() == Some(fn_ref));
                if long {
                    (limits.long_ms, limits.wait_long)
                } else {
                    (limits.call_ms, limits.wait_action)
                }
            }
            "hooks" | "exporters" => (limits.call_ms, limits.wait_hook),
            _ => (limits.call_ms, limits.wait_action),
        }
    }

    /// The plugin's engine, made again (same files, same declaration, a host of its own) when it
    /// died while the plugin stayed on.
    async fn live_engine(&self, lp: &Arc<LoadedPlugin>, limits: &PluginLimits) -> KernelResult<Live> {
        let live = lp.live();
        if !live.engine.is_dead() {
            return Ok(live);
        }
        if lp.closed.load(Ordering::SeqCst) {
            return Err(KernelError::unavailable(format!("{} was turned off.", lp.manifest.title)));
        }
        let lp = Arc::clone(lp);
        let limits = limits.clone();
        let services = self.services.clone();
        tokio::task::spawn_blocking(move || {
            let _guard = lp.revive.lock().unwrap();
            let current = lp.live();
            if !current.engine.is_dead() {
                return Ok(current); // another call made it meanwhile
            }
            let (live, _) = start_engine(&lp.manifest, &lp.files, &lp.wasm_files, &services, &limits)?;
            *lp.live.write().unwrap() = live.clone();
            if lp.closed.load(Ordering::SeqCst) {
                live.engine.close(); // closed while it was made
                return Err(KernelError::unavailable(format!("{} was turned off.", lp.manifest.title)));
            }
            Ok(live)
        })
        .await
        .map_err(|e| KernelError::internal(format!("Plugin task failed: {e}")))?
    }

    /// A call's problem: kept in the plugin's status (the last `MAX_PROBLEMS`), and the call's
    /// error. The plugin stays on.
    fn problem(&self, lp: &LoadedPlugin, code: ErrorCode, reason: &str) -> KernelError {
        {
            let mut all = self.problems.lock().unwrap();
            let list = all.entry(lp.manifest.name.clone()).or_default();
            list.push(PluginProblem { when: utc_now_iso(), reason: reason.to_string() });
            if list.len() > MAX_PROBLEMS {
                list.remove(0);
            }
        }
        let title = &lp.manifest.title;
        let message = match code {
            ErrorCode::TooLong => format!("{title} took too long: {reason}."),
            _ => format!("{title} stopped: {reason}."),
        };
        KernelError::new(code, message)
    }

    /// Invoke all hooks registered on `stage` in topological `after`/`before` order, threading
    /// payload values, `$buf` binary buffers, and zero-copy `$blob` handles across plugins. The
    /// hooks run in `env`: the caller's, within its permission ceiling.
    pub async fn run_hooks_with_scope(
        &self,
        stage: &str,
        mut payload: Value,
        mut buffers: Buffers,
        caller_scope: Arc<CallScope>,
        env: CallEnv,
    ) -> KernelResult<(Value, Buffers)> {
        let next_depth = caller_scope.depth + 1;
        if next_depth > MAX_CALL_DEPTH {
            return Err(KernelError::bad_request(format!(
                "Plugin call depth limit ({MAX_CALL_DEPTH}) exceeded while running hooks for '{stage}'."
            )));
        }
        let (hooks, continue_on_error) = {
            let reg = self.services.state.registry.read().unwrap();
            let hooks = reg.hooks_for(stage)
                .into_iter()
                .map(|h| (h.owner.clone(), h.handler_fn.clone()))
                .collect::<Vec<_>>();
            (hooks, reg.stages.get(stage).is_some_and(|stage| stage.continue_on_error))
        };
        for (owner, fn_opt) in hooks {
            if caller_scope.cancel.load(Ordering::SeqCst) {
                return Err(stopped());
            }
            let Some(fn_ref) = fn_opt else {
                continue;
            };
            match self
                .invoke_fn_scoped(
                    &owner,
                    &fn_ref,
                    vec![payload.clone()],
                    buffers.clone(),
                    env.clone(),
                    next_depth,
                    &caller_scope,
                )
                .await
            {
                Ok((next_val, next_bufs)) if !next_val.is_null() => {
                    payload = next_val;
                    buffers = next_bufs;
                }
                Ok(_) => {}
                Err(error) if error.code == ErrorCode::Cancelled || caller_scope.cancel.load(Ordering::SeqCst) => {
                    return Err(stopped());
                }
                Err(error) if continue_on_error => eprintln!("Plugin {owner} failed its '{stage}' hook: {error}"),
                Err(error) => return Err(error),
            }
        }
        Ok((payload, buffers))
    }

    /// Run exporter `id` (any loaded plugin's) on `payload` = `{model, options}`: its `run(ctx, model, options)` gets the caller's environment, and its answer
    /// (`{file name: bytes}`) comes back as it is. `options` are checked against its schema.
    pub async fn run_exporter_with_scope(
        &self,
        id: &str,
        payload: Value,
        buffers: Buffers,
        caller_scope: Arc<CallScope>,
        env: CallEnv,
    ) -> KernelResult<(Value, Buffers)> {
        let next_depth = caller_scope.depth + 1;
        if next_depth > MAX_CALL_DEPTH {
            return Err(KernelError::bad_request(format!(
                "Plugin call depth limit ({MAX_CALL_DEPTH}) exceeded while running exporter '{id}'."
            )));
        }
        let exporter = {
            let reg = self.services.state.registry.read().unwrap();
            reg.exporters
                .get(id)
                .filter(|e| !reg.disabled_owners.contains(&e.owner))
                .cloned()
        };
        let Some(exporter) = exporter else {
            let have: Vec<String> = self.services.state.registry.read().unwrap().exporters.keys().cloned().collect();
            let have = if have.is_empty() { "none".to_string() } else { have.join(", ") };
            return Err(KernelError::bad_request(format!(
                "No export format '{id}'. There are: {have}."
            ))
            .with_field("exporters"));
        };
        let mut options = payload.get("options").cloned().unwrap_or_else(|| json!({}));
        if let Some(schema) = &exporter.options_schema {
            options = crate::registry::jschema::validate(schema, &options, true, &HashSet::new(), "options")
                .map_err(|e| {
                    KernelError::bad_request(format!("Options for {}: {}.", exporter.label, e.problems.join("; ")))
                        .with_field("exporter_options")
                })?;
        }
        let Some(fn_ref) = exporter.handler_fn.clone() else {
            return Err(KernelError::bad_request(format!("The {} export has no run function.", exporter.label)));
        };
        let model = payload.get("model").cloned().unwrap_or_else(|| json!({}));
        self.invoke_fn_scoped(
            &exporter.owner,
            &fn_ref,
            vec![model, options],
            buffers,
            env,
            next_depth,
            &caller_scope,
        )
        .await
    }

    /// Close all loaded QuickJS runtimes cleanly on shutdown.
    pub fn close_all(&self) {
        let loaded: Vec<Arc<LoadedPlugin>> = {
            let mut inner = self.inner.write().unwrap();
            let mut loaded = inner.loaded.drain().map(|(_, v)| v).collect::<Vec<_>>();
            loaded.extend(inner.retiring.drain(..).filter_map(|lp| lp.upgrade()));
            loaded
        };
        for lp in loaded {
            lp.close();
        }
    }

    #[cfg(test)]
    fn engine_of(&self, name: &str) -> Arc<Engine> {
        self.inner.read().unwrap().loaded[name].engine()
    }
}

/// The library plugins among `plugins`, by name.
fn libraries<'a>(plugins: impl IntoIterator<Item = &'a Arc<LoadedPlugin>>) -> HashMap<String, Arc<LoadedPlugin>> {
    plugins.into_iter().filter(|lp| lp.manifest.library).map(|lp| (lp.manifest.name.clone(), Arc::clone(lp))).collect()
}

/// `files` with the modules of each library `manifest` requires under `<library>/`, and whether
/// any of them is agent-written code the user hasn't approved.
fn with_libraries(
    manifest: &PluginManifest, mut files: HashMap<String, String>, libs: &HashMap<String, Arc<LoadedPlugin>>,
) -> KernelResult<(HashMap<String, String>, bool)> {
    let mut agent_authored = false;
    for lib in manifest.requires.iter().filter_map(|name| libs.get(name)) {
        let prefix = format!("{}/", lib.manifest.name);
        if files.keys().any(|file| file.starts_with(&prefix)) {
            return Err(KernelError::bad_request(format!(
                "Plugin '{}': its folder '{}' has the name of a library it requires.", manifest.name, lib.manifest.name
            )));
        }
        for (file, source) in &lib.files {
            if file != RUNTIME_SHIM_MODULE && file != RUNTIME_WRAPPER_ENTRY {
                files.insert(format!("{prefix}{file}"), source.clone());
            }
        }
        agent_authored |= lib.agent_authored;
    }
    Ok((files, agent_authored))
}

fn is_live(lp: &Arc<LoadedPlugin>, live: &HashMap<String, Arc<LoadedPlugin>>) -> bool {
    live.values().any(|l| Arc::ptr_eq(l, lp))
}

/// The runtime shim with the `ctx.kernels` operations filled in.
fn runtime_shim() -> String {
    let names: Vec<_> = OPERATIONS.iter().map(|operation| operation.name).collect();
    let ops = serde_json::to_string(&names).expect("kernel operation names serialize");
    RUNTIME_SHIM_JS.replace(KERNEL_OPS_MARKER, &ops)
}

/// A new engine for `files` with a host of its own, the plugin's declaration loaded.
fn start_engine(
    manifest: &PluginManifest,
    files: &HashMap<String, String>,
    wasm_files: &HashMap<String, Vec<u8>>,
    services: &HostServices,
    limits: &PluginLimits,
) -> KernelResult<(Live, Value)> {
    let host = PluginHostImpl::new(manifest.clone(), wasm_files.clone(), services.clone());
    let engine = Arc::new(Engine::with_nd_limit(
        &manifest.name,
        files.clone(),
        RUNTIME_WRAPPER_ENTRY,
        limits.memory_bytes,
        limits.nd_bytes,
        limits.call_ms,
        host.clone(),
    ));
    host.bind_engine(&engine);
    let raw = engine.load().map_err(|e| {
        engine.close();
        load_error(&e, limits)
    })?;
    let decl: Value = serde_json::from_str(&raw).map_err(|e| {
        engine.close();
        KernelError::bad_request(format!("Invalid plugin declaration JSON: {e}"))
    })?;
    if !decl.is_object() {
        engine.close();
        return Err(KernelError::bad_request("definePlugin(...) must receive an object."));
    }
    Ok((Live { engine, host }, decl))
}

/// Why loading a plugin failed, in plain words.
fn load_error(err: &EngineError, limits: &PluginLimits) -> KernelError {
    use std::sync::LazyLock;
    static LOCATION: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"([A-Za-z0-9_./-]+\.js):(\d+)").unwrap());
    let locate = |mut error: KernelError, message: &str, stack: Option<&str>| {
        for text in [message, stack.unwrap_or("")] {
            if let Some(parts) = LOCATION.captures_iter(text).find(|p| !p[1].starts_with("__ps")) {
                error = error.with_extra("file", json!(parts[1].trim_start_matches("./")))
                    .with_extra("line", json!(parts[2].parse::<u64>().ok()));
                break;
            }
        }
        error
    };
    match err {
        EngineError::Thrown { message, json, stack } => {
            let error = json.as_deref().and_then(|raw| serde_json::from_str::<Map<String, Value>>(raw).ok())
                .map_or_else(|| KernelError::bad_request(clip(&scrub_paths(message))), |fields| plugin_action_error(&fields, false, None));
            locate(error, message, stack.as_deref())
        }
        EngineError::TimeLimit => KernelError::bad_request(format!(
            "it ran for more than {} s while loading",
            secs(Duration::from_millis(limits.call_ms))
        )),
        EngineError::Memory => KernelError::bad_request(format!(
            "it needed more than {} MB of memory",
            limits.memory_bytes / (1024 * 1024)
        )),
        other => KernelError::bad_request(other.to_string()),
    }
}

/// Hash of what makes a plugin's engine: its manifest, its JavaScript and its WebAssembly.
fn plugin_digest(
    manifest: &PluginManifest,
    js: &HashMap<String, String>,
    wasm: &HashMap<String, Vec<u8>>,
) -> String {
    let mut h = Sha256::new();
    h.update(serde_json::to_vec(manifest).unwrap_or_default());
    h.update(manifest.folder.to_string_lossy().as_bytes());
    let mut names: Vec<&String> = js.keys().collect();
    names.sort();
    for n in names {
        h.update(b"\0js\0");
        h.update(n.as_bytes());
        h.update(b"\0");
        h.update(js[n].as_bytes());
    }
    let mut names: Vec<&String> = wasm.keys().collect();
    names.sort();
    for n in names {
        h.update(b"\0wasm\0");
        h.update(n.as_bytes());
        h.update(b"\0");
        h.update(&wasm[n]);
    }
    h.update(RUNTIME_SHIM_JS.as_bytes());
    crate::models::hex_lower(&h.finalize())
}

fn secs(d: Duration) -> String {
    format!("{}", d.as_secs_f64())
}

fn clip(text: &str) -> String {
    match text.char_indices().nth(MAX_MESSAGE) {
        Some((i, _)) => text[..i].to_string(),
        None => text.to_string(),
    }
}

fn stopped() -> KernelError {
    KernelError::cancelled("Stopped.")
}

/// The plugin threw something that isn't an ActionError: a bug in its code.
fn plugin_code_error(title: &str, message: &str) -> KernelError {
    KernelError::internal(clip(&format!("{title} failed: {}", scrub_paths(message))))
}

/// The runtime owns its timeout and engine failure codes. Plugin errors can suggest reading
/// the current state after a not-found error. The studio window may receive other recovery hints.
fn plugin_action_error(fields: &Map<String, Value>, window: bool, exporter: Option<&str>) -> KernelError {
    let native = fields.get("native").and_then(Value::as_object);
    let reported = native.unwrap_or(fields);
    let code = reported
        .get("code")
        .and_then(|c| serde_json::from_value::<ErrorCode>(c.clone()).ok())
        .filter(|c| native.is_some() || match c {
            ErrorCode::TooLong | ErrorCode::PluginFailed => false,
            _ => true,
        })
        .unwrap_or(ErrorCode::BadRequest);
    if code == ErrorCode::Cancelled {
        return stopped();
    }
    let message = reported
        .get("message")
        .and_then(|m| m.as_str())
        .filter(|m| !m.is_empty())
        .unwrap_or("The plugin refused.");
    let mut out = KernelError::new(code, clip(&scrub_paths(message)));
    if let Some(id) = exporter.filter(|_| code == ErrorCode::Internal) {
        out = out.with_extra("exporter", json!(id));
    }
    if let Some(status) = reported.get("status").and_then(Value::as_u64).filter(|status| {
        (400..500).contains(status) || (native.is_some() && (500..600).contains(status))
    }) {
        out = out.with_status(status as u16);
    }
    if code == ErrorCode::Busy || code == ErrorCode::Stale {
        out = out.with_retryable(true);
    }
    if let Some(field) = fields.get("field").and_then(|f| f.as_str()) {
        out = out.with_field(field.chars().take(200).collect::<String>());
    }
    if matches!(code, ErrorCode::NoWindow | ErrorCode::Declined)
        && native.and_then(|error| error.get("needsUserOk")).and_then(Value::as_bool) == Some(true)
    {
        return out.with_fix(json!({ "needs_user_ok": true }));
    }
    if let Some(fix) = fields.get("fix").filter(|fix| {
        fix["tool"].as_str().is_some_and(|name| !name.is_empty() && name.len() <= 100
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)))
            && fix["args"].is_object() && fix["needs_user_ok"].is_boolean()
    }) {
        let read_state = code == ErrorCode::NotFound && fix["tool"] == "get_state"
            && fix["args"].as_object().is_some_and(Map::is_empty) && fix["needs_user_ok"] == false;
        if window || read_state {
            out = out.with_fix(json!({
                "tool": fix["tool"], "args": fix["args"], "needs_user_ok": fix["needs_user_ok"],
            }));
        }
    }
    out
}

/// Register one plugin's manifest and `definePlugin` declaration into `staging`. Fails without a
/// partial result being kept (the caller registers into a copy).
fn register_plugin(
    staging: &mut Staging,
    manifest: &PluginManifest,
    ui_dir: &Path,
    decl: &Value,
    core_settings: &HashMap<String, String>,
) -> KernelResult<()> {
    let Some(obj) = decl.as_object() else {
        return Err(KernelError::bad_request("definePlugin(...) must receive an object."));
    };
    let owner = manifest.owner();
    for m in &manifest.models {
        staging.models.register(m.clone())?;
    }
    let js_settings = super::manifest::parse_settings(obj.get("settings"), &manifest.name, &owner, "definePlugin")?;
    let settings = manifest.settings.iter().chain(js_settings.iter().filter(|spec| {
        !manifest.settings.iter().any(|declared| declared.key == spec.key)
    }));
    for s in settings {
        if let Some(other) = core_settings.get(&s.key) {
            return Err(KernelError::bad_request(format!(
                "Setting '{}' is already declared by '{other}'.",
                s.key
            )));
        }
        if let Some(other) = staging.settings.iter().find(|x| x.key == s.key) {
            return Err(KernelError::bad_request(format!(
                "Setting '{}' is already declared by '{}'.",
                s.key, other.owner
            )));
        }
        staging.settings.push(s.clone());
    }
    for mp in &manifest.pages {
        stage_page(
            staging,
            PageDecl {
                id: mp.id.clone(),
                owner: owner.clone(),
                plugin: manifest.name.clone(),
                title: mp.title.clone(),
                slot: mp.slot.clone(),
                screen: mp.screen.clone(),
                step: mp.step.clone(),
                tool: mp.tool.clone(),
                drawer: None,
                kinds: mp.kinds.clone().or_else(|| manifest.kinds.clone()),
                kit: mp.kit,
                scripts: mp.scripts.clone(),
                styles: mp.styles.clone(),
                ui_folder: ui_dir.to_path_buf(),
                libraries: Vec::new(),
                enabled: true,
            },
        )?;
    }
    let reg = &mut staging.registry;

    // 1. projectKinds
    if let Some(kinds) = obj.get("projectKinds").and_then(|v| v.as_object()) {
        for (id, kv) in kinds {
            let Some(ko) = kv.as_object() else { continue };
            let label = str_or(ko, "label", id);
            let plural = str_or(ko, "plural", &format!("{label}s"));
            let new_label = str_or(ko, "newLabel", &format!("New {label}"));
            let primary_screens = str_vec(ko.get("primaryScreens"));
            let default_screen = ko
                .get("defaultScreen")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| primary_screens.first().cloned())
                .unwrap_or_default();
            let uses_variants = ko
                .get("usesVariants")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let variant_label = str_or(ko, "variantLabel", "");
            let protected_variants = ko.get("protectedVariants")
                .map(|value| serde_json::from_value(value.clone()))
                .transpose()
                .map_err(|_| KernelError::bad_request(format!(
                    "Project kind '{id}': protectedVariants must map ids to labels."
                )))?
                .unwrap_or_default();
            reg.register_kind(ProjectKind {
                id: id.clone(),
                label,
                plural,
                new_label,
                owner: owner.clone(),
                doc: str_or(ko, "doc", ""),
                primary_screens,
                default_screen,
                uses_variants,
                variant_label,
                protected_variants,
                init_data_fn: fn_ref(ko.get("initData")),
                hydrate_data_fn: fn_ref(ko.get("hydrateData")),
                init_variant_fn: fn_ref(ko.get("initVariant")),
                summarize_fn: fn_ref(ko.get("summarize")),
                export_fn: fn_ref(ko.get("export")),
            })?;
        }
    }

    // 2. screens
    if let Some(screens) = obj.get("screens").and_then(|v| v.as_object()) {
        for (id, sv) in screens {
            let Some(so) = sv.as_object() else { continue };
            let default_layout = if so.get("results").is_some_and(Value::is_object) { "gallery" } else { "workbench" };
            let layout = match so.get("layout").map_or(Some(default_layout), Value::as_str) {
                Some("gallery") => ScreenLayout::Gallery,
                Some("workbench") => ScreenLayout::Workbench,
                Some("split") => ScreenLayout::Split,
                _ => return Err(KernelError::bad_request(format!(
                    "Screen '{id}': layout is one of gallery, workbench, split."
                ))),
            };
            let gallery = layout == ScreenLayout::Gallery;
            let view = match so.get("view").and_then(|v| v.as_str()).unwrap_or(if gallery { "image" } else { "script" }) {
                "image" => ScreenView::Image,
                _ => ScreenView::Script,
            };
            let results = so.get("results").and_then(|v| v.as_object()).map(|ro| {
                let name = str_or(ro, "name", "");
                if !crate::project::result_segment(&name, false) {
                    return Err(KernelError::bad_request(format!("Screen '{id}': results needs a valid name.")));
                }
                let label = name.split('_').filter(|word| !word.is_empty()).map(|word| {
                    let (initial, tail) = word.split_at(1);
                    initial.to_ascii_uppercase() + tail
                }).collect::<Vec<_>>().join(" ");
                Ok(Gallery {
                    name, label: str_or(ro, "label", &label),
                    tile: ro.get("tile").and_then(|v| v.as_u64()).unwrap_or(128) as u32,
                })
            }).transpose()?;
            let cards = so.get("cards")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|c| c.as_object())
                        .map(|co| {
                            let card = str_or(co, "id", "card");
                            let main_label = str_or(co, "mainLabel", "Generate");
                            if main_label.chars().count() > 12 {
                                return Err(KernelError::bad_request(format!("Screen card '{card}': mainLabel is limited to 12.")));
                            }
                            if co.get("needs").is_some_and(|needs| !needs.as_array().is_some_and(|a| a.iter().all(Value::is_string))) {
                                return Err(KernelError::bad_request(format!("Screen card '{card}': needs is a list of artifacts.")));
                            }
                            let mut seen = HashSet::new();
                            Ok(ScreenCard {
                                id: card,
                                screen: id.clone(),
                                card: str_or(co, "card", "card"),
                                fields: co.get("fields").cloned(),
                                main_action: co
                                    .get("mainAction")
                                    .or_else(|| co.get("main_action"))
                                    .and_then(|v| v.as_str())
                                    .map(str::to_string),
                                main_label,
                                owner: owner.clone(),
                                needs: str_vec(co.get("needs")).into_iter().filter(|need| seen.insert(need.clone())).collect(),
                            })
                        })
                        .collect::<KernelResult<Vec<_>>>()
                })
                .transpose()?.unwrap_or_default();
            reg.register_screen(Screen {
                id: id.clone(),
                label: str_or(so, "label", id),
                layout,
                view,
                kinds: opt_str_vec(so.get("kinds")).or_else(|| manifest.kinds.clone()),
                order: so.get("order").and_then(|v| v.as_i64()).unwrap_or(if gallery { 100 } else { 50 }) as i32,
                primary: so.get("primary").and_then(Value::as_bool).unwrap_or(false),
                owner: owner.clone(),
                slots: str_vec(so.get("slots")),
                cards,
                results,
                doing: str_or(so, "doing", ""),
                making: str_or(so, "making", ""),
            })?;
        }
    }

    // 3. slots
    if let Some(slots) = obj.get("slots").and_then(|v| v.as_object()) {
        for (id, sv) in slots {
            let Some(so) = sv.as_object() else { continue };
            reg.register_slot(Slot {
                id: id.clone(),
                screen: so.get("screen").and_then(|v| v.as_str()).map(str::to_string),
                region: str_or(so, "region", "main"),
                owner: owner.clone(),
                capabilities: str_vec(so.get("capabilities")),
                doc: str_or(so, "doc", ""),
                example: str_or(so, "example", ""),
            })?;
        }
    }

    // 4. artifacts
    if let Some(arts) = obj.get("artifacts").and_then(|v| v.as_object()) {
        for (id, av) in arts {
            let Some(ao) = av.as_object() else { continue };
            reg.register_artifact(Artifact {
                id: id.clone(),
                label: str_or(ao, "label", id),
                owner: owner.clone(),
                doc: str_or(ao, "doc", ""),
                kinds: opt_str_vec(ao.get("kinds")).or_else(|| manifest.kinds.clone()),
                scoped_to_variant: ao
                    .get("scopedToVariant")
                    .or_else(|| ao.get("scoped_to_variant"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                depends_on: str_vec(ao.get("dependsOn").or_else(|| ao.get("depends_on"))),
                files: str_vec(ao.get("files")),
                data_keys: str_vec(ao.get("dataKeys").or_else(|| ao.get("data_keys"))),
                present_fn: fn_ref(ao.get("present")),
                validate_fn: fn_ref(ao.get("validate")),
            })?;
        }
    }

    // 5. stages & hooks
    if let Some(stages) = obj.get("stages").and_then(|v| v.as_object()) {
        for (id, sv) in stages {
            let Some(so) = sv.as_object() else { continue };
            reg.register_stage(Stage {
                id: id.clone(),
                schema: so.get("schema").cloned(),
                doc: str_or(so, "doc", ""),
                continue_on_error: so.get("continueOnError").and_then(Value::as_bool).unwrap_or(false),
                owner: owner.clone(),
            })?;
        }
    }
    if let Some(hooks) = obj.get("hooks").and_then(|v| v.as_array()) {
        for hv in hooks {
            let Some(ho) = hv.as_object() else { continue };
            let stage = ho
                .get("stage")
                .and_then(|v| v.as_str())
                .ok_or_else(|| KernelError::bad_request("Hook is missing 'stage'."))?;
            reg.register_hook(Hook {
                stage: stage.to_string(),
                handler_fn: fn_ref(ho.get("run")),
                after: str_vec(ho.get("after")),
                before: str_vec(ho.get("before")),
                owner: owner.clone(),
            })?;
        }
    }

    // 6. steps & methods
    if let Some(steps) = obj.get("steps").and_then(|v| v.as_object()) {
        for (id, sv) in steps {
            let Some(so) = sv.as_object() else { continue };
            reg.register_step(Step {
                id: id.clone(),
                card: str_or(so, "card", id),
                doc: str_or(so, "doc", ""),
                produces: str_vec(so.get("produces")),
                needs: str_vec(so.get("needs")),
                after: so.get("after").and_then(|v| v.as_str()).map(str::to_string),
                before: so.get("before").and_then(|v| v.as_str()).map(str::to_string),
                main_action: so
                    .get("mainAction")
                    .or_else(|| so.get("main_action"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                kinds: opt_str_vec(so.get("kinds")).or_else(|| manifest.kinds.clone()),
                optional: so.get("optional").and_then(|v| v.as_bool()).unwrap_or(false),
                owner: owner.clone(),
                done_fn: fn_ref(so.get("done")),
                lock_fn: fn_ref(so.get("lock")),
            })?;
        }
    }
    if let Some(methods) = obj.get("methods").and_then(|v| v.as_array()) {
        for mv in methods {
            let Some(mo) = mv.as_object() else { continue };
            let step = mo
                .get("step")
                .and_then(|v| v.as_str())
                .ok_or_else(|| KernelError::bad_request("Method is missing 'step'."))?;
            let id = mo
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| KernelError::bad_request("Method is missing 'id'."))?;
            reg.register_method(Method {
                step: step.to_string(),
                id: id.to_string(),
                label: str_or(mo, "label", id),
                handler_fn: fn_ref(mo.get("run")),
                default: mo.get("default").and_then(|v| v.as_bool()).unwrap_or(false),
                needs: mo
                    .get("needs")
                    .and_then(|v| v.as_object())
                    .cloned()
                    .unwrap_or_default(),
                owner: owner.clone(),
            })?;
        }
    }

    // 7. exporters
    if let Some(exps) = obj.get("exporters").and_then(|v| v.as_object()) {
        for (id, ev) in exps {
            // An exporter has: label, ext, accepts, options, run
            let what = format!("its exporter '{id}'");
            let Some(eo) = ev.as_object() else {
                return Err(KernelError::bad_request(format!("{what} must be an object.")));
            };
            let mut unknown: Vec<&str> = eo
                .keys()
                .map(String::as_str)
                .filter(|k| !["label", "ext", "accepts", "options", "run"].contains(k))
                .collect();
            if !unknown.is_empty() {
                unknown.sort();
                return Err(KernelError::bad_request(format!("{what} has unknown keys: {}.", unknown.join(", "))));
            }
            let prefix = format!("{}.", manifest.name.replace('-', "_"));
            if !id.starts_with(&prefix) {
                return Err(KernelError::bad_request(format!("{what} must start with '{prefix}'.")));
            }
            let ext = str_or(eo, "ext", "").trim().to_string();
            if ext.is_empty() || ext.chars().count() > 12 {
                return Err(KernelError::bad_request(format!("{what} needs an ext (at most 12 letters).")));
            }
            let Some(run) = fn_ref(eo.get("run")) else {
                return Err(KernelError::bad_request(format!("{what} needs a run function.")));
            };
            let mut accepts = str_vec(eo.get("accepts"));
            if accepts.is_empty() {
                accepts.push("final".to_string());
            }
            reg.register_exporter(Exporter {
                id: id.clone(),
                label: str_or(eo, "label", id),
                ext,
                accepts,
                options_schema: eo.get("options").cloned(),
                handler_fn: Some(run),
                owner: owner.clone(),
            })?;
        }
    }

    // 8. actions
    if let Some(actions) = obj.get("actions").and_then(|v| v.as_object()) {
        for (id, av) in actions {
            let Some(ao) = av.as_object() else { continue };
            let effect = parse_effect(ao.get("effect"))?;
            let undo = parse_undo(ao.get("undo"))?;
            let http = match ao.get("http") {
                Some(Value::String(s)) => vec![s.clone()],
                Some(Value::Array(arr)) => arr
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect(),
                _ => Vec::new(),
            };
            let agent = match ao.get("agent") {
                Some(Value::Bool(b)) => AgentPolicy::Allowed(*b),
                Some(Value::String(reason)) => AgentPolicy::DisabledReason(reason.clone()),
                _ => AgentPolicy::Allowed(true),
            };
            let args_schema = ao.get("args").or_else(|| ao.get("argsSchema"));
            let mut local_files = crate::local_input::fields(args_schema);
            if let Some((_, field, extension)) = local_files.next() {
                if effect != Some(Effect::Project) || !manifest.has_permission("projects")
                    || field.get("type").and_then(Value::as_str) != Some("string")
                    || !extension.as_str().is_some_and(|ext| manifest.extra_data_types.iter().any(|declared| declared == ext))
                    || local_files.next().is_some()
                {
                    return Err(KernelError::bad_request(format!(
                        "Action '{id}' can read one local file using a string argument, the 'projects' permission, and a declared file extension."
                    )));
                }
            }
            reg.register_action(ActionDecl {
                id: id.clone(),
                title: str_or(ao, "title", id),
                doc: str_or(ao, "doc", ""),
                http,
                effect,
                undo,
                plugin_perm: ao
                    .get("pluginPerm")
                    .or_else(|| ao.get("plugin_perm"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                agent,
                group: ao.get("group").and_then(|v| v.as_str()).map(str::to_string),
                gpu: ao.get("gpu").and_then(|v| v.as_bool()).unwrap_or(false),
                long: ao.get("long").and_then(|v| v.as_bool()).unwrap_or(false),
                reads: str_vec(ao.get("reads")),
                writes: str_vec(ao.get("writes")),
                apply_before: str_vec(ao.get("applyBefore")),
                kinds: opt_str_vec(ao.get("kinds")).or_else(|| manifest.kinds.clone()),
                api: ao.get("api").and_then(|v| v.as_str()).map(str::to_string),
                owner: owner.clone(),
                args_schema: args_schema.cloned(),
                result_schema: ao.get("result").or_else(|| ao.get("resultSchema")).cloned(),
                version_label: ao
                    .get("versionLabel")
                    .or_else(|| ao.get("version_label"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                asset: ao.get("asset").and_then(|v| v.as_str()).map(str::to_string),
                handler_fn: fn_ref(ao.get("run")),
                asks_first_fn: fn_ref(ao.get("asksFirst")),
            })?;
        }
    }

    // 9. routes
    if let Some(routes) = obj.get("routes").and_then(|v| v.as_object()) {
        for (spec, rv) in routes {
            let Some(ro) = rv.as_object() else { continue };
            let effect = parse_effect(ro.get("effect"))?.or(Some(Effect::Read));
            let undo = parse_undo(ro.get("undo"))?;
            reg.register_route(RouteDecl {
                spec: spec.clone(),
                owner: owner.clone(),
                effect,
                undo,
                asset: ro.get("asset").and_then(|v| v.as_str()).map(str::to_string),
                handler_fn: fn_ref(ro.get("run")),
            })?;
        }
    }

    // 10. pages declared in JS
    if let Some(pages) = obj.get("pages").and_then(|v| v.as_array()) {
        for pv in pages {
            let Some(po) = pv.as_object() else { continue };
            let id = po
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| KernelError::bad_request("Declared page missing 'id'."))?;
            let kit = match po.get("kit").and_then(|v| v.as_str()) {
                Some(k) => FrameKit::parse(k)?,
                None => FrameKit::Core,
            };
            stage_page(
                staging,
                PageDecl {
                    id: id.to_string(),
                    owner: owner.clone(),
                    plugin: manifest.name.clone(),
                    title: str_or(po, "title", id),
                    slot: po.get("slot").and_then(|v| v.as_str()).map(str::to_string),
                    screen: po.get("screen").and_then(|v| v.as_str()).map(str::to_string),
                    step: po.get("step").and_then(|v| v.as_str()).map(str::to_string),
                    tool: po.get("tool").and_then(|v| v.as_str()).map(str::to_string),
                    drawer: None,
                    kinds: opt_str_vec(po.get("kinds")).or_else(|| manifest.kinds.clone()),
                    kit,
                    scripts: str_vec(po.get("scripts")),
                    styles: str_vec(po.get("styles")),
                    ui_folder: ui_dir.to_path_buf(),
                    libraries: Vec::new(),
                    enabled: true,
                },
            )?;
        }
    }

    for drawer in &manifest.drawers {
        let Some(index) = staging.pages.iter().position(|page|
            page.owner == owner && page.id == drawer.page && page.slot.as_deref() == Some("app.drawer"))
        else {
            let own = staging.pages.iter().filter(|p| p.owner == owner && p.slot.as_deref() == Some("app.drawer"))
                .map(|p| p.id.as_str()).collect::<Vec<_>>().join(", ");
            return Err(KernelError::bad_request(format!(
                "Drawer '{}' names page '{}', but this plugin has no app.drawer page with that id (its app.drawer pages: {own}). Set `page` in [[drawers]] to one of them, or declare the page with `slot = \"app.drawer\"`.",
                drawer.id, drawer.page)));
        };
        let page = &mut staging.pages[index];
        if page.kinds.is_some() || page.screen.is_some() || page.step.is_some() || page.tool.is_some() {
            return Err(KernelError::bad_request("An app.drawer page is independent of screens, kinds, steps and tools."));
        }
        let mut entry = drawer.clone();
        page.id = format!("{}.{}", manifest.name, page.id);
        entry.page = page.id.clone();
        page.drawer = Some(entry);
    }
    if staging.pages.iter().any(|page|
        page.owner == owner && page.slot.as_deref() == Some("app.drawer") && page.drawer.is_none())
    {
        return Err(KernelError::bad_request("Each app.drawer page needs a [[drawers]] entry in plugin.toml: `[[drawers]]` with `id`, `title`, `icon` (plugin.docs api:icons) and `page` = the page's id."));
    }
    Ok(())
}

/// A page into the staging set, checked as `FrameManager::replace_all` will. A page a plugin
/// declares twice is refused (pages are the plugin's own: another plugin may use the same id).
fn stage_page(staging: &mut Staging, page: PageDecl) -> KernelResult<()> {
    if page.id.trim().is_empty() {
        return Err(KernelError::bad_request("Page id cannot be empty."));
    }
    for s in page.scripts.iter().chain(page.styles.iter()) {
        validate_rel_asset_path(s)?;
    }
    if staging.pages.iter().any(|p| p.id == page.id && p.owner == page.owner) {
        return Err(KernelError::bad_request(format!("Page '{}' is declared twice.", page.id)));
    }
    staging.pages.push(page);
    Ok(())
}

/// A plugin that isn't loaded, as its manifest (if it reads) describes it.
fn validate_dialog_setting(definition: &Value, value: Value) -> KernelResult<Value> {
    if value.is_null() {
        return Ok(value);
    }
    let label = definition["label"].as_str().unwrap_or("This setting");
    let error = |reason: &str| KernelError::bad_request(format!("{label} {reason}."));
    match definition["type"].as_str() {
        Some("bool") if !value.is_boolean() => Err(error("is on or off (true or false)")),
        Some(kind @ ("int" | "float")) => {
            let number = value.as_f64().ok_or_else(|| error("takes a number"))?;
            if kind == "int" && number.fract() != 0.0 {
                return Err(error("takes a whole number"));
            }
            let min = definition["min"].as_f64();
            let max = definition["max"].as_f64();
            if min.is_some_and(|n| number < n) || max.is_some_and(|n| number > n) {
                let bound = |n: Option<f64>| n.map(|n| n.to_string()).unwrap_or_else(|| "any".into());
                return Err(error(&format!("takes a number from {} to {}", bound(min), bound(max))));
            }
            if kind == "int" && !value.is_i64() && !value.is_u64() && number >= i64::MIN as f64 && number < i64::MAX as f64 {
                return Ok(json!(number as i64));
            }
            Ok(value)
        }
        Some("choice") if !definition["choices"].as_array().is_some_and(|choices| choices.contains(&value)) => {
            let choices = definition["choices"].as_array().into_iter().flatten()
                .filter_map(Value::as_str).collect::<Vec<_>>().join(", ");
            Err(error(&format!("takes one of: {choices}")))
        }
        Some("text") if !value.as_str().is_some_and(|text| text.chars().take(2001).count() <= 2000) => {
            Err(error("takes text"))
        }
        _ => Ok(value),
    }
}

fn plugin_info(
    name: &str, folder: &Path, source: PluginSource, meta: Option<&PluginManifest>,
    state: &str, error: Option<String>,
) -> PluginInfo {
    let source_label = match source {
        PluginSource::Bundled => "Built in",
        PluginSource::User => "Added",
        PluginSource::Dev => "Developer folder",
    };
    PluginInfo {
        name: name.to_owned(),
        title: meta.map(|m| m.title.clone()).unwrap_or_else(|| name.to_owned()),
        version: meta.map(|m| m.version.clone()).unwrap_or_default(),
        description: meta.map(|m| m.description.clone()).unwrap_or_default(),
        author: meta.map(|m| m.author.clone()).unwrap_or_default(),
        enabled: false,
        loaded: false,
        state: state.to_owned(),
        problem: error.clone().unwrap_or_default(),
        source_label: source_label.to_owned(),
        folder: folder.to_path_buf(),
        removable: source == PluginSource::User,
        library: meta.is_some_and(|m| m.library),
        api: meta.map(|m| m.api.clone()).unwrap_or_default(),
        source,
        hides: Vec::new(),
        kinds: meta.and_then(|m| m.kinds.clone()),
        permissions: meta.map(|m| super::manifest::ALLOWED_PERMISSIONS.iter()
            .filter(|p| m.has_permission(p)).map(|p| permission_line(p).to_owned()).collect()).unwrap_or_default(),
        adds: Vec::new(),
        shares: Vec::new(),
        settings: Vec::new(),
        models: Vec::new(),
        llm_tasks: Vec::new(),
        download_words: meta.map_or_else(String::new, |_| "Downloads nothing".to_owned()),
        snapshot_count: 0,
        approval: None,
        error,
        problems: Vec::new(),
    }
}

/// Every plugin folder by name, in lookup order: a developer folder's plugin hides a shipped
/// or added one of the same name (that is how a plugin is worked on), and a shipped plugin's name is
/// never taken by an added one: that copy is refused (returned apart). `dirs` holds the shipped
/// folder, the user's folder, then the developer folders.
fn discover_plugin_folders(dirs: &[PathBuf]) -> (BTreeMap<String, Found>, Vec<(String, PathBuf)>) {
    let source_of = |i: usize| match i {
        0 => PluginSource::Bundled,
        1 => PluginSource::User,
        _ => PluginSource::Dev,
    };
    let order = (2..dirs.len()).chain([0, 1]).filter(|&i| i < dirs.len());
    let mut found: BTreeMap<String, Found> = BTreeMap::new();
    let mut bundled = HashSet::new();
    let mut refused = Vec::new();
    for i in order {
        let source = source_of(i);
        for (name, folder) in plugin_folders_in(&dirs[i]) {
            if source == PluginSource::Bundled {
                bundled.insert(name.clone());
            }
            if source == PluginSource::User && bundled.contains(&name) {
                refused.push((name.clone(), folder.clone()));
            }
            match found.get_mut(&name) {
                Some(winner) => winner.hides.push(source),
                None => {
                    let manifest = load_manifest(&folder, true);
                    found.insert(name, Found { folder, source, hides: Vec::new(), manifest });
                }
            }
        }
    }
    (found, refused)
}

/// The plugin folders directly in `root`, sorted by name.
fn plugin_folders_in(root: &Path) -> BTreeMap<String, PathBuf> {
    let mut found = BTreeMap::new();
    if !root.is_dir() || is_link(root) {
        return found;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return found;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if is_link(&p) || !p.is_dir() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') || !p.join("plugin.toml").is_file() {
            continue;
        }
        found.insert(name.to_string(), p);
    }
    found
}

pub const MAX_PLUGIN_TOTAL: u64 = 200 * 1024 * 1024;
const MAX_PLUGIN_FILE: u64 = 50 * 1024 * 1024;
const MAX_PLUGIN_FILES: usize = 2000;

pub enum InstallInput {
    Zip(Vec<u8>),
    Path(PathBuf),
}

fn plugin_io(error: std::io::Error) -> KernelError {
    bad_plugin(error)
}

fn bad_plugin(message: impl std::fmt::Display) -> KernelError {
    KernelError::bad_request(format!("This isn't a plugin Polysprite can add: {message}"))
}

fn checked_plugin_path(name: &str) -> KernelResult<String> {
    if name.split('/').any(|part| crate::project::is_reserved_windows_name(part) || part.ends_with([' ', '.']) && part != "." && part != "..") {
        return Err(bad_plugin(format!("'{name}' isn't a name Windows allows.")));
    }
    let path_error = |_| bad_plugin(format!("'{name}' points outside its folder."));
    let parts = if name == ".gitignore" {
        vec![name.to_owned()]
    } else if let Some(parent) = name.strip_suffix("/.gitignore") {
        let mut parts = safe_rel_posix(parent).map_err(path_error)?;
        parts.push(".gitignore".to_owned());
        parts
    } else {
        safe_rel_posix(name).map_err(path_error)?
    };
    let path = parts.join("/");
    if crate::storage::is_never_type(&path) {
        let leaf = parts.last().map(String::as_str).unwrap_or(name);
        return Err(bad_plugin(format!(
            "it has a program, script, shortcut or native library ('{leaf}'), which plugins can't have."
        )));
    }
    Ok(path)
}

fn unpack_plugin_zip(bytes: &[u8], stage: &Path) -> KernelResult<()> {
    if bytes.len() as u64 > MAX_PLUGIN_TOTAL {
        return Err(bad_plugin("it's too large."));
    }
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|_| bad_plugin("it isn't a .zip file."))?;
    if zip.len() > MAX_PLUGIN_FILES {
        return Err(bad_plugin(format!("it has more than {MAX_PLUGIN_FILES} files.")));
    }
    let mut files = BTreeMap::new();
    let mut lowered = HashSet::new();
    let mut total = 0;
    for index in 0..zip.len() {
        let entry = zip.by_index_raw(index).map_err(|_| bad_plugin("it isn't a .zip file."))?;
        let name = entry.name();
        let path = checked_plugin_path(name.trim_end_matches(['/', '\\']))?;
        if entry.is_symlink() {
            return Err(bad_plugin(format!("'{name}' is a link.")));
        }
        if entry.encrypted() {
            return Err(bad_plugin("it's password-protected."));
        }
        if entry.is_dir() || path.split('/').any(|part| part == ".git") {
            continue;
        }
        if !lowered.insert(path.to_lowercase()) {
            return Err(bad_plugin("two files in it have the same name."));
        }
        if entry.size() > MAX_PLUGIN_FILE {
            return Err(bad_plugin(format!("'{name}' is too large.")));
        }
        total += entry.size();
        if total > MAX_PLUGIN_TOTAL {
            return Err(bad_plugin("it's too large."));
        }
        files.insert(path, index);
    }
    let prefix = if files.contains_key("plugin.toml") {
        String::new()
    } else {
        let top = files.first_key_value().and_then(|(path, _)| path.split_once('/'))
            .map(|(top, _)| format!("{top}/"))
            .ok_or_else(|| bad_plugin("it has no plugin.toml."))?;
        if !files.contains_key(&format!("{top}plugin.toml")) || !files.keys().all(|p| p.starts_with(&top)) {
            return Err(bad_plugin("it has no plugin.toml."));
        }
        top
    };
    let mut written = 0;
    for (path, index) in files {
        let mut entry = zip.by_index(index).map_err(|_| bad_plugin("it isn't a .zip file."))?;
        written += write_plugin_file(&mut entry, &stage.join(&path[prefix.len()..]), &path, MAX_PLUGIN_TOTAL - written)?;
    }
    Ok(())
}

fn copy_plugin_folder(folder: &Path, stage: &Path) -> KernelResult<()> {
    if is_link(folder) {
        return Err(bad_plugin("the plugin folder is a link."));
    }
    if !folder.join("plugin.toml").is_file() {
        return Err(bad_plugin("the folder has no plugin.toml."));
    }
    let mut todo = vec![folder.to_path_buf()];
    let mut names = HashSet::new();
    let mut total = 0;
    while let Some(dir) = todo.pop() {
        for file in fs::read_dir(dir).map_err(plugin_io)? {
            let file = file.map_err(plugin_io)?;
            let path = file.path();
            let rel = path.strip_prefix(folder).unwrap().to_string_lossy().replace('\\', "/");
            let kind = file.file_type().map_err(plugin_io)?;
            if kind.is_dir() && file.file_name() == ".git" {
                continue;
            }
            if is_link(&path) {
                return Err(bad_plugin(format!("'{rel}' is a link.")));
            }
            let rel = checked_plugin_path(&rel)?;
            if kind.is_dir() {
                todo.push(path);
                continue;
            }
            if !kind.is_file() {
                return Err(bad_plugin(format!("'{rel}' isn't a file.")));
            }
            if !names.insert(rel.to_lowercase()) {
                return Err(bad_plugin("two files in it have the same name."));
            }
            if names.len() > MAX_PLUGIN_FILES {
                return Err(bad_plugin("it's too large."));
            }
            let mut input = fs::File::open(path).map_err(plugin_io)?;
            total += write_plugin_file(&mut input, &stage.join(&rel), &rel, MAX_PLUGIN_TOTAL - total)?;
        }
    }
    Ok(())
}

fn write_plugin_file(input: &mut impl Read, dest: &Path, name: &str, remaining: u64) -> KernelResult<u64> {
    fs::create_dir_all(dest.parent().unwrap()).map_err(plugin_io)?;
    let mut output = fs::OpenOptions::new().write(true).create_new(true).open(dest).map_err(plugin_io)?;
    let count = std::io::copy(&mut input.take(MAX_PLUGIN_FILE.min(remaining) + 1), &mut output).map_err(plugin_io)?;
    if count > remaining {
        return Err(bad_plugin("it's too large."));
    }
    if count > MAX_PLUGIN_FILE {
        return Err(bad_plugin(format!("'{name}' is too large.")));
    }
    Ok(count)
}

fn new_plugin_stage(root: &Path) -> KernelResult<PathBuf> {
    if is_link(root) {
        return Err(bad_plugin("the plugins folder is a link."));
    }
    fs::create_dir_all(root).map_err(plugin_io)?;
    let stage = unique_tmp_path(&root.join(".add"));
    fs::create_dir(&stage).map_err(plugin_io)?;
    Ok(stage)
}

fn publish_plugin(stage: &Path, dest: &Path, replace: bool) -> KernelResult<Option<PathBuf>> {
    publish_directory(stage, dest, replace, retry_rename)
}

fn publish_dev(stage: &Path, dest: &Path, replace: bool) -> KernelResult<Option<PathBuf>> {
    publish_directory(stage, dest, replace, rename_dev)
}

fn publish_directory(
    stage: &Path, dest: &Path, replace: bool,
    mut rename: impl FnMut(&Path, &Path) -> KernelResult<()>,
) -> KernelResult<Option<PathBuf>> {
    if is_link(dest) {
        return Err(bad_plugin("the plugin folder is a link."));
    }
    let backup = if replace {
        let backup = unique_tmp_path(&dest.with_file_name(".old"));
        rename(dest, &backup)?;
        Some(backup)
    } else {
        if dest.exists() {
            return Err(bad_plugin("a folder with that name already exists."));
        }
        None
    };
    if let Err(error) = rename(stage, dest) {
        if let Some(backup) = &backup {
            rename(backup, dest)?;
        }
        return Err(error);
    }
    Ok(backup)
}

fn rename_dev(src: &Path, dest: &Path) -> KernelResult<()> {
    retry_dev_directory(|| fs::rename(src, dest), std::thread::sleep)
        .map_err(|error| KernelError::from_io(&error, Some(dest), None))
}

fn retry_dev_directory(
    mut rename: impl FnMut() -> std::io::Result<()>, mut sleep: impl FnMut(Duration),
) -> std::io::Result<()> {
    for &delay in crate::project::RETRY_MS {
        match rename() {
            Err(error) if matches!(error.raw_os_error(), Some(5 | 32)) => sleep(Duration::from_millis(delay)),
            answer => return answer,
        }
    }
    rename()
}

const DEV_FILE_BYTES: u64 = 512 * 1024;
/// The name `plugin.read_file` and `plugin.search` give the API files (never a plugin name).
const SDK_NAME: &str = "sdk";
const DEV_READ_LINES: i64 = 400;
const DEV_READ_MAX_LINES: i64 = 2000;
const DEV_DIFF_CHARS: usize = 60_000;
const DEV_TEXT_EXTENSIONS: [&str; 9] = ["css", "glsl", "js", "json", "md", "svg", "toml", "txt", "wgsl"];
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

enum Readable {
    Folder { folder: PathBuf, dev: bool },
    Sdk(BTreeMap<String, String>),
}

impl Readable {
    fn writable(&self) -> bool {
        matches!(self, Readable::Folder { dev: true, .. })
    }

    fn files(&self) -> KernelResult<Vec<(String, u64)>> {
        match self {
            Readable::Folder { folder, .. } => Ok(dev_files(folder)?.into_iter().collect()),
            Readable::Sdk(files) => Ok(files.iter().map(|(path, text)| (path.clone(), text.len() as u64)).collect()),
        }
    }

    fn checked_path(&self, path: &str) -> KernelResult<String> {
        match self {
            Readable::Folder { folder, .. } => dev_target(folder, path).map(|(path, _)| path),
            Readable::Sdk(files) => {
                let path = path.trim().replace('\\', "/");
                if files.contains_key(&path) { Ok(path) } else { Err(no_dev_file(SDK_NAME, &path)) }
            }
        }
    }

    fn text(&self, name: &str, path: &str) -> KernelResult<String> {
        match self {
            Readable::Folder { folder, .. } => read_dev_text(name, path, &folder.join(path)),
            Readable::Sdk(files) => files.get(path).cloned().ok_or_else(|| no_dev_file(name, path)),
        }
    }

    fn bytes(&self, name: &str, path: &str) -> KernelResult<Vec<u8>> {
        match self {
            Readable::Folder { folder, .. } => read_dev_bytes(name, path, &folder.join(path)),
            Readable::Sdk(_) => Err(no_dev_file(name, path)),
        }
    }
}

fn dev_extension(path: &str) -> String {
    Path::new(path).extension().and_then(|ext| ext.to_str()).unwrap_or("").to_ascii_lowercase()
}

fn is_text_path(path: &str) -> bool {
    DEV_TEXT_EXTENSIONS.contains(&dev_extension(path).as_str())
}

/// A line with its number in a fixed-width gutter the file's own text can't imitate.
fn numbered_line(number: usize, line: &str) -> String {
    format!("{number:>6}\u{2502}{line}")
}

fn clipped_line(line: &str) -> String {
    line.trim_end_matches(is_line_break).chars().take(200).collect()
}

/// The bytes a write puts on disk: PNG files arrive as base64, every other file as text.
fn dev_content(path: &str, content: &str) -> KernelResult<Vec<u8>> {
    if dev_extension(path) != "png" {
        return Ok(content.as_bytes().to_vec());
    }
    let bytes = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, content.trim())
        .map_err(|_| KernelError::bad_request(format!("'{path}' is a PNG: its content must be base64.")))?;
    if !bytes.starts_with(&PNG_SIGNATURE) {
        return Err(KernelError::bad_request(format!("'{path}' content is not a PNG image.")));
    }
    Ok(bytes)
}

fn pick_snapshot(folder: &Path, name: &str, id: Option<&str>) -> KernelResult<PathBuf> {
    let snapshots = dev_snapshots(folder);
    if snapshots.is_empty() {
        return Err(KernelError::not_found(format!("No snapshots for '{name}'.")));
    }
    let Some(id) = id.filter(|id| !id.is_empty()) else {
        return Ok(snapshots.into_iter().next().unwrap());
    };
    if id.starts_with('.') || id.contains('/') || id.contains('\\') || id.contains("..") {
        return Err(KernelError::bad_request("Invalid snapshot id."));
    }
    snapshots.into_iter().find(|path| path.file_name().and_then(|part| part.to_str()) == Some(id))
        .ok_or_else(|| KernelError::not_found(format!("Snapshot '{id}' not found for '{name}'.")))
}

/// One file's change as unified-diff text with three lines of context.
fn unified_diff(path: &str, old: &str, new: &str, status: &str) -> String {
    let (old_lines, new_lines) = (dev_lines(old), dev_lines(new));
    let strip = |lines: &[&str]| lines.iter().map(|line| line.trim_end_matches(is_line_break).to_owned()).collect::<Vec<_>>();
    let (a, b) = (strip(&old_lines), strip(&new_lines));
    let prefix = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let suffix = a[prefix..].iter().rev().zip(b[prefix..].iter().rev()).take_while(|(x, y)| x == y).count();
    let (middle_a, middle_b) = (&a[prefix..a.len() - suffix], &b[prefix..b.len() - suffix]);
    let mut ops: Vec<(char, &str)> = a[..prefix].iter().map(|line| (' ', line.as_str())).collect();
    if middle_a.len().saturating_mul(middle_b.len()) > 4_000_000 {
        ops.extend(middle_a.iter().map(|line| ('-', line.as_str())));
        ops.extend(middle_b.iter().map(|line| ('+', line.as_str())));
    } else {
        let width = middle_b.len() + 1;
        let mut common = vec![0u32; (middle_a.len() + 1) * width];
        for i in (0..middle_a.len()).rev() {
            for j in (0..middle_b.len()).rev() {
                common[i * width + j] = if middle_a[i] == middle_b[j] {
                    common[(i + 1) * width + j + 1] + 1
                } else {
                    common[(i + 1) * width + j].max(common[i * width + j + 1])
                };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < middle_a.len() || j < middle_b.len() {
            if i < middle_a.len() && j < middle_b.len() && middle_a[i] == middle_b[j] {
                ops.push((' ', middle_a[i].as_str()));
                i += 1;
                j += 1;
            } else if j == middle_b.len() || (i < middle_a.len() && common[(i + 1) * width + j] >= common[i * width + j + 1]) {
                ops.push(('-', middle_a[i].as_str()));
                i += 1;
            } else {
                ops.push(('+', middle_b[j].as_str()));
                j += 1;
            }
        }
    }
    ops.extend(a[a.len() - suffix..].iter().map(|line| (' ', line.as_str())));
    let mut at = Vec::with_capacity(ops.len());
    let (mut old_at, mut new_at) = (0usize, 0usize);
    for (op, _) in &ops {
        at.push((old_at, new_at));
        old_at += usize::from(*op != '+');
        new_at += usize::from(*op != '-');
    }
    let mut hunks: Vec<(usize, usize)> = Vec::new();
    for change in ops.iter().enumerate().filter(|(_, (op, _))| *op != ' ').map(|(i, _)| i) {
        let (start, end) = (change.saturating_sub(3), (change + 4).min(ops.len()));
        match hunks.last_mut() {
            Some(last) if start <= last.1 => last.1 = end,
            _ => hunks.push((start, end)),
        }
    }
    let (from, to) = match status {
        "added" => ("/dev/null".to_owned(), format!("b/{path}")),
        "removed" => (format!("a/{path}"), "/dev/null".to_owned()),
        _ => (format!("a/{path}"), format!("b/{path}")),
    };
    let mut out = if hunks.is_empty() { String::new() } else { format!("--- {from}\n+++ {to}\n") };
    for (start, end) in hunks {
        let slice = &ops[start..end];
        let old_len = slice.iter().filter(|(op, _)| *op != '+').count();
        let new_len = slice.iter().filter(|(op, _)| *op != '-').count();
        let first = |len: usize, at: usize| if len == 0 { at } else { at + 1 };
        out.push_str(&format!("@@ -{},{old_len} +{},{new_len} @@\n", first(old_len, at[start].0), first(new_len, at[start].1)));
        for (op, line) in slice {
            out.push(*op);
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

const DEV_SNAPSHOT_META: &str = "meta.json";

const AI_EDITING_OFF: &str =
    "AI plugin editing is off. Ask the user to turn on Allow AI plugin editing in Plugins, then try again.";

/// What an agent tells the user when a plugin it wrote needs permissions only the user can grant.
fn approval_answer(info: &PluginInfo) -> Option<Value> {
    let approval = info.approval.as_ref()?;
    let permissions = approval["permissions"].as_array().filter(|p| !p.is_empty())?;
    let labels = approval["permission_labels"].as_array()
        .map(|labels| labels.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("; "))
        .unwrap_or_default();
    let mut answer = approval.clone();
    answer["permissions"] = json!(permissions);
    answer["ask"] = json!(format!(
        "Ask the user to open Plugins and approve {}'s new permissions ({labels}). It stays off until they do.", info.title
    ));
    Some(answer)
}

pub(crate) enum DevEdit {
    /// A text file's content, or a PNG file's content as base64.
    Write(String),
    Delete,
    /// Exact edits, applied in order.
    Patch(Vec<PatchEdit>),
    Move { to: String },
}

pub(crate) struct PatchEdit {
    pub target: String,
    pub replacement: String,
    pub all: bool,
}

fn dev_name(name: &str) -> KernelResult<&str> {
    let name = name.trim();
    if name == SDK_NAME {
        return Err(KernelError::bad_request("'sdk' names the API files, not a plugin."));
    }
    crate::plugins::manifest::validate_plugin_name(name).map_err(|_| KernelError::bad_request(
        "Plugin name must be a plugin id: 2 to 40 lower case letters, digits and dashes, like 'my-tool' (not a title). plugins.list shows the installed ids."
    ))?;
    Ok(name)
}

fn dev_conflict(name: &str) -> KernelError {
    KernelError::new(ErrorCode::Conflict, format!("Dev plugin '{name}' already exists."))
}

fn dev_target(folder: &Path, path: &str) -> KernelResult<(String, PathBuf)> {
    if path.trim().is_empty() {
        return Err(KernelError::bad_request("Specify a relative file path inside the plugin folder."));
    }
    let path = path.replace('\\', "/");
    let parts = safe_rel_posix(&path)?;
    let filename = parts.last().unwrap();
    let extension = dev_extension(filename);
    if extension != "png" && !DEV_TEXT_EXTENSIONS.contains(&extension.as_str()) {
        return Err(KernelError::bad_request(format!(
            "Only text plugin files (.css, .glsl, .js, .json, .md, .svg, .toml, .txt, .wgsl) and .png images are allowed, got '{filename}'."
        )));
    }
    let mut target = folder.to_path_buf();
    for segment in parts {
        target.push(&segment);
        if is_link(&target) {
            return Err(KernelError::bad_request(format!("'{segment}' cannot be a link.")));
        }
    }
    Ok((path, target))
}

fn dev_size_error(path: &str) -> KernelError {
    KernelError::bad_request(format!("'{path}' exceeds the 512 KB file size limit."))
}

fn no_dev_file(name: &str, path: &str) -> KernelError {
    KernelError::not_found(format!("No file '{path}' in '{name}'."))
}

fn read_dev_bytes(name: &str, path: &str, target: &Path) -> KernelResult<Vec<u8>> {
    if !target.is_file() {
        return Err(no_dev_file(name, path));
    }
    let file = fs::File::open(target).map_err(plugin_io)?;
    let mut bytes = Vec::new();
    file.take(DEV_FILE_BYTES + 1).read_to_end(&mut bytes).map_err(plugin_io)?;
    if bytes.len() as u64 > DEV_FILE_BYTES {
        return Err(dev_size_error(path));
    }
    Ok(bytes)
}

fn read_dev_text(name: &str, path: &str, target: &Path) -> KernelResult<String> {
    let bytes = read_dev_bytes(name, path, target)?;
    String::from_utf8(bytes).map_err(|_| KernelError::bad_request(format!("'{path}' is not valid UTF-8 text.")))
}

fn is_line_break(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn dev_lines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((pos, ch)) = chars.next() {
        if is_line_break(ch) {
            let end = if ch == '\r' && chars.peek().is_some_and(|(_, ch)| *ch == '\n') {
                chars.next();
                pos + 2
            } else {
                pos + ch.len_utf8()
            };
            lines.push(&text[start..end]);
            start = end;
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

fn dev_files(folder: &Path) -> KernelResult<BTreeMap<String, u64>> {
    if is_link(folder) {
        return Err(bad_plugin("the plugin folder is a link."));
    }
    let mut pending = vec![folder.to_path_buf()];
    let mut files = BTreeMap::new();
    while let Some(dir) = pending.pop() {
        for item in fs::read_dir(dir).map_err(plugin_io)? {
            let item = item.map_err(plugin_io)?;
            let path = item.path();
            let kind = item.file_type().map_err(plugin_io)?;
            if kind.is_dir() && item.file_name() == ".git" {
                continue;
            }
            let rel = path.strip_prefix(folder).unwrap().to_string_lossy().replace('\\', "/");
            if is_link(&path) {
                return Err(bad_plugin(format!("'{rel}' is a link.")));
            }
            if kind.is_dir() {
                pending.push(path);
            } else if kind.is_file() {
                files.insert(rel, item.metadata().map_err(plugin_io)?.len());
            }
        }
    }
    Ok(files)
}

fn check_dev_budget(folder: &Path, name: &str) -> KernelResult<BTreeMap<String, u64>> {
    let files = dev_files(folder)?;
    if files.len() > 200 {
        return Err(KernelError::bad_request(format!("Plugin '{name}' cannot have more than 200 files.")));
    }
    if files.values().sum::<u64>() > 10 * 1024 * 1024 {
        return Err(KernelError::bad_request(format!("Plugin '{name}' exceeds the 10 MB total size limit.")));
    }
    Ok(files)
}

/// `tests/*.js` among a plugin's file paths, sorted.
fn test_file_names(paths: &[String]) -> Vec<String> {
    let mut names: Vec<String> = paths.iter()
        .filter(|path| path.strip_prefix("tests/").is_some_and(|rest| rest.ends_with(".js") && !rest.contains('/')))
        .cloned().collect();
    names.sort();
    names
}

/// Hands the plugin's test files to the runtime shim, which exposes their exported functions as
/// `tests` in the declaration.
fn tests_module(files: &HashMap<String, String>) -> String {
    let names = test_file_names(&files.keys().cloned().collect::<Vec<_>>());
    let imports: String = names.iter().enumerate().map(|(i, file)| format!("import * as t{i} from './{file}';\n")).collect();
    let table: Vec<String> = names.iter().enumerate().map(|(i, file)| format!("{file:?}: t{i}")).collect();
    format!("{imports}globalThis.__psTests = {{{}}};\n", table.join(", "))
}

pub(crate) fn copy_dev_tree(source: &Path, dest: &Path, name: &str) -> KernelResult<()> {
    let mut names = HashSet::new();
    for (file, capacity) in check_dev_budget(source, name)? {
        // Keep inert hidden files through snapshots, while still applying all Windows path
        // and executable-file checks. The authoring tools never select hidden paths.
        let path_check = file.split('/').map(|part| {
            if part.starts_with('.') { format!("_{part}") } else { part.to_owned() }
        }).collect::<Vec<_>>().join("/");
        checked_plugin_path(&path_check)?;
        if !names.insert(file.to_lowercase()) {
            return Err(bad_plugin("two files in it have the same name."));
        }
        let mut input = fs::File::open(source.join(&file)).map_err(plugin_io)?;
        write_plugin_file(&mut input, &dest.join(&file), &file, capacity)?;
    }
    Ok(())
}

fn dev_revision(folder: &Path) -> KernelResult<String> {
    let mut hash = Sha256::new();
    for (path, len) in check_dev_budget(folder, "revision")? {
        hash.update((path.len() as u64).to_le_bytes());
        hash.update(path.as_bytes());
        hash.update(len.to_le_bytes());
        let mut file = fs::File::open(folder.join(path)).map_err(plugin_io)?;
        std::io::copy(&mut file, &mut hash).map_err(plugin_io)?;
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn dev_cache_root(folder: &Path) -> KernelResult<PathBuf> {
    let root = folder.parent().ok_or_else(|| bad_plugin("the developer folder is unavailable."))?;
    let cache = root.join(".active");
    let plugin = cache.join(folder.file_name().unwrap_or_default());
    if [root, cache.as_path(), plugin.as_path()].into_iter().any(is_link) {
        return Err(bad_plugin("the active plugin folder is a link."));
    }
    Ok(plugin)
}

fn revision_path(root: &Path, revision: &str) -> KernelResult<PathBuf> {
    if revision.len() != 64 || !revision.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(KernelError::bad_request("Invalid plugin revision."));
    }
    let path = root.join(revision);
    if is_link(&path) {
        return Err(bad_plugin("the plugin revision is a link."));
    }
    Ok(path)
}

fn cache_dev_revision(folder: &Path, name: &str, source: &Path) -> KernelResult<(String, PathBuf)> {
    let root = dev_cache_root(folder)?;
    let revision = dev_revision(source)?;
    let path = revision_path(&root, &revision)?;
    if path.is_dir() && dev_revision(&path)? == revision {
        return Ok((revision, path));
    }
    let draft = new_plugin_stage(&root)?;
    let result = (|| {
        copy_dev_tree(source, &draft, name)?;
        let revision = dev_revision(&draft)?;
        let path = revision_path(&root, &revision)?;
        let saved = publish_dev(&draft, &path, path.exists())?;
        if let Some(saved) = saved {
            retire_plugin_folder(&saved);
        }
        Ok((revision, path))
    })();
    retire_plugin_folder(&draft);
    result
}

fn prune_dev_cache(dev_root: &Path, kept: &BTreeMap<String, BTreeSet<String>>) {
    let cache = dev_root.join(".active");
    if is_link(dev_root) || is_link(&cache) {
        return;
    }
    for plugin in fs::read_dir(&cache).into_iter().flatten().flatten() {
        let name = plugin.file_name();
        let Some(name) = name.to_str().filter(|name| dev_name(name).is_ok()) else { continue };
        let path = plugin.path();
        if is_link(&path) {
            continue;
        }
        for revision in fs::read_dir(&path).into_iter().flatten().flatten() {
            let id = revision.file_name();
            if let Some(id) = id.to_str().filter(|id| revision_path(&path, id).is_ok()) {
                if !kept.get(name).is_some_and(|set| set.contains(id)) {
                    retire_plugin_folder(&revision.path());
                }
            }
        }
    }
}

fn added_permissions(manifest: &PluginManifest, authoring: &AuthoringState) -> Vec<String> {
    manifest.permissions.iter().filter(|permission| !authoring.permissions.contains(permission)).cloned().collect()
}

fn set_deferred_revision(state: &mut PluginState, name: &str, revision: Option<String>) {
    if let Some(revision) = revision {
        state.deferred.insert(name.to_owned(), revision);
    } else {
        state.deferred.remove(name);
    }
}

fn snapshot_dev(folder: &Path, reason: &str) -> KernelResult<String> {
    let snapshots = dev_snapshot_root(folder)?;
    let draft = new_plugin_stage(&snapshots)?;
    let result = (|| {
        let files_dir = draft.join("files");
        let name = folder.file_name().and_then(|name| name.to_str()).unwrap_or("");
        copy_dev_tree(folder, &files_dir, name)?;
        let files = dev_files(&files_dir)?.into_keys().collect::<Vec<_>>();
        let id = format!("{}-{}", crate::project::utc_now_id(), draft.file_name().unwrap().to_string_lossy().trim_start_matches('.'));
        atomic_write_json(&draft.join(DEV_SNAPSHOT_META), &json!({
            "id": id, "when": utc_now_iso(), "reason": reason, "files": files,
        }))?;
        publish_dev(&draft, &snapshots.join(&id), false)?;
        for expired in dev_snapshots(folder).into_iter().skip(20) {
            retire_plugin_folder(&expired);
        }
        Ok(id)
    })();
    retire_plugin_folder(&draft);
    result
}

fn dev_diagnostic(file: &str, line: Option<u64>, message: &str) -> Value {
    json!({"file": file, "line": line, "message": message})
}

fn check_dev_source(draft: &Path, rel: &str, errors: &mut Vec<Value>, warnings: &mut Vec<Value>) -> KernelResult<()> {
    use std::sync::LazyLock;
    static CSS_COMMENT: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"(?s)/\*.*?\*/").unwrap());
    static CSS_IMPORT: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"(?i)@\s*import\b|@\\(?:0*69|0*49)").unwrap());
    static JS_WARNINGS: LazyLock<Vec<(regex::Regex, &str)>> = LazyLock::new(|| [
        (r"\beval\s*\(", "Avoid eval() in plugin scripts."),
        (r"\bnew\s+Function\s*\(", "Avoid new Function() in plugin scripts."),
        (r"(?i)<script\b", "Avoid inline <script> tags in plugin scripts."),
    ].into_iter().map(|(pattern, message)| (regex::Regex::new(pattern).unwrap(), message)).collect());
    let ext = Path::new(rel).extension().and_then(|part| part.to_str()).unwrap_or("").to_ascii_lowercase();
    if !matches!(ext.as_str(), "js" | "css" | "toml" | "json" | "md" | "txt" | "svg" | "glsl" | "wgsl") {
        return Ok(());
    }
    let path = draft.join(rel);
    let bytes = fs::read(&path).map_err(plugin_io)?;
    let Ok(content) = std::str::from_utf8(&bytes) else {
        errors.push(dev_diagnostic(rel, None, "File is not valid UTF-8 text."));
        return Ok(());
    };
    let line_at = |text: &str, start| Some(text[..start].bytes().filter(|b| *b == b'\n').count() as u64 + 1);
    if ext == "css" {
        let stripped = CSS_COMMENT.replace_all(content, |captures: &regex::Captures<'_>| {
            captures[0].chars().map(|ch| if ch == '\n' { ch } else { ' ' }).collect::<String>()
        });
        for found in CSS_IMPORT.find_iter(&stripped) {
            errors.push(dev_diagnostic(rel, line_at(&stripped, found.start()), "Plugin stylesheets cannot use @import."));
        }
    } else if ext == "js" {
        if rel.starts_with("ui/") {
            // Starting Node can take several seconds on a busy or slow machine (a Steam Deck, a parallel test
            // run); the limit only stops a check that hangs.
            if let Some(error) = check_page_syntax(&path, rel, Duration::from_secs(30)) {
                errors.push(error);
            }
        }
        for (pattern, message) in JS_WARNINGS.iter() {
            for found in pattern.find_iter(content) {
                warnings.push(dev_diagnostic(rel, line_at(content, found.start()), message));
            }
        }
    }
    Ok(())
}

fn check_page_syntax(path: &Path, rel: &str, timeout: Duration) -> Option<Value> {
    check_page_syntax_with(std::process::Command::new("node"), path, rel, timeout)
}

fn check_page_syntax_with(mut command: std::process::Command, path: &Path, rel: &str, timeout: Duration) -> Option<Value> {
    use std::process::Stdio;
    command.arg("--check").arg(path).env_remove("NODE_OPTIONS")
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => return Some(dev_diagnostic(rel, None, &format!("Could not run JavaScript syntax check: {error}"))),
    };
    let mut stderr = child.stderr.take().unwrap();
    let read = std::thread::spawn(move || {
        let mut output = Vec::new();
        let _ = stderr.by_ref().take(64 * 1024).read_to_end(&mut output);
        let _ = std::io::copy(&mut stderr, &mut std::io::sink());
        output
    });
    let deadline = Instant::now() + timeout;
    let diagnostic = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            Ok(None) => break Err("JavaScript syntax check timed out.".to_owned()),
            Err(error) => break Err(format!("Could not run JavaScript syntax check: {error}")),
        }
    };
    if diagnostic.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    let output = read.join().unwrap_or_default();
    match diagnostic {
        Ok(status) if status.success() => None,
        Err(message) => Some(dev_diagnostic(rel, None, &message)),
        Ok(_) => {
            let output = String::from_utf8_lossy(&output);
            let line = output.lines().next().and_then(|line| line.rsplit(':').next()?.trim().parse().ok());
            let message = output.lines().find_map(|line| line.find("SyntaxError:").map(|pos| line[pos..].trim()))
                .unwrap_or("JavaScript syntax error.");
            Some(dev_diagnostic(rel, line, message))
        }
    }
}

// The starter plugin for the panel and action templates: `count` lives in the project (Undo restores it),
// `bumps` in the plugin's own stored data (outside Undo). {PAGES} is filled by the template.
const PANEL_PLUGIN: &str = r#"export default definePlugin({
  actions: {
    "{ID}.ping": {
      title: "Ping",
      doc: "How many times the count was set, from this plugin's stored data.",
      http: "GET /ping",
      effect: "read",
      run: (ctx) => ({
        ok: true,
        plugin: ctx.me.name,
        bumps: ctx.me.data.exists("bumps.json") ? ctx.me.data.readJson("bumps.json").n : 0,
      }),
    },
    "{ID}.bump": {
      title: "Set count",
      doc: "Set the count to `to`; one Undo step.",
      http: "POST /bump",
      effect: "project",
      undo: "snapshot",
      args: {
        type: "object",
        properties: { to: { type: "integer" } },
        required: ["to"],
        additionalProperties: false,
      },
      run: (ctx, { to }) => {
        const bumps = (ctx.me.data.exists("bumps.json") ? ctx.me.data.readJson("bumps.json").n : 0) + 1;
        ctx.project.setData({ {ID}_count: to });
        ctx.me.data.writeJson("bumps.json", { n: bumps });
        return { count: to, bumps };
      },
    },
  }{PAGES}
});
"#;

// The panel the page templates share. One sync() writes every control from the state; it runs on every
// state change and when a job ends. The edit is queued with ps.pending and applied at once, so each click is
// one Undo step.
const PANEL_BODY: &str = r#"const KEY = "{ID}_count";
let bumps = null;
const status = ps.ui.status("");
const add = ps.ui.button("Add one", { primary: true, onClick: () => bump() });
const panel = ps.ui.frame({ title: {LABEL} }, status, add);
const data = () => ps.state.get()?.project?.data;
const count = () => data()?.[KEY] ?? 0;

function sync() {
  const open = !!data();
  add.disabled = !open || ps.busy();
  status.textContent = !open ? "No project" : bumps === null ? String(count()) : `${count()} (${bumps} saved)`;
}

async function refresh() {
  const answer = await ps.call("{ID}.ping", {}).catch(() => null);
  bumps = answer ? answer.bumps : null;
  sync();
}

async function bump() {
  await ps.pending.add({
    key: "count", label: "Add one", action: "{ID}.bump",
    value: count() + 1, previous: count(), args: (value) => ({ to: value }),
  });
  await ps.pending.apply(["count"]);
  await refresh();
}

const offs = [ps.on("state", sync), ps.on("busy", sync)];
sync();
refresh();
"#;

fn indent(text: &str, spaces: usize) -> String {
    let pad = " ".repeat(spaces);
    text.lines().map(|line| if line.is_empty() { String::new() } else { format!("{pad}{line}") }).collect::<Vec<_>>().join("\n")
}

fn dev_starter(
    name: &str, title: Option<String>, description: String, template: &str,
) -> KernelResult<Vec<(&'static str, String)>> {
    let caption = name.replace('-', " ");
    let caption = caption.split_whitespace().map(|word| {
        let mut chars = word.chars();
        chars.next().map(|first| first.to_ascii_uppercase().to_string() + chars.as_str()).unwrap_or_default()
    }).collect::<Vec<_>>().join(" ");
    let title = title.unwrap_or(caption);
    let title = if title.trim().is_empty() { name } else { title.trim() };
    let description = if description.trim().is_empty() { format!("{title} plugin.") } else { description.trim().to_owned() };
    let manifest = format!(
        "name = {name}\nversion = \"0.1.0\"\napi = \"1\"\nmain = \"plugin.js\"\ntitle = {title}\ndescription = {description}\nauthor = \"Polysprite contributors\"\n",
        name = json!(name), title = json!(title), description = json!(description),
    );
    let screen = json!(name.replace('-', "_")).to_string();
    let label = json!(title).to_string();
    let action_name = |suffix: &str| json!(format!("{}.{}", name.replace('-', "_"), suffix)).to_string();
    let mut result = vec![("plugin.toml", manifest)];
    match template {
        "workbench" | "drawer" | "sidebar" => {
            let id = name.replace('-', "_");
            let fill = |text: &str| text.replace("{ID}", &id).replace("{NAME}", name).replace("{LABEL}", &label).replace("{SCREEN}", &screen);
            result[0].1.push_str("permissions = [\"projects\"]\n");
            if template == "drawer" {
                result[0].1.push_str(&fill(
                    "\n[[pages]]\nid = \"panel\"\ntitle = {LABEL}\nslot = \"app.drawer\"\nscripts = [\"panel.js\"]\n\n[[drawers]]\nid = \"panel\"\ntitle = {LABEL}\nicon = \"ps-icon-pixels\"\npage = \"panel\"\n",
                ));
            }
            let pages = match template {
                "workbench" => fill(",\n  screens: { {SCREEN}: { label: {LABEL}, layout: \"workbench\" } },\n  pages: [{ id: \"{NAME}.0\", slot: \"screen.workbench\", screen: {SCREEN},\n    title: {LABEL}, scripts: [\"workbench.js\"], styles: [\"workbench.css\"] }]"),
                "sidebar" => fill(",\n  pages: [{ id: \"{NAME}.panel\", slot: \"3d.sidebar\", screen: \"3d\", title: {LABEL}, kit: \"core\", scripts: [\"panel.js\"] }]"),
                _ => String::new(),
            };
            let js = fill(PANEL_PLUGIN).replace("{PAGES}", &pages);
            let body = fill(PANEL_BODY);
            result.push(("plugin.js", js));
            match template {
                "workbench" => {
                    let page = fill("ps.mount(\"screen.workbench\", null, {\n  screen: {SCREEN},\n  mount(wb) {\n    const shell = document.createElement(\"div\");\n    shell.className = \"wb-shell\";\n    {BODY}\n    shell.append(panel);\n    wb.root.append(shell);\n  }\n});\n").replace("{BODY}", &indent(&body, 4));
                    let css = ".wb-shell {\n  display: grid;\n  grid-template-rows: auto 1fr;\n  width: 100%;\n  height: 100%;\n  padding: 12px;\n  gap: 10px;\n  background: var(--ps-bg-0);\n  color: var(--ps-text);\n  font: 600 12px/1.35 var(--ps-font-ui);\n}\n";
                    result.extend([("ui/workbench.js", page), ("ui/workbench.css", css.to_owned())]);
                }
                "drawer" => {
                    result.push(("ui/panel.js", format!("{body}\nps.mount(\"app.drawer\", panel);\n")));
                }
                _ => {
                    result.push(("ui/panel.js", format!(
                        "export function mount(root, ps) {{\n{}\n  root.append(panel);\n  return () => offs.forEach((off) => off());\n}}\n",
                        indent(&body, 2),
                    )));
                }
            }
        }
        "gallery" => {
            let action = action_name("run");
            let card = action_name("make");
            let js = format!(r#"const SIZE = {{ type: "integer", title: "Size", minimum: 16, maximum: 256, default: 64 }};
export default definePlugin({{
  actions: {{
    {action}: {{
      title: {make_title}, doc: "Create a gallery item.", http: "POST /run", effect: "project", undo: "snapshot",
      args: {{ type: "object", properties: {{ size: SIZE }} }},
      run(ctx, args) {{
        const n = args.size;
        const data = new Uint8Array(n * n * 4);
        for (let i = 0; i < data.length; i += 4) data.set([90, 180, 140, 255], i);
        const image = ctx.kernels.image_encode_rgba_nd({{ tensor: ctx.nd("uint8", [n, n, 4], data) }});
        return {{ result: ctx.results("items").add(image.blob, {{ label: n + " px", settings: args }}) }};
      }}
    }}
  }},
  screens: {{
    {screen}: {{
      label: {label}, view: "image",
      results: {{ name: "items", label: {label}, tile: 128 }},
      doing: {doing},
      making: "{{size}} px",
      cards: {{
        {card}: {{ card: {label}, mainAction: {action}, mainLabel: "Make", fields: {{ type: "object", properties: {{ size: SIZE }} }} }}
      }}
    }}
  }}
}});"#, make_title = json!(format!("Make {title}")), doing = json!(format!("Making {}", title.chars().take(24).collect::<String>())));
            result.push(("plugin.js", js));
        }
        "hook" => {
            result[0].1.push_str(
                "\n[settings.amount]\ntitle = \"Amount\"\ntype = \"integer\"\ndefault = 10\nmin = 0\nmax = 100\n",
            );
            result.push(("plugin.js", r#"export default definePlugin({
  hooks: [{
    // Change stage to any declared stage; use ctx.nd.fromImage(...) for pixel buffers.
    stage: "export.files",
    run(ctx, files) {
      const _amount = ctx.me.settings().amount;
      return { ...files };
    }
  }]
});"#.to_owned()));
        }
        "exporter" => {
            let exporter_id = action_name("txt");
            let exp_label = json!(format!("{title} (.txt)")).to_string();
            let js = format!(r#"export default definePlugin({{
  exporters: {{
    {exporter_id}: {{
      label: {exp_label},
      ext: "txt",
      accepts: ["final", "rigged"],
      run(_ctx, model, _options) {{
        const text = JSON.stringify({{ id: model?.id || "item" }}, null, 2) + "\n";
        return {{ ".txt": new TextEncoder().encode(text) }};
      }}
    }}
  }}
}});"#);
            result.push(("plugin.js", js));
        }
        "action" => {
            let id = name.replace('-', "_");
            let js = r#"export default definePlugin({
  actions: {
    "{ID}.run": {
      title: "Run",
      doc: "Echo the note and the last one remembered. Effect \"read\": it changes nothing.",
      http: "POST /run",
      effect: "read",
      agent: true,
      args: {
        type: "object",
        additionalProperties: false,
        properties: { note: { type: "string", default: "" } }
      },
      result: {
        type: "object",
        additionalProperties: false,
        properties: { ok: { type: "boolean" }, note: { type: "string" }, last: { type: "string" } }
      },
      run(ctx, args) {
        const last = ctx.me.data.exists("last.json") ? ctx.me.data.readJson("last.json").note : "";
        return { ok: true, note: args.note || "", last };
      }
    },
    "{ID}.remember": {
      title: "Remember",
      doc: "Keep the note in this plugin's stored data. Effect \"global\": it writes outside the project, so Undo doesn't cover it. To change the open project use effect \"project\", undo \"snapshot\" and the projects permission.",
      http: "POST /remember",
      effect: "global",
      agent: true,
      args: {
        type: "object",
        additionalProperties: false,
        required: ["note"],
        properties: { note: { type: "string" } }
      },
      run(ctx, args) {
        ctx.me.data.writeJson("last.json", { note: args.note });
        return { ok: true };
      }
    }
  }
});"#.replace("{ID}", &id);
            result.push(("plugin.js", js));
        }
        _ => return Err(KernelError::bad_request("Template must be one of workbench, drawer, sidebar, gallery, hook, exporter, action.")),
    }
    Ok(result)
}

fn rewrite_fork_identity(
    stage: &Path,
    source_name: &str,
    target_name: &str,
    title: Option<&str>,
) -> KernelResult<()> {
    let manifest_path = stage.join("plugin.toml");
    let raw = fs::read_to_string(&manifest_path).map_err(plugin_io)?;
    let mut out = String::with_capacity(raw.len() + 64);
    let mut in_header = true;
    let mut replaced_name = false;
    let mut replaced_title = false;
    let old_page_prefix = format!("{source_name}.");
    let new_page_prefix = format!("{target_name}.");
    for line in raw.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with('[') {
            in_header = false;
        }
        let nl = if line.ends_with("\r\n") { "\r\n" } else if line.ends_with('\n') { "\n" } else { "" };
        if in_header && is_toml_key_line(trimmed, "name") {
            out.push_str(&format!("name = {}{nl}", json!(target_name)));
            replaced_name = true;
            continue;
        }
        if in_header && title.is_some() && is_toml_key_line(trimmed, "title") {
            out.push_str(&format!("title = {}{nl}", json!(title.unwrap())));
            replaced_title = true;
            continue;
        }
        if !in_header && is_toml_key_line(trimmed, "id") {
            let rewritten = line
                .replace(&format!("\"{old_page_prefix}"), &format!("\"{new_page_prefix}"))
                .replace(&format!("'{old_page_prefix}"), &format!("'{new_page_prefix}"));
            out.push_str(&rewritten);
            continue;
        }
        out.push_str(line);
    }
    if !replaced_name {
        out = format!("name = {}\n{out}", json!(target_name));
    }
    if let Some(t) = title {
        if !replaced_title {
            out = format!("title = {}\n{out}", json!(t));
        }
    }
    atomic_write_bytes(&manifest_path, out.as_bytes())?;
    let manifest = load_manifest(stage, false)?;
    if manifest.name != target_name {
        return Err(KernelError::bad_request(format!(
            "Forked manifest name '{}' does not match '{target_name}'.",
            manifest.name
        )));
    }
    let old_prefix = format!("{}.", source_name.replace('-', "_"));
    let new_prefix = format!("{}.", target_name.replace('-', "_"));
    let mut stack = vec![stage.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).map_err(plugin_io)? {
            let entry = entry.map_err(plugin_io)?;
            let path = entry.path();
            if is_link(&path) {
                continue;
            }
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if !matches!(ext, "js" | "mjs") {
                continue;
            }
            let Ok(text) = fs::read_to_string(&path) else { continue };
            let mut updated = text
                .replace(&format!("\"{old_prefix}"), &format!("\"{new_prefix}"))
                .replace(&format!("'{old_prefix}"), &format!("'{new_prefix}"));
            if old_page_prefix != old_prefix {
                updated = updated
                    .replace(&format!("\"{old_page_prefix}"), &format!("\"{new_page_prefix}"))
                    .replace(&format!("'{old_page_prefix}"), &format!("'{new_page_prefix}"));
            }
            if updated != text {
                atomic_write_bytes(&path, updated.as_bytes())?;
            }
        }
    }
    Ok(())
}

fn is_toml_key_line(trimmed: &str, key: &str) -> bool {
    trimmed
        .strip_prefix(key)
        .is_some_and(|rest| rest.trim_start().starts_with('='))
}

fn dev_snapshot_root(folder: &Path) -> KernelResult<PathBuf> {
    let root = folder.parent().ok_or_else(|| bad_plugin("the developer folder is unavailable."))?;
    let parent = root.join(".snapshots");
    let snapshots = parent.join(folder.file_name().unwrap_or_default());
    if is_link(root) || is_link(&parent) || is_link(&snapshots) {
        return Err(bad_plugin("the snapshots folder is a link."));
    }
    Ok(snapshots)
}

fn dev_snapshots(folder: &Path) -> Vec<PathBuf> {
    let mut paths = dev_snapshot_root(folder).ok().and_then(|root| fs::read_dir(root).ok())
        .into_iter().flatten().flatten().map(|entry| entry.path())
        .filter(|path| path.is_dir() && !is_link(path) && !path.file_name().unwrap_or_default().to_string_lossy().starts_with('.'))
        .filter(|path| path.join("plugin.toml").is_file() || (path.join(DEV_SNAPSHOT_META).is_file() && !is_link(&path.join("files"))))
        .collect::<Vec<_>>();
    paths.sort_by(|a, b| {
        let changed = |path: &Path| fs::metadata(path).and_then(|metadata| metadata.modified()).ok();
        changed(b).cmp(&changed(a)).then_with(|| b.cmp(a))
    });
    paths
}

fn retire_plugin_folder(folder: &Path) {
    if !is_link(folder) && folder.is_dir() {
        let _ = fs::remove_dir_all(folder);
    }
}

fn read_plugin_state(path: &Path) -> PluginState {
    if is_link(path) || !path.is_file() {
        return PluginState::default();
    }
    fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

fn str_or(obj: &Map<String, Value>, key: &str, fallback: &str) -> String {
    obj.get(key)
        .and_then(|v| v.as_str())
        .unwrap_or(fallback)
        .to_string()
}

fn str_vec(val: Option<&Value>) -> Vec<String> {
    val.and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn opt_str_vec(val: Option<&Value>) -> Option<Vec<String>> {
    val.and_then(|v| v.as_array()).map(|arr| {
        arr.iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect()
    })
}

fn fn_ref(val: Option<&Value>) -> Option<String> {
    val.and_then(|v| v.get("$fn"))
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

fn parse_effect(val: Option<&Value>) -> KernelResult<Option<Effect>> {
    let Some(s) = val.and_then(|v| v.as_str()) else {
        return Ok(None);
    };
    match s {
        "read" => Ok(Some(Effect::Read)),
        "project" => Ok(Some(Effect::Project)),
        "global" => Ok(Some(Effect::Global)),
        other => Err(KernelError::bad_request(format!(
            "Invalid effect '{other}': expected 'read', 'project', or 'global'."
        ))),
    }
}

fn parse_undo(val: Option<&Value>) -> KernelResult<Option<UndoPolicy>> {
    let Some(s) = val.and_then(|v| v.as_str()) else {
        return Ok(None);
    };
    match s {
        "snapshot" => Ok(Some(UndoPolicy::Snapshot)),
        "keep" => Ok(Some(UndoPolicy::Keep)),
        "clear" => Ok(Some(UndoPolicy::Clear)),
        other => Err(KernelError::bad_request(format!(
            "Invalid undo policy '{other}': expected 'snapshot', 'keep', or 'clear'."
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::{KernelRuntime, KernelRuntimeConfig};

    fn f3_runtime(root: &Path) -> Arc<KernelRuntime> {
        let mut config = KernelRuntimeConfig::from_root(root.to_owned());
        config.dev_watch = false;
        config.plugin_dirs.truncate(2);
        config.plugin_dirs.push(root.join("data/plugins-dev"));
        let rt = KernelRuntime::new(config, None, tokio::runtime::Handle::current());
        rt.plugins.load_all().unwrap();
        rt
    }

    fn f3_root(name: &str) -> PathBuf {
        let root = unique_tmp_path(&std::env::temp_dir().join(name));
        fs::create_dir_all(root.join("app/ui")).unwrap();
        root
    }

    fn f3_plugin(root: &Path, name: &str, code: &str) {
        let folder = root.join("plugins").join(name);
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("plugin.toml"), format!(
            "name = {name:?}\ntitle = {name:?}\nversion = \"0.1.0\"\napi = \"1\"\ndefault = \"on\"\nmain = \"plugin.js\"\n"
        )).unwrap();
        fs::write(folder.join("plugin.js"), code).unwrap();
    }

    async fn f3_agent(rt: &Arc<KernelRuntime>, id: &str, args: Value) -> KernelResult<Value> {
        rt.execute_tool(id, args, None, CancelToken::default()).await
    }

    async fn f3_user(rt: &Arc<KernelRuntime>, id: &str, args: Value) -> KernelResult<Value> {
        let action = rt.find_action(id).unwrap();
        rt.run_action(&action, args, crate::http::RunOpts {
            actor: Some(crate::http::Actor::User), ..Default::default()
        }).await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn a_library_runs_in_the_plugins_that_require_it_and_an_edit_that_breaks_one_is_refused() {
        let root = f3_root("f3-library");
        let lib = root.join("plugins/util");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("plugin.toml"), "name = \"util\"\nversion = \"0.1.0\"\napi = \"1\"\ndefault = \"on\"\nlibrary = true\n").unwrap();
        fs::write(lib.join("math.js"), "export const twice = (x) => 2 * x;\n").unwrap();
        fs::create_dir_all(lib.join("ui")).unwrap();
        fs::write(lib.join("ui/panel.js"), "// shared panel\n").unwrap();
        f3_plugin(&root, "user", r#"import { twice } from "./util/math.js";
            definePlugin({actions: {"user.run": {effect: "read", run() { return twice(21); }}}});"#);
        let toml = root.join("plugins/user/plugin.toml");
        fs::write(&toml, fs::read_to_string(&toml).unwrap() + "requires = [\"util\"]\n"
            + "[[pages]]\nid = \"user.panel\"\ntitle = \"User\"\nslot = \"user.slot\"\nscripts = [\"util/panel.js\"]\n").unwrap();
        let rt = f3_runtime(&root);
        let info = rt.plugins.info("user").unwrap();
        assert!(info.loaded, "{:?} / {:?}", info.error, rt.plugins.info("util").map(|i| i.error));
        assert_eq!(f3_user(&rt, "user.run", json!({})).await.unwrap(), 42);

        rt.plugins.set_ai_editing(true).unwrap();
        rt.plugins.dev_fork("util", None, None, false, true).await.unwrap();
        let broken = DevEdit::Write("export const half = (x) => x / 2;\n".into());
        let written = rt.plugins.dev_write("util".into(), vec![("math.js".into(), broken)], true, false).await.unwrap();
        assert_eq!(written["rolled_back"], true, "{written}");
        assert!(written["error"].as_str().unwrap().contains("'user' doesn't load"), "{written}");
        assert_eq!(f3_user(&rt, "user.run", json!({})).await.unwrap(), 42);

        let working = DevEdit::Write("export const twice = (x) => 2 * x + 1;\n".into());
        let written = rt.plugins.dev_write("util".into(), vec![("math.js".into(), working)], true, false).await.unwrap();
        assert_eq!(written["rolled_back"], false, "{written}");
        assert_eq!(f3_user(&rt, "user.run", json!({})).await.unwrap(), 43);
        assert!(rt.plugins.pin("plugin:user").unwrap().agent_authored, "the agent's library code runs as the agent");

        let written = rt.plugins.dev_write("util".into(), vec![("ui/panel.js".into(), DevEdit::Delete)], true, false).await.unwrap();
        assert_eq!(written["rolled_back"], true, "{written}");
        assert!(written["error"].as_str().unwrap().contains("A page of 'user' loads 'util/panel.js'"), "{written}");
        rt.plugins.close_all();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn undoing_or_removing_a_library_its_users_need_is_refused() {
        let root = f3_root("f3-library-undo");
        f3_plugin(&root, "user", r#"import { twice } from "./kit/math.js";
            definePlugin({actions: {"user.run": {effect: "read", run() { return twice(21); }}}});"#);
        let toml = root.join("plugins/user/plugin.toml");
        fs::write(&toml, fs::read_to_string(&toml).unwrap() + "requires = [\"kit\"]\n").unwrap();
        let rt = f3_runtime(&root);
        rt.plugins.set_ai_editing(true).unwrap();
        rt.plugins.dev_create("kit".into(), None, "".into(), "action".into(), true, true).await.unwrap();
        let library = "name = \"kit\"\nversion = \"0.1.0\"\napi = \"1\"\ndefault = \"on\"\nlibrary = true\n";
        let written = rt.plugins.dev_write("kit".into(), vec![
            ("plugin.toml".into(), DevEdit::Write(library.into())), ("plugin.js".into(), DevEdit::Delete),
            ("math.js".into(), DevEdit::Write("export const twice = (x) => 2 * x;\n".into())),
        ], true, true).await.unwrap();
        assert_eq!(written["rolled_back"], false, "{written}");
        assert_eq!(f3_user(&rt, "user.run", json!({})).await.unwrap(), 42);

        let refused = rt.plugins.dev_revert("kit".into(), None, true).await.unwrap_err();
        assert!(refused.message.contains("'user' requires the library 'kit'"), "{}", refused.message);
        let refused = rt.plugins.dev_remove("kit", true).await.unwrap_err();
        assert!(refused.message.contains("'user' requires the library 'kit'"), "{}", refused.message);
        assert_eq!(f3_user(&rt, "user.run", json!({})).await.unwrap(), 42);
        rt.plugins.close_all();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn authoring_reload_drains_the_previous_engine_and_keeps_disable_semantics() {
        let root = f3_root("f3-drain");
        let first = r#"definePlugin({actions: {
            "alpha.run": {effect: "read", long: true, run(_ctx, args) {
                const end = Date.now() + (args.wait || 0);
                while (Date.now() < end) {}
                return "old code";
            }}
        }});"#;
        f3_plugin(&root, "alpha", first);
        let rt = f3_runtime(&root);
        rt.plugins.set_ai_editing(true).unwrap();
        rt.plugins.dev_fork("alpha", None, None, false, true).await.unwrap();
        let old = rt.plugins.pin("plugin:alpha").unwrap();
        // Longer than a reload takes on a busy machine, so the old call is still running when it ends.
        let call = {
            let rt = Arc::clone(&rt);
            tokio::spawn(async move { f3_user(&rt, "alpha.run", json!({"wait": 15000})).await })
        };
        tokio::time::timeout(Duration::from_secs(10), async {
            while old.in_flight.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }).await.unwrap();
        let new = first.replace("old code", "new code");
        let written = rt.plugins.dev_write("alpha".into(), vec![("plugin.js".into(), DevEdit::Write(new))], true, false).await.unwrap();
        assert_eq!(written["reloaded"], true, "{written}");
        assert!(!call.is_finished(), "reload must complete while the old generation is running");
        assert_eq!(f3_user(&rt, "alpha.run", json!({})).await.unwrap(), "new code");
        assert_eq!(call.await.unwrap().unwrap(), "old code");

        let current = rt.plugins.pin("plugin:alpha").unwrap();
        let call = {
            let rt = Arc::clone(&rt);
            tokio::spawn(async move { f3_user(&rt, "alpha.run", json!({"wait": 5000})).await })
        };
        tokio::time::timeout(Duration::from_secs(10), async {
            while current.in_flight.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }).await.unwrap();
        rt.plugins.disable("alpha").await.unwrap();
        assert!(call.await.unwrap().is_err(), "turning off a plugin must stop its calls");
        assert!(current.closed.load(Ordering::SeqCst));
        rt.shutdown();
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn authoring_agent_policy_reaches_actions_routes_hooks_and_nested_project_calls() {
        let root = f3_root("f3-actor");
        f3_plugin(&root, "gate", r#"definePlugin({
            stages: {"gate.tests": {}},
            actions: {
                "gate.private": {effect: "read", agent: "user only", run() { return "user only"; }},
                "gate.ask": {effect: "read", asksFirst() { return "test a change"; }, run() { return "confirmed"; }},
                "gate.hook": {effect: "read", run(ctx) { return ctx.runHooks("gate.tests", {}); }}
            }
        });"#);
        f3_plugin(&root, "editor", r#"definePlugin({
            actions: {
                "editor.private": {effect: "read", agent: "user only", run() { return true; }},
                "editor.forward": {effect: "read", run(ctx) { return ctx.call("gate.private", {}); }},
                "editor.project": {effect: "project", undo: "snapshot", run(ctx) { return ctx.call("gate.ask", {}); }}
            },
            routes: {"GET /test": {effect: "read", async run(ctx) {
                return {json: await ctx.call("gate.private", {})};
            }}},
            hooks: [{stage: "gate.tests", run(ctx) { return ctx.call("gate.private", {}); }}]
        });"#);
        let rt = f3_runtime(&root);
        rt.plugins.set_ai_editing(true).unwrap();
        assert_eq!(f3_user(&rt, "editor.forward", json!({})).await.unwrap(), "user only");
        rt.plugins.dev_fork("editor", None, None, false, false).await.unwrap();
        for action in ["editor.private", "editor.forward", "gate.hook"] {
            let error = f3_user(&rt, action, json!({})).await.unwrap_err();
            assert_eq!(error.code, ErrorCode::Forbidden, "{action}: {error:?}");
        }
        let error = f3_user(&rt, "editor.project", json!({})).await.unwrap_err();
        assert_eq!(error.message, "Ask the user before taking the project lock.");

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        assert_ne!(address.port(), 7865);
        let router = rt.router();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap(); });
        let response = reqwest::get(format!("http://{address}/api/plugins/editor/test")).await.unwrap();
        assert_eq!(response.status(), 403);
        let info = rt.plugins.info("editor").unwrap();
        let revision = info.approval.unwrap()["snapshot"].as_str().unwrap().to_owned();
        rt.plugins.approve_dev("editor".into(), revision).await.unwrap();
        assert_eq!(f3_user(&rt, "editor.forward", json!({})).await.unwrap(), "user only");
        assert_eq!(f3_user(&rt, "gate.hook", json!({})).await.unwrap(), "user only");
        server.abort();
        rt.shutdown();
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn a_page_write_answers_with_the_full_check_and_a_waiting_plugin_names_its_approval() {
        let root = f3_root("f3-page-check");
        let rt = f3_runtime(&root);
        rt.plugins.set_ai_editing(true).unwrap();
        let made = f3_agent(&rt, "plugin.create", json!({"name": "panel-demo", "template": "workbench"})).await.unwrap();
        assert!(made["approval"].is_object(), "{made}");
        let error = rt.find_action("panel_demo.bump").unwrap_err();
        assert!(error.message.contains("waiting for the user's approval") && error.message.contains("panel-demo") || error.message.contains("Panel Demo"), "{error:?}");
        let page = f3_agent(&rt, "plugin.write_file", json!({"name": "panel-demo", "path": "ui/workbench.js", "content": "ps.mount(\"screen.workbench\", null, {screen: \"panel_demo\", mount() {}});\n"})).await.unwrap();
        let listed = f3_agent(&rt, "plugin.check", json!({"name": "panel-demo"})).await.unwrap();
        assert_eq!(page["check"]["actions"], listed["actions"], "{page}");
        assert_eq!(page["check"]["actions"], json!(["panel_demo.bump", "panel_demo.ping"]), "{page}");
    }

    #[tokio::test]
    async fn a_call_answer_keeps_its_text_and_names_no_local_path() {
        let root = f3_root("f3-answer-paths");
        f3_plugin(&root, "base", r##"definePlugin({actions: {"base.echo": {effect: "read", run(_ctx, args) { return args; }}}});"##);
        f3_plugin(&root, "caller", r##"definePlugin({actions: {"caller.relay": {effect: "read", run(ctx, args) { return ctx.call("base.echo", args); }}}});"##);
        let rt = f3_runtime(&root);
        let kept = json!({"code": "// a comment\nps.call('x');", "route": "/api/lite/state", "url": "https://example.com/home/a",
            "list": ["/", "\\d+", "ui/home/a.js", "$model:net/w.onnx"], "ratio": "16:9"});
        assert_eq!(f3_user(&rt, "caller.relay", kept.clone()).await.unwrap(), kept);
        let local = json!({"prompt": "see C:\\My Games\\a b\\c.png, then D:/x/y", "list": ["/home/jo doe/a.png", "\\\\nas\\jo\\a.png"],
            "note": "failed (/run/media/jo/a.png): file:///tmp/jo"});
        assert_eq!(f3_user(&rt, "caller.relay", local).await.unwrap(), json!({"prompt": "see <path>, then <path>",
            "list": ["<path>", "<path>"], "note": "failed (<path>): file://<path>"}));
        rt.shutdown();
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn an_agents_new_plugin_is_on_unless_its_template_needs_a_permission() {
        let root = f3_root("f3-template-approval");
        f3_plugin(&root, "fixture", r#"definePlugin({stages: {"export.files": {}}});"#);
        let rt = f3_runtime(&root);
        rt.plugins.set_ai_editing(true).unwrap();
        for (template, asks) in [("workbench", true), ("drawer", true), ("sidebar", true), ("gallery", false),
            ("hook", false), ("exporter", false), ("action", false)] {
            let made = f3_agent(&rt, "plugin.create", json!({"name": format!("new-{template}"), "template": template})).await.unwrap();
            assert_eq!((&made["enabled"], &made["loaded"]), (&json!(!asks), &json!(!asks)), "{made}");
            let permissions = if asks { json!(["projects"]) } else { Value::Null };
            assert_eq!(made["approval"]["permissions"], permissions, "{made}");
        }
        rt.shutdown();
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn an_agent_runs_what_it_writes_calls_unlisted_actions_and_can_remove_it() {
        let root = f3_root("f3-run-own");
        f3_plugin(&root, "base", r#"definePlugin({actions: {
            "base.info": {effect: "read", agent: false, run() { return "info"; }},
            "base.secret": {effect: "read", agent: "user only", run() { return "secret"; }}
        }});"#);
        let rt = f3_runtime(&root);

        let error = f3_agent(&rt, "plugin.create", json!({"name": "dice"})).await.unwrap_err();
        assert!(error.message.contains("Allow AI plugin editing"), "{error:?}");
        rt.plugins.set_ai_editing(true).unwrap();

        let made = f3_agent(&rt, "plugin.create", json!({"name": "dice", "template": "action"})).await.unwrap();
        assert_eq!((made["enabled"].clone(), made["loaded"].clone()), (json!(true), json!(true)), "{made}");
        assert_eq!(f3_agent(&rt, "dice.run", json!({"note": "hi"})).await.unwrap()["note"], "hi");

        let code = r#"export default definePlugin({actions: {
            "dice.run": {effect: "read", run(ctx) { return ctx.call("base.info", {}); }},
            "dice.peek": {effect: "read", run(ctx) { return ctx.call("base.secret", {}); }}
        }});"#;
        let write = f3_agent(&rt, "plugin.write_file", json!({"name": "dice", "path": "plugin.js", "content": code})).await.unwrap();
        assert_eq!(write["reloaded"], true, "{write}");
        assert_eq!(f3_agent(&rt, "dice.run", json!({})).await.unwrap(), "info");
        assert_eq!(f3_agent(&rt, "dice.peek", json!({})).await.unwrap_err().code, ErrorCode::Forbidden);

        f3_agent(&rt, "plugin.write_file", json!({"name": "dice", "path": "note.txt", "content": "x"})).await.unwrap();
        let deleted = f3_agent(&rt, "plugin.delete_file", json!({"name": "dice", "path": "note.txt"})).await.unwrap();
        assert_eq!(deleted["files"][0]["deleted"], true, "{deleted}");
        assert!(!root.join("data/plugins-dev/dice/note.txt").exists());
        let broken = f3_agent(&rt, "plugin.delete_file", json!({"name": "dice", "path": "plugin.js"})).await.unwrap();
        assert_eq!(broken["rolled_back"], true, "{broken}");

        f3_agent(&rt, "plugin.remove", json!({"name": "dice"})).await.unwrap();
        assert!(rt.find_action("dice.run").is_err());
        assert_eq!(f3_agent(&rt, "plugin.remove", json!({"name": "base"})).await.unwrap_err().code, ErrorCode::NotFound);
        f3_agent(&rt, "plugin.revert", json!({"name": "dice"})).await.unwrap();
        assert_eq!(f3_agent(&rt, "dice.run", json!({})).await.unwrap(), "info");

        rt.plugins.set_ai_editing(false).unwrap();
        let error = f3_agent(&rt, "plugin.read_file", json!({"name": "dice"})).await.unwrap_err();
        assert!(error.message.contains("Allow AI plugin editing"), "{error:?}");
        rt.shutdown();
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn authoring_new_permissions_wait_for_the_exact_approved_revision_across_restart() {
        let root = f3_root("f3-permissions");
        f3_plugin(&root, "editor", r#"definePlugin({actions: {
            "editor.read": {effect: "read", run() { return "old code"; }},
            "editor.private": {effect: "read", agent: "user only", run() { return true; }}
        }});"#);
        let rt = f3_runtime(&root);
        rt.plugins.set_ai_editing(true).unwrap();
        let result = rt.execute_tool("plugin.fork", json!({"name": "editor"}), None, CancelToken::default()).await.unwrap();
        assert_eq!(result["reloaded"], true);
        let first_approval = rt.plugins.info("editor").unwrap().approval.unwrap()["snapshot"].as_str().unwrap().to_owned();
        rt.plugins.approve_dev("editor".into(), first_approval.clone()).await.unwrap();
        let code = r#"definePlugin({actions: {"editor.read": {effect: "read", run() { return "new code"; }}}});"#;
        let write = rt.plugins.dev_write("editor".into(), vec![("plugin.js".into(), DevEdit::Write(code.into()))], false, false).await.unwrap();
        assert_eq!(write["reloaded"], false);
        assert_eq!(f3_user(&rt, "editor.read", json!({})).await.unwrap(), "old code");

        let folder = root.join("data/plugins-dev/editor");
        let manifest = fs::read_to_string(folder.join("plugin.toml")).unwrap() + "permissions = [\"library\"]\n";
        let write = rt.plugins.dev_write("editor".into(), vec![("plugin.toml".into(), DevEdit::Write(manifest))], true, false).await.unwrap();
        assert_eq!(write["reloaded"], false, "{write}");
        assert_eq!(write["approval"]["permissions"], json!(["library"]));
        assert_eq!(f3_user(&rt, "editor.read", json!({})).await.unwrap(), "old code");
        assert_eq!(rt.plugins.permissions_map()["editor"], json!([]));
        assert_eq!(rt.plugins.approve_dev("editor".into(), first_approval).await.unwrap_err().code, ErrorCode::Stale);
        let revision = write["approval"]["snapshot"].as_str().unwrap().to_owned();

        rt.shutdown();
        drop(rt);
        let rt = f3_runtime(&root);
        assert_eq!(f3_user(&rt, "editor.read", json!({})).await.unwrap(), "old code");
        assert_eq!(rt.plugins.permissions_map()["editor"], json!([]));
        assert_eq!(rt.plugins.info("editor").unwrap().approval.unwrap()["snapshot"], revision);
        rt.plugins.approve_dev("editor".into(), revision).await.unwrap();
        assert_eq!(f3_user(&rt, "editor.read", json!({})).await.unwrap(), "new code");
        assert_eq!(rt.plugins.permissions_map()["editor"], json!(["library"]));
        assert!(rt.plugins.info("editor").unwrap().approval.is_none());

        rt.plugins.dev_write("editor".into(), vec![("note.txt".into(), DevEdit::Write("new note".into()))], true, false).await.unwrap();
        assert!(rt.plugins.info("editor").unwrap().approval.is_some(), "the next agent edit requires fresh approval");
        assert!(rt.plugins.pin("plugin:editor").unwrap().agent_authored);
        rt.shutdown();
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn authoring_check_leaves_the_registry_settings_running_engine_and_events_unchanged() {
        let root = f3_root("f3-check");
        // This fixture supplies the generic stage used by the hook template.
        f3_plugin(&root, "fixture", r#"definePlugin({stages: {"export.files": {}}});"#);
        let rt = f3_runtime(&root);
        rt.plugins.set_ai_editing(true).unwrap();
        let created = rt.plugins.dev_create("check-demo".into(), None, "".into(), "workbench".into(), true, true).await.unwrap();
        assert_eq!(created["check"]["ok"], true, "{created}");
        let engine = rt.plugins.engine_of("check-demo");
        let registry_before = rt.state.registry.read().unwrap().actions.clone();
        let folder = root.join("data/plugins-dev/check-demo");
        fs::write(folder.join("ui/workbench.js"), "eval('1');\nnew Function('return 1');\nconst tag = '<script>';\n").unwrap();
        fs::write(folder.join("ui/workbench.css"), "/* comment */\n@import 'bad.css';\n").unwrap();
        fs::write(folder.join("plugin.js"), "definePlugin({actions: {'wrong_prefix.ping': {run() {return 1;}}}});").unwrap();
        let state_before = fs::read(&rt.plugins.state_file).unwrap();
        let mut events = rt.events.subscribe();
        let checked = rt.plugins.dev_check("check-demo").unwrap();
        assert_eq!(checked["warnings"].as_array().unwrap().len(), 3);
        let errors = checked["errors"].as_array().unwrap();
        assert!(errors.iter().any(|e| e["file"] == "ui/workbench.css" && e["line"] == 2));
        assert!(errors.iter().any(|e| e["file"] == "plugin.js" && e["message"].as_str().unwrap().contains("wrong_prefix.ping")));
        assert_eq!(rt.state.registry.read().unwrap().actions, registry_before);
        assert_eq!(fs::read(&rt.plugins.state_file).unwrap(), state_before);
        assert!(Arc::ptr_eq(&rt.plugins.engine_of("check-demo"), &engine));
        assert!(!engine.is_dead());
        assert!(matches!(events.try_recv(), Err(tokio::sync::broadcast::error::TryRecvError::Empty)));
        rt.shutdown();
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn authoring_directory_rename_retries_windows_denials_and_rolls_back_after_exhaustion() {
        let root = f3_root("f3-rename");
        for code in [5, 32] {
            for (operation, replacing) in [("create", false), ("fork", false), ("revert", true), ("revert-missing", false)] {
                let stage = new_plugin_stage(&root).unwrap();
                let dest = root.join(operation);
                fs::write(stage.join("plugin.toml"), "replacement").unwrap();
                if replacing {
                    fs::create_dir(&dest).unwrap();
                    fs::write(dest.join("plugin.toml"), "original").unwrap();
                }
                let mut denied = HashSet::new();
                let mut waits = Vec::new();
                let backup = publish_directory(&stage, &dest, replacing, |src, dst| {
                    retry_dev_directory(|| {
                        if denied.insert(src.to_owned()) {
                            Err(std::io::Error::from_raw_os_error(code))
                        } else {
                            fs::rename(src, dst)
                        }
                    }, |delay| waits.push(delay)).map_err(plugin_io)
                }).unwrap();
                assert_eq!(denied.len(), if replacing { 2 } else { 1 });
                assert_eq!(waits, vec![Duration::from_millis(crate::project::RETRY_MS[0]); denied.len()]);
                assert_eq!(fs::read_to_string(dest.join("plugin.toml")).unwrap(), "replacement");
                if let Some(backup) = backup {
                    retire_plugin_folder(&backup);
                }
                retire_plugin_folder(&dest);

                let stage = new_plugin_stage(&root).unwrap();
                fs::write(stage.join("plugin.toml"), "replacement").unwrap();
                if replacing {
                    fs::create_dir(&dest).unwrap();
                    fs::write(dest.join("plugin.toml"), "original").unwrap();
                }
                let mut attempts = 0;
                let mut denied_rollback = false;
                let mut waits = Vec::new();
                assert!(publish_directory(&stage, &dest, replacing, |src, dst| {
                    retry_dev_directory(|| {
                        if src == stage {
                            attempts += 1;
                            return Err(std::io::Error::from_raw_os_error(code));
                        }
                        if src != dest && !denied_rollback {
                            denied_rollback = true;
                            return Err(std::io::Error::from_raw_os_error(32));
                        }
                        fs::rename(src, dst)
                    }, |delay| waits.push(delay)).map_err(plugin_io)
                }).is_err());
                assert_eq!(attempts, crate::project::RETRY_MS.len() + 1);
                assert_eq!(&waits[..crate::project::RETRY_MS.len()], crate::project::RETRY_MS.iter()
                    .copied().map(Duration::from_millis).collect::<Vec<_>>().as_slice());
                assert_eq!(denied_rollback, replacing);
                if replacing {
                    assert_eq!(fs::read_to_string(dest.join("plugin.toml")).unwrap(), "original");
                } else {
                    assert!(!dest.exists());
                }
                retire_plugin_folder(&stage);
                retire_plugin_folder(&dest);
            }
        }
        for code in [Some(2), Some(17), Some(183), None] {
            let mut attempts = 0;
            let error = retry_dev_directory(|| {
                attempts += 1;
                Err(code.map(std::io::Error::from_raw_os_error).unwrap_or_else(|| std::io::Error::other("failure")))
            }, |_| panic!("an unrelated error must not retry")).unwrap_err();
            assert_eq!(attempts, 1);
            assert_eq!(error.raw_os_error(), code);
        }
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn authoring_page_syntax_handles_timeout_and_missing_node() {
        let root = f3_root("f3-node");
        let path = root.join("workbench.js");
        fs::write(&path, "const answer = 42;\n").unwrap();
        assert!(check_page_syntax_with(std::process::Command::new(root.join("missing-node")),
            &path, "workbench.js", Duration::from_secs(5)).is_none());
        if std::process::Command::new("node").arg("--version").output().is_ok() {
            assert_eq!(check_page_syntax(&path, "workbench.js", Duration::ZERO),
                Some(dev_diagnostic("workbench.js", None, "JavaScript syntax check timed out.")));
        }
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn bundled_plugins_pass_the_check_without_errors() {
        let bundled = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../plugins");
        let root = f3_root("f3-bundled-lint");
        let mut config = KernelRuntimeConfig::from_root(root.clone());
        config.dev_watch = false;
        config.ui_root = bundled.join("../app/ui");
        config.plugin_dirs = vec![bundled.clone(), root.join("data/plugins"), root.join("data/plugins-dev")];
        let rt = KernelRuntime::new(config, None, tokio::runtime::Handle::current());
        rt.plugins.load_all().unwrap();
        let mut failures = Vec::new();
        for entry in fs::read_dir(&bundled).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name().to_string_lossy().into_owned();
            let result = rt.plugins.check_dev_draft(&name, &entry.path()).unwrap();
            if !result["errors"].as_array().unwrap().is_empty() {
                failures.push(format!("{name}: {}", result["errors"]));
            }
        }
        rt.shutdown();
        fs::remove_dir_all(&root).unwrap();
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[tokio::test]
    async fn authoring_starters_and_check_diagnostics_use_the_live_contract() {
        let root = f3_root("f3-starters");
        f3_plugin(&root, "fixture", r#"definePlugin({stages: {"export.files": {}}});"#);
        let rt = f3_runtime(&root);
        rt.plugins.set_ai_editing(true).unwrap();
        for (name, template) in [("gal-demo", "gallery"), ("hk-demo", "hook"), ("js-err", "workbench")] {
            let created = rt.plugins.dev_create(name.into(), None, "".into(), template.into(), true, true).await.unwrap();
            assert_eq!(created["check"]["ok"], true, "{created}");
            assert_eq!(created["enabled"], true);
        }
        let folder = root.join("data/plugins-dev/js-err");
        let previous = fs::read_to_string(folder.join("plugin.js")).unwrap();
        fs::create_dir_all(folder.join("lib")).unwrap();
        fs::write(folder.join("lib/boom.js"), "// boom\nexport function boom() { return null.x; }\n").unwrap();
        for (code, file, line, expected) in [
            ("import './lib/missing.js';\ndefinePlugin({});", "plugin.js", None, "no file"),
            ("import {boom} from './lib/boom.js';\nboom();\ndefinePlugin({});", "lib/boom.js", Some(2), "TypeError"),
            ("definePlugin({actions: (\n", "plugin.js", Some(2), "SyntaxError"),
        ] {
            fs::write(folder.join("plugin.js"), code).unwrap();
            let result = rt.plugins.dev_check("js-err").unwrap();
            let error = &result["errors"][0];
            assert_eq!(error["file"], file, "{result}");
            assert_eq!(error["line"], json!(line), "{result}");
            assert!(error["message"].as_str().unwrap().contains(expected), "{result}");
            assert!(!error["message"].as_str().unwrap().contains('\n'), "{result}");
        }
        fs::write(folder.join("plugin.js"), &previous).unwrap();
        let broken = "definePlugin({\n  actions: (,\n});";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        assert_ne!(address.port(), 7865);
        let router = rt.router();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap(); });
        let response = reqwest::Client::new().post(format!("http://{address}/api/lite/plugins/dev/file"))
            .header("Content-Type", "application/json")
            .body(json!({"name": "js-err", "path": "plugin.js", "content": broken}).to_string())
            .send().await.unwrap();
        assert_eq!(response.status(), 200);
        let write: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!((&write["rolled_back"], &write["files"]), (&json!(true), &json!([])), "{write}");
        let message = write["check"]["errors"][0]["message"].as_str().unwrap();
        assert!(message.starts_with("SyntaxError") && !message.contains('\n'), "{write}");
        assert_eq!(fs::read_to_string(folder.join("plugin.js")).unwrap(), previous);
        assert_eq!(f3_user(&rt, "js_err.ping", json!({})).await.unwrap(), json!({"ok": true, "plugin": "js-err", "bumps": 0}));
        server.abort();
        rt.shutdown();
        fs::remove_dir_all(&root).unwrap();
    }


    #[tokio::test]
    async fn a_dead_engine_is_made_again_and_a_call_it_ends_fails_with_the_reason() {
        let root = std::env::temp_dir().join(format!("ps_plugin_revive_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("plugins").join("phoenix");
        fs::create_dir_all(&dir).unwrap();
        fs::create_dir_all(root.join("app/ui")).unwrap();
        fs::write(
            dir.join("plugin.toml"),
            "api = \"1\"\ndefault = \"on\"\nname = \"phoenix\"\ntitle = \"Phoenix\"\nversion = \"0.1.0\"\nmain = \"index.js\"\n",
        )
        .unwrap();
        fs::write(
            dir.join("index.js"),
            concat!(
                "let calls = 0;\ndefinePlugin({ actions: {\n",
                "  \"phoenix.count\": { effect: \"read\", run() { calls += 1; return calls; } },\n",
                "  \"phoenix.wait\": { effect: \"read\", async run() { await new Promise(() => {}); } },\n",
                "} });\n",
            ),
        )
        .unwrap();
        let rt = KernelRuntime::new(KernelRuntimeConfig::from_root(root.clone()), None, tokio::runtime::Handle::current());
        rt.plugins.load_all().unwrap();
        let fn_ref = rt.state.registry.read().unwrap().actions["phoenix.count"].handler_fn.clone().unwrap();
        let count = || {
            rt.plugins.invoke_fn(
                "plugin:phoenix",
                &fn_ref,
                vec![json!({})],
                Vec::new(),
                CallEnv::top(Effect::Read, None),
                0,
                Arc::new(AtomicBool::new(false)),
                None,
            )
        };
        assert_eq!(count().await.unwrap().0, json!(1));
        assert_eq!(count().await.unwrap().0, json!(2));

        // The engine dies under the plugin (a crash): the next call gets a fresh one.
        let dead = rt.plugins.engine_of("phoenix");
        dead.close();
        assert!(dead.is_dead());
        assert_eq!(count().await.unwrap().0, json!(1), "a fresh engine, its state anew");
        assert!(!rt.plugins.engine_of("phoenix").is_dead());
        assert!(rt.plugins.list()[0].loaded && rt.plugins.list()[0].enabled);
        assert!(rt.plugins.list()[0].problems.is_empty(), "no call failed");

        // The engine dies during a call: that call fails with the reason, the plugin stays on and
        // lists it, and the next call gets a fresh engine.
        assert_eq!(count().await.unwrap().0, json!(2));
        let wait_ref = rt.state.registry.read().unwrap().actions["phoenix.wait"].handler_fn.clone().unwrap();
        let waiting = {
            let plugins = Arc::clone(&rt.plugins);
            tokio::spawn(async move {
                plugins
                    .invoke_fn(
                        "plugin:phoenix",
                        &wait_ref,
                        vec![json!({})],
                        Vec::new(),
                        CallEnv::top(Effect::Read, None),
                        0,
                        Arc::new(AtomicBool::new(false)),
                        None,
                    )
                    .await
            })
        };
        tokio::time::sleep(Duration::from_millis(300)).await;
        rt.plugins.engine_of("phoenix").close();
        let err = waiting.await.unwrap().unwrap_err();
        assert_eq!((err.code, err.status), (ErrorCode::PluginFailed, 500), "{err:?}");
        assert_eq!(err.message, "Phoenix stopped: its engine stopped working.");
        let info = rt.plugins.list().remove(0);
        assert!(info.loaded && info.enabled && info.error.is_none());
        assert_eq!(info.problems.len(), 1);
        assert_eq!(info.problems[0].reason, "its engine stopped working");
        assert_eq!(count().await.unwrap().0, json!(1), "a fresh engine again");
        rt.shutdown();
        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn console_output_of_an_action_reaches_the_plugins_log_with_where_it_ran() {
        let root = f3_root("console-log");
        f3_plugin(&root, "talker", r#"console.log("loading");
            definePlugin({ actions: { "talker.say": { effect: "read", run() {
                console.log("hello", { a: 1 }, 2);
                console.error(new Error("boom"));
                return {};
            } } } });"#);
        let rt = f3_runtime(&root);
        f3_user(&rt, "talker.say", json!({})).await.unwrap();
        let lines = rt.plugins.logs("talker", 10, None).unwrap();
        let text: Vec<_> = lines.iter().map(|l| (l["level"].as_str().unwrap(), l["source"].as_str().unwrap(), l["message"].as_str().unwrap())).collect();
        assert!(text[0].0 == "error" && text[0].2.starts_with("Error: boom"), "{text:?}");
        assert_eq!(text[1], ("log", "actions/talker.say/run", "hello {\"a\":1} 2"));
        assert_eq!(text[2], ("log", "load", "loading"));
        let at = lines[1]["at"].as_u64().unwrap();
        assert!(rt.plugins.logs("talker", 10, Some(at)).unwrap().len() <= 1);
        rt.shutdown();
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn plugin_surface_requires_templates_fork_as_summarize_and_outline_work() {
        let root = f3_root("f3-batch");
        // Base capability plugin (default on) + dependent plugin + disabled bundled plugin + agent plugin.
        f3_plugin(&root, "base-cap", r#"definePlugin({
            stages: {
                "export.files": { doc: "Modify export files." },
                "project.summarize": { doc: "Contribute summary fields." },
            },
            projectKinds: {
                unit: {
                    label: "Unit", plural: "Units", newLabel: "New Unit", doc: "Generic unit kind.",
                    usesVariants: false,
                },
            },
            screens: {
                primary_a: { label: "Primary A", layout: "workbench", order: 10, primary: true, kinds: ["unit"], slots: ["primary_a.side"] },
            },
            slots: {
                "primary_a.side": { screen: "primary_a", region: "sidebar", doc: "Side slot.", example: "ps.mount('primary_a.side', el)" },
            },
            artifacts: {
                draft: { label: "Draft", doc: "Initial draft artifact." },
            },
            steps: {
                make_draft: { card: "Make Draft", doc: "Produces the draft.", produces: ["draft"] },
            },
            actions: {
                "base_cap.internal": { effect: "read", agent: false, doc: "Cross-plugin read.", run() { return { ok: true }; } },
                "base_cap.secret": { effect: "read", pluginPerm: "self", run() { return { ok: true }; } },
            },
            hooks: [{
                stage: "project.summarize",
                run(_ctx, summary) {
                    return { ...summary, stage: "drafted", meta: { ...(summary.meta || {}), hooked: true } };
                },
            }],
        });"#);

        // Dependent plugin requiring base-cap and listing an unknown kind in manifest.kinds.
        let dep_dir = root.join("plugins").join("dep-tool");
        fs::create_dir_all(&dep_dir).unwrap();
        fs::write(dep_dir.join("plugin.toml"), concat!(
            "name = \"dep-tool\"\ntitle = \"Dep Tool\"\nversion = \"0.1.0\"\napi = \"1\"\n",
            "default = \"on\"\nmain = \"plugin.js\"\nrequires = [\"base-cap\"]\nkinds = [\"unknown_kind\", \"unit\"]\n",
        )).unwrap();
        fs::write(dep_dir.join("plugin.js"), r#"definePlugin({
            actions: {
                "dep_tool.ping": { effect: "read", run() { return { pong: true }; } },
                "dep_tool.surface": { effect: "read", async run(ctx) { return await ctx.call("kernel.plugin.surface", {}); } },
            },
        });"#).unwrap();

        // Disabled bundled plugin to test forking a disabled built-in and fork-as-new-name.
        let off_dir = root.join("plugins").join("off-tool");
        fs::create_dir_all(&off_dir).unwrap();
        fs::write(off_dir.join("plugin.toml"), concat!(
            "name = \"off-tool\"\ntitle = \"Off Tool\"\nversion = \"0.1.0\"\napi = \"1\"\n",
            "default = \"off\"\nmain = \"plugin.js\"\n",
        )).unwrap();
        fs::write(off_dir.join("plugin.js"), r#"definePlugin({
            actions: { "off_tool.greet": { effect: "read", run() { return { hi: "from-off" }; } } },
        });"#).unwrap();

        // Agent-permitted plugin to exercise kernel.plugin.surface + outline kernel op.
        let agent_dir = root.join("plugins").join("inspector");
        fs::create_dir_all(&agent_dir).unwrap();
        fs::write(agent_dir.join("plugin.toml"), concat!(
            "name = \"inspector\"\ntitle = \"Inspector\"\nversion = \"0.1.0\"\napi = \"1\"\n",
            "default = \"on\"\nmain = \"plugin.js\"\npermissions = [\"agent\"]\n",
        )).unwrap();
        fs::write(agent_dir.join("plugin.js"), r#"definePlugin({
            actions: {
                "inspector.surface": { effect: "read", async run(ctx) { return await ctx.call("kernel.plugin.surface", {}); } },
                "inspector.outline_bad": { effect: "read", run(ctx) {
                    const png = ctx.kernels.image_encode_rgba_nd({ tensor: ctx.nd("uint8", [4, 4, 4], new Uint8Array(64).fill(255)) }).blob;
                    return ctx.kernels.image_apply_outline({ image: png });
                }},
                "inspector.outline_ok": { effect: "read", run(ctx) {
                    const data = new Uint8Array(4 * 4 * 4);
                    data.set([200, 100, 50, 255], (1 * 4 + 1) * 4);
                    const png = ctx.kernels.image_encode_rgba_nd({ tensor: ctx.nd("uint8", [4, 4, 4], data) }).blob;
                    return ctx.kernels.image_apply_outline({ image: png, outline: "outer" });
                }},
            },
        });"#).unwrap();

        let rt = f3_runtime(&root);
        rt.plugins.set_ai_editing(true).unwrap();

        // 1. dep-tool loaded despite unknown kind in manifest.kinds; base-cap cannot be disabled while dep-tool is on.
        assert!(rt.plugins.info("dep-tool").unwrap().loaded);
        let conflict = rt.plugins.disable("base-cap").await.unwrap_err();
        assert_eq!(conflict.code, ErrorCode::Conflict);
        assert!(conflict.message.contains("dep-tool") && conflict.message.contains("base-cap"), "{}", conflict.message);

        // Disabling dep-tool first lets base-cap disable, and re-enabling dep-tool while base-cap is off fails with requires message.
        rt.plugins.disable("dep-tool").await.unwrap();
        rt.plugins.disable("base-cap").await.unwrap();
        rt.plugins.enable("dep-tool", true).await.unwrap();
        let dep_info = rt.plugins.info("dep-tool").unwrap();
        assert!(!dep_info.loaded);
        assert_eq!(dep_info.error.as_deref(), Some("Requires plugin 'base-cap', which is not enabled."));
        rt.plugins.enable("base-cap", true).await.unwrap();
        assert!(rt.plugins.info("dep-tool").unwrap().loaded);

        // 2. kernel.plugin.surface permission gate + full payload checks.
        assert_eq!(f3_user(&rt, "dep_tool.surface", json!({})).await.unwrap_err().code, ErrorCode::Forbidden);
        let surface = f3_user(&rt, "inspector.surface", json!({})).await.unwrap();
        let action_ids: Vec<&str> = surface["actions"].as_array().unwrap().iter().filter_map(|a| a["id"].as_str()).collect();
        assert!(action_ids.contains(&"base_cap.internal"), "agent:false cross-plugin action must be included");
        assert!(!action_ids.contains(&"base_cap.secret"), "pluginPerm:'self' action must be excluded");
        assert_eq!(surface["slots"][0]["doc"], "Side slot.");
        assert_eq!(surface["slots"][0]["example"], "ps.mount('primary_a.side', el)");
        assert_eq!(surface["artifacts"][0]["doc"], "Initial draft artifact.");
        assert_eq!(surface["steps"][0]["doc"], "Produces the draft.");
        assert_eq!(surface["kinds"][0]["doc"], "Generic unit kind.");
        assert_eq!(surface["kinds"][0]["primary_screens"], json!(["primary_a"]));
        assert_eq!(surface["kinds"][0]["default_screen"], "primary_a");
        assert_eq!(surface["screens"][0]["primary"], true);
        assert!(surface["kernels"].as_array().unwrap().len() >= 100);
        assert!(surface["gpu_endpoints"].is_array());

        // 3. project.summarize stage hook runs even when summarize_fn is None.
        let proj = rt.state.project_store.create("unit", false, Some("Demo"), "").unwrap();
        let rt_clone = Arc::clone(&rt);
        let handle = tokio::runtime::Handle::current();
        let sum = tokio::task::spawn_blocking(move || {
            let summarizer = |dir: &Path, rel: &str, doc: &crate::project::ProjectDoc| {
                rt_clone.summarize_with_plugin(&handle, dir, rel, doc)
            };
            rt_clone.state.library.info_with_summarizer(
                Some(&rt_clone.state.registry.read().unwrap()),
                &proj.rel_path,
                Some(&summarizer),
            )
        }).await.unwrap().unwrap();
        assert_eq!(sum.stage, "drafted");
        assert_eq!(sum.meta.get("hooked"), Some(&json!(true)));

        // 4. plugin.create new templates: exporter, action, and enriched hook.
        for (name, template) in [("exp-demo", "exporter"), ("act-demo", "action"), ("hk2-demo", "hook"), ("drw-demo", "drawer"), ("sb-demo", "sidebar")] {
            let created = rt.plugins.dev_create(name.into(), None, "".into(), template.into(), true, true).await.unwrap();
            assert_eq!(created["check"]["ok"], true, "{template}: {created}");
            assert_eq!(created["enabled"], true, "{template}: {created}");
        }
        assert!(rt.plugins.info("hk2-demo").unwrap().settings.iter().any(|s| s["key"] == "amount"));

        // 5. plugin.fork disabled built-in & fork with new_name + title.
        let forked_as = rt.plugins.dev_fork("off-tool", Some("my-sheet"), Some("My Sheet"), true, true).await.unwrap();
        assert_eq!(forked_as["name"], "my-sheet");
        assert_eq!(forked_as["from_name"], "off-tool");
        assert_eq!(forked_as["enabled"], true);
        assert_eq!(forked_as["reloaded"], true);
        assert_eq!(f3_user(&rt, "my_sheet.greet", json!({})).await.unwrap(), json!({"hi": "from-off"}));
        // Forking into an already-taken name fails with conflict.
        assert_eq!(
            rt.plugins.dev_fork("off-tool", Some("my-sheet"), None, false, true).await.unwrap_err().code,
            ErrorCode::Conflict
        );
        // Forking disabled built-in in-place works cleanly and stays disabled when enable=false.
        let forked_off = rt.plugins.dev_fork("off-tool", None, None, false, true).await.unwrap();
        assert_eq!(forked_off["name"], "off-tool");
        assert_eq!(forked_off["enabled"], false);

        // 6. image_apply_outline requires explicit valid outline.
        let bad = f3_user(&rt, "inspector.outline_bad", json!({})).await.unwrap_err();
        assert_eq!(bad.code, ErrorCode::BadRequest);
        let ok = f3_user(&rt, "inspector.outline_ok", json!({})).await.unwrap();
        assert_eq!(ok["width"], 4);

        rt.shutdown();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_unified_diff_shows_the_changed_line_with_its_context() {
        let diff = unified_diff("a.txt", "1\n2\n3\n4\n5\n6\n7\n8\n", "1\n2\n3\nfour\n5\n6\n7\n8\n", "modified");
        assert_eq!(diff, "--- a/a.txt\n+++ b/a.txt\n@@ -1,7 +1,7 @@\n 1\n 2\n 3\n-4\n+four\n 5\n 6\n 7\n");
        assert_eq!(unified_diff("a.txt", "same\n", "same\n", "modified"), "");
    }

    #[test]
    fn png_content_must_be_base64_of_a_png() {
        let png = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, [PNG_SIGNATURE.as_slice(), &[0; 4]].concat());
        assert_eq!(&dev_content("ui/a.png", &png).unwrap()[..4], b"\x89PNG");
        assert!(dev_content("ui/a.png", "not base64!").is_err());
        assert!(dev_content("ui/a.png", "aGVsbG8=").is_err());
        assert_eq!(dev_content("ui/a.js", "x = 1;").unwrap(), b"x = 1;");
    }
}
