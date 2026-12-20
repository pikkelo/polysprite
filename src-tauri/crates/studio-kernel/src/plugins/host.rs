//! Pure-Rust `polysprite_plugin_engine::Host` implementation wiring the full `ctx.*` surface.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock, Weak};

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use futures_util::future::BoxFuture;
use polysprite_plugin_engine::{Buffers, Engine, Host, HostError, NdBuffer, NdView, LOAD_CALL_ID};
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::artifacts;
use crate::blobs::{BlobHandle, BlobStore};
use crate::errors::{ErrorCode, KernelError, KernelResult};
use crate::events::{EventBus, RequestMeta};
use crate::library::{CustomSummary, Summarizer};
use crate::gpu::{
    call_json_for_turn as gpu_call_json, onnx_generate, onnx_run, CancelToken, GpuTransport, GpuTurn, ProgressFn,
};
use crate::llm::LlmService;
use crate::plugins::kernels_bridge::{dispatch_kernel, dispatch_kernel_with_nd, encode_nd_pixels, nd_decode_image};
use crate::plugins::manifest::PluginManifest;
use crate::project::{ensure_variant, list_variants, write_doc};
use crate::registry::Effect;
use crate::settings::SettingsManager;
use crate::storage::{check_zip_entries_with_extra, is_valid_broker_name, Broker};
use crate::{KernelState, OpenProject};

/// Maximum nested `ctx.call(...)` depth allowed across plugins.
pub const MAX_CALL_DEPTH: usize = 8;

/// What the kernel lets one plugin call do. Fixed by the kernel when it starts the call (an action,
/// a route, a hook, a summary), passed into the call's `CallScope` and inherited down `ctx.call`
/// and `ctx.runHooks`.
#[derive(Clone, Debug)]
pub struct CallEnv {
    /// Effect of the running action or route. Only `Project` may change the open project.
    pub effect: Effect,
    /// The call chain holds the project write lock (it runs inside one change of the open project).
    pub holds_lock: bool,
    /// Permission ceiling from the calling plugins: a plugin never gains a permission through
    /// `ctx.call` or a hook. `None` when the kernel itself started the call.
    pub perms: Option<HashSet<String>>,
    /// Another project to read instead of the open one (library summaries); always read-only.
    pub project: Option<OpenProject>,
    /// Immediate plugin caller of ctx.call, set by the dispatcher.
    pub caller_plugin: Option<String>,
    pub job_id: Option<String>,
    /// The request that started the chain (state events name its client and actor).
    pub meta: Option<RequestMeta>,
    pub(crate) plugin: Option<Arc<super::loader::LoadedPlugin>>,
    pub(crate) authored_chain: bool,
    pub(crate) artifact_presence: Option<Arc<HashMap<String, bool>>>,
    pub(crate) gpu_turn: Arc<tokio::sync::Mutex<Option<GpuTurn>>>,
}

impl CallEnv {
    /// A call the kernel starts itself: a `Project` effect runs under the project lock.
    pub fn top(effect: Effect, meta: Option<RequestMeta>) -> Self {
        Self {
            effect,
            holds_lock: effect == Effect::Project,
            perms: None,
            project: None,
            caller_plugin: None,
            job_id: None,
            meta,
            plugin: None,
            authored_chain: false,
            artifact_presence: None,
            gpu_turn: Default::default(),
        }
    }

    /// Read-only call on `project` (a library summary).
    pub fn reading(project: OpenProject) -> Self {
        Self {
            effect: Effect::Read,
            holds_lock: false,
            perms: None,
            project: Some(project),
            caller_plugin: None,
            job_id: None,
            meta: None,
            plugin: None,
            authored_chain: false,
            artifact_presence: None,
            gpu_turn: Default::default(),
        }
    }

    /// May this call change the open project?
    pub fn writes_project(&self) -> bool {
        self.effect == Effect::Project && self.holds_lock && self.project.is_none()
    }

    pub(crate) fn as_agent(&mut self) {
        self.authored_chain = true;
        self.meta.get_or_insert_with(RequestMeta::default).actor = Some("agent".into());
    }
}

/// A nested `ctx.call`: the calling scope, the calling plugin and its effective permissions.
pub struct NestedCall {
    pub scope: Arc<CallScope>,
    pub owner: String,
    pub perms: HashSet<String>,
}

/// Callback allowing `ctx.call(action_id, args)` to dispatch through `KernelRuntime`.
pub type ActionDispatchFn = Arc<
    dyn Fn(String, Value, Buffers, NestedCall) -> BoxFuture<'static, KernelResult<(Value, Buffers)>> + Send + Sync,
>;

pub type ArtifactValidatorFn = Arc<
    dyn Fn(String, String, Value, Buffers, CallEnv, Arc<CallScope>)
        -> BoxFuture<'static, KernelResult<()>> + Send + Sync,
>;

/// Callback allowing `ctx.runHooks(stage, payload)` to invoke registered cross-plugin hooks with
/// the caller's scope and the environment the hooks run in.
pub type HookDispatchFn = Arc<
    dyn Fn(
            String,
            Value,
            Buffers,
            Arc<CallScope>,
            CallEnv,
        ) -> BoxFuture<'static, KernelResult<(Value, Buffers)>>
        + Send
        + Sync,
>;

/// A kind's `summarize` callback for library listings (blocking: it calls the kind's plugin).
pub type LibrarySummaryFn = Arc<
    dyn Fn(&std::path::Path, &str, &crate::project::ProjectDoc) -> KernelResult<Option<CustomSummary>>
        + Send
        + Sync,
>;

/// Per-call invocation state (holds per-call `BlobStore`, dropped automatically on return).
pub struct CallScope {
    pub call_id: u64,
    /// The plugin function this call runs, as a JSON Pointer into its declaration (`/actions/x/run`).
    pub fn_ref: String,
    pub depth: usize,
    pub blobs: Mutex<BlobStore>,
    /// Stop for this call's host work: set on Stop and when the call ends, however it ends.
    pub cancel: CancelToken,
    pub progress: Option<ProgressFn>,
    /// What the kernel lets this call do, passed in by whoever started it.
    pub env: CallEnv,
    /// The call's async host work still running, and whether the call ended: none outlives it.
    work: Mutex<Work>,
    /// `ctx.sleep` waits in flight: the call's wall clock keeps running while it sleeps.
    pub sleeping: AtomicUsize,
    last_gpu_run: Mutex<Value>,
}

#[derive(Default)]
struct Work {
    ended: bool,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

/// The longest one `ctx.sleep`; a plugin sleeping in a loop is held by the call's wall clock.
const MAX_SLEEP_MS: u64 = 60_000;

/// What a plugin's host function gets once the call that started it has ended.
pub fn call_ended() -> KernelError {
    KernelError::bad_request("The plugin's call ended before this finished; await it.")
}

impl CallScope {
    pub fn new(
        call_id: u64,
        fn_ref: &str,
        env: CallEnv,
        depth: usize,
        cancel: CancelToken,
        progress: Option<ProgressFn>,
        blobs: BlobStore,
    ) -> Arc<Self> {
        Arc::new(Self {
            call_id,
            fn_ref: fn_ref.to_string(),
            depth,
            blobs: Mutex::new(blobs),
            cancel,
            progress,
            env,
            work: Mutex::new(Work::default()),
            sleeping: AtomicUsize::new(0),
            last_gpu_run: Mutex::new(Value::Null),
        })
    }

    /// Runs `fut` (async host work of this call) on `handle`. False, and nothing runs, once the
    /// call has ended.
    pub fn spawn(
        &self,
        handle: &tokio::runtime::Handle,
        fut: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> bool {
        let mut work = self.work.lock().unwrap_or_else(|e| e.into_inner());
        if work.ended {
            return false;
        }
        work.tasks.retain(|t| !t.is_finished());
        work.tasks.push(handle.spawn(fut));
        true
    }

    /// The call ended: it starts no more host work, and the work still running is asked to stop.
    /// Returns that work, for the caller to wait for or abort.
    pub fn end(&self) -> Vec<tokio::task::JoinHandle<()>> {
        let mut work = self.work.lock().unwrap_or_else(|e| e.into_inner());
        work.ended = true;
        self.cancel.store(true, Ordering::SeqCst);
        std::mem::take(&mut work.tasks)
    }

    pub fn ended(&self) -> bool {
        self.work.lock().unwrap_or_else(|e| e.into_inner()).ended
    }

    /// May write `ctx.me.data` and exports (any effect but `Read`).
    pub fn mutating(&self) -> bool {
        self.env.effect != Effect::Read
    }
}

/// Optional adapter to the embedding application's diagnostic log.
pub type PluginLogSink = fn(owner: &str, message: &str);

/// Shared services needed by every plugin host instance.
#[derive(Clone)]
pub struct HostServices {
    pub state: Arc<KernelState>,
    pub settings: Arc<SettingsManager>,
    pub gpu: Arc<dyn GpuTransport>,
    pub llm: Arc<LlmService>,
    pub events: Arc<EventBus>,
    pub tokio_handle: tokio::runtime::Handle,
    pub action_dispatch: Arc<RwLock<Option<ActionDispatchFn>>>,
    pub hook_dispatch: Arc<RwLock<Option<HookDispatchFn>>>,
    /// `ctx.exporters.run(id, model, options)`: the exporter id, `{model, options}`, buffers.
    pub exporter_dispatch: Arc<RwLock<Option<HookDispatchFn>>>,
    pub artifact_validator: Arc<RwLock<Option<ArtifactValidatorFn>>>,
    pub library_summary: Arc<RwLock<Option<LibrarySummaryFn>>>,
    pub log_sink: Arc<RwLock<Option<PluginLogSink>>>,
    /// What every plugin printed or threw, by plugin name.
    pub plugin_logs: Arc<super::logs::PluginLogs>,
}

/// Concrete `polysprite_plugin_engine::Host` backing one QuickJS engine of a plugin: an engine made
/// again gets a host of its own, so nothing a closed engine still does reaches the new one.
pub struct PluginHostImpl {
    me: Weak<PluginHostImpl>,
    manifest: PluginManifest,
    owner: String,
    permissions: HashSet<String>,
    extra_data_types: HashSet<String>,
    wasm_files: HashMap<String, Vec<u8>>,
    services: HostServices,
    engine: RwLock<Weak<Engine>>,
    scopes: Mutex<HashMap<u64, Arc<CallScope>>>,
}

impl PluginHostImpl {
    pub fn new(
        manifest: PluginManifest,
        wasm_files: HashMap<String, Vec<u8>>,
        services: HostServices,
    ) -> Arc<Self> {
        let owner = manifest.owner();
        let permissions: HashSet<String> = manifest.permissions.iter().cloned().collect();
        let extra_data_types = manifest.extra_data_type_set();
        Arc::new_cyclic(|me| Self {
            me: me.clone(),
            manifest,
            owner,
            permissions,
            extra_data_types,
            wasm_files,
            services,
            engine: RwLock::new(Weak::new()),
            scopes: Mutex::new(HashMap::new()),
        })
    }

    /// The engine this host serves (once, when the engine is made).
    pub fn bind_engine(&self, engine: &Arc<Engine>) {
        *self.engine.write().unwrap() = Arc::downgrade(engine);
    }

    pub fn register_scope(&self, scope: Arc<CallScope>) {
        self.scopes.lock().unwrap().insert(scope.call_id, scope);
    }

    pub fn remove_scope(&self, call_id: u64) {
        if let Some(scope) = self.scopes.lock().unwrap().remove(&call_id) {
            scope.blobs.lock().unwrap().clear();
        }
    }

    pub fn take_scope_blobs(&self, call_id: u64) -> BlobStore {
        if let Some(scope) = self.scopes.lock().unwrap().remove(&call_id) {
            std::mem::take(&mut *scope.blobs.lock().unwrap())
        } else {
            BlobStore::new()
        }
    }

    fn scope(&self, call_id: u64) -> KernelResult<Arc<CallScope>> {
        if call_id == LOAD_CALL_ID {
            return Err(KernelError::forbidden(
                "Host context APIs cannot be called while loading the plugin.",
            ));
        }
        // A promise the call didn't await runs on after it ended: its host calls are refused.
        self.scopes
            .lock()
            .unwrap()
            .get(&call_id)
            .filter(|scope| !scope.ended())
            .cloned()
            .ok_or_else(call_ended)
    }

    fn require_perm(&self, scope: &CallScope, perm: &str) -> KernelResult<()> {
        if !self.permissions.contains(perm) {
            return Err(KernelError::forbidden(format!(
                "Plugin '{}' requires the '{perm}' permission. In plugin.toml, add \"{perm}\" to permissions.",
                self.manifest.name
            )));
        }
        if let Some(ceiling) = &scope.env.perms {
            if !ceiling.contains(perm) {
                return Err(KernelError::forbidden(format!(
                    "Plugin '{}' can't use the '{perm}' permission here: the plugin that called it doesn't have it.",
                    self.manifest.name
                )));
            }
        }
        Ok(())
    }

    /// This plugin's permissions within the ceiling of the calling plugins.
    fn effective_perms(&self, scope: &CallScope) -> HashSet<String> {
        match &scope.env.perms {
            Some(ceiling) => self.permissions.intersection(ceiling).cloned().collect(),
            None => self.permissions.clone(),
        }
    }

    fn require_mutating(&self, scope: &CallScope, what: &str) -> KernelResult<()> {
        if !scope.mutating() {
            return Err(KernelError::forbidden(format!(
                "Cannot {what} from a read-only action or route."
            )));
        }
        Ok(())
    }

    /// Only an action or route with effect "project", running under the project lock, changes the
    /// open project's files, data, variants or history.
    fn require_project_write(&self, scope: &CallScope, what: &str) -> KernelResult<()> {
        if !scope.env.writes_project() {
            return Err(KernelError::forbidden(format!(
                "Only an action that changes the project (effect \"project\") can {what}."
            )));
        }
        Ok(())
    }

    fn wrote(&self) {
        self.services.state.note_project_write();
    }

    /// The project this call reads: the one it was started on (a library summary), else the open one.
    fn project_view(&self, scope: &CallScope) -> KernelResult<OpenProject> {
        match &scope.env.project {
            Some(p) => Ok(p.clone()),
            None => self.require_open_project(),
        }
    }

    /// The shared broker for a folder of this plugin's data, with its extra data types.
    fn cached_broker(&self, make: impl FnOnce() -> KernelResult<Broker>) -> KernelResult<Arc<Broker>> {
        self.services
            .state
            .brokers
            .get_or_create(|| self.apply_extra_types(make()?))
    }

    fn project_data_broker(&self, scope: &CallScope) -> KernelResult<Arc<Broker>> {
        let view = self.project_view(scope)?;
        self.cached_broker(|| Broker::project_data(&view.dir, &self.owner))
    }

    fn variant_data_broker(&self, scope: &CallScope, vid: &str, write: bool) -> KernelResult<Arc<Broker>> {
        let view = self.project_view(scope)?;
        let uses_variants = self.kind_uses_variants(&view.doc.kind, view.doc.active_variant.is_some());
        let vid = crate::project::clean_variant_id(vid)?;
        let broker = self.cached_broker(|| Broker::variant_data(&view.dir, &vid, &self.owner, uses_variants))?;
        if write && !list_variants(&view.dir).contains(&vid) {
            return Err(KernelError::not_found(format!("Variant '{vid}' not found.")).with_field("variant"));
        }
        Ok(broker)
    }

    /// Project switches and folder operations from a plugin: never from a read-only call, never
    /// inside a running change of the open project, and `busy` at once when another change runs.
    fn switch_lock(&self, scope: &CallScope, what: &str) -> KernelResult<crate::ProjectWriteGuard<'_>> {
        if scope.env.effect == Effect::Read || scope.env.project.is_some() {
            return Err(KernelError::forbidden(format!(
                "A read-only action can't {what}."
            )));
        }
        if scope.env.holds_lock {
            return Err(KernelError::busy(format!(
                "Can't {what} while an action is changing the open project. Do it first, then run the action."
            )));
        }
        self.services.state.try_lock_project(what)
    }

    fn emit_state(&self, scope: &CallScope) {
        let v = self.services.state.state_version();
        let events = Arc::clone(&self.services.events);
        let meta = scope.env.meta.clone();
        self.services
            .tokio_handle
            .spawn(crate::events::with_meta(meta, async move { events.emit_state_changed(v) }));
    }

    /// Results galleries belong to the plugin named by each entry.
    fn check_results_patch(&self, current: Option<&Value>, next: &Value) -> KernelResult<()> {
        let mine = format!("{}/", self.manifest.name);
        let empty = Map::new();
        if !next.is_null() && !next.is_object() {
            return Err(KernelError::bad_request("Project results must be an object."));
        }
        let current = current.and_then(Value::as_object).unwrap_or(&empty);
        let next = next.as_object().unwrap_or(&empty);
        for key in current.keys().chain(next.keys()) {
            if current.get(key) != next.get(key) && !key.starts_with(&mine) {
                return Err(KernelError::forbidden(format!(
                    "Keep your results under results[\"{mine}...\"]."
                )));
            }
        }
        Ok(())
    }

    fn apply_extra_types(&self, broker: Broker) -> KernelResult<Broker> {
        if self.extra_data_types.is_empty() {
            Ok(broker)
        } else {
            let list: Vec<String> = self.extra_data_types.iter().cloned().collect();
            broker.with_extra_data_types(list)
        }
    }

    fn handle_sync(
        &self,
        name: &str,
        call_id: u64,
        args: Value,
        mut buffers: Buffers,
    ) -> KernelResult<(Value, Buffers)> {
        if name == "runtime.log" {
            // Printing never fails the plugin, even while it loads or after its call ended.
            let source = match self.scope(call_id) {
                Ok(scope) => scope.fn_ref.trim_start_matches('/').to_string(),
                Err(_) if call_id == LOAD_CALL_ID => "load".to_string(),
                Err(_) => String::new(),
            };
            let level = args.get("level").and_then(|v| v.as_str()).unwrap_or("log");
            let msg = args.get("message").and_then(|v| v.as_str()).unwrap_or("");
            self.services.plugin_logs.push(&self.manifest.name, level, &source, msg);
            let log_sink = *self.services.log_sink.read().unwrap();
            if let Some(sink) = log_sink {
                sink(&self.owner, msg);
            }
            return Ok((Value::Null, Vec::new()));
        }
        let scope = self.scope(call_id)?;
        let mut out_bufs: Buffers = Vec::new();

        match name {
            // ---- ctx.me ----
            "exporters.list" => {
                let reg = self.services.state.registry.read().unwrap();
                let list: Vec<Value> = reg
                    .exporter_order
                    .iter()
                    .filter_map(|id| reg.exporters.get(id))
                    .filter(|e| !reg.disabled_owners.contains(&e.owner))
                    .map(|e| {
                        json!({
                            "id": e.id,
                            "label": e.label,
                            "ext": e.ext,
                            "accepts": e.accepts,
                            "options": e.options_schema,
                        })
                    })
                    .collect();
                Ok((Value::Array(list), out_bufs))
            }
            "me.info" => Ok((
                json!({
                    "id": self.owner,
                    "name": self.manifest.name,
                    "title": self.manifest.title,
                    "version": self.manifest.version,
                    "permissions": self.manifest.permissions,
                }),
                out_bufs,
            )),
            "me.settings" => Ok((
                Value::Object(self.services.settings.plugin_settings(&self.manifest.name)),
                out_bufs,
            )),
            "me.setSettings" => {
                if scope.env.effect == Effect::Read {
                    return Err(KernelError::forbidden("A read-only action can't save settings."));
                }
                let patch = args["patch"].as_object()
                    .ok_or_else(|| KernelError::bad_request("Settings update must be a JSON object."))?;
                let saved = self.services.settings.update_own(&self.manifest.name, patch)?;
                self.services.events.emit_settings_changed();
                Ok((Value::Object(saved), out_bufs))
            }
            "me.modelPath" => {
                let id = req_str(&args, "id")?;
                let models = self.services.state.models.read().unwrap();
                let installed = models.is_installed(&self.owner, &id)?;
                let dir = models.model_dir(&self.owner, &id)?;
                let rel = dir
                    .strip_prefix(&models.models_root)
                    .map(|p| p.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_default();
                Ok((
                    json!({
                        "installed": installed,
                        "token": format!("$model:{rel}"),
                    }),
                    out_bufs,
                ))
            }
            "me.modelHas" => {
                let id = req_str(&args, "id")?;
                let rel = args.get("rel").and_then(|v| v.as_str()).unwrap_or("");
                let has = self.services.state.models.read().unwrap().has_file(&self.owner, &id, rel)?;
                Ok((Value::Bool(has), out_bufs))
            }
            "me.modelList" => {
                let id = req_str(&args, "id")?;
                let sub = args.get("sub").and_then(|v| v.as_str()).unwrap_or("");
                let files = self.services.state.models.read().unwrap().list_files(&self.owner, &id, sub)?;
                let list: Vec<Value> = files.into_iter().map(|(rel, size)| json!({ "rel": rel, "size": size })).collect();
                Ok((Value::Array(list), out_bufs))
            }
            "me.modelMetadata" => {
                let id = req_str(&args, "id")?;
                let rel = req_str(&args, "rel")?;
                let metadata = self.services.state.models.read().unwrap().weight_metadata(&self.owner, &id, &rel)?;
                Ok((metadata, out_bufs))
            }
            "me.modelRead" => {
                let id = req_str(&args, "id")?;
                let file = req_str(&args, "file")?;
                let bytes = self
                    .services
                    .state
                    .models
                    .read()
                    .unwrap()
                    .read_side_file(&self.owner, &id, &file)?;
                let idx = out_bufs.len();
                out_bufs.push(bytes);
                Ok((json!({ "$buf": idx }), out_bufs))
            }
            "me.readModelText" => {
                let id = model_text_arg(&args, "id", 80)?;
                let models = self.services.state.models.read().unwrap();
                if models.get(&self.owner, id).is_none() {
                    return Err(self.undeclared_model(id));
                }
                let file = model_text_arg(&args, "file", 400)?;
                let txt = models.read_side_file_text(&self.owner, id, file)?;
                Ok((Value::String(txt), out_bufs))
            }
            "me.ensureModel" => {
                self.require_perm(&scope, "gpu")?;
                let id = model_text_arg(&args, "id", 80)?;
                let models = self.services.state.models.read().unwrap();
                let item = models.get(&self.owner, id).ok_or_else(|| self.undeclared_model(id))?;
                let installed = models.is_installed(&self.owner, id)?;
                let by_agent = scope.env.authored_chain || scope.env.meta.as_ref()
                    .and_then(|m| m.actor.as_deref()) == Some("agent");
                crate::models::check_download_allowed(&self.manifest.title, &item.label, true, by_agent, installed)?;
                if !installed {
                    return Err(crate::models::confirm_download(
                        &self.manifest.name, &self.manifest.title, id, &item.label, item.total_size_bytes(),
                    ));
                }
                Ok((Value::Bool(true), out_bufs))
            }

            // ---- Broker operations: me.data, projectData, variantData ----
            n if n.starts_with("me.data.") => {
                let op = &n["me.data.".len()..];
                if is_broker_write(op) {
                    self.require_mutating(&scope, "write plugin data")?;
                }
                let broker = self.cached_broker(|| self.services.state.plugin_data_broker(&self.manifest.name))?;
                self.dispatch_broker(&broker, op, &args, &buffers, &scope, &mut out_bufs, true)
            }
            n if n.starts_with("me.files.") => {
                let op = &n["me.files.".len()..];
                if !matches!(op, "list" | "read" | "readText" | "exists") {
                    return Err(KernelError::forbidden("Plugin package files are read-only."));
                }
                let broker = Broker::packaged_files(&self.manifest.folder);
                self.dispatch_broker(&broker, op, &args, &buffers, &scope, &mut out_bufs, false)
            }
            n if n.starts_with("projectData.") => {
                let op = &n["projectData.".len()..];
                let write = is_broker_write(op);
                if write {
                    self.require_project_write(&scope, "write project data")?;
                }
                let broker = self.project_data_broker(&scope)?;
                let out = self.dispatch_broker(&broker, op, &args, &buffers, &scope, &mut out_bufs, true);
                if write {
                    self.wrote();
                }
                out
            }
            n if n.starts_with("variantData.") => {
                let op = &n["variantData.".len()..];
                let write = is_broker_write(op);
                if write {
                    self.require_project_write(&scope, "write variant data")?;
                }
                let vid = req_str(&args, "vid")?;
                let broker = self.variant_data_broker(&scope, &vid, write)?;
                let out = self.dispatch_broker(&broker, op, &args, &buffers, &scope, &mut out_bufs, true);
                if write {
                    self.wrote();
                }
                out
            }

            // ---- ctx.exports ----
            n if n.starts_with("exports.") => {
                self.require_perm(&scope, "exports")?;
                let op = &n["exports.".len()..];
                if is_broker_write(op) {
                    self.require_mutating(&scope, "write exports")?;
                }
                // Not cached: one exports folder for every plugin, each with its own extra types.
                let broker = self.apply_extra_types(self.services.state.exports_broker())?;
                if op == "writeNewText" {
                    let name = req_str(&args, "name")?;
                    let text = args.get("text").and_then(Value::as_str)
                        .ok_or_else(|| KernelError::bad_request("Give the text to export."))?;
                    return Ok((broker.write_new(&name, text.as_bytes())?, out_bufs));
                }
                if op == "writeNewBlob" {
                    let name = req_str(&args, "name")?;
                    let handle = extract_blob_handle(args.get("blob"))?;
                    let blobs = scope.blobs.lock().unwrap();
                    return Ok((broker.write_new(&name, blobs.get_handle(&handle)?)?, out_bufs));
                }
                let replace = args.get("replace").and_then(Value::as_bool) == Some(true);
                self.dispatch_broker(&broker, op, &args, &buffers, &scope, &mut out_bufs, replace)
            }

            // ---- ctx.blobs ----
            "blobs.create" => {
                let bytes = extract_bytes_arg(args.get("data"), &buffers, &scope)?;
                let handle = scope.blobs.lock().unwrap().insert(bytes)?;
                Ok((handle.to_value(), out_bufs))
            }
            "blobs.read" => {
                let handle = extract_blob_handle(args.get("handle"))?;
                let bytes = scope.blobs.lock().unwrap().get_handle(&handle)?.to_vec();
                let idx = out_bufs.len();
                out_bufs.push(bytes);
                Ok((json!({ "$buf": idx }), out_bufs))
            }
            "blobs.size" => {
                let handle = extract_blob_handle(args.get("handle"))?;
                let sz = scope.blobs.lock().unwrap().size(&handle.id)?;
                Ok((json!(sz), out_bufs))
            }
            "blobs.drop" => {
                let handle = extract_blob_handle(args.get("handle"))?;
                let removed = scope.blobs.lock().unwrap().drop_handle(&handle.id);
                Ok((json!(removed), out_bufs))
            }

            "results.list" | "results.add" => {
                let gallery = req_str(&args, "gallery")?;
                let declared = self.services.state.registry.read().unwrap().screens.values().any(|screen| {
                    screen.owner == self.owner && screen.results.as_ref().is_some_and(|result| result.name == gallery)
                });
                if !declared {
                    return Err(KernelError::bad_request(format!("There's no results strip '{gallery}'. Declare it on the screen first.")));
                }
                if name == "results.list" {
                    let open = self.project_view(&scope)?;
                    let items = crate::project::ResultGallery::new(&open.dir, &self.manifest.name, &gallery)?.list(&open.doc);
                    return Ok((json!(items), out_bufs));
                }
                self.require_project_write(&scope, "add a result")?;
                let label = args.get("label").and_then(Value::as_str).unwrap_or("");
                let settings = args.get("settings").cloned().unwrap_or_else(|| json!({}));
                if !settings.is_object() {
                    return Err(KernelError::bad_request("Result settings must be an object."));
                }
                let image = extract_bytes_arg(args.get("image"), &buffers, &scope)?;
                let mut state = self.services.state.open_project.write().unwrap();
                let open = state.as_mut().ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                let result = crate::project::ResultGallery::new(&open.dir, &self.manifest.name, &gallery)?
                    .add(&mut open.doc, &image, label, settings)?;
                self.wrote();
                Ok((result, out_bufs))
            }

            // ---- ctx.project ----
            "project.info" => {
                let Ok(open) = self.project_view(&scope) else {
                    return Ok((Value::Null, out_bufs));
                };
                Ok((
                    json!({
                        "path": open.rel_path,
                        "kind": open.doc.kind,
                        "title": open.doc.title,
                        "untitled": open.doc.untitled,
                        "exists": !open.doc.untitled || !crate::undo::project_is_initial(&open.dir),
                        "created": open.doc.created,
                        "updated": open.doc.updated,
                        "active_variant": open.doc.active_variant,
                        "variants": list_variants(&open.dir),
                        "version": self.services.state.state_version(),
                    }),
                    out_bufs,
                ))
            }
            "project.data" => {
                let open = self.project_view(&scope)?;
                Ok((Value::Object(open.doc.data), out_bufs))
            }
            "project.setData" => {
                self.require_project_write(&scope, "change project data")?;
                let patch = args
                    .get("patch")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| KernelError::bad_request("setData requires an object patch."))?;
                let mut guard = self.services.state.open_project.write().unwrap();
                let open = guard
                    .as_mut()
                    .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                if let Some(results) = patch.get("results") {
                    self.check_results_patch(open.doc.data.get("results"), results)?;
                }
                if patch.iter().any(|(key, value)| {
                    key != "results" && open.doc.data.get(key).unwrap_or(&Value::Null) != value
                }) {
                    self.require_perm(&scope, "projects")?;
                }
                let before = open.doc.data.clone();
                for (k, v) in patch {
                    if v.is_null() {
                        open.doc.data.remove(k);
                    } else {
                        open.doc.data.insert(k.clone(), v.clone());
                    }
                }
                self.wrote();
                let reg = self.services.state.registry.read().unwrap();
                let cascade = artifacts::cascade_data_change(&reg, &open.dir, &mut open.doc, &before);
                if cascade.as_ref().map_or(true, |reports| !reports.is_empty()) {
                    self.services.state.brokers.invalidate_under(&open.dir);
                }
                cascade?;
                write_doc(&open.dir, &mut open.doc)?;
                Ok((Value::Object(open.doc.data.clone()), out_bufs))
            }
            "project.ext" => {
                let open = self.project_view(&scope)?;
                let my_ext = open
                    .doc
                    .ext
                    .get(&self.manifest.name)
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                Ok((my_ext, out_bufs))
            }
            "project.setExt" => {
                self.require_project_write(&scope, "change project ext")?;
                let patch = args
                    .get("patch")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| KernelError::bad_request("setExt requires an object patch."))?;
                let mut guard = self.services.state.open_project.write().unwrap();
                let open = guard
                    .as_mut()
                    .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                let entry = open
                    .doc
                    .ext
                    .entry(self.manifest.name.clone())
                    .or_insert_with(|| Value::Object(Map::new()));
                if !entry.is_object() {
                    *entry = Value::Object(Map::new());
                }
                let map = entry.as_object_mut().unwrap();
                for (k, v) in patch {
                    if v.is_null() {
                        map.remove(k);
                    } else {
                        map.insert(k.clone(), v.clone());
                    }
                }
                let snap = entry.clone();
                self.wrote();
                write_doc(&open.dir, &mut open.doc)?;
                Ok((snap, out_bufs))
            }
            "project.followTitle" => {
                self.require_project_write(&scope, "follow a project title")?;
                self.services.state.defer_project_title(req_str(&args, "title")?);
                Ok((Value::Null, out_bufs))
            }
            "project.keepVersion" => {
                self.require_project_write(&scope, "keep a project version")?;
                let label = req_str(&args, "label")?;
                let guard = self.services.state.undo_guard();
                let manager = guard.as_ref()
                    .ok_or_else(|| KernelError::not_found("No project is open."))?;
                let outcome = manager.keep_version(&label, false)?;
                Ok((json!(outcome), out_bufs))
            }
            "project.setTitle" => {
                self.require_project_write(&scope, "rename the project")?;
                let title = req_str(&args, "title")?;
                let mut guard = self.services.state.open_project.write().unwrap();
                let open = guard
                    .as_mut()
                    .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                open.doc.title = title;
                open.doc.untitled = false;
                self.wrote();
                write_doc(&open.dir, &mut open.doc)?;
                Ok((json!({ "title": open.doc.title }), out_bufs))
            }
            "project.activeVariant" => {
                let open = self.project_view(&scope)?;
                Ok((json!(open.doc.active_variant), out_bufs))
            }
            "project.listVariants" => {
                let open = self.project_view(&scope)?;
                Ok((json!(list_variants(&open.dir)), out_bufs))
            }
            "project.setActiveVariant" => {
                self.require_project_write(&scope, "change the active variant")?;
                let vid = req_str(&args, "vid")?;
                let mut guard = self.services.state.open_project.write().unwrap();
                let open = guard
                    .as_mut()
                    .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                let uses_variants = self.kind_uses_variants(&open.doc.kind, open.doc.active_variant.is_some());
                self.wrote();
                ensure_variant(&open.dir, &mut open.doc, &vid, uses_variants)?;
                open.doc.active_variant = Some(vid.clone());
                write_doc(&open.dir, &mut open.doc)?;
                Ok((json!({ "active_variant": vid }), out_bufs))
            }
            "project.createVariant" => {
                self.require_project_write(&scope, "create a variant")?;
                let vid = req_str(&args, "vid")?;
                let mut guard = self.services.state.open_project.write().unwrap();
                let open = guard
                    .as_mut()
                    .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                let uses_variants = self.kind_uses_variants(&open.doc.kind, open.doc.active_variant.is_some());
                self.wrote();
                ensure_variant(&open.dir, &mut open.doc, &vid, uses_variants)?;
                write_doc(&open.dir, &mut open.doc)?;
                Ok((json!({ "variant": vid, "variants": list_variants(&open.dir) }), out_bufs))
            }
            "project.deleteVariant" => {
                self.require_project_write(&scope, "delete a variant")?;
                let vid = crate::project::clean_variant_id(&req_str(&args, "vid")?)?;
                let mut guard = self.services.state.open_project.write().unwrap();
                let open = guard
                    .as_mut()
                    .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                self.services.state.check_variant_change(&open.doc.kind, &vid, "deleted")?;
                let out = crate::project::delete_variant(&open.dir, &mut open.doc, &vid);
                self.wrote();
                let remaining = out?;
                Ok((json!({ "deleted": vid, "variants": remaining }), out_bufs))
            }
            "project.renameVariant" => {
                self.require_project_write(&scope, "rename a variant")?;
                let old_id = crate::project::clean_variant_id(&req_str(&args, "old_id")?)?;
                let new_id = crate::project::clean_variant_id(&req_str(&args, "new_id")?)?;
                let mut guard = self.services.state.open_project.write().unwrap();
                let open = guard
                    .as_mut()
                    .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                self.services.state.check_variant_change(&open.doc.kind, &old_id, "renamed")?;
                let out = crate::project::rename_variant(&open.dir, &mut open.doc, &old_id, &new_id);
                self.wrote();
                out?;
                Ok((json!({ "old_id": old_id, "new_id": new_id }), out_bufs))
            }

            // ---- ctx.projects (requires "projects" permission) ----
            "projects.list" => {
                self.require_perm(&scope, "projects")?;
                let entries = self.services.state.project_store.walk_visible();
                let list: Vec<Value> = entries
                    .into_iter()
                    .map(|e| json!({ "path": e.rel_path, "kind": e.kind }))
                    .collect();
                Ok((json!(list), out_bufs))
            }
            "projects.info" => {
                self.require_perm(&scope, "projects")?;
                let path = req_str(&args, "path")?;
                let reg = self.services.state.registry.read().unwrap();
                let info = self.services.state.library.info(Some(&reg), &path)?;
                Ok((serde_json::to_value(info).unwrap(), out_bufs))
            }
            "projects.save" => {
                self.require_perm(&scope, "projects")?;
                self.require_project_write(&scope, "save the project")?;
                let mut guard = self.services.state.open_project.write().unwrap();
                let open = guard
                    .as_mut()
                    .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                self.wrote();
                write_doc(&open.dir, &mut open.doc)?;
                Ok((json!({ "saved": true, "path": open.rel_path }), out_bufs))
            }
            "projects.rename" => {
                self.require_perm(&scope, "projects")?;
                let path = req_str(&args, "path")?;
                let new_name = req_str(&args, "name")?;
                let _lock = self.switch_lock(&scope, "rename a project")?;
                let res = self.services.state.rename_project(&path, &new_name)?;
                self.emit_state(&scope);
                Ok((serde_json::to_value(res).unwrap(), out_bufs))
            }
            "projects.move" => {
                self.require_perm(&scope, "projects")?;
                let path = req_str(&args, "path")?;
                let dest = args.get("dest").and_then(|v| v.as_str()).unwrap_or("");
                let _lock = self.switch_lock(&scope, "move a project")?;
                let res = self.services.state.move_project(&path, dest)?;
                self.emit_state(&scope);
                Ok((serde_json::to_value(res).unwrap(), out_bufs))
            }
            "projects.duplicate" => {
                self.require_perm(&scope, "projects")?;
                self.require_mutating(&scope, "duplicate a project")?;
                let path = req_str(&args, "path")?;
                let res = self.services.state.project_store.duplicate(&path)?;
                Ok((serde_json::to_value(res).unwrap(), out_bufs))
            }
            "projects.delete" => {
                self.require_perm(&scope, "projects")?;
                let path = req_str(&args, "path")?;
                let _lock = self.switch_lock(&scope, "delete a project")?;
                let rel = crate::project::clean_path(&path, "path")?;
                if scope.env.meta.as_ref().and_then(|meta| meta.actor.as_deref()) != Some("ui")
                    && self.services.state.open_project_within(&rel).is_some()
                {
                    self.services.state.check_pending_switch()?;
                }
                let res = self.services.state.delete_project(&path)?;
                self.emit_state(&scope);
                Ok((serde_json::to_value(res).unwrap(), out_bufs))
            }

            // ---- ctx.artifacts & ctx.undo ----
            "artifacts.evaluate" => {
                let open = self.project_view(&scope)?;
                let reg = self.services.state.registry.read().unwrap();
                let eval = artifacts::evaluate_with_overrides(&reg, &open.dir, &open.doc,
                    open.doc.active_variant.as_deref(), &|artifact| {
                        scope.env.artifact_presence.as_ref()?.get(&artifact.id).copied()
                    })?;
                Ok((serde_json::to_value(eval).unwrap(), out_bufs))
            }
            "artifacts.invalidate" => {
                self.require_project_write(&scope, "invalidate artifacts")?;
                let ids: Vec<String> = args
                    .get("ids")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut guard = self.services.state.open_project.write().unwrap();
                let open = guard
                    .as_mut()
                    .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                let reg = self.services.state.registry.read().unwrap();
                let mut reports = Vec::with_capacity(ids.len());
                let target_v = args.get("variant").and_then(Value::as_str)
                    .map(str::trim).filter(|v| !v.is_empty());
                self.wrote();
                let result = ids.iter().try_for_each(|aid| {
                    let rep = artifacts::invalidate(
                        &reg,
                        &open.dir,
                        &mut open.doc,
                        aid,
                        target_v,
                    )?;
                    reports.push(rep);
                    Ok::<_, KernelError>(())
                });
                self.services.state.brokers.invalidate_under(&open.dir);
                result?;
                write_doc(&open.dir, &mut open.doc)?;
                Ok((serde_json::to_value(reports).unwrap(), out_bufs))
            }
            "undo.status" => {
                let guard = self.services.state.undo_guard();
                let Some(mgr) = guard.as_ref() else {
                    return Ok((json!({ "can_undo": false, "can_redo": false }), out_bufs));
                };
                Ok((serde_json::to_value(mgr.history_status()).unwrap(), out_bufs))
            }
            "undo.undo" | "undo.redo" => {
                self.require_perm(&scope, "projects")?;
                self.require_project_write(&scope, "undo or redo")?;
                let info = {
                    let mut guard = self.services.state.undo_guard();
                    let mgr = guard
                        .as_mut()
                        .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                    if name == "undo.undo" {
                        mgr.undo()?
                    } else {
                        mgr.redo()?
                    }
                };
                self.wrote();
                self.services.state.reload_open_doc()?;
                Ok((serde_json::to_value(info).unwrap(), out_bufs))
            }
            "undo.clear" => {
                self.require_perm(&scope, "projects")?;
                self.require_project_write(&scope, "clear undo history")?;
                let mut guard = self.services.state.undo_guard();
                let mgr = guard
                    .as_mut()
                    .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
                if mgr.is_transaction_open() {
                    return Err(KernelError::busy(
                        "Can't clear Undo while this edit is being recorded. Use undo \"clear\" on the action instead.",
                    ));
                }
                mgr.clear_history()?;
                Ok((json!({ "cleared": true }), out_bufs))
            }

            // ---- ctx.kernels ----
            "kernels.run" => {
                let op = req_str(&args, "op")?;
                let op_args = args.get("args").cloned().unwrap_or_else(|| json!({}));
                let mut blobs = scope.blobs.lock().unwrap();
                let res = dispatch_kernel(&op, &op_args, &mut buffers, &mut blobs, &mut out_bufs)?;
                Ok((res, out_bufs))
            }

            // ---- ctx.wasm ----
            "wasm.bytes" => {
                let name = req_str(&args, "name")?;
                if !is_valid_broker_name(&name) || crate::project::safe_rel_posix(&name).is_err() {
                    return Err(KernelError::bad_request(format!("'{name}' isn't a file name a plugin can use."))
                        .with_field("name"));
                }
                if !name.to_ascii_lowercase().ends_with(".wasm") {
                    return Err(KernelError::bad_request("A WebAssembly module must end in .wasm.")
                        .with_field("name"));
                }
                let bytes = self.wasm_files.get(&name).cloned().ok_or_else(|| {
                    KernelError::not_found(format!("WASM module '{name}' not found in plugin."))
                })?;
                let idx = out_bufs.len();
                out_bufs.push(bytes);
                Ok((json!({ "$buf": idx }), out_bufs))
            }

            // ---- ctx.gpu / ctx.llm sync metadata ----
            "gpu.vram" => {
                self.require_perm(&scope, "gpu")?;
                Ok((self.services.gpu.vram_info(), out_bufs))
            }
            "llm.available" => {
                self.require_perm(&scope, "llm")?;
                let task = self.llm_task(&args)?;
                let selected = self.services.llm.selection(&self.services.settings, &task)?;
                Ok((selected.as_public(), out_bufs))
            }

            // ---- ctx.progress / ctx.cancelled / ctx.log ----
            "runtime.callerPlugin" => Ok((json!(scope.env.caller_plugin), out_bufs)),
            "runtime.progress" => {
                let frac = args.get("fraction").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let stage = args.get("stage").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(ref cb) = scope.progress {
                    cb(frac, stage);
                }
                Ok((Value::Null, out_bufs))
            }
            "runtime.cancelled" => Ok((
                Value::Bool(scope.cancel.load(Ordering::SeqCst)),
                out_bufs,
            )),
            other => Err(KernelError::not_found(format!(
                "Unknown host function '{other}'."
            ))),
        }
    }

    fn llm_task(&self, args: &Value) -> KernelResult<String> {
        let task = req_str(args, "task")?;
        if !self.manifest.llm.contains_key(&task) {
            return Err(KernelError::not_found(format!(
                "{} has no language model task '{task}': add [llm.{task}] to its plugin.toml.",
                self.manifest.title
            )).with_field("task"));
        }
        Ok(format!("{}.{task}", self.manifest.name))
    }

    fn dispatch_broker(
        &self,
        broker: &Broker,
        op: &str,
        args: &Value,
        buffers: &[Vec<u8>],
        scope: &CallScope,
        out_bufs: &mut Buffers,
        replace: bool,
    ) -> KernelResult<(Value, Buffers)> {
        let write = |name: &str, data: &[u8]| {
            if replace {
                return broker.write(name, data).map(|_| ());
            }
            broker.write_new(name, data).map(|_| ()).map_err(|error| {
                if error.code == ErrorCode::Conflict {
                    return KernelError::bad_request(format!("There's already a '{name}' in your exports folder."))
                        .with_field("name")
                        .with_fix(json!({ "args": { "replace": true } }));
                }
                error
            })
        };
        match op {
            "read" => {
                let name = req_str(args, "name")?;
                let bytes = broker.read(&name)?;
                let idx = out_bufs.len();
                out_bufs.push(bytes);
                Ok((json!({ "$buf": idx }), std::mem::take(out_bufs)))
            }
            "readText" => {
                let name = req_str(args, "name")?;
                let txt = broker.read_text(&name)?;
                Ok((Value::String(txt), std::mem::take(out_bufs)))
            }
            "readJson" => {
                let name = req_str(args, "name")?;
                let txt = broker.read_text(&name)?;
                let v: Value = serde_json::from_str(&txt)
                    .map_err(|e| KernelError::bad_request(format!("Invalid JSON in '{name}': {e}")))?;
                Ok((v, std::mem::take(out_bufs)))
            }
            "readBlob" => {
                let name = req_str(args, "name")?;
                let mut blobs = scope.blobs.lock().unwrap();
                let handle = broker.read_blob(&name, &mut blobs)?;
                Ok((handle.to_value(), std::mem::take(out_bufs)))
            }
            "write" => {
                let name = req_str(args, "name")?;
                let bytes = extract_bytes_arg(args.get("data"), buffers, scope)?;
                write(&name, &bytes)?;
                Ok((json!({ "ok": true, "bytes": bytes.len() }), std::mem::take(out_bufs)))
            }
            "writeText" => {
                let name = req_str(args, "name")?;
                let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
                write(&name, text.as_bytes())?;
                Ok((json!({ "ok": true, "bytes": text.len() }), std::mem::take(out_bufs)))
            }
            "writeJson" => {
                let name = req_str(args, "name")?;
                let val = args.get("value").cloned().unwrap_or(Value::Null);
                let text = serde_json::to_string_pretty(&val)
                    .map_err(|e| KernelError::internal(format!("JSON encode failed: {e}")))?;
                write(&name, text.as_bytes())?;
                Ok((json!({ "ok": true, "bytes": text.len() }), std::mem::take(out_bufs)))
            }
            "writeBlob" => {
                let name = req_str(args, "name")?;
                let handle = extract_blob_handle(args.get("blob"))?;
                let blobs = scope.blobs.lock().unwrap();
                let bytes = blobs.get_handle(&handle)?;
                write(&name, bytes)?;
                Ok((json!({ "ok": true, "bytes": bytes.len() }), std::mem::take(out_bufs)))
            }
            "remove" => {
                let name = req_str(args, "name")?;
                let removed = broker.delete(&name)?;
                Ok((json!({ "removed": removed }), std::mem::take(out_bufs)))
            }
            "exists" => {
                let name = req_str(args, "name")?;
                Ok((Value::Bool(broker.exists(&name)?), std::mem::take(out_bufs)))
            }
            "list" => {
                let prefix = args.get("prefix").and_then(|v| v.as_str()).unwrap_or("");
                let mut list = broker.list();
                if !prefix.is_empty() {
                    list.retain(|item| item.starts_with(prefix));
                }
                Ok((json!(list), std::mem::take(out_bufs)))
            }
            "stat" => {
                let name = req_str(args, "name")?;
                let stat = broker.stat(&name)?;
                Ok((serde_json::to_value(stat).unwrap(), std::mem::take(out_bufs)))
            }
            other => Err(KernelError::not_found(format!(
                "Unknown broker method '{other}'."
            ))),
        }
    }

    fn undeclared_model(&self, id: &str) -> KernelError {
        KernelError::not_found(format!(
            "{} has no model '{id}': add [models.{id}] to its plugin.toml.", self.manifest.title
        )).with_field("id")
    }

    fn require_open_project(&self) -> KernelResult<crate::OpenProject> {
        self.services
            .state
            .current_project()
            .ok_or_else(|| KernelError::not_found("No project is currently open."))
    }

    fn kind_uses_variants(&self, kind: &str, fallback: bool) -> bool {
        self.services
            .state
            .registry
            .read()
            .unwrap()
            .kinds
            .get(kind)
            .map(|k| k.uses_variants)
            .unwrap_or(fallback)
    }

    /// `ctx.library.*`, with the kinds' `summarize` callbacks as `/library/*` uses them. Blocking
    /// (each summary is a plugin call): run it on a blocking thread.
    fn library_op(&self, op: &str, args: &Value, scope: &CallScope) -> KernelResult<(Value, Buffers)> {
        let summary = self.services.library_summary.read().unwrap().clone();
        let summarize = |dir: &std::path::Path, rel: &str, doc: &crate::project::ProjectDoc| match &summary {
            Some(f) => f(dir, rel, doc),
            None => Ok(None),
        };
        let summarizer: &Summarizer<'_> = &summarize;
        let reg = self.services.state.registry.read().unwrap().clone();
        let library = &self.services.state.library;
        match op {
            "library.projects" => {
                let kind_filter = args.get("kind").and_then(|v| v.as_str());
                let asset_filter = args.get("asset_type").and_then(|v| v.as_str());
                let items = library.projects_with_summarizer(Some(&reg), kind_filter, asset_filter, Some(summarizer))?;
                Ok((serde_json::to_value(items).unwrap(), Vec::new()))
            }
            "library.info" => {
                let path = req_str(args, "path")?;
                let item = library.info_with_summarizer(Some(&reg), &path, Some(summarizer))?;
                Ok((serde_json::to_value(item).unwrap(), Vec::new()))
            }
            "library.readAsset" => {
                let path = req_str(args, "path")?;
                let asset_id = req_str(args, "asset_id")?;
                let bytes = library.read_asset_with_summarizer(Some(&reg), &path, &asset_id, Some(summarizer))?;
                Ok((json!({ "$buf": 0 }), vec![bytes]))
            }
            "library.readAssetBlob" => {
                let path = req_str(args, "path")?;
                let asset_id = req_str(args, "asset_id")?;
                let bytes = library.read_asset_with_summarizer(Some(&reg), &path, &asset_id, Some(summarizer))?;
                let handle = scope.blobs.lock().unwrap().insert(bytes)?;
                Ok((handle.to_value(), Vec::new()))
            }
            other => Err(KernelError::not_found(format!("Unknown host function '{other}'."))),
        }
    }

    async fn write_artifact(
        &self,
        scope: &Arc<CallScope>,
        args: &Value,
        buffers: &[Vec<u8>],
    ) -> KernelResult<artifacts::ArtifactWriteReport> {
        self.require_perm(scope, "projects")?;
        self.require_project_write(scope, "write artifacts")?;
        let id = req_str(args, "id")?;
        let variant = match args.get("variant") {
            None | Some(Value::Null) => None,
            Some(Value::String(variant)) => Some(variant.as_str()),
            _ => return Err(KernelError::bad_request("Artifact variant must be a string.").with_field("variant")),
        };
        let empty = Map::new();
        let object = |key: &str| match args.get(key) {
            None => Ok(&empty),
            Some(Value::Object(value)) => Ok(value),
            _ => Err(KernelError::bad_request(format!("Artifact {key} must be an object.")).with_field(key)),
        };
        let file_args = object("files")?;
        let data = object("data")?;
        let files = file_args
            .iter()
            .map(|(name, value)| Ok((name.clone(), extract_bytes_arg(Some(value), buffers, scope)?)))
            .collect::<KernelResult<Vec<_>>>()?;
        let (plan, validator) = {
            let open = self.project_view(scope)?;
            let reg = self.services.state.registry.read().unwrap();
            let artifact = reg.artifacts.get(&id);
            let validator = artifact.and_then(|art| {
                art.validate_fn.as_ref().map(|f| (art.owner.clone(), f.clone()))
            });
            let uses_variants = reg.kinds.get(&open.doc.kind).is_some_and(|kind| kind.uses_variants);
            let plan = artifacts::plan_write(
                &reg, &open.dir, &open.doc, uses_variants, &id, variant, files, data, validator.is_none(),
            )?;
            (plan, validator)
        };
        if let Some((owner, function)) = validator {
            if scope.depth >= MAX_CALL_DEPTH {
                return Err(KernelError::bad_request("Plugin call depth limit exceeded while validating an artifact."));
            }
            let validate = self.services.artifact_validator.read().unwrap().clone()
                .ok_or_else(|| KernelError::unavailable("Artifact validator is not initialized."))?;
            let env = CallEnv {
                effect: Effect::Read,
                perms: Some(self.effective_perms(scope)),
                ..scope.env.clone()
            };
            let arg = json!({ "id": id, "variant": plan.variant, "files": file_args, "data": data });
            validate(owner, function, arg, buffers.to_vec(), env, Arc::clone(scope)).await?;
        }
        let mut guard = self.services.state.open_project.write().unwrap();
        if scope.cancel.load(Ordering::SeqCst) {
            return Err(call_ended());
        }
        let open = guard.as_mut()
            .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
        let reg = self.services.state.registry.read().unwrap();
        self.wrote();
        let result = artifacts::apply_write(&reg, &open.dir, &mut open.doc, plan);
        self.services.state.brokers.invalidate_under(&open.dir);
        result
    }

    async fn handle_async(
        self: Arc<Self>,
        name: String,
        scope: Arc<CallScope>,
        args: Value,
        mut buffers: Buffers,
    ) -> KernelResult<(Value, Buffers)> {
        let mut out_bufs: Buffers = Vec::new();

        match name.as_str() {
            "sleep" => {
                let ms = args.get("ms").and_then(Value::as_u64).filter(|ms| *ms <= MAX_SLEEP_MS)
                    .ok_or_else(|| KernelError::bad_request(format!("ctx.sleep takes whole milliseconds, at most {MAX_SLEEP_MS}.")))?;
                scope.sleeping.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
                scope.sleeping.fetch_sub(1, Ordering::SeqCst);
                Ok((Value::Null, out_bufs))
            }
            "artifacts.write" => {
                let report = self.write_artifact(&scope, &args, &buffers).await?;
                Ok((serde_json::to_value(report).unwrap(), out_bufs))
            }
            "action.call" | "projects.create" | "projects.open" => {
                let (action_id, call_args) = if name != "action.call" {
                    self.require_perm(&scope, "projects")?;
                    (format!("kernel.{name}"), args.clone())
                } else {
                    (req_str(&args, "action")?, args.get("args").cloned().unwrap_or_else(|| json!({})))
                };
                if scope.depth + 1 > MAX_CALL_DEPTH {
                    return Err(KernelError::bad_request(format!(
                        "Plugin call depth limit ({MAX_CALL_DEPTH}) exceeded while calling '{action_id}'."
                    )));
                }
                let dispatcher = self
                    .services
                    .action_dispatch
                    .read()
                    .unwrap()
                    .clone()
                    .ok_or_else(|| {
                        KernelError::unavailable("Action dispatcher is not initialized.")
                    })?;
                let nested = NestedCall {
                    scope: Arc::clone(&scope),
                    owner: self.owner.clone(),
                    perms: self.effective_perms(&scope),
                };
                let (mut answer, returned) = dispatcher(action_id, call_args, buffers, nested).await?;
                scrub_answer(&mut answer);
                Ok((answer, returned))
            }
            "hooks.run" => {
                let stage = req_str(&args, "stage")?;
                let payload = args.get("payload").cloned().unwrap_or(Value::Null);
                if scope.depth + 1 > MAX_CALL_DEPTH {
                    return Err(KernelError::bad_request(format!(
                        "Plugin call depth limit ({MAX_CALL_DEPTH}) exceeded while running hooks for '{stage}'."
                    )));
                }
                let dispatcher = self
                    .services
                    .hook_dispatch
                    .read()
                    .unwrap()
                    .clone()
                    .ok_or_else(|| {
                        KernelError::unavailable("Hook dispatcher is not initialized.")
                    })?;
                let env = CallEnv {
                    perms: Some(self.effective_perms(&scope)),
                    ..scope.env.clone()
                };
                dispatcher(stage, payload, buffers, Arc::clone(&scope), env).await
            }
            "exporters.run" => {
                let id = req_str(&args, "id")?;
                if scope.depth + 1 > MAX_CALL_DEPTH {
                    return Err(KernelError::bad_request(format!(
                        "Plugin call depth limit ({MAX_CALL_DEPTH}) exceeded while running exporter '{id}'."
                    )));
                }
                let payload = json!({
                    "model": args.get("model").cloned().unwrap_or_else(|| json!({})),
                    "options": args.get("options").cloned().unwrap_or_else(|| json!({})),
                });
                let dispatcher = self
                    .services
                    .exporter_dispatch
                    .read()
                    .unwrap()
                    .clone()
                    .ok_or_else(|| KernelError::unavailable("Exporter dispatcher is not initialized."))?;
                let env = CallEnv {
                    perms: Some(self.effective_perms(&scope)),
                    ..scope.env.clone()
                };
                let output = dispatcher(id, payload, buffers, Arc::clone(&scope), env).await?;
                if let Some(entries) = output.0.as_object() {
                    // Exporters may return a suffix such as ".txt", which acquires an
                    // export name before it reaches the archive broker.
                    let names: Vec<_> = entries.keys().map(|name| format!("export{name}")).collect();
                    check_zip_entries_with_extra(names.iter().map(String::as_str), &self.extra_data_types)?;
                }
                Ok(output)
            }
            n if n.starts_with("library.") => {
                self.require_perm(&scope, "library")?;
                // A summary is part of a library listing: it never starts another one (each
                // listing calls the kinds' summaries).
                if scope.env.project.is_some() {
                    return Err(KernelError::forbidden(
                        "A library summary reads only the project it summarizes, not the library.",
                    ));
                }
                let host = Arc::clone(&self);
                let op = n.to_string();
                let read_scope = Arc::clone(&scope);
                tokio::task::spawn_blocking(move || host.library_op(&op, &args, &read_scope))
                    .await
                    .map_err(|_| KernelError::internal("Reading the library stopped unexpectedly. Try again."))?
            }
            "gpu.health" => {
                self.require_perm(&scope, "gpu")?;
                let res = self.services.gpu.health().await?;
                Ok((res, out_bufs))
            }
            "gpu.beginTurn" => {
                self.require_perm(&scope, "gpu")?;
                let mut turn = scope.env.gpu_turn.lock().await;
                if turn.is_some() {
                    return Ok((json!(false), out_bufs));
                }
                *turn = self.services.gpu.hold_turn(Arc::clone(&scope.cancel)).await?;
                Ok((json!(turn.is_some()), out_bufs))
            }
            "gpu.endTurn" => {
                self.require_perm(&scope, "gpu")?;
                scope.env.gpu_turn.lock().await.take();
                Ok((Value::Null, out_bufs))
            }
            "gpu.call" => {
                self.require_perm(&scope, "gpu")?;
                let ep = req_str(&args, "endpoint")?;
                let raw_body = args.get("body").cloned().unwrap_or_else(|| json!({}));
                let model_dir = match raw_body.get("model_dir").and_then(Value::as_str) {
                    Some(token) => self.services.state.models.read().unwrap()
                        .preinstalled_model_dir(&self.owner, token)?,
                    None => None,
                };
                let turn = scope.env.gpu_turn.lock().await.clone();
                let (mapped, elapsed_s) = gpu_call_json(
                    self.services.gpu.as_ref(),
                    &ep,
                    &raw_body,
                    &scope.blobs,
                    &self.services.state.paths.data_dir,
                    Arc::clone(&scope.cancel),
                    scope.progress.clone(),
                    model_dir,
                    turn,
                )
                .await?;
                if mapped["interrupted"] != true {
                    let result = crate::gpu::diagnostic_result(&mapped).unwrap_or(Value::Null);
                    *scope.last_gpu_run.lock().unwrap() = json!({ "endpoint": ep, "elapsed_s": elapsed_s, "result": result });
                }
                Ok((mapped, out_bufs))
            }
            "gpu.lastRun" => {
                self.require_perm(&scope, "gpu")?;
                Ok((scope.last_gpu_run.lock().unwrap().clone(), out_bufs))
            }
            "onnx.run" => {
                self.require_perm(&scope, "gpu")?;
                let model = req_str(&args, "model")?;
                let inputs = decode_nd_map(args.get("inputs"), &mut buffers)?;
                let wanted: Option<Vec<String>> = args
                    .get("outputs")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    });
                let device = args.get("device").and_then(|v| v.as_str());
                let res_map = onnx_run(
                    self.services.gpu.as_ref(),
                    &model,
                    &inputs,
                    wanted.as_deref(),
                    device,
                    Arc::clone(&scope.cancel),
                    scope.progress.clone(),
                )
                .await?;
                let mut out_obj = Map::new();
                for (k, nd) in res_map {
                    out_obj.insert(k, nd.into_wire_json(&mut out_bufs));
                }
                Ok((Value::Object(out_obj), out_bufs))
            }
            "onnx.generate" => {
                self.require_perm(&scope, "gpu")?;
                let model = req_str(&args, "model")?;
                let inputs = decode_nd_map(args.get("inputs"), &mut buffers)?;
                let mut opts = args.as_object().cloned().unwrap_or_default();
                opts.remove("model");
                opts.remove("inputs");
                let res = onnx_generate(
                    self.services.gpu.as_ref(),
                    &model,
                    &inputs,
                    &opts,
                    Arc::clone(&scope.cancel),
                    scope.progress.clone(),
                )
                .await?;
                Ok((res, out_bufs))
            }
            "llm.askOnce" => {
                self.require_perm(&scope, "llm")?;
                let task = self.llm_task(&args)?;
                if let Some(progress) = &scope.progress {
                    progress(0.0, args["stage"].as_str().unwrap_or("llm"));
                }
                let res = self.services.llm.ask_once(&self.services.settings, &task, &args,
                    Arc::clone(&scope.cancel)).await?;
                Ok((res, out_bufs))
            }
            other => Err(KernelError::not_found(format!(
                "Unknown async host function '{other}'."
            ))),
        }
    }
}

impl Host for PluginHostImpl {
    fn call_with_nd(
        &self, name: &str, call_id: u64, args: Value, mut buffers: Buffers, tensors: &HashMap<u64, NdView<'_>>,
    ) -> Result<(String, Buffers), HostError> {
        let result: KernelResult<_> = (|| {
            let scope = self.scope(call_id)?;
            let mut blobs = scope.blobs.lock().unwrap();
            let mut out = Vec::new();
            let result = match name {
                "kernels.run" => dispatch_kernel_with_nd(
                    &req_str(&args, "op")?, &args["args"], &mut buffers, &mut blobs, &mut out, tensors,
                )?,
                "nd.fromImage" => {
                    let blob = extract_blob_handle(args.get("blob"))?;
                    let max_bytes = args["maxBytes"].as_u64().unwrap_or(0);
                    nd_decode_image(blobs.get_handle(&blob)?, max_bytes, &mut out)?
                }
                "nd.toImage" => {
                    let id = args.pointer("/array/$ndHandle").and_then(Value::as_u64)
                        .ok_or_else(|| KernelError::bad_request("Expected a ctx.nd array."))?;
                    let view = tensors.get(&id).ok_or_else(|| KernelError::bad_request("Unknown ctx.nd array."))?;
                    let opts = &args["options"];
                    let format = opts.as_str().or_else(|| opts["format"].as_str()).unwrap_or("png");
                    let quality = if let Some(q) = opts.get("quality") {
                        q.as_u64().filter(|v| (1..=100).contains(v))
                            .ok_or_else(|| KernelError::bad_request("JPEG quality must be between 1 and 100."))? as u8
                    } else { 90 };
                    blobs.insert(encode_nd_pixels(view.dtype, view.shape, view.data, format, quality)?)?.to_value()
                }
                _ => return Err(KernelError::bad_request("Unknown ctx.nd host operation.")),
            };
            Ok((result.to_string(), out))
        })();
        result.map_err(|err| kernel_err_to_host_err(&err))
    }

    fn nd_read_blob(&self, call_id: u64, blob: &Value) -> Result<Arc<Vec<u8>>, HostError> {
        let result: KernelResult<_> = (|| {
            let scope = self.scope(call_id)?;
            let blob = extract_blob_handle(Some(blob))?;
            let bytes = scope.blobs.lock().unwrap().get_shared(&blob.id);
            bytes
        })();
        result.map_err(|err| kernel_err_to_host_err(&err))
    }

    fn nd_write_blob(&self, call_id: u64, bytes: Arc<Vec<u8>>) -> Result<Value, HostError> {
        let result: KernelResult<_> = (|| {
            let scope = self.scope(call_id)?;
            let blob = scope.blobs.lock().unwrap().insert_shared(bytes)?;
            Ok(blob.to_value())
        })();
        result.map_err(|err| kernel_err_to_host_err(&err))
    }

    fn is_async(&self, name: &str) -> bool {
        matches!(
            name,
            "action.call"
                | "projects.create"
                | "projects.open"
                | "hooks.run"
                | "exporters.run"
                | "artifacts.write"
                | "library.projects"
                | "library.info"
                | "library.readAsset"
                | "library.readAssetBlob"
                | "gpu.health"
                | "gpu.beginTurn"
                | "gpu.endTurn"
                | "gpu.call"
                | "gpu.lastRun"
                | "onnx.run"
                | "onnx.generate"
                | "llm.askOnce"
                | "sleep"
        )
    }

    fn call(
        &self,
        name: &str,
        call_id: u64,
        args_json: &str,
        buffers: Buffers,
    ) -> Result<(String, Buffers), HostError> {
        let args: Value = serde_json::from_str(args_json).map_err(|e| HostError {
            message: format!("Invalid host arguments JSON: {e}"),
            json: None,
        })?;
        match self.handle_sync(name, call_id, args, buffers) {
            Ok((val, out_bufs)) => Ok((val.to_string(), out_bufs)),
            Err(err) => Err(kernel_err_to_host_err(&err)),
        }
    }

    fn start(&self, name: &str, call_id: u64, args_json: &str, buffers: Buffers, token: u64) {
        let engine = self.engine.read().unwrap().clone();
        let refuse = |err: KernelError| {
            if let Some(eng) = engine.upgrade() {
                eng.resolve(token, false, &host_error_payload(&err), Vec::new());
            }
        };
        let args: Value = match serde_json::from_str(args_json) {
            Ok(v) => v,
            Err(e) => return refuse(KernelError::bad_request(format!("Invalid async args: {e}"))),
        };
        let scope = match self.scope(call_id) {
            Ok(scope) => scope,
            Err(err) => return refuse(err),
        };
        let Some(host) = self.me.upgrade() else {
            return refuse(call_ended());
        };
        let op_name = name.to_string();
        let task_engine = engine.clone();
        let task_scope = Arc::clone(&scope);
        let started = scope.spawn(&self.services.tokio_handle, async move {
            let outcome = host.handle_async(op_name, task_scope, args, buffers).await;
            if let Some(eng) = task_engine.upgrade() {
                match outcome {
                    Ok((val, out_bufs)) => eng.resolve(token, true, &val.to_string(), out_bufs),
                    Err(err) => eng.resolve(token, false, &host_error_payload(&err), Vec::new()),
                }
            }
        });
        if !started {
            refuse(call_ended());
        }
    }
}

/// An error as the engine passes it to the plugin (`{"message", ...ActionError fields}`).
fn host_error_payload(err: &KernelError) -> String {
    let he = kernel_err_to_host_err(err);
    he.json.unwrap_or_else(|| json!({ "message": he.message }).to_string())
}

fn is_broker_write(op: &str) -> bool {
    matches!(op, "write" | "writeText" | "writeJson" | "writeBlob" | "writeNewText" | "writeNewBlob" | "remove")
}

fn model_text_arg<'a>(args: &'a Value, key: &str, max_len: usize) -> KernelResult<&'a str> {
    args.get(key)
        .ok_or_else(|| KernelError::bad_request(format!("{key} is missing.")).with_field(key))?
        .as_str()
        .filter(|s| s.chars().count() <= max_len)
        .ok_or_else(|| KernelError::bad_request(format!("{key} is text.")).with_field(key))
}

fn req_str(args: &Value, key: &str) -> KernelResult<String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| KernelError::bad_request(format!("Missing required argument '{key}'.")))
}

fn extract_blob_handle(val: Option<&Value>) -> KernelResult<BlobHandle> {
    let Some(v) = val else {
        return Err(KernelError::bad_request("Missing blob handle."));
    };
    if let Some(h) = BlobHandle::from_value(v) {
        return Ok(h);
    }
    if let Some(id) = v.as_str() {
        if !id.is_empty() {
            return Ok(BlobHandle::new(id));
        }
    }
    Err(KernelError::bad_request(
        "Expected a blob handle ({$blob: id}).",
    ))
}

fn extract_bytes_arg(
    val: Option<&Value>,
    buffers: &[Vec<u8>],
    scope: &CallScope,
) -> KernelResult<Vec<u8>> {
    let Some(v) = val else {
        return Err(KernelError::bad_request("Missing binary data argument."));
    };
    if let Some(h) = BlobHandle::from_value(v) {
        return Ok(scope.blobs.lock().unwrap().get_handle(&h)?.to_vec());
    }
    if let Some(idx) = v.get("$buf").and_then(|x| x.as_u64()) {
        return buffers
            .get(idx as usize)
            .cloned()
            .ok_or_else(|| KernelError::bad_request("Buffer index out of range."));
    }
    if let Some(b64) = v.get("$b64").and_then(|x| x.as_str()) {
        return B64
            .decode(b64)
            .map_err(|e| KernelError::bad_request(format!("Invalid base64 bytes: {e}")));
    }
    if let Some(s) = v.as_str() {
        return Ok(s.as_bytes().to_vec());
    }
    Err(KernelError::bad_request("Expected binary bytes or buffer."))
}

/// Tensor arguments, moved out of `buffers`.
fn decode_nd_map(
    raw: Option<&Value>,
    buffers: &mut Buffers,
) -> KernelResult<HashMap<String, NdBuffer>> {
    let Some(obj) = raw.and_then(|v| v.as_object()) else {
        return Ok(HashMap::new());
    };
    let mut out = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        let nd = NdBuffer::take_from_wire_json(v, buffers).map_err(KernelError::bad_request)?;
        out.insert(k.clone(), nd);
    }
    Ok(out)
}

/// `scrub_paths` on every text of an action's answer to another plugin.
fn scrub_answer(value: &mut Value) {
    match value {
        Value::Object(fields) => fields.values_mut().for_each(scrub_answer),
        Value::Array(items) => items.iter_mut().for_each(scrub_answer),
        Value::String(text) => *text = scrub_paths(text),
        _ => {}
    }
}

/// Machine-local paths become `<path>` in what crosses a plugin boundary: they name the user's account
/// and disks. A folder in a path may hold spaces; URLs, routes and relative paths stay as they are.
pub fn scrub_paths(msg: &str) -> String {
    static WIN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(
        r#"(?:\b[A-Za-z]:[\\/]|\\\\[\w.$-]+\\\b)(?:[^\\/:*?"'<>|,;()\r\n]*[\\/])*[^\s\\/:*?"'<>|,;()]*"#).unwrap());
    static UNIX_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(
        r#"(^|file://|[^\w./+-])/(?:Users|home|var|tmp|opt|etc|root|mnt|run/media)/(?:[^/:*?"'<>|,;()\r\n]*/)*[^\s/:*?"'<>|,;()]*"#).unwrap());
    UNIX_RE.replace_all(&WIN_RE.replace_all(msg, "<path>"), "${1}<path>").into_owned()
}

pub(crate) fn scrub_worker_paths(message: &str) -> String {
    let Some((kind, path)) = message.split_once(" model not found: ") else {
        return scrub_paths(message);
    };
    let basename = path.trim_matches(['"', '\'']).rsplit(['/', '\\']).next().unwrap_or_default();
    if basename.contains('.') && basename.chars().all(|ch| ch.is_alphanumeric() || "._- ".contains(ch)) {
        return format!("{} model not found: {basename}", scrub_paths(kind));
    }
    scrub_paths(message)
}

fn kernel_err_to_host_err(err: &KernelError) -> HostError {
    let clean_msg = scrub_paths(&err.message);
    let mut obj = Map::new();
    obj.insert("message".into(), Value::String(clean_msg.clone()));
    obj.insert("code".into(), Value::String(err.code.as_str().to_string()));
    obj.insert("status".into(), json!(err.status));
    if let Some(ref fix) = err.fix {
        obj.insert("fix".into(), fix.clone());
    }
    if let Some(field) = err.extra.get("field") {
        obj.insert("field".into(), field.clone());
    }
    HostError {
        message: clean_msg,
        json: Some(Value::Object(obj).to_string()),
    }
}
