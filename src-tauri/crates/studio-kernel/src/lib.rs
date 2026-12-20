//! Pure-Rust, 100% domain-agnostic Polysprite Studio Kernel.
//!
//! Exports all core primitives (`errors`, `registry`, `project`, `storage`, `blobs`, `undo`,
//! `artifacts`, `library`, `models`) plus the full runtime layer (`gpu`, `llm`, `frames`,
//! `jobs`, `events`, `settings`, `plugins`, `http`) unified in [`KernelRuntime`].

mod agent_tools;
pub mod artifacts;
pub mod blobs;
pub mod errors;
pub mod events;
pub mod frames;
pub mod gpu;
pub mod http;
pub mod jobs;
pub mod library;
mod local_input;
pub mod llm;
pub mod model_sources;
pub mod models;
pub mod plugins;
mod plugin_test;
pub mod project;
pub mod registry;
pub mod settings;
pub mod storage;
pub mod undo;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::errors::{ErrorCode, KernelError, KernelResult};
use crate::events::EventBus;
use crate::frames::FrameManager;
use crate::gpu::{GpuTransport, UnavailableGpuTransport};
use crate::jobs::JobManager;
use crate::library::Library;
use crate::llm::LlmService;
use crate::models::ModelRegistry;
use crate::plugins::{
    spawn_dev_watcher, ActionDispatchFn, HookDispatchFn, HostServices, PluginManager,
};
use crate::plugins::host::{ArtifactValidatorFn, LibrarySummaryFn};
use crate::project::{ProjectDoc, ProjectStore};
use crate::registry::Registry;
use crate::settings::SettingsManager;
use crate::storage::{Broker, BrokerCache};
use crate::undo::UndoManager;

pub const KERNEL_API_VERSION: &str = "1";
pub const UI_MANIFEST_API_VERSION: &str = "1.0";

/// Standard workspace directories managed by the Studio Kernel.
#[derive(Clone, Debug)]
pub struct KernelPaths {
    pub root_dir: PathBuf,
    pub data_dir: PathBuf,
    pub projects_dir: PathBuf,
    pub exports_dir: PathBuf,
    pub models_dir: PathBuf,
}

impl KernelPaths {
    pub fn from_root(root_dir: PathBuf) -> Self {
        let data_dir = root_dir.join("data");
        let projects_dir = root_dir.join("projects");
        let exports_dir = root_dir.join("exports");
        let models_dir = data_dir.join("models");
        Self {
            root_dir,
            data_dir,
            projects_dir,
            exports_dir,
            models_dir,
        }
    }
}

/// Currently open project snapshot in memory.
#[derive(Clone, Debug)]
pub struct OpenProject {
    pub rel_path: String,
    pub dir: PathBuf,
    pub doc: ProjectDoc,
}

/// How long a project switch waits for a running change before it answers `busy`.
pub const SWITCH_WAIT: Duration = Duration::from_secs(1);
const PENDING_EDITS_TTL: Duration = Duration::from_secs(60);

struct PendingEditsReport {
    count: u64,
    epoch: u64,
    at: Instant,
}

/// Shared core kernel state container.
pub struct KernelState {
    pub paths: KernelPaths,
    pub registry: RwLock<Registry>,
    pub models: RwLock<ModelRegistry>,
    pub project_store: ProjectStore,
    pub library: Library,
    pub open_project: RwLock<Option<OpenProject>>,
    pub undo: Mutex<Option<UndoManager>>,
    /// The project write lock: one change to the open project (or a project switch) at a time.
    project_lock: tokio::sync::Mutex<()>,
    project_locations: tokio::sync::Mutex<()>,
    /// What holds `project_lock`, named in the `busy` answer a project switch gives.
    writer: Mutex<Option<String>>,
    pending_project_title: Mutex<Option<String>>,
    /// Counts writes to the open project's files and `project.json` (plugin host operations and
    /// kernel routes). An action that failed after a write is told apart from one that changed nothing.
    project_writes: AtomicU64,
    pub state_version: AtomicU64,
    pub open_epoch: AtomicU64,
    pending_edits: Mutex<Option<PendingEditsReport>>,
    /// One broker per storage folder for the plugins' data (quota and write lock shared by every
    /// caller). Dropped for a project when its files change behind the brokers' backs, all on reload.
    pub brokers: BrokerCache,
}

/// Holds the project write lock; clears the writer label when dropped.
pub struct ProjectWriteGuard<'a> {
    _guard: tokio::sync::MutexGuard<'a, ()>,
    _locations: Option<tokio::sync::MutexGuard<'a, ()>>,
    writer: &'a Mutex<Option<String>>,
    pending_project_title: &'a Mutex<Option<String>>,
}

impl Drop for ProjectWriteGuard<'_> {
    fn drop(&mut self) {
        self.pending_project_title.lock().unwrap_or_else(|e| e.into_inner()).take();
        *self.writer.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

impl KernelState {
    pub fn new(paths: KernelPaths) -> Self {
        let project_store = ProjectStore::new(paths.projects_dir.clone());
        let library = Library::from_store(project_store.clone());
        let models = ModelRegistry::new(paths.models_dir.clone());
        Self {
            paths,
            registry: RwLock::new(Registry::with_agent_tools()),
            models: RwLock::new(models),
            project_store,
            library,
            open_project: RwLock::new(None),
            undo: Mutex::new(None),
            project_lock: tokio::sync::Mutex::new(()),
            project_locations: tokio::sync::Mutex::new(()),
            writer: Mutex::new(None),
            pending_project_title: Mutex::new(None),
            project_writes: AtomicU64::new(0),
            state_version: AtomicU64::new(1),
            open_epoch: AtomicU64::new(1),
            pending_edits: Mutex::new(None),
            brokers: BrokerCache::new(),
        }
    }

    /// The open project's Undo manager. A panic while it was held (a bug, put right by the change
    /// that panicked) doesn't lock it for good.
    pub fn undo_guard(&self) -> std::sync::MutexGuard<'_, Option<UndoManager>> {
        self.undo.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn write_guard<'a>(&'a self, guard: tokio::sync::MutexGuard<'a, ()>,
        locations: Option<tokio::sync::MutexGuard<'a, ()>>, label: &str) -> ProjectWriteGuard<'a> {
        *self.writer.lock().unwrap_or_else(|e| e.into_inner()) = Some(label.to_string());
        ProjectWriteGuard {
            _guard: guard,
            _locations: locations,
            writer: &self.writer,
            pending_project_title: &self.pending_project_title,
        }
    }

    pub(crate) fn defer_project_title(&self, title: String) {
        *self.pending_project_title.lock().unwrap() = Some(title);
    }

    pub(crate) async fn finish_project_title(&self) -> KernelResult<Option<crate::project::RenameOutcome>> {
        let Some(title) = self.pending_project_title.lock().unwrap().take() else { return Ok(None); };
        let _locations = self.lock_project_locations().await;
        let Some(open) = self.current_project().filter(|open| open.doc.untitled) else { return Ok(None); };
        let out = self.project_store.follow_title(&open.rel_path, &title)?;
        self.repoint_open_project(&out.old_path, &out.new_path)?;
        Ok(Some(out))
    }

    fn busy_error(&self) -> KernelError {
        let busy = self
            .writer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "a job".to_string());
        KernelError::busy(format!("Wait for {busy} to finish, or stop it, then try again."))
            .with_extra("retryable", json!(true))
    }

    /// Take the project write lock for a change, waiting behind any running change.
    pub async fn lock_project(&self, label: &str) -> ProjectWriteGuard<'_> {
        let guard = self.project_lock.lock().await;
        self.write_guard(guard, None, label)
    }

    pub(crate) async fn lock_project_locations(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.project_locations.lock().await
    }

    /// Take the project write lock for a project switch or a folder operation: wait briefly, then
    /// answer `busy` naming what runs, so the window never freezes behind a long job.
    pub async fn lock_project_for_switch(&self, label: &str) -> KernelResult<ProjectWriteGuard<'_>> {
        tokio::time::timeout(SWITCH_WAIT, async {
            let guard = self.project_lock.lock().await;
            let locations = self.lock_project_locations().await;
            self.write_guard(guard, Some(locations), label)
        }).await.map_err(|_| self.busy_error())
    }

    /// The same for code that can't wait (plugin host functions): `busy` at once when held.
    pub fn try_lock_project(&self, label: &str) -> KernelResult<ProjectWriteGuard<'_>> {
        let guard = self.project_lock.try_lock().map_err(|_| self.busy_error())?;
        let locations = self.project_locations.try_lock().map_err(|_| self.busy_error())?;
        Ok(self.write_guard(guard, Some(locations), label))
    }

    pub(crate) fn check_variant_change(&self, kind: &str, id: &str, change: &str) -> KernelResult<()> {
        let registry = self.registry.read().unwrap();
        if let Some(label) = registry.kinds.get(kind).and_then(|kind| kind.protected_variants.get(id)) {
            return Err(KernelError::bad_request(format!(
                "The {} can't be {change}.",
                label.to_lowercase()
            )));
        }
        Ok(())
    }

    fn validate_protected_variants(&self, dir: &Path, doc: &ProjectDoc) -> KernelResult<()> {
        let protected = self.registry.read().unwrap().kinds.get(&doc.kind)
            .map(|kind| kind.protected_variants.clone()).unwrap_or_default();
        if protected.is_empty() {
            return Ok(());
        }
        let variants = doc.data.get("variants").and_then(serde_json::Value::as_object);
        for (id, label) in protected {
            if variants.is_none_or(|variants| !variants.contains_key(&id)) {
                return Err(KernelError::bad_request(format!(
                    "This project's {label} is missing, so it can't be opened. Restore it from a backup."
                )));
            }
        }
        if let Some(id) = doc.active_variant.as_deref() {
            if variants.is_none_or(|variants| !variants.contains_key(id))
                && !crate::project::list_variants(dir).iter().any(|variant| variant == id)
            {
                return Err(KernelError::bad_request(format!(
                    "Couldn't open the project '{}': its active variant '{id}' is missing. Its project.json is damaged.",
                    doc.title
                )));
            }
        }
        Ok(())
    }

    /// Record a write to the open project (see `project_writes`).
    pub fn note_project_write(&self) {
        self.project_writes.fetch_add(1, Ordering::SeqCst);
    }

    pub fn project_writes(&self) -> u64 {
        self.project_writes.load(Ordering::SeqCst)
    }

    pub fn state_version(&self) -> u64 {
        self.state_version.load(Ordering::SeqCst)
    }

    pub fn bump_version(&self) -> u64 {
        self.state_version.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn open_epoch(&self) -> u64 {
        self.open_epoch.load(Ordering::SeqCst)
    }

    pub(crate) fn report_pending_edits(&self, path: &str, count: u64) {
        let epoch = self.open_epoch();
        let open = self.open_project.read().unwrap();
        if open.as_ref().is_some_and(|project| project.rel_path == path) {
            *self.pending_edits.lock().unwrap() = Some(PendingEditsReport { count, epoch, at: Instant::now() });
        }
    }

    pub(crate) fn check_pending_switch(&self) -> KernelResult<()> {
        let report = self.pending_edits.lock().unwrap();
        let Some(report) = report.as_ref().filter(|report| {
            report.count > 0 && report.epoch == self.open_epoch() && report.at.elapsed() < PENDING_EDITS_TTL
        }) else {
            return Ok(());
        };
        let n = report.count;
        let plural = if n == 1 { "" } else { "s" };
        Err(KernelError::new(ErrorCode::PendingEdits, format!(
            "The user has {n} edit{plural} waiting for Apply in this project. Ask them to Apply or Discard first."
        )).with_fix(json!({ "needs_user_ok": true })))
    }

    pub(crate) fn check_request_switch(&self) -> KernelResult<()> {
        if crate::events::current_meta().and_then(|meta| meta.actor).is_some_and(|actor| actor != "ui") {
            self.check_pending_switch()?;
        }
        Ok(())
    }

    fn check_request_switch_within(&self, path: &str) -> KernelResult<()> {
        let rel = crate::project::clean_path(path, "path")?;
        if self.open_project_within(&rel).is_some() {
            self.check_request_switch()?;
        }
        Ok(())
    }

    /// Compare-and-set check for `If-Match` / `if_version` on `Effect::Project` actions.
    pub fn check_if_match(&self, expected: Option<u64>) -> KernelResult<()> {
        if let Some(want) = expected {
            let current = self.state_version();
            if current != want {
                return Err(KernelError::stale(
                    "The project changed since your last read. Refresh state and try again.",
                )
                .with_extra("version", json!(current))
                .with_tool_fix("get_state", json!({}), false));
            }
        }
        Ok(())
    }

    pub fn last_project_file(&self) -> PathBuf {
        self.paths.data_dir.join("last_project.txt")
    }

    fn remember_last_project(&self, rel_path: Option<&str>) {
        let lp_file = self.last_project_file();
        if crate::project::is_link(&lp_file) {
            return;
        }
        match rel_path {
            Some(p) => {
                let _ = crate::project::atomic_write_bytes(&lp_file, format!("{p}\n").as_bytes());
            }
            None => {
                let _ = std::fs::remove_file(&lp_file);
            }
        }
    }

    /// Make `opened` the open project. Call with the project write lock held and no edit
    /// transaction open. Claims the project's lock file (a live foreign one answers `in_use`) and
    /// releases the previous project's.
    pub fn set_open_project(&self, rel_path: String, dir: PathBuf, doc: ProjectDoc) -> KernelResult<()> {
        if self
            .undo_guard()
            .as_ref()
            .map(|m| m.is_transaction_open())
            .unwrap_or(false)
        {
            return Err(KernelError::busy(
                "Can't open another project in the middle of an edit. Finish it first.",
            ));
        }
        self.validate_protected_variants(&dir, &doc)?;
        crate::project::claim_lock(&dir)?;
        self.brokers.invalidate_under(&dir);
        let previous = self.open_project.write().unwrap().replace(OpenProject {
            rel_path: rel_path.clone(),
            dir: dir.clone(),
            doc,
        });
        if let Some(prev) = previous {
            self.brokers.invalidate_under(&prev.dir);
            if prev.dir != dir {
                let discarded = prev.doc.untitled
                    && !dir.starts_with(&prev.dir)
                    && self.project_store.discard_initial_project(&prev.rel_path, &prev.dir).unwrap_or(false);
                if !discarded {
                    crate::project::release_lock(&prev.dir);
                }
            }
        }
        self.remember_last_project(Some(&rel_path));
        *self.undo_guard() = Some(UndoManager::new(dir));
        self.open_epoch.fetch_add(1, Ordering::SeqCst);
        self.bump_version();
        Ok(())
    }

    pub fn clear_open_project(&self) {
        if let Some(prev) = self.open_project.write().unwrap().take() {
            self.brokers.invalidate_under(&prev.dir);
            crate::project::release_lock(&prev.dir);
        }
        self.remember_last_project(None);
        *self.undo_guard() = None;
        self.open_epoch.fetch_add(1, Ordering::SeqCst);
        self.bump_version();
    }

    /// The open project when it is `old_rel` or lies inside folder `old_rel`.
    pub fn open_project_within(&self, old_rel: &str) -> Option<OpenProject> {
        let open = self.current_project()?;
        let old_rel = old_rel.to_lowercase();
        let path = open.rel_path.to_lowercase();
        let inside = path == old_rel || path.starts_with(&format!("{old_rel}/"));
        inside.then_some(open)
    }

    /// After a project or one of its folders moved from `old_rel` to `new_rel` on disk, point the
    /// open project (and its Undo) at the new place. Same project: the epoch stays.
    pub fn repoint_open_project(&self, old_rel: &str, new_rel: &str) -> KernelResult<()> {
        let Some(open) = self.open_project_within(old_rel) else {
            return Ok(());
        };
        self.brokers.invalidate_under(&open.dir);
        let moved = format!("{new_rel}{}", &open.rel_path[old_rel.len()..]);
        let dir = self.project_store.project_folder(&moved)?;
        let doc = crate::project::read_doc(&dir)?;
        let rel = self.project_store.path_of(&dir);
        if let Some(mgr) = self.undo_guard().as_mut() {
            mgr.set_project_dir(dir.clone());
        }
        *self.open_project.write().unwrap() = Some(OpenProject {
            rel_path: rel.clone(),
            dir,
            doc,
        });
        self.remember_last_project(Some(&rel));
        self.bump_version();
        Ok(())
    }

    /// Re-read the open project's `project.json` and forget its data brokers (after Undo, Redo, a
    /// rollback or a restore: its files changed behind them).
    pub fn reload_open_doc(&self) -> KernelResult<()> {
        let mut guard = self.open_project.write().unwrap();
        if let Some(open) = guard.as_mut() {
            self.brokers.invalidate_under(&open.dir);
            open.doc = crate::project::read_doc(&open.dir)?;
        }
        Ok(())
    }

    // Project and folder operations. Call them with the project write lock held: the open project
    // follows a rename or move, and closes when it (or its folder) is deleted.

    pub fn rename_project(&self, path: &str, name: &str) -> KernelResult<crate::project::RenameOutcome> {
        self.check_request_switch_within(path)?;
        let out = self.project_store.rename(path, name)?;
        self.repoint_open_project(&out.old_path, &out.new_path)?;
        Ok(out)
    }

    pub fn move_project(&self, path: &str, dest: &str) -> KernelResult<crate::project::MoveOutcome> {
        self.check_request_switch_within(path)?;
        let out = self.project_store.move_project(path, dest)?;
        if out.moved {
            self.repoint_open_project(&out.old_path, &out.new_path)?;
        }
        Ok(out)
    }

    pub fn rename_folder(&self, path: &str, name: &str) -> KernelResult<crate::project::RenameOutcome> {
        ProjectStore::check_folder_source(path)?;
        self.check_request_switch_within(path)?;
        let out = self.project_store.rename_folder(path, name)?;
        self.repoint_open_project(&out.old_path, &out.new_path)?;
        Ok(out)
    }

    pub fn move_folder(&self, path: &str, dest: &str) -> KernelResult<crate::project::MoveOutcome> {
        ProjectStore::check_folder_source(path)?;
        self.check_request_switch_within(path)?;
        let out = self.project_store.move_folder(path, dest)?;
        if out.moved {
            self.repoint_open_project(&out.old_path, &out.new_path)?;
        }
        Ok(out)
    }

    pub fn delete_project(&self, path: &str) -> KernelResult<crate::project::DeleteOutcome> {
        let dir = self.project_store.project_folder(path)?;
        let rel = self.project_store.path_of(&dir);
        self.delete_closing_open(&rel, || self.project_store.delete(path))
    }

    pub fn delete_folder(&self, path: &str) -> KernelResult<crate::project::DeleteOutcome> {
        let dir = self.project_store.user_folder(path)?;
        let rel = self.project_store.path_of(&dir);
        self.delete_closing_open(&rel, || self.project_store.delete_folder(path))
    }

    /// Delete `rel` (a project or folder); when the open project is inside, give up its lock file
    /// first and open the newest remaining project (or take the lock back when the delete failed).
    fn delete_closing_open(
        &self,
        rel: &str,
        delete: impl FnOnce() -> KernelResult<crate::project::DeleteOutcome>,
    ) -> KernelResult<crate::project::DeleteOutcome> {
        let open = self.open_project_within(rel);
        if let Some(o) = &open {
            self.check_request_switch()?;
            crate::project::release_lock(&o.dir);
        }
        match delete() {
            Ok(out) => {
                if open.is_some() {
                    self.open_newest_after_delete();
                }
                Ok(out)
            }
            Err(e) => {
                if let Some(o) = &open {
                    let _ = crate::project::claim_lock(&o.dir);
                }
                Err(e)
            }
        }
    }

    fn open_newest_after_delete(&self) {
        let mut projects = self.project_store.walk_visible();
        projects.retain(|entry| entry.kind == crate::project::EntryKind::Project);
        projects.sort_by_cached_key(|entry| {
            std::cmp::Reverse(crate::project::project_modified_at(&entry.abs_path))
        });
        for entry in projects {
            if let Ok(opened) = self.project_store.open(&entry.rel_path) {
                if self.set_open_project(opened.rel_path, opened.dir, opened.doc).is_ok() {
                    return;
                }
            }
        }
        self.clear_open_project();
    }

    /// Reopen the previously active project recorded in `<data_dir>/last_project.txt` if still valid.
    pub fn restore_last_project(&self) -> bool {
        let lp_file = self.last_project_file();
        if crate::project::is_link(&lp_file) || !lp_file.is_file() {
            return false;
        }
        let Ok(raw) = std::fs::read_to_string(&lp_file) else {
            return false;
        };
        let last_path = raw.trim();
        if last_path.is_empty() {
            return false;
        }
        match self.project_store.open(last_path) {
            Ok(opened) => self
                .set_open_project(opened.rel_path, opened.dir, opened.doc)
                .is_ok(),
            Err(_) => false,
        }
    }

    pub fn current_project(&self) -> Option<OpenProject> {
        self.open_project.read().unwrap().clone()
    }

    /// Build a `Broker` for `<open_project>/data/<owner>/`.
    pub fn project_broker(&self, owner: &str) -> KernelResult<Broker> {
        let open = self
            .current_project()
            .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
        Broker::project_data(&open.dir, owner)
    }

    /// Build a `Broker` for `<open_project>/variants/<vid>/<owner>/` (enforcing `uses_variants`).
    pub fn variant_broker(&self, vid: &str, owner: &str) -> KernelResult<Broker> {
        let open = self
            .current_project()
            .ok_or_else(|| KernelError::not_found("No project is currently open."))?;
        let uses_variants = {
            let reg = self.registry.read().unwrap();
            reg.kinds
                .get(&open.doc.kind)
                .map(|k| k.uses_variants)
                .unwrap_or_else(|| open.doc.active_variant.is_some())
        };
        Broker::variant_data(&open.dir, vid, owner, uses_variants)
    }

    /// Build a `Broker` for `<data>/plugin-data/<plugin>/` (`me.data`).
    pub fn plugin_data_broker(&self, plugin: &str) -> KernelResult<Broker> {
        Broker::plugin_data(&self.paths.data_dir, plugin)
    }

    /// Build a `Broker` for `<exports>/` (flat, MOTW on all writes).
    pub fn exports_broker(&self) -> Broker {
        Broker::exports(&self.paths.exports_dir)
    }

    /// Render the core `GET /ui/manifest` JSON structure (Section 4.1) from registered declarations.
    pub fn ui_manifest(&self) -> Value {
        let reg = self.registry.read().unwrap();

        let kinds: Vec<Value> = reg
            .kind_order
            .iter()
            .filter_map(|id| reg.kinds.get(id))
            .map(|k| {
                let (primary_screens, default_screen) = reg.effective_primary_screens(k);
                json!({
                    "id": k.id,
                    "label": k.label,
                    "plural": k.plural,
                    "new_label": k.new_label,
                    "owner": k.owner,
                    "primary_screens": primary_screens,
                    "default_screen": default_screen,
                    "uses_variants": k.uses_variants,
                    "variant_label": k.variant_label,
                })
            })
            .collect();

        let mut screens_sorted: Vec<&registry::Screen> = reg.screens.values().collect();
        screens_sorted.sort_by_key(|s| (s.order, s.id.as_str()));
        let screens: Vec<Value> = screens_sorted
            .into_iter()
            .map(|s| {
                json!({
                    "id": s.id,
                    "label": s.label,
                    "layout": s.layout,
                    "view": s.view,
                    "kinds": match &s.kinds {
                        None if s.layout == registry::ScreenLayout::Gallery => json!(reg.kinds.keys().collect::<Vec<_>>()),
                        kinds => json!(kinds),
                    },
                    "order": s.order,
                    "primary": s.primary,
                    "owner": s.owner,
                    "slots": s.slots,
                    "cards": s.cards,
                    "results": s.results,
                    "doing": s.doing,
                    "making": s.making,
                })
            })
            .collect();

        let slots: Vec<Value> = reg
            .slots
            .values()
            .map(|sl| {
                json!({
                    "id": sl.id,
                    "screen": sl.screen,
                    "region": sl.region,
                    "owner": sl.owner,
                    "capabilities": sl.capabilities,
                })
            })
            .collect();

        let mut actions = BTreeMap::new();
        for (id, act) in &reg.actions {
            if let Some((method, path)) = act.http.first() {
                actions.insert(
                    id.clone(),
                    json!({
                        "method": method,
                        "path": path,
                        "title": act.title,
                        "owner": act.owner,
                        "effect": act.effect,
                        "long": act.long,
                    }),
                );
            }
        }

        json!({
            "api": UI_MANIFEST_API_VERSION,
            "kinds": kinds,
            "screens": screens,
            "slots": slots,
            "actions": actions,
            "scripts": [],
            "pages": [],
            "permissions": {},
            "asset_routes": [],
        })
    }
}

/// Configuration for booting a complete [`KernelRuntime`].
#[derive(Clone, Debug)]
pub struct KernelRuntimeConfig {
    pub paths: KernelPaths,
    pub ui_root: PathBuf,
    /// The shipped plugins folder, the user's (`data/plugins`), then the developer folder
    /// (`data/plugins-dev`). The position gives each plugin its source.
    pub plugin_dirs: Vec<PathBuf>,
    /// Developer mode: reload plugins on save, and agents may add plugins.
    pub dev_watch: bool,
}

impl KernelRuntimeConfig {
    pub fn from_root(root_dir: PathBuf) -> Self {
        let paths = KernelPaths::from_root(root_dir.clone());
        let ui_root = root_dir.join("app").join("ui");
        let dev_watch = std::env::var("POLYSPRITE_DEV")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let plugin_dirs = vec![
            root_dir.join("plugins"),
            paths.data_dir.join("plugins"),
            paths.data_dir.join("plugins-dev"),
        ];
        Self {
            paths,
            ui_root,
            plugin_dirs,
            dev_watch,
        }
    }
}

/// Unified pure-Rust Studio Kernel runtime tying together state, events, settings, GPU,
/// LLM, workbench frames, background jobs, plugins, and HTTP/MCP routing.
pub struct KernelRuntime {
    pub state: Arc<KernelState>,
    pub events: Arc<EventBus>,
    pub settings: Arc<SettingsManager>,
    pub gpu: Arc<dyn GpuTransport>,
    pub llm: Arc<LlmService>,
    pub(crate) agent_asks: http::AgentAsks,
    pub(crate) inspects: http::WindowInspects,
    pub frames: Arc<FrameManager>,
    pub jobs: Arc<JobManager>,
    pub plugins: Arc<PluginManager>,
    watcher_stop: Arc<AtomicBool>,
}

impl KernelRuntime {
    /// Construct and wire a complete `KernelRuntime` on the active Tokio runtime.
    pub fn new(
        cfg: KernelRuntimeConfig,
        gpu: Option<Arc<dyn GpuTransport>>,
        tokio_handle: tokio::runtime::Handle,
    ) -> Arc<Self> {
        let state = Arc::new(KernelState::new(cfg.paths.clone()));
        let events = Arc::new(EventBus::new());
        let settings = Arc::new(SettingsManager::new(cfg.paths.data_dir.clone()));
        llm::register_settings(&settings);
        http::register_agent_settings(&settings);
        http::register_step_settings(&settings);
        let gpu: Arc<dyn GpuTransport> =
            gpu.unwrap_or_else(|| Arc::new(UnavailableGpuTransport::new(cfg.paths.models_dir.clone())));
        let llm = Arc::new(LlmService::new(Arc::clone(&gpu), Arc::clone(&state), Arc::clone(&settings)));
        let frames = Arc::new(FrameManager::new(cfg.ui_root.clone()));
        let jobs = JobManager::new(Arc::clone(&events), cfg.paths.data_dir.clone());
        let action_dispatch = Arc::new(RwLock::new(None));
        let hook_dispatch = Arc::new(RwLock::new(None));
        let artifact_validator = Arc::new(RwLock::new(None));
        let library_summary = Arc::new(RwLock::new(None));

        let host_services = HostServices {
            state: Arc::clone(&state),
            settings: Arc::clone(&settings),
            gpu: Arc::clone(&gpu),
            llm: Arc::clone(&llm),
            events: Arc::clone(&events),
            tokio_handle: tokio_handle.clone(),
            action_dispatch,
            hook_dispatch,
            exporter_dispatch: Arc::new(RwLock::new(None)),
            artifact_validator: Arc::clone(&artifact_validator),
            library_summary: Arc::clone(&library_summary),
            log_sink: Arc::new(RwLock::new(None)),
            plugin_logs: Arc::new(crate::plugins::PluginLogs::default()),
        };
        let plugins = PluginManager::new(
            cfg.plugin_dirs,
            cfg.dev_watch,
            host_services,
            Arc::clone(&frames),
            Arc::clone(&jobs),
            Arc::clone(&events),
        );

        let watcher_stop = Arc::new(AtomicBool::new(false));
        let rt = Arc::new(Self {
            state,
            events,
            settings,
            gpu,
            llm,
            agent_asks: http::AgentAsks::default(),
            inspects: http::WindowInspects::default(),
            frames,
            jobs,
            plugins,
            watcher_stop: Arc::clone(&watcher_stop),
        });

        // Wire `ctx.call(action_id, args)` to `KernelRuntime::execute_nested` via Weak reference
        // so there is zero Arc cycle when KernelRuntime drops.
        let rt_weak = Arc::downgrade(&rt);
        let dispatch: ActionDispatchFn = Arc::new(move |action_id, args, buffers, nested| {
            let weak = rt_weak.clone();
            Box::pin(async move {
                let Some(rt_arc) = weak.upgrade() else {
                    return Err(KernelError::unavailable("Studio runtime has shut down."));
                };
                rt_arc.execute_nested(&action_id, args, buffers, nested).await
            })
        });
        rt.plugins.set_action_dispatch(dispatch);

        let rt_weak_hooks = Arc::downgrade(&rt);
        let hooks_dispatch: HookDispatchFn = Arc::new(move |stage, payload, buffers, scope, env| {
            let weak = rt_weak_hooks.clone();
            Box::pin(async move {
                let Some(rt_arc) = weak.upgrade() else {
                    return Err(KernelError::unavailable("Studio runtime has shut down."));
                };
                rt_arc
                    .plugins
                    .run_hooks_with_scope(&stage, payload, buffers, scope, env)
                    .await
            })
        });
        rt.plugins.set_hook_dispatch(hooks_dispatch);

        let rt_weak_exp = Arc::downgrade(&rt);
        let exporter_dispatch: HookDispatchFn = Arc::new(move |id, payload, buffers, scope, env| {
            let weak = rt_weak_exp.clone();
            Box::pin(async move {
                let Some(rt_arc) = weak.upgrade() else {
                    return Err(KernelError::unavailable("Studio runtime has shut down."));
                };
                rt_arc.plugins.run_exporter_with_scope(&id, payload, buffers, scope, env).await
            })
        });
        rt.plugins.set_exporter_dispatch(exporter_dispatch);
        let weak = Arc::downgrade(&rt);
        let validate: ArtifactValidatorFn = Arc::new(move |owner, function, arg, buffers, env, scope| {
            let weak = weak.clone();
            Box::pin(async move {
                let rt = weak.upgrade()
                    .ok_or_else(|| KernelError::unavailable("Studio runtime has shut down."))?;
                let (answer, _) = rt.plugins
                    .invoke_fn_scoped(&owner, &function, vec![arg], buffers, env, scope.depth + 1, &scope)
                    .await?;
                match answer {
                    serde_json::Value::Null => Ok(()),
                    serde_json::Value::String(message) => Err(KernelError::bad_request(message)),
                    _ => Err(KernelError::bad_request("An artifact validator must return null or an error message.")),
                }
            })
        });
        *artifact_validator.write().unwrap() = Some(validate);

        // `ctx.library.*` summaries come from the kinds' `summarize` callbacks, as `/library/*`.
        let rt_weak_lib = Arc::downgrade(&rt);
        let summary: LibrarySummaryFn = Arc::new(move |dir, rel, doc| match rt_weak_lib.upgrade() {
            Some(rt_arc) => rt_arc.summarize_with_plugin(&tokio_handle, dir, rel, doc),
            None => Ok(None),
        });
        *library_summary.write().unwrap() = Some(summary);

        rt.state.restore_last_project();

        if cfg.dev_watch {
            let _ = spawn_dev_watcher(Arc::clone(&rt.plugins), watcher_stop);
        }

        rt
    }

    /// Build the Axum router serving all `/api/lite/*` kernel and plugin endpoints.
    pub fn router(self: &Arc<Self>) -> axum::Router {
        http::router(Arc::clone(self))
    }

    /// Gracefully stop watchers, cancel active jobs, close SSE streams (`bye`), and close plugins.
    pub fn shutdown(&self) {
        self.watcher_stop.store(true, Ordering::SeqCst);
        self.jobs.cancel_all();
        self.events.close_all();
        self.plugins.close_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::ErrorCode;
    use crate::registry::{
        ActionDecl, Effect, ProjectKind, Screen, ScreenLayout, ScreenView, UndoPolicy,
    };

    #[test]
    fn kernel_state_wires_registry_projects_brokers_and_manifest() {
        let dir = std::env::temp_dir().join(format!("ps_state_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let state = KernelState::new(KernelPaths::from_root(dir.clone()));

        {
            let mut reg = state.registry.write().unwrap();
            reg.register_screen(Screen {
                id: "canvas".into(),
                label: "Canvas".into(),
                layout: ScreenLayout::Workbench,
                view: ScreenView::Script,
                kinds: Some(vec!["sheet".into()]),
                order: 10,
                primary: false,
                owner: "plugin:sheet".into(),
                slots: vec!["canvas.viewport".into()],
                cards: vec![],
                results: None,
                doing: String::new(),
                making: String::new(),
            })
            .unwrap();
            reg.register_kind(ProjectKind {
                id: "sheet".into(),
                label: "Sheet".into(),
                plural: "Sheets".into(),
                new_label: "New Sheet".into(),
                owner: "plugin:sheet".into(),
                doc: String::new(),
                primary_screens: vec!["canvas".into()],
                default_screen: "canvas".into(),
                uses_variants: false,
                variant_label: String::new(),
                init_data_fn: None,
                protected_variants: Default::default(),
                hydrate_data_fn: None,
                init_variant_fn: None,
                summarize_fn: None,
                export_fn: None,
            })
            .unwrap();
            reg.register_action(ActionDecl {
                id: "sheet.save".into(),
                title: "Save Sheet".into(),
                http: vec!["POST /save".into()],
                effect: Some(Effect::Project),
                undo: Some(UndoPolicy::Snapshot),
                owner: "plugin:sheet".into(),
                ..Default::default()
            })
            .unwrap();
            reg.validate().unwrap();
        }

        let manifest = state.ui_manifest();
        assert_eq!(manifest["api"], "1.0");
        assert_eq!(manifest["kinds"][0]["id"], "sheet");
        assert_eq!(manifest["screens"][0]["id"], "canvas");
        assert_eq!(manifest["actions"]["sheet.save"]["effect"], "project");

        let opened = state
            .project_store
            .create("sheet", false, Some("Tiles"), "")
            .unwrap();
        state
            .set_open_project(opened.rel_path, opened.dir, opened.doc)
            .unwrap();

        let v = state.state_version();
        assert!(state.check_if_match(Some(v)).is_ok());
        assert_eq!(
            state.check_if_match(Some(v - 1)).unwrap_err().code,
            ErrorCode::Stale
        );

        let pb = state.project_broker("plugin:sheet").unwrap();
        pb.write_text("grid.json", "{\"w\":16}").unwrap();
        assert_eq!(pb.read_text("grid.json").unwrap(), "{\"w\":16}");
        assert!(state.variant_broker("default", "plugin:sheet").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn data_brokers_are_shared_until_the_project_changes_behind_them() {
        let dir = std::env::temp_dir().join(format!("ps_state_brokers_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let state = KernelState::new(KernelPaths::from_root(dir.clone()));
        let a = state.project_store.create("sheet", false, Some("A"), "").unwrap();
        let b = state.project_store.create("sheet", false, Some("B"), "").unwrap();
        let a_dir = a.dir.clone();
        state.set_open_project(a.rel_path, a.dir, a.doc).unwrap();
        let broker = || state.brokers.get_or_create(|| Broker::project_data(&a_dir, "plugin:sheet")).unwrap();
        let first = broker();
        assert!(Arc::ptr_eq(&first, &broker()), "one broker per folder");

        // Undo, Redo, a rollback or a restore re-read the project: its brokers go.
        state.reload_open_doc().unwrap();
        let after_reload = broker();
        assert!(!Arc::ptr_eq(&first, &after_reload));

        // Switching away forgets the old project's brokers too.
        state.set_open_project(b.rel_path, b.dir, b.doc).unwrap();
        assert!(!Arc::ptr_eq(&after_reload, &broker()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn opening_takes_the_project_lock_and_never_happens_mid_edit() {
        let dir = std::env::temp_dir().join(format!("ps_state_lock_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let state = KernelState::new(KernelPaths::from_root(dir.clone()));
        let a = state.project_store.create("sheet", false, Some("A"), "").unwrap();
        let b = state.project_store.create("sheet", false, Some("B"), "").unwrap();
        let lock_of = |d: &std::path::Path| d.join(".polysprite").join("lock.json");

        // Another live window has B open.
        let mut other = std::process::Command::new("cmd")
            .args(["/C", "ping -n 30 127.0.0.1 >NUL"])
            .spawn()
            .unwrap();
        crate::project::write_lock_for(&b.dir, other.id());

        state
            .set_open_project(a.rel_path.clone(), a.dir.clone(), a.doc.clone())
            .unwrap();
        assert!(lock_of(&a.dir).is_file(), "the open project carries our lock");
        let err = state
            .set_open_project(b.rel_path.clone(), b.dir.clone(), b.doc.clone())
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::InUse);
        assert_eq!(state.current_project().unwrap().rel_path, a.rel_path);
        let _ = other.kill();
        let _ = other.wait();

        // Never in the middle of an edit.
        state
            .undo
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .begin_transaction("Edit", None)
            .unwrap();
        let err = state
            .set_open_project(b.rel_path.clone(), b.dir.clone(), b.doc.clone())
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Busy);
        assert_eq!(state.current_project().unwrap().rel_path, a.rel_path);
        state.undo.lock().unwrap().as_mut().unwrap().rollback().unwrap();

        // B is free now; opening it gives A's lock back.
        state
            .set_open_project(b.rel_path.clone(), b.dir.clone(), b.doc.clone())
            .unwrap();
        assert!(!lock_of(&a.dir).exists());
        assert!(lock_of(&b.dir).is_file());
        state.clear_open_project();
        assert!(!lock_of(&b.dir).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
