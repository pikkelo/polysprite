//! Unified `.polysprite/{undo,versions,tmp}` manager using workspace-relative POSIX paths only.
//!
//! Because every manifest (`undo/<seq>/manifest.json`, `versions/<id> <label>.json`)
//! records only relative POSIX paths, all undo history, soft-deleted items, and named versions survive
//! project folder renames and moves without path rewriting, and stay hidden under `.polysprite/`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::errors::{KernelError, KernelResult};
use crate::models::{is_valid_sha256, sha256_file};
use crate::project::{
    atomic_write_json, hide_dir_on_windows, is_link, retry_rename, safe_rel_posix, unique_tmp_path,
    utc_now_id, utc_now_iso, HIDDEN_DIR, INITIAL_DOC_HASH, PROJECT_FILE,
};

pub const UNDO_SUBDIR: &str = "undo";
pub const VERSIONS_SUBDIR: &str = "versions";
pub const TMP_SUBDIR: &str = "tmp";

pub const DEFAULT_MAX_UNDO: usize = 30;
pub const KEEP_AUTO_VERSIONS: usize = 20;
pub const VERSION_BY_YOU_LABEL: &str = "Kept by you";
const HASHES_FILE: &str = "hashes.json";
const DIRECTORY: &str = "directory";
const STACK_FILE: &str = "stack.json";
const MANIFEST_FILE: &str = "manifest.json";


// -------------------------------------------------------------------------------------------------
// Public types

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryStatus {
    pub can_undo: bool,
    pub can_redo: bool,
    pub undo_label: Option<String>,
    pub redo_label: Option<String>,
    pub undo_count: usize,
    pub redo_count: usize,
    pub open_tx: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoEntryInfo {
    pub seq: u64,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionSummary {
    pub id: String,
    pub label: String,
    pub time: String,
    pub by_you: bool,
    pub files: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeepVersionOutcome {
    pub kept: bool,
    pub renamed: bool,
    pub version: Option<VersionSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StackIndex {
    next_seq: u64,
    undo: Vec<u64>,
    redo: Vec<u64>,
}

impl Default for StackIndex {
    fn default() -> Self {
        Self {
            next_seq: 1,
            undo: Vec::new(),
            redo: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct TxManifest {
    seq: u64,
    label: String,
    created: String,
    committed: bool,
    scope_paths: Option<Vec<String>>,
    before: BTreeMap<String, String>,
    after: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
struct OpenTx {
    seq: u64,
    label: String,
    scope_paths: Option<Vec<String>>,
    before: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct VersionManifest {
    id: String,
    label: String,
    time: String,
    by_you: bool,
    files: BTreeMap<String, String>,
}

// -------------------------------------------------------------------------------------------------
// UndoManager

#[derive(Debug)]
pub struct UndoManager {
    project_dir: PathBuf,
    max_undo: usize,
    open_tx: Option<OpenTx>,
}

impl UndoManager {
    pub fn new(project_dir: PathBuf) -> Self {
        Self {
            project_dir,
            max_undo: DEFAULT_MAX_UNDO,
            open_tx: None,
        }
    }

    pub fn with_max_undo(mut self, max_undo: usize) -> Self {
        self.max_undo = max_undo.max(1);
        self
    }

    pub fn project_dir(&self) -> &Path {
        &self.project_dir
    }

    /// Update root after a project folder rename or move (all persisted paths are relative).
    pub fn set_project_dir(&mut self, new_dir: PathBuf) {
        self.project_dir = new_dir;
    }

    fn hidden_root(&self) -> KernelResult<PathBuf> {
        let p = self.project_dir.join(HIDDEN_DIR);
        if is_link(&p) {
            return Err(KernelError::bad_request(
                "Project .polysprite folder cannot be a link.",
            ));
        }
        Ok(p)
    }

    fn ensure_hidden_subdir(&self, sub: &str) -> KernelResult<PathBuf> {
        let hidden = self.hidden_root()?;
        if !hidden.is_dir() {
            fs::create_dir_all(&hidden)
                .map_err(|e| KernelError::from_io(&e, Some(&hidden), None))?;
            hide_dir_on_windows(&hidden);
        }
        let dir = hidden.join(sub);
        if is_link(&dir) {
            return Err(KernelError::bad_request(format!(
                "Project .polysprite/{sub} folder cannot be a link."
            )));
        }
        fs::create_dir_all(&dir).map_err(|e| KernelError::from_io(&e, Some(&dir), None))?;
        Ok(dir)
    }

    pub fn tmp_dir(&self) -> KernelResult<PathBuf> {
        self.ensure_hidden_subdir(TMP_SUBDIR)
    }

    // ---------------------------------------------------------------------------------------------
    // 1. Transactions (`begin_transaction`, `commit`, `rollback`, `undo`, `redo`)

    fn load_stack(&self) -> KernelResult<StackIndex> {
        let undo_dir = self.hidden_root()?.join(UNDO_SUBDIR);
        if !undo_dir.is_dir() {
            return Ok(StackIndex::default());
        }
        if is_link(&undo_dir) {
            return Err(KernelError::bad_request("Undo folder cannot be a link."));
        }
        let p = undo_dir.join(STACK_FILE);
        match fs::read_to_string(&p) {
            Ok(txt) => Ok(serde_json::from_str::<StackIndex>(&txt).unwrap_or_default()),
            Err(_) => Ok(StackIndex::default()),
        }
    }

    fn save_stack(&self, stack: &StackIndex) -> KernelResult<()> {
        let undo_dir = self.ensure_hidden_subdir(UNDO_SUBDIR)?;
        let val = serde_json::to_value(stack).unwrap();
        atomic_write_json(&undo_dir.join(STACK_FILE), &val)
    }

    fn read_tx_manifest(&self, seq: u64) -> KernelResult<TxManifest> {
        let p = self
            .hidden_root()?
            .join(UNDO_SUBDIR)
            .join(seq.to_string())
            .join(MANIFEST_FILE);
        let txt = fs::read_to_string(&p).map_err(|_| {
            KernelError::not_found(format!("Undo snapshot {seq} is no longer available."))
        })?;
        serde_json::from_str::<TxManifest>(&txt).map_err(|_| {
            KernelError::bad_request(format!("Undo snapshot {seq} manifest is damaged."))
        })
    }

    pub fn is_transaction_open(&self) -> bool {
        self.open_tx.is_some()
    }

    pub fn history_status(&self) -> HistoryStatus {
        let stack = self.load_stack().unwrap_or_default();
        let undo_label = stack
            .undo
            .last()
            .and_then(|&seq| self.read_tx_manifest(seq).ok())
            .map(|m| m.label);
        let redo_label = stack
            .redo
            .last()
            .and_then(|&seq| self.read_tx_manifest(seq).ok())
            .map(|m| m.label);
        HistoryStatus {
            can_undo: !stack.undo.is_empty(),
            can_redo: !stack.redo.is_empty(),
            undo_label,
            redo_label,
            undo_count: stack.undo.len(),
            redo_count: stack.redo.len(),
            open_tx: self.open_tx.is_some(),
        }
    }

    /// Begin an atomic transaction by snapshotting `scope_paths` (or all project files when `None`).
    pub fn begin_transaction(
        &mut self,
        label: &str,
        scope_paths: Option<&[String]>,
    ) -> KernelResult<u64> {
        if self.open_tx.is_some() {
            return Err(KernelError::busy("Another edit transaction is already open."));
        }
        let clean_scopes = match scope_paths {
            Some(list) => {
                let mut out = Vec::with_capacity(list.len());
                for raw in list {
                    let parts = safe_rel_posix(raw)?;
                    out.push(parts.join("/"));
                }
                Some(out)
            }
            None => None,
        };

        let undo_dir = self.ensure_hidden_subdir(UNDO_SUBDIR)?;
        let mut stack = self.load_stack()?;
        let seq = stack.next_seq;
        stack.next_seq += 1;
        self.save_stack(&stack)?;

        let tx_dir = undo_dir.join(seq.to_string());
        let files_dir = tx_dir.join("files");
        fs::create_dir_all(&files_dir)
            .map_err(|e| KernelError::from_io(&e, Some(&files_dir), None))?;

        let existing_index = index_existing_undo_blobs(&undo_dir, seq);
        let before = snapshot_workspace_files(
            &self.project_dir,
            clean_scopes.as_deref(),
            &files_dir,
            &existing_index,
        )?;

        let tx_label = if label.trim().is_empty() {
            "Edit".to_string()
        } else {
            label.trim().to_string()
        };
        let manifest = TxManifest {
            seq,
            label: tx_label.clone(),
            created: utc_now_iso(),
            committed: false,
            scope_paths: clean_scopes.clone(),
            before: before.clone(),
            after: BTreeMap::new(),
        };
        atomic_write_json(&tx_dir.join(MANIFEST_FILE), &serde_json::to_value(&manifest).unwrap())?;

        self.open_tx = Some(OpenTx {
            seq,
            label: tx_label,
            scope_paths: clean_scopes,
            before,
        });
        Ok(seq)
    }

    /// Commit the open transaction: capture `after` snapshot, push onto undo stack, clear redo.
    pub fn commit(&mut self) -> KernelResult<UndoEntryInfo> {
        let Some(tx) = self.open_tx.take() else {
            return Err(KernelError::bad_request("No transaction is open to commit."));
        };
        let undo_dir = self.ensure_hidden_subdir(UNDO_SUBDIR)?;
        let tx_dir = undo_dir.join(tx.seq.to_string());
        let files_dir = tx_dir.join("files");
        fs::create_dir_all(&files_dir)
            .map_err(|e| KernelError::from_io(&e, Some(&files_dir), None))?;

        let existing_index = index_existing_undo_blobs(&undo_dir, 0);
        let after = snapshot_workspace_files(
            &self.project_dir,
            tx.scope_paths.as_deref(),
            &files_dir,
            &existing_index,
        )?;

        let manifest = TxManifest {
            seq: tx.seq,
            label: tx.label.clone(),
            created: utc_now_iso(),
            committed: true,
            scope_paths: tx.scope_paths,
            before: tx.before,
            after,
        };
        atomic_write_json(&tx_dir.join(MANIFEST_FILE), &serde_json::to_value(&manifest).unwrap())?;

        let mut stack = self.load_stack()?;
        // Clear redo branch on new commit.
        for old_redo in stack.redo.drain(..) {
            let _ = fs::remove_dir_all(undo_dir.join(old_redo.to_string()));
        }
        stack.undo.push(tx.seq);
        while stack.undo.len() > self.max_undo {
            let evicted = stack.undo.remove(0);
            let _ = fs::remove_dir_all(undo_dir.join(evicted.to_string()));
        }
        self.save_stack(&stack)?;
        Ok(UndoEntryInfo {
            seq: tx.seq,
            label: tx.label,
        })
    }

    /// Abort the open transaction and restore workspace files to their pre-transaction state.
    /// When restoring fails, the snapshot stays in `.polysprite/undo/<seq>/` and the error says so:
    /// it is the only copy of the files as they were.
    pub fn rollback(&mut self) -> KernelResult<()> {
        let Some(tx) = self.open_tx.take() else {
            return Ok(());
        };
        let tx_dir = self.hidden_root()?.join(UNDO_SUBDIR).join(tx.seq.to_string());
        let files_dir = tx_dir.join("files");
        let restored = collect_scoped_files(&self.project_dir, tx.scope_paths.as_deref(), true).and_then(
            |current| apply_snapshot_map(&self.project_dir, &files_dir, &tx.before, &current),
        );
        match restored {
            Ok(()) => {
                let _ = fs::remove_dir_all(&tx_dir);
                Ok(())
            }
            Err(e) => Err(KernelError::internal(format!(
                "The failed edit couldn't be fully put back ({}). A copy of the project from before it is kept in .polysprite/undo/{}.",
                e.message, tx.seq
            ))),
        }
    }

    /// Close the open transaction without touching the workspace (nothing changed, so there is
    /// nothing to undo or restore).
    pub fn discard(&mut self) -> KernelResult<()> {
        let Some(tx) = self.open_tx.take() else {
            return Ok(());
        };
        let tx_dir = self.hidden_root()?.join(UNDO_SUBDIR).join(tx.seq.to_string());
        let _ = fs::remove_dir_all(&tx_dir);
        Ok(())
    }

    /// Undo the newest committed transaction.
    pub fn undo(&mut self) -> KernelResult<UndoEntryInfo> {
        if self.open_tx.is_some() {
            return Err(KernelError::busy(
                "Finish or roll back the active transaction before undoing.",
            ));
        }
        let undo_dir = self.hidden_root()?.join(UNDO_SUBDIR);
        let mut stack = self.load_stack()?;
        let Some(seq) = stack.undo.pop() else {
            return Err(KernelError::bad_request("Nothing to undo."));
        };
        let manifest = self.read_tx_manifest(seq)?;
        let files_dir = undo_dir.join(seq.to_string()).join("files");

        apply_committed_change(&self.project_dir, &files_dir, &manifest.after, &manifest.before)?;
        stack.redo.push(seq);
        self.save_stack(&stack)?;
        Ok(UndoEntryInfo {
            seq,
            label: manifest.label,
        })
    }

    /// Redo the last undone transaction.
    pub fn redo(&mut self) -> KernelResult<UndoEntryInfo> {
        if self.open_tx.is_some() {
            return Err(KernelError::busy(
                "Finish or roll back the active transaction before redoing.",
            ));
        }
        let undo_dir = self.hidden_root()?.join(UNDO_SUBDIR);
        let mut stack = self.load_stack()?;
        let Some(seq) = stack.redo.pop() else {
            return Err(KernelError::bad_request("Nothing to redo."));
        };
        let manifest = self.read_tx_manifest(seq)?;
        let files_dir = undo_dir.join(seq.to_string()).join("files");

        apply_committed_change(&self.project_dir, &files_dir, &manifest.before, &manifest.after)?;
        stack.undo.push(seq);
        self.save_stack(&stack)?;
        Ok(UndoEntryInfo {
            seq,
            label: manifest.label,
        })
    }

    /// Drop all committed undo/redo history (used by `UndoPolicy::Clear`).
    pub fn clear_history(&mut self) -> KernelResult<()> {
        self.open_tx = None;
        let undo_dir = self.hidden_root()?.join(UNDO_SUBDIR);
        if undo_dir.is_dir() && !is_link(&undo_dir) {
            let _ = fs::remove_dir_all(&undo_dir);
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------------
    // 3. Named Versions (`.polysprite/versions/`)

    fn versions_dir(&self) -> KernelResult<PathBuf> {
        let p = self.hidden_root()?.join(VERSIONS_SUBDIR);
        if is_link(&p) {
            return Err(KernelError::bad_request(
                "That version contains a linked file or folder.",
            ));
        }
        Ok(p)
    }

    fn versions_files_dir(&self) -> KernelResult<PathBuf> {
        let p = self.versions_dir()?.join("files");
        if is_link(&p) {
            return Err(KernelError::bad_request(
                "That version contains a linked file or folder.",
            ));
        }
        Ok(p)
    }

    /// Compute `{relative_posix_path: sha256}` for all non-dot project files using `hashes.json` cache.
    pub fn project_hashes(&self) -> KernelResult<BTreeMap<String, String>> {
        let vdir = self.versions_dir()?;
        let cache_path = vdir.join(HASHES_FILE);
        let cache_time = fs::metadata(&cache_path).and_then(|m| m.modified()).ok();
        let cache: HashMap<String, (u64, u128, String)> = fs::read_to_string(&cache_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let files = collect_scoped_files(&self.project_dir, None, false)?;
        let mut out = BTreeMap::new();
        let mut fresh: HashMap<String, (u64, u128, String)> = HashMap::new();

        for (rel, path) in files {
            let meta = fs::metadata(&path)
                .map_err(|e| KernelError::from_io(&e, Some(&path), None))?;
            let size = meta.len();
            let modified = meta.modified().ok();
            let mtime_ns = modified
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            // Writes in the same filesystem tick can share both size and modification time.
            let older = modified.zip(cache_time).is_some_and(|(file, cache)| file < cache);
            let sha = match cache.get(&rel).filter(|_| older) {
                Some((cs, cm, ch)) if *cs == size && *cm == mtime_ns && is_valid_sha256(ch) => {
                    ch.clone()
                }
                _ => sha256_file(&path)?,
            };
            fresh.insert(rel.clone(), (size, mtime_ns, sha.clone()));
            out.insert(rel, sha);
        }
        if fresh != cache && vdir.is_dir() {
            let _ = atomic_write_json(&cache_path, &serde_json::to_value(&fresh).unwrap());
        }
        Ok(out)
    }

    fn read_version_manifests(&self) -> KernelResult<Vec<(PathBuf, VersionManifest)>> {
        let vdir = self.versions_dir()?;
        if !vdir.is_dir() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let rd = fs::read_dir(&vdir).map_err(|e| KernelError::from_io(&e, Some(&vdir), None))?;
        for entry in rd.flatten() {
            let p = entry.path();
            if is_link(&p) {
                return Err(KernelError::bad_request(
                    "That version contains a linked file or folder.",
                ));
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name == HASHES_FILE || !name.ends_with(".json") || !p.is_file() {
                continue;
            }
            if let Ok(txt) = fs::read_to_string(&p) {
                if let Ok(m) = serde_json::from_str::<VersionManifest>(&txt) {
                    if is_valid_version_id(&m.id) {
                        out.push((p, m));
                    }
                }
            }
        }
        out.sort_by(|a, b| b.1.id.cmp(&a.1.id));
        Ok(out)
    }

    pub fn list_versions(&self) -> KernelResult<Vec<VersionSummary>> {
        Ok(self
            .read_version_manifests()?
            .into_iter()
            .map(|(_, m)| version_summary(&m))
            .collect())
    }

    /// Keep a snapshot version if files changed since newest version.
    /// A custom user label on an unchanged project renames the newest version and marks `by_you = true`.
    pub fn keep_version(&self, label: &str, by_you: bool) -> KernelResult<KeepVersionOutcome> {
        if !self.project_dir.join(PROJECT_FILE).is_file() {
            return Ok(KeepVersionOutcome {
                kept: false,
                renamed: false,
                version: None,
            });
        }
        let cleaned = clean_version_label(label);
        let final_label = if cleaned.is_empty() {
            if by_you {
                VERSION_BY_YOU_LABEL.to_string()
            } else {
                "Version".to_string()
            }
        } else {
            cleaned
        };

        let now = self.project_hashes()?;
        if now.len() == 1 && initial_document_hash(&self.project_dir)
            .is_some_and(|initial| now.get(PROJECT_FILE) == Some(&initial))
        {
            return Err(KernelError::bad_request("There's nothing to keep yet: this project hasn't changed since it was made."));
        }
        let vdir = self.ensure_hidden_subdir(VERSIONS_SUBDIR)?;
        let found = self.read_version_manifests()?;

        if let Some((newest_path, mut newest)) = found.into_iter().next() {
            if newest.files == now {
                let mut renamed = false;
                if by_you
                    && final_label != VERSION_BY_YOU_LABEL
                    && (newest.label != final_label || !newest.by_you)
                {
                    newest.label = final_label.clone();
                    newest.by_you = true;
                    let new_path = vdir.join(format!("{} {}.json", newest.id, final_label));
                    atomic_write_json(&new_path, &serde_json::to_value(&newest).unwrap())?;
                    if new_path != newest_path {
                        let _ = fs::remove_file(&newest_path);
                    }
                    renamed = true;
                }
                return Ok(KeepVersionOutcome {
                    kept: false,
                    renamed,
                    version: Some(version_summary(&newest)),
                });
            }
        }

        let store = self.versions_files_dir()?;
        fs::create_dir_all(&store).map_err(|e| KernelError::from_io(&e, Some(&store), None))?;
        for (rel, sha) in &now {
            let dst = store.join(sha);
            if is_link(&dst) {
                return Err(KernelError::bad_request(
                    "That version contains a linked file or folder.",
                ));
            }
            if dst.is_file() {
                continue;
            }
            let src = safe_join_rel(&self.project_dir, rel)?;
            let tmp = unique_tmp_path(&dst);
            let copied = fs::copy(&src, &tmp);
            if let Err(e) = copied {
                let _ = fs::remove_file(&tmp);
                return Err(KernelError::from_io(&e, Some(&dst), None));
            }
            if sha256_file(&tmp)? != *sha {
                let _ = fs::remove_file(&tmp);
                return Err(KernelError::busy(
                    "A file changed while the version was kept. Try again.",
                ));
            }
            if let Err(e) = retry_rename(&tmp, &dst) {
                let _ = fs::remove_file(&tmp);
                return Err(e);
            }
        }

        let vid = next_version_id(&self.read_version_manifests()?);
        let manifest = VersionManifest {
            id: vid.clone(),
            label: final_label.clone(),
            time: utc_now_iso(),
            by_you,
            files: now,
        };
        let mpath = vdir.join(format!("{vid} {final_label}.json"));
        atomic_write_json(&mpath, &serde_json::to_value(&manifest).unwrap())?;
        self.prune_versions(KEEP_AUTO_VERSIONS)?;

        Ok(KeepVersionOutcome {
            kept: true,
            renamed: false,
            version: Some(version_summary(&manifest)),
        })
    }

    pub fn prune_versions(&self, keep_auto: usize) -> KernelResult<()> {
        let store = self.versions_files_dir()?;
        let manifests = self.read_version_manifests()?;
        let auto: Vec<&PathBuf> = manifests
            .iter()
            .filter(|(_, m)| !m.by_you)
            .map(|(p, _)| p)
            .collect();
        if auto.len() > keep_auto {
            for p in &auto[keep_auto..] {
                let _ = fs::remove_file(p);
            }
        }
        let remaining = self.read_version_manifests()?;
        let live_shas: HashSet<&str> = remaining
            .iter()
            .flat_map(|(_, m)| m.files.values().map(|s| s.as_str()))
            .collect();
        if store.is_dir() {
            if let Ok(rd) = fs::read_dir(&store) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if is_link(&p) {
                        return Err(KernelError::bad_request(
                            "That version contains a linked file or folder.",
                        ));
                    }
                    if p.is_file() {
                        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                            if !live_shas.contains(name) {
                                let _ = fs::remove_file(&p);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn delete_version(&self, vid: &str) -> KernelResult<()> {
        let (path, _) = self.find_version(vid)?;
        fs::remove_file(&path).map_err(|e| KernelError::from_io(&e, Some(&path), None))?;
        self.prune_versions(usize::MAX)?;
        Ok(())
    }

    /// Restore project files to version `vid` (validates every entry BEFORE modifying the workspace).
    pub fn restore_version(&self, vid: &str) -> KernelResult<VersionSummary> {
        let (_, m) = self.find_version(vid)?;
        let store = self.versions_files_dir()?;
        validate_snapshot_map(&self.project_dir, &store, &m.files, false)?;

        let current = collect_scoped_files(&self.project_dir, None, false)?;
        let now_hashes = self.project_hashes()?;
        for (rel, sha) in &m.files {
            if now_hashes.get(rel) != Some(sha) {
                let dst = safe_join_rel(&self.project_dir, rel)?;
                copy_atomic(&store.join(sha), &dst)?;
            }
        }
        let mut emptied: Vec<PathBuf> = Vec::new();
        for (rel, p) in &current {
            if !m.files.contains_key(rel) {
                let _ = fs::remove_file(p);
                let mut cur = p.parent();
                while let Some(d) = cur {
                    if d == self.project_dir || !d.starts_with(&self.project_dir) {
                        break;
                    }
                    emptied.push(d.to_path_buf());
                    cur = d.parent();
                }
            }
        }
        prune_empty_dirs(&self.project_dir, emptied);
        let _ = self.project_hashes();
        Ok(version_summary(&m))
    }

    /// Copy version `vid` into a new project folder `dest` without `.polysprite/`.
    pub fn copy_version_out(&self, vid: &str, dest: &Path) -> KernelResult<()> {
        let (_, m) = self.find_version(vid)?;
        let store = self.versions_files_dir()?;
        validate_snapshot_map(&self.project_dir, &store, &m.files, false)?;
        fs::create_dir_all(dest).map_err(|e| KernelError::from_io(&e, Some(dest), None))?;
        for (rel, sha) in &m.files {
            let dst = safe_join_rel(dest, rel)?;
            copy_atomic(&store.join(sha), &dst)?;
        }
        Ok(())
    }

    pub fn stored_version_file(&self, vid: &str, rel_posix: &str) -> KernelResult<Option<PathBuf>> {
        let (_, m) = self.find_version(vid)?;
        let Some(sha) = m.files.get(rel_posix) else {
            return Ok(None);
        };
        if !is_valid_sha256(sha) {
            return Ok(None);
        }
        let p = self.versions_files_dir()?.join(sha);
        if is_link(&p) {
            return Err(KernelError::bad_request(
                "That version contains a linked file or folder.",
            ));
        }
        Ok(if p.is_file() { Some(p) } else { None })
    }

    fn find_version(&self, vid: &str) -> KernelResult<(PathBuf, VersionManifest)> {
        for (p, m) in self.read_version_manifests()? {
            if m.id == vid {
                return Ok((p, m));
            }
        }
        Err(KernelError::not_found("That version isn't there any more.").with_field("id"))
    }
}

// -------------------------------------------------------------------------------------------------
// Internal helpers

fn version_summary(m: &VersionManifest) -> VersionSummary {
    VersionSummary {
        id: m.id.clone(),
        label: if m.label.is_empty() {
            "Version".to_string()
        } else {
            m.label.clone()
        },
        time: m.time.clone(),
        by_you: m.by_you,
        files: m.files.len(),
    }
}

fn clean_version_label(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&c| (c as u32) >= 0x20 && !matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*'))
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_end_matches(['.', ' ']);
    trimmed.chars().take(60).collect()
}

fn is_valid_version_id(id: &str) -> bool {
    let b = id.as_bytes();
    b.len() == 19
        && b[8] == b'-'
        && b[15] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, &c)| i == 8 || i == 15 || c.is_ascii_digit())
}

fn next_version_id(existing: &[(PathBuf, VersionManifest)]) -> String {
    let taken: HashSet<&str> = existing.iter().map(|(_, m)| m.id.as_str()).collect();
    let mut vid = utc_now_id();
    let mut ms: u32 = vid[16..19].parse().unwrap_or(0);
    while taken.contains(vid.as_str()) {
        ms = (ms + 1) % 1000;
        vid = format!("{}{:03}", &vid[..16], ms);
    }
    vid
}

fn safe_join_rel(root: &Path, rel_posix: &str) -> KernelResult<PathBuf> {
    let parts = safe_rel_posix(rel_posix)?;
    let mut cur = root.to_path_buf();
    for part in parts {
        cur.push(part);
        if is_link(&cur) {
            return Err(KernelError::bad_request(format!(
                "Path '{rel_posix}' passes through a link."
            )));
        }
    }
    Ok(cur)
}

fn copy_atomic(src: &Path, dst: &Path) -> KernelResult<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| KernelError::from_io(&e, Some(parent), None))?;
    }
    let tmp = unique_tmp_path(dst);
    if let Err(e) = fs::copy(src, &tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(KernelError::from_io(&e, Some(dst), None));
    }
    if let Err(e) = retry_rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Index immutable content-addressed blobs already stored in sibling undo snapshots so we can hardlink them.
fn index_existing_undo_blobs(undo_dir: &Path, skip_seq: u64) -> HashMap<String, PathBuf> {
    let mut map = HashMap::new();
    let Ok(rd) = fs::read_dir(undo_dir) else {
        return map;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_dir() || is_link(&p) {
            continue;
        }
        let seq = p
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        if seq == 0 || seq == skip_seq {
            continue;
        }
        let files_dir = p.join("files");
        if let Ok(frd) = fs::read_dir(&files_dir) {
            for f in frd.flatten() {
                let fp = f.path();
                if fp.is_file() && !is_link(&fp) {
                    if let Some(sha) = fp.file_name().and_then(|s| s.to_str()) {
                        if is_valid_sha256(sha) {
                            map.entry(sha.to_string()).or_insert(fp);
                        }
                    }
                }
            }
        }
    }
    map
}

fn initial_document_hash(project_dir: &Path) -> Option<String> {
    let hidden = project_dir.join(HIDDEN_DIR);
    let marker = hidden.join(INITIAL_DOC_HASH);
    if is_link(&hidden) || is_link(&marker) {
        return None;
    }
    fs::read_to_string(marker).ok()
}

pub(crate) fn project_is_initial(project_dir: &Path) -> bool {
    let Some(initial) = initial_document_hash(project_dir) else { return false; };
    sha256_file(&project_dir.join(PROJECT_FILE)).is_ok_and(|hash| hash == initial)
        && collect_scoped_files(project_dir, None, false).is_ok_and(|files| files.len() == 1)
}

fn collect_scoped_files(
    project_dir: &Path,
    scope_paths: Option<&[String]>,
    include_dirs: bool,
) -> KernelResult<BTreeMap<String, PathBuf>> {
    let mut out = BTreeMap::new();
    match scope_paths {
        None => walk_non_dot_files(project_dir, "", include_dirs, &mut out),
        Some(scopes) => {
            for scope in scopes {
                let p = safe_join_rel(project_dir, scope)?;
                if p.is_file() {
                    out.insert(scope.clone(), p);
                } else if p.is_dir() {
                    walk_non_dot_files(&p, scope, include_dirs, &mut out);
                }
            }
        }
    }
    Ok(out)
}

fn walk_non_dot_files(dir: &Path, rel: &str, include_dirs: bool, out: &mut BTreeMap<String, PathBuf>) {
    if include_dirs && !rel.is_empty() {
        out.insert(rel.to_owned(), dir.to_owned());
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<(String, PathBuf)> = rd
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().to_str()?.to_string();
            Some((n, e.path()))
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, p) in entries {
        if name.starts_with('.') || is_link(&p) {
            continue;
        }
        let cur = if rel.is_empty() {
            name
        } else {
            format!("{rel}/{name}")
        };
        if p.is_dir() {
            walk_non_dot_files(&p, &cur, include_dirs, out);
        } else if p.is_file() {
            out.insert(cur, p);
        }
    }
}

/// Snapshot scoped workspace files into `files_dir/<sha256>`.
/// Uses hardlinks ONLY between immutable snapshot blobs (never to mutable workspace files), falling back to copy.
fn snapshot_workspace_files(
    project_dir: &Path,
    scope_paths: Option<&[String]>,
    files_dir: &Path,
    existing_blobs: &HashMap<String, PathBuf>,
) -> KernelResult<BTreeMap<String, String>> {
    let files = collect_scoped_files(project_dir, scope_paths, true)?;
    let mut map = BTreeMap::new();
    for (rel, src) in files {
        if src.is_dir() {
            map.insert(rel, DIRECTORY.to_owned());
            continue;
        }
        let sha = sha256_file(&src)?;
        let dst = files_dir.join(&sha);
        if !dst.is_file() {
            let linked = existing_blobs
                .get(&sha)
                .map(|prev| fs::hard_link(prev, &dst).is_ok())
                .unwrap_or(false);
            if !linked {
                copy_atomic(&src, &dst)?;
            }
        }
        map.insert(rel, sha);
    }
    Ok(map)
}

fn validate_snapshot_map(
    project_dir: &Path,
    files_dir: &Path,
    snapshot: &BTreeMap<String, String>,
    include_dirs: bool,
) -> KernelResult<()> {
    if is_link(files_dir) {
        return Err(KernelError::bad_request(
            "Snapshot store contains a linked folder.",
        ));
    }
    for (rel, sha) in snapshot {
        let _ = safe_join_rel(project_dir, rel)?;
        if include_dirs && sha == DIRECTORY {
            continue;
        }
        if !is_valid_sha256(sha) {
            return Err(KernelError::bad_request(
                "That snapshot is damaged: invalid file digest.",
            ));
        }
        let blob = files_dir.join(sha);
        if is_link(&blob) || !blob.is_file() {
            return Err(KernelError::bad_request(
                "That snapshot is damaged: some of its files are missing.",
            ));
        }
    }
    Ok(())
}

fn apply_snapshot_map(
    project_dir: &Path,
    files_dir: &Path,
    target: &BTreeMap<String, String>,
    current: &BTreeMap<String, PathBuf>,
) -> KernelResult<()> {
    validate_snapshot_map(project_dir, files_dir, target, true)?;
    let mut emptied = Vec::new();
    for (rel, path) in current {
        if target.contains_key(rel) {
            continue;
        }
        if path.is_dir() {
            emptied.push(path.clone());
        } else if path.is_file() {
            fs::remove_file(path).map_err(|e| KernelError::from_io(&e, Some(path), None))?;
        }
    }
    prune_empty_dirs(project_dir, emptied);
    for (rel, sha) in target {
        let dst = safe_join_rel(project_dir, rel)?;
        if sha == DIRECTORY {
            fs::create_dir_all(&dst).map_err(|e| KernelError::from_io(&e, Some(&dst), None))?;
        } else {
            copy_atomic(&files_dir.join(sha), &dst)?;
        }
    }
    Ok(())
}

/// Apply only the changes this transaction made. A later operation that keeps
/// history may have written other files or fields since the snapshot.
fn apply_committed_change(
    project_dir: &Path,
    files_dir: &Path,
    from: &BTreeMap<String, String>,
    to: &BTreeMap<String, String>,
) -> KernelResult<()> {
    validate_snapshot_map(project_dir, files_dir, from, true)?;
    validate_snapshot_map(project_dir, files_dir, to, true)?;
    let mut restore = BTreeMap::new();
    let mut remove = BTreeMap::new();
    let mut merged = None;
    let paths: BTreeSet<_> = from.keys().chain(to.keys()).collect();
    for rel in paths {
        let expected = from.get(rel);
        let target = to.get(rel);
        if expected == target {
            continue;
        }
        let path = safe_join_rel(project_dir, rel)?;
        let current = if path.is_dir() {
            Some(DIRECTORY.to_owned())
        } else {
            path.is_file().then(|| sha256_file(&path)).transpose()?
        };
        if current.as_ref() == expected {
            match target {
                Some(digest) => { restore.insert(rel.clone(), digest.clone()); }
                None => { remove.insert(rel.clone(), path); }
            }
        } else if rel == PROJECT_FILE {
            if let (Some(from), Some(to), Some(_)) = (expected, target, current) {
                let read_json = |source: &Path| -> KernelResult<Value> {
                    let bytes = fs::read(source).map_err(|e| KernelError::from_io(&e, Some(source), None))?;
                    serde_json::from_slice(&bytes)
                        .map_err(|e| KernelError::bad_request(format!("Invalid project snapshot: {e}")))
                };
                let mut value = read_json(&path)?;
                let before = read_json(&files_dir.join(from))?;
                let after = read_json(&files_dir.join(to))?;
                apply_json_delta(&mut value, &before, &after);
                merged = Some((path, value));
            }
        }
    }
    apply_snapshot_map(project_dir, files_dir, &restore, &remove)?;
    if let Some((path, value)) = merged {
        atomic_write_json(&path, &value)?;
    }
    Ok(())
}

fn apply_json_delta(current: &mut Value, from: &Value, to: &Value) {
    if from == to {
        return;
    }
    if current == from {
        *current = to.clone();
        return;
    }
    match (current, from, to) {
        (Value::Object(current), Value::Object(from), Value::Object(to)) => {
            for (name, old) in from {
                if let Some(next) = to.get(name) {
                    if let Some(value) = current.get_mut(name) {
                        apply_json_delta(value, old, next);
                    }
                } else if current.get(name) == Some(old) {
                    current.remove(name);
                }
            }
            for (name, value) in to {
                if !from.contains_key(name) {
                    current.entry(name.clone()).or_insert_with(|| value.clone());
                }
            }
        }
        (Value::Array(current), Value::Array(from), Value::Array(to)) if current.starts_with(from) => {
            current.splice(..from.len(), to.iter().cloned());
        }
        _ => {}
    }
}

fn prune_empty_dirs(root: &Path, mut dirs: Vec<PathBuf>) {
    dirs.sort_by_key(|d| std::cmp::Reverse(d.components().count()));
    dirs.dedup();
    for d in dirs {
        if d != root && d.starts_with(root) && d.is_dir() && !is_link(&d) {
            let _ = fs::remove_dir(&d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::ErrorCode;
    use crate::project::{ProjectDoc, ProjectStore};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_project(tag: &str) -> (PathBuf, ProjectStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "ps_undo_{tag}_{}_{}",
            std::process::id(),
            TOKEN_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        let store = ProjectStore::new(dir.join("projects")).with_max_folder_path(2000);
        let opened = store.create("unit", true, Some("Alpha"), "").unwrap();
        (dir, store, opened.dir)
    }

    #[test]
    fn undo_redo_and_rollback_restore_empty_folders() {
        let (tmp, _, project) = temp_project("folders");
        let mut mgr = UndoManager::new(project.clone());
        let before = project.join("items/first/empty");
        let after = project.join("items/second");
        fs::create_dir_all(&before).unwrap();
        mgr.begin_transaction("Replace", None).unwrap();
        fs::remove_dir_all(before.parent().unwrap()).unwrap();
        fs::create_dir_all(&after).unwrap();
        mgr.commit().unwrap();
        mgr.undo().unwrap();
        assert!(before.is_dir() && !after.exists());
        mgr.redo().unwrap();
        assert!(!before.parent().unwrap().exists() && after.is_dir());
        mgr.begin_transaction("Fill", None).unwrap();
        fs::write(after.join("file"), b"x").unwrap();
        mgr.rollback().unwrap();
        assert!(after.read_dir().unwrap().next().is_none());
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn transaction_commit_undo_redo_and_rollback_survive_project_rename() {
        let (tmp, store, proj_dir) = temp_project("tx_rename");
        let f1 = proj_dir.join("data/editor/scene.json");
        fs::create_dir_all(f1.parent().unwrap()).unwrap();
        fs::write(&f1, b"{\"v\":1}").unwrap();

        let mut mgr = UndoManager::new(proj_dir.clone());
        let seq = mgr.begin_transaction("Update scene", None).unwrap();
        // Overlapping transaction refused.
        assert_eq!(
            mgr.begin_transaction("Second", None).unwrap_err().code,
            ErrorCode::Busy
        );

        // Mutate existing file in place AND create a new file.
        fs::write(&f1, b"{\"v\":2}").unwrap();
        fs::write(proj_dir.join("data/editor/extra.txt"), b"added").unwrap();
        let committed = mgr.commit().unwrap();
        assert_eq!(committed.seq, seq);
        assert!(mgr.history_status().can_undo);

        // Verify manifest contains NO absolute paths.
        let manifest_txt = fs::read_to_string(
            proj_dir
                .join(HIDDEN_DIR)
                .join(UNDO_SUBDIR)
                .join(seq.to_string())
                .join(MANIFEST_FILE),
        )
        .unwrap();
        assert!(!manifest_txt.contains(&tmp.to_string_lossy().to_string()));
        assert!(manifest_txt.contains("data/editor/scene.json"));

        // Rename project folder on disk!
        let renamed = store.rename("Alpha", "Beta Renamed").unwrap();
        let new_dir = store.project_folder(&renamed.new_path).unwrap();

        // Fresh UndoManager at the renamed path must undo and redo cleanly!
        let mut mgr2 = UndoManager::new(new_dir.clone());
        mgr2.undo().unwrap();
        assert_eq!(
            fs::read(new_dir.join("data/editor/scene.json")).unwrap(),
            b"{\"v\":1}"
        );
        assert!(!new_dir.join("data/editor/extra.txt").exists());
        assert!(mgr2.history_status().can_redo);

        mgr2.redo().unwrap();
        assert_eq!(
            fs::read(new_dir.join("data/editor/scene.json")).unwrap(),
            b"{\"v\":2}"
        );
        assert_eq!(
            fs::read(new_dir.join("data/editor/extra.txt")).unwrap(),
            b"added"
        );

        // Failed transaction rollback restores pre-tx state without dropping earlier undo!
        mgr2.begin_transaction("Failed edit", None).unwrap();
        fs::write(new_dir.join("data/editor/scene.json"), b"{\"v\":999}").unwrap();
        fs::write(new_dir.join("data/editor/temp.txt"), b"bad").unwrap();
        mgr2.rollback().unwrap();
        assert_eq!(
            fs::read(new_dir.join("data/editor/scene.json")).unwrap(),
            b"{\"v\":2}"
        );
        assert!(!new_dir.join("data/editor/temp.txt").exists());
        assert!(mgr2.history_status().can_undo);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn version_keeps_same_size_edit_at_cache_time() {
        let (tmp, _store, dir) = temp_project("cache_time");
        let path = dir.join("data/a.bin");
        let mgr = UndoManager::new(dir);
        fs::create_dir_all(mgr.versions_dir().unwrap()).unwrap();
        fs::write(&path, b"old").unwrap();
        assert!(mgr.keep_version("", false).unwrap().kept);
        let time = fs::metadata(&path).unwrap().modified().unwrap();

        fs::write(&path, b"new").unwrap();
        for file in [path, mgr.versions_dir().unwrap().join(HASHES_FILE)] {
            fs::File::options().write(true).open(file).unwrap().set_modified(time).unwrap();
        }
        assert!(mgr.keep_version("", false).unwrap().kept);
        let _ = fs::remove_dir_all(tmp);
    }

    #[test]
    fn versions_deduplicate_prune_validate_and_restore() {
        let (tmp, _store, proj_dir) = temp_project("versions");
        fs::write(proj_dir.join("data/a.bin"), b"same").unwrap();
        fs::write(proj_dir.join("data/b.bin"), b"same").unwrap();
        fs::write(proj_dir.join("data/c.bin"), b"other").unwrap();
        fs::create_dir_all(proj_dir.join("data/empty_untouched")).unwrap();

        let mgr = UndoManager::new(proj_dir.clone());
        let first = mgr.keep_version("Start", false).unwrap();
        assert!(first.kept);
        let first_id = first.version.unwrap().id;

        // Unchanged project keeps nothing; custom user label renames newest & marks by_you.
        let unchanged = mgr.keep_version("", true).unwrap();
        assert!(!unchanged.kept && !unchanged.renamed);
        let renamed = mgr.keep_version("Milestone 1", true).unwrap();
        assert!(!renamed.kept && renamed.renamed);
        let rows = mgr.list_versions().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].label, "Milestone 1");
        assert!(rows[0].by_you);

        // Store deduplicated "same" once: project.json + "same" + "other" = 3 blobs.
        let store_dir = proj_dir.join(HIDDEN_DIR).join(VERSIONS_SUBDIR).join("files");
        assert_eq!(fs::read_dir(&store_dir).unwrap().count(), 3);

        // Mutate, add extra dir, delete b.bin, then restore!
        fs::write(proj_dir.join("data/a.bin"), b"edited").unwrap();
        fs::remove_file(proj_dir.join("data/b.bin")).unwrap();
        fs::create_dir_all(proj_dir.join("data/temp_sub")).unwrap();
        fs::write(proj_dir.join("data/temp_sub/extra.bin"), b"extra").unwrap();
        fs::write(proj_dir.join(".scratch.tmp"), b"dotfile").unwrap();

        mgr.restore_version(&first_id).unwrap();
        assert_eq!(fs::read(proj_dir.join("data/a.bin")).unwrap(), b"same");
        assert_eq!(fs::read(proj_dir.join("data/b.bin")).unwrap(), b"same");
        assert!(!proj_dir.join("data/temp_sub").exists());
        assert!(proj_dir.join("data/empty_untouched").is_dir());
        assert!(proj_dir.join(".scratch.tmp").is_file());

        // Damaged version manifest fails before touching the project.
        let mpath = fs::read_dir(proj_dir.join(HIDDEN_DIR).join(VERSIONS_SUBDIR))
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .map(|n| n.starts_with(&first_id))
                    .unwrap_or(false)
            })
            .unwrap();
        let mut bad_m: VersionManifest =
            serde_json::from_str(&fs::read_to_string(&mpath).unwrap()).unwrap();
        let sha = bad_m.files["data/a.bin"].clone();
        bad_m.files.insert("../outside.bin".into(), sha);
        fs::write(&mpath, serde_json::to_string(&bad_m).unwrap()).unwrap();
        fs::write(proj_dir.join("data/a.bin"), b"keep-me").unwrap();
        assert!(mgr.restore_version(&first_id).is_err());
        assert_eq!(fs::read(proj_dir.join("data/a.bin")).unwrap(), b"keep-me");
        assert!(!proj_dir.parent().unwrap().join("outside.bin").exists());

        // Project without project.json keeps nothing.
        let empty_proj = tmp.join("unwritten");
        fs::create_dir_all(&empty_proj).unwrap();
        let empty_mgr = UndoManager::new(empty_proj);
        assert_eq!(
            empty_mgr.keep_version("X", false).unwrap(),
            KeepVersionOutcome {
                kept: false,
                renamed: false,
                version: None
            }
        );

        // Prune keeps all `by_you` + newest 20 auto versions.
        let prune_dir = tmp.join("prune_proj");
        fs::create_dir_all(prune_dir.join("data")).unwrap();
        let mut doc = ProjectDoc::new("unit", "Prune", false, false);
        crate::project::write_doc(&prune_dir, &mut doc).unwrap();
        fs::write(prune_dir.join("data/f.bin"), b"0").unwrap();
        let pmgr = UndoManager::new(prune_dir.clone());
        pmgr.keep_version("Mine", true).unwrap();
        for i in 1..=24 {
            fs::write(prune_dir.join("data/f.bin"), format!("{i}").as_bytes()).unwrap();
            pmgr.keep_version(&format!("Auto {i}"), false).unwrap();
        }
        let rows = pmgr.list_versions().unwrap();
        assert_eq!(rows.len(), KEEP_AUTO_VERSIONS + 1);
        assert_eq!(rows.last().unwrap().label, "Mine");
        assert_eq!(rows.first().unwrap().label, "Auto 24");

        // Hash cache invalid digest recomputation + copy_version_out + stored_version_file.
        let hashes_file = prune_dir.join(HIDDEN_DIR).join(VERSIONS_SUBDIR).join(HASHES_FILE);
        let mut cached: HashMap<String, (u64, u128, String)> =
            serde_json::from_str(&fs::read_to_string(&hashes_file).unwrap()).unwrap();
        let expected_sha = cached["data/f.bin"].2.clone();
        cached.get_mut("data/f.bin").unwrap().2 = "incomplete".into();
        fs::write(&hashes_file, serde_json::to_string(&cached).unwrap()).unwrap();
        assert_eq!(pmgr.project_hashes().unwrap()["data/f.bin"], expected_sha);

        let newest_id = rows[0].id.clone();
        let stored_blob = pmgr.stored_version_file(&newest_id, "data/f.bin").unwrap().unwrap();
        assert_eq!(fs::read(stored_blob).unwrap(), b"24");

        let copy_dest = tmp.join("copied_out");
        pmgr.copy_version_out(&newest_id, &copy_dest).unwrap();
        assert_eq!(fs::read(copy_dest.join("data/f.bin")).unwrap(), b"24");
        assert!(!copy_dest.join(HIDDEN_DIR).exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rollback_that_cannot_restore_keeps_its_snapshot_and_says_so() {
        let (tmp, _store, proj_dir) = temp_project("rollback_fail");
        let f = proj_dir.join("data/editor/scene.json");
        fs::create_dir_all(f.parent().unwrap()).unwrap();
        fs::write(&f, b"before").unwrap();
        let mut mgr = UndoManager::new(proj_dir.clone());
        let seq = mgr.begin_transaction("Edit", None).unwrap();
        fs::write(&f, b"after").unwrap();
        // Damage the snapshot store so restoring can't work.
        let files_dir = proj_dir
            .join(HIDDEN_DIR)
            .join(UNDO_SUBDIR)
            .join(seq.to_string())
            .join("files");
        for e in fs::read_dir(&files_dir).unwrap().flatten() {
            fs::remove_file(e.path()).unwrap();
        }
        fs::write(files_dir.join("keep.txt"), b"x").unwrap();
        let err = mgr.rollback().unwrap_err();
        assert!(err.message.contains(&format!(".polysprite/undo/{seq}")), "{}", err.message);
        assert!(files_dir.join("keep.txt").is_file(), "the snapshot was deleted");
        assert!(!mgr.is_transaction_open());

        // discard closes a transaction without touching files.
        mgr.begin_transaction("Nothing", None).unwrap();
        fs::write(&f, b"kept").unwrap();
        mgr.discard().unwrap();
        assert_eq!(fs::read(&f).unwrap(), b"kept");
        assert!(!mgr.is_transaction_open() && !mgr.history_status().can_undo);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn scoped_transaction_only_affects_declared_paths_and_clear_history_wipes_stack() {
        let (tmp, _store, proj_dir) = temp_project("scoped_tx");
        let a = proj_dir.join("variants/default/kit/a.bin");
        let b = proj_dir.join("variants/alt/kit/b.bin");
        fs::create_dir_all(a.parent().unwrap()).unwrap();
        fs::create_dir_all(b.parent().unwrap()).unwrap();
        fs::write(&a, b"a1").unwrap();
        fs::write(&b, b"b1").unwrap();

        let mut mgr = UndoManager::new(proj_dir.clone());
        let scope = vec!["variants/default".to_string()];
        mgr.begin_transaction("Edit default only", Some(&scope)).unwrap();
        fs::write(&a, b"a2").unwrap();
        fs::write(&b, b"b2").unwrap();
        mgr.commit().unwrap();

        mgr.undo().unwrap();
        assert_eq!(fs::read(&a).unwrap(), b"a1");
        // Out-of-scope file untouched by undo!
        assert_eq!(fs::read(&b).unwrap(), b"b2");

        mgr.clear_history().unwrap();
        let st = mgr.history_status();
        assert!(!st.can_undo && !st.can_redo);

        let _ = fs::remove_dir_all(&tmp);
    }
}
