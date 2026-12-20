//! Lightweight dev-mode polling watcher for plugin hot reload (`POLYSPRITE_DEV=1`). Scanning and
//! reloading run on the blocking pool, never on the async runtime's worker threads.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use crate::plugins::loader::PluginManager;
use crate::project::is_link;

type FileStamp = (u64, u128);

/// Spawn a lightweight 500 ms polling task watching plugin files for mtime/size changes.
///
/// Stops cleanly when `stop_flag` is set to `true`.
pub fn spawn_dev_watcher(
    plugins: Arc<PluginManager>,
    stop_flag: Arc<AtomicBool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let dirs = plugins.plugin_dirs().to_vec();
        let mut prev = snapshot(&dirs).await;
        let mut ticker = tokio::time::interval(Duration::from_millis(500));
        ticker.tick().await;
        while !stop_flag.load(Ordering::SeqCst) {
            ticker.tick().await;
            if stop_flag.load(Ordering::SeqCst) {
                break;
            }
            let next = snapshot(&dirs).await;
            if next != prev {
                prev = next;
                let _ = plugins.reload().await;
            }
        }
    })
}

/// `snapshot_dirs` off the async runtime's worker threads (it walks every plugin folder).
async fn snapshot(dirs: &[PathBuf]) -> BTreeMap<PathBuf, FileStamp> {
    let dirs = dirs.to_vec();
    tokio::task::spawn_blocking(move || snapshot_dirs(&dirs))
        .await
        .unwrap_or_default()
}

fn snapshot_dirs(dirs: &[PathBuf]) -> BTreeMap<PathBuf, FileStamp> {
    let mut out = BTreeMap::new();
    for root in dirs {
        scan_dir(root, &mut out);
    }
    out
}

fn scan_dir(dir: &Path, out: &mut BTreeMap<PathBuf, FileStamp>) {
    if !dir.is_dir() || is_link(dir) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if is_link(&p) {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            scan_dir(&p, out);
        } else if p.is_file() {
            if let Ok(meta) = fs::metadata(&p) {
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                out.insert(p, (meta.len(), mtime));
            }
        }
    }
}
