//! Crash-safe file writes: unique sibling temp file, fsync, rename over the target (with busy
//! retries on Windows). Moved here from `settings.rs` so kernels can save files; the app re-exports
//! these from `studio::settings`.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use serde_json::Value;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Retry delays (ms) for Windows file-busy rename/remove (antivirus, open GLB handles).
pub const RETRY_MS: &[u64] = &[50, 100, 200, 300, 500, 500, 750, 1000];

/// Retry `fs::rename` across transient Windows file-busy errors (AV scan, open viewer handle).
pub fn retry_rename(src: &Path, dst: &Path) -> Result<(), String> {
    let mut last_err = None;
    for (idx, &delay) in RETRY_MS.iter().enumerate() {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(format!("rename {} -> {}: {}", src.display(), dst.display(), e));
            }
            Err(e) => {
                last_err = Some(e);
                if idx + 1 < RETRY_MS.len() {
                    thread::sleep(Duration::from_millis(delay));
                }
            }
        }
    }
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        Err(e) => Err(format!(
            "rename {} -> {}: {}",
            src.display(),
            dst.display(),
            last_err.unwrap_or(e)
        )),
    }
}

/// Unique sibling temp file path in the same directory as `path`.
pub fn unique_tmp_path(path: &Path) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("tmp");
    let tmp_name = format!(".{}.{}.{}.tmp", name, pid, seq);
    match path.parent() {
        Some(parent) => parent.join(tmp_name),
        None => PathBuf::from(tmp_name),
    }
}

/// Atomic byte write, used for every file the user could lose: write a unique sibling temp
/// file, flush it to disk, then rename it over the target (with busy retries).
///
/// The old file is never deleted first. `fs::rename` replaces an existing file on Windows too
/// (`MoveFileExW` with `MOVEFILE_REPLACE_EXISTING`), so if the target stays locked the rename
/// fails, the temp file is removed and the old content is still there.
pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {}", e))?;
        }
    }
    let tmp = unique_tmp_path(path);
    let written = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()
    })();
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write {}: {}", tmp.display(), e));
    }
    let res = retry_rename(&tmp, path);
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

/// Atomic JSON write: write to unique sibling `.tmp`, flush + `sync_all`, rename over target.
pub fn atomic_write_json(path: &Path, val: &Value) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(val).map_err(|e| format!("json encode: {}", e))?;
    atomic_write_bytes(path, &bytes)
}

