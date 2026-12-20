//! `<data_dir>/studio.port`: where a running studio listens, for `polysprite.exe --mcp` and other
//! local clients that weren't told a URL.
//!
//! The studio writes it atomically after binding (`{port, pid, started}`), so a studio restarted by
//! the shell rewrites it, and removes it on a clean exit. A studio that was killed leaves it behind:
//! readers check `/api/health` before trusting it, and the shell removes it when it stops a studio.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::settings::{atomic_write_json, AppPaths};

pub const FILE_NAME: &str = "studio.port";

#[derive(Clone, Debug, PartialEq)]
pub struct PortInfo {
    pub port: u16,
    pub pid: u32,
    pub started: f64,
}

pub fn path(data_dir: &Path) -> PathBuf {
    data_dir.join(FILE_NAME)
}

/// The data folder a studio started from `root` uses (`POLYSPRITE_DATA_DIR` or `<root>/data`).
pub fn data_dir_for_root(root: &Path) -> PathBuf {
    AppPaths::discover(root.to_path_buf()).data_dir
}

fn now_unix() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Write this process's port file (atomically: readers never see half a file).
pub fn write(data_dir: &Path, port: u16) -> Result<PortInfo, String> {
    let info = PortInfo { port, pid: std::process::id(), started: (now_unix() * 1000.0).round() / 1000.0 };
    atomic_write_json(&path(data_dir), &json!({"port": info.port, "pid": info.pid, "started": info.started}))?;
    Ok(info)
}

pub fn read(data_dir: &Path) -> Option<PortInfo> {
    let text = std::fs::read_to_string(path(data_dir)).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    let port = v.get("port")?.as_u64().filter(|&p| p > 0 && p <= u16::MAX as u64)? as u16;
    let pid = v.get("pid").and_then(|p| p.as_u64()).unwrap_or(0) as u32;
    let started = v.get("started").and_then(|s| s.as_f64()).unwrap_or(0.0);
    Some(PortInfo { port, pid, started })
}

/// Remove the port file if it was written by `pid` (a newer studio's file is left alone).
pub fn remove_if_pid(data_dir: &Path, pid: u32) -> bool {
    match read(data_dir) {
        Some(info) if info.pid == pid => std::fs::remove_file(path(data_dir)).is_ok(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ps_portfile_{}_{}_{}", tag, std::process::id(),
            super::super::util::rand_hex(3)));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn write_read_and_remove_only_our_own() {
        let d = tmp("rw");
        assert!(read(&d).is_none());
        let info = write(&d, 18765).unwrap();
        assert_eq!(info.pid, std::process::id());
        assert_eq!(read(&d), Some(info.clone()));
        // a restart on the same port rewrites it in place
        let again = write(&d, 18765).unwrap();
        assert_eq!(read(&d).unwrap().port, 18765);
        assert!(again.started >= info.started);
        // another studio's file stays
        assert!(!remove_if_pid(&d, info.pid.wrapping_add(1)));
        assert!(path(&d).is_file());
        assert!(remove_if_pid(&d, info.pid));
        assert!(!path(&d).exists());
        assert!(!remove_if_pid(&d, info.pid));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_broken_file_reads_as_none() {
        let d = tmp("bad");
        std::fs::write(path(&d), b"{\"port\": 0}").unwrap();
        assert!(read(&d).is_none());
        std::fs::write(path(&d), b"not json").unwrap();
        assert!(read(&d).is_none());
        std::fs::write(path(&d), b"{\"port\": 7865}").unwrap();
        assert_eq!(read(&d).map(|i| i.port), Some(7865));
        let _ = std::fs::remove_dir_all(&d);
    }
}
