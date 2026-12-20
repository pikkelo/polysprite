//! Persistent settings, path resolution, and atomic JSON I/O.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{Map, Value};

pub use polysprite_kernels::fsio::{atomic_write_bytes, atomic_write_json, retry_rename, unique_tmp_path};

#[derive(Clone, Debug)]
pub struct AppPaths {
    pub root_dir: PathBuf,
    pub data_dir: PathBuf,
    pub tmp_dir: PathBuf,
    pub workspaces_dir: PathBuf,
    pub projects_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub exports_dir: PathBuf,
    pub ui_dir: PathBuf,
    pub settings_path: PathBuf,
}

impl AppPaths {
    pub fn discover(root_dir: PathBuf) -> Self {
        let data_dir = env_path("POLYSPRITE_DATA_DIR").unwrap_or_else(|| root_dir.join("data"));
        let tmp_dir = data_dir.join("tmp");
        let workspaces_dir = data_dir.join("workspace");
        let projects_dir =
            env_path("POLYSPRITE_PROJECTS_DIR").unwrap_or_else(|| root_dir.join("projects"));
        let logs_dir = env_path("POLYSPRITE_LOGS_DIR").unwrap_or_else(|| root_dir.join("logs"));
        let exports_dir =
            env_path("POLYSPRITE_EXPORTS_DIR").unwrap_or_else(|| root_dir.join("exports"));
        let ui_dir = root_dir.join("app").join("ui");
        let settings_path = env_path("POLYSPRITE_SETTINGS_PATH")
            .unwrap_or_else(|| root_dir.join("settings.json"));
        Self {
            root_dir,
            data_dir,
            tmp_dir,
            workspaces_dir,
            projects_dir,
            logs_dir,
            exports_dir,
            ui_dir,
            settings_path,
        }
    }

    pub fn ensure_local_dirs(&self) {
        let _ = fs::create_dir_all(&self.tmp_dir);
        let _ = fs::create_dir_all(&self.workspaces_dir);
        let _ = fs::create_dir_all(&self.projects_dir);
        let _ = fs::create_dir_all(&self.logs_dir);
    }

    pub fn dev_mode(&self) -> bool {
        if let Ok(v) = std::env::var("POLYSPRITE_DEV") {
            let low = v.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "1" | "true" | "yes" | "on") {
                return true;
            }
            if matches!(low.as_str(), "0" | "false" | "no" | "off") {
                return false;
            }
        }
        self.root_dir.join("dev.local").is_file()
    }

    pub fn abs_from_app(&self, raw: &str) -> PathBuf {
        let trimmed = raw.trim().trim_matches('"').trim_matches('\'');
        let p = PathBuf::from(trimmed);
        if p.is_absolute() {
            p
        } else {
            self.root_dir.join(p)
        }
    }

    /// A folder named "models", or one that already holds the model folders, is the models folder;
    /// anywhere else they go in a "models" folder inside it.
    pub fn resolve_models_dir(&self, raw: &str) -> PathBuf {
        let picked: PathBuf = if raw.trim().is_empty() { self.data_dir.clone() } else { self.abs_from_app(raw) }
            .components()
            .collect();
        let named = picked.file_name().is_some_and(|name| name.eq_ignore_ascii_case("models"));
        if named || picked.join("anima").is_dir() {
            picked
        } else {
            picked.join("models")
        }
    }
}

pub fn fwd_path(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// Detect Steam Deck (LCD "Jupiter" / OLED "Galileo") or explicit `POLYSPRITE_STEAM_DECK=1`.
pub fn is_steam_deck() -> bool {
    if let Ok(v) = std::env::var("POLYSPRITE_STEAM_DECK") {
        let t = v.trim().to_ascii_lowercase();
        if matches!(t.as_str(), "1" | "true" | "yes") {
            return true;
        }
        if matches!(t.as_str(), "0" | "false" | "no") {
            return false;
        }
    }
    #[cfg(target_os = "linux")]
    {
        for p in [
            "/sys/devices/virtual/dmi/id/product_name",
            "/sys/devices/virtual/dmi/id/board_name",
        ] {
            if let Ok(txt) = fs::read_to_string(p) {
                let low = txt.to_ascii_lowercase();
                if low.contains("jupiter") || low.contains("galileo") || low.contains("steam deck") {
                    return true;
                }
            }
        }
    }
    false
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}


pub struct SettingsStore {
    pub paths: AppPaths,
    lock: Mutex<()>,
}

impl SettingsStore {
    pub fn new(paths: AppPaths) -> Self {
        paths.ensure_local_dirs();
        Self {
            paths,
            lock: Mutex::new(()),
        }
    }

    pub fn read_raw(&self) -> Map<String, Value> {
        let _g = self.lock.lock().unwrap();
        match fs::read_to_string(&self.paths.settings_path) {
            Ok(txt) => serde_json::from_str::<Value>(&txt)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default(),
            Err(_) => Map::new(),
        }
    }

    pub fn get(&self, key: &str) -> Option<Value> {
        self.read_raw().get(key).cloned()
    }

    pub fn save_key(&self, key: &str, val: Value) -> Result<(), String> {
        let _g = self.lock.lock().unwrap();
        let mut obj = match fs::read_to_string(&self.paths.settings_path) {
            Ok(txt) => serde_json::from_str::<Value>(&txt)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default(),
            Err(_) => Map::new(),
        };
        obj.insert(key.to_string(), val);
        atomic_write_json(&self.paths.settings_path, &Value::Object(obj))
    }

    pub fn models_dir(&self) -> PathBuf {
        let raw = std::env::var("POLYSPRITE_MODELS_ROOT")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| self.get("models_root").and_then(|v| v.as_str().map(str::to_string)))
            .unwrap_or_default();
        self.paths.resolve_models_dir(&raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atomic_test_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ps_atomic_{}_{}", tag, std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn leftover_tmp_files(dir: &Path) -> Vec<String> {
        fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".tmp"))
            .collect()
    }

    #[test]
    fn atomic_write_replaces_and_leaves_no_temp_file() {
        let dir = atomic_test_dir("replace");
        let p = dir.join("meta.json");
        atomic_write_bytes(&p, b"one").unwrap();
        atomic_write_bytes(&p, b"two, longer").unwrap();
        assert_eq!(fs::read(&p).unwrap(), b"two, longer");
        assert!(leftover_tmp_files(&dir).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    /// The old file must survive a write that can't finish: a target held open without
    /// delete sharing can't be replaced, and the write reports an error instead of deleting it.
    #[cfg(windows)]
    #[test]
    fn atomic_write_keeps_the_old_file_when_the_target_is_locked() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = atomic_test_dir("locked");
        let p = dir.join("settings.json");
        atomic_write_bytes(&p, b"old content").unwrap();
        let lock = fs::OpenOptions::new().read(true).share_mode(0).open(&p).unwrap();
        let res = atomic_write_bytes(&p, b"new content");
        drop(lock);
        assert!(res.is_err(), "a locked target can't be replaced");
        assert_eq!(fs::read(&p).unwrap(), b"old content", "the old file is kept");
        assert!(leftover_tmp_files(&dir).is_empty(), "the temp file is removed");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_from_many_threads_always_leaves_valid_json() {
        let dir = atomic_test_dir("threads");
        let p = dir.join("index.json");
        let handles: Vec<_> = (0..4)
            .map(|t| {
                let p = p.clone();
                std::thread::spawn(move || {
                    for i in 0..25 {
                        let v = serde_json::json!({"thread": t, "i": i, "pad": "x".repeat(4096)});
                        // A busy target may refuse a write; it must never leave a broken file.
                        let _ = atomic_write_json(&p, &v);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let v: Value = serde_json::from_slice(&fs::read(&p).unwrap()).expect("valid JSON");
        assert!(v.get("thread").is_some());
        assert!(leftover_tmp_files(&dir).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
