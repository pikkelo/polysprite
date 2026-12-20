//! Pure-Rust Plugin Host built over `polysprite-plugin-engine` (QuickJS-NG + Wasmtime).

pub mod host;
pub mod kernels_bridge;
mod lint;
pub mod loader;
pub mod logs;
pub mod manifest;
pub mod watcher;

pub use host::{
    ActionDispatchFn, CallScope, HookDispatchFn, HostServices, PluginHostImpl, MAX_CALL_DEPTH,
};
pub use logs::PluginLogs;
pub use loader::{PluginInfo, PluginManager, PluginProblem, PluginSource};
pub use manifest::{load_manifest, scan_plugin_files, PluginManifest, ALLOWED_PERMISSIONS};
pub use watcher::spawn_dev_watcher;
