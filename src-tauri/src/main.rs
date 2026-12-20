#![recursion_limit = "256"]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! The desktop app. The startup and process code is in `shell/`, the window in `window.rs`; the
//! SteamOS / Linux shell in `cef/` shares both.

use polysprite::shell;

#[cfg(feature = "gui")]
mod window;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(code) = shell::run_cli(&args) {
        std::process::exit(code);
    }

    #[cfg(feature = "gui")]
    window::run(tauri::Builder::default(), tauri::generate_context!());

    #[cfg(not(feature = "gui"))]
    std::process::exit(shell::run_headless());
}
