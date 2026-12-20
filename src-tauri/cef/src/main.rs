#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! The SteamOS / Linux app: the desktop app with a bundled Chromium as its web view. Only the Tauri
//! runtime differs; keep everything else in `../../src` (`shell/`, `window.rs`).

#[cfg(target_os = "linux")]
mod focus;
#[path = "../../src/window.rs"]
mod window;

#[tauri_runtime_cef::cef_entry_point]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(code) = polysprite::shell::run_cli(&args) {
        std::process::exit(code);
    }
    let builder = tauri::Builder::<tauri_runtime_cef::CefRuntime<_>>::new();
    #[cfg(target_os = "linux")]
    let builder = builder.plugin(
        tauri::plugin::Builder::<_>::new("focus")
            .on_webview_ready(focus::install)
            .build(),
    );
    window::run(
        // As `additionalBrowserArgs` in tauri.conf.json for WebView2: plugin pages can't reach the
        // network through WebRTC, which Content-Security-Policy doesn't cover. No UDP is gathered at
        // all (Chromium dropped the older `force-` spelling of this switch without a warning), and TCP
        // goes to a proxy that isn't there. Chromium never proxies loopback, all the window needs.
        builder.runtime(
            tauri_runtime_cef::Cef::default()
                .command_line_arg("webrtc-ip-handling-policy", Some("disable_non_proxied_udp"))
                .command_line_arg("proxy-server", Some("http://127.0.0.1:9"))
                // `--password-store=basic`: Chromium otherwise asks the secret portal, Secret Service
                // or KWallet for its cookie key on every launch, which pops a wallet prompt on KDE.
                // Only cookies and saved passwords use that key, and the app keeps neither (its
                // settings are in localStorage, which is never encrypted).
                .secret_storage(tauri_runtime_cef::SecretStorage::Mock),
        ),
        tauri::generate_context!("../tauri.conf.json"),
    );
}
