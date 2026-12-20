//! The app window. The desktop shell (`main.rs`) and the SteamOS / Linux shell (`cef/src/main.rs`)
//! both compile this file, each against its own Tauri, with the same `tauri.conf.json`: the startup
//! page, its commands and the window can't differ between them.

use polysprite::shell::{Engine, EngineStatus};
use tauri::Manager;

#[path = "shell/capture.rs"]
mod capture;
use capture::{CaptureRuntime, CaptureState};

#[tauri::command]
fn engine_status(state: tauri::State<'_, Engine>) -> EngineStatus {
    state.status()
}

#[tauri::command]
fn retry_engine(state: tauri::State<'_, Engine>) -> EngineStatus {
    state.restart()
}

/// Starts the engine, opens the window and returns when the app has closed.
pub fn run<R: CaptureRuntime>(builder: tauri::Builder<R>, context: tauri::Context<R>) {
    let engine = Engine::start();
    let on_exit = engine.clone();
    let navigation_engine = engine.clone();
    let permitted_ports = std::sync::Mutex::new(std::collections::HashSet::new());
    let app = builder
        .plugin(tauri::plugin::Builder::<R>::new("studio-navigation")
            .on_navigation(move |webview, url| {
                let boot = matches!((url.scheme(), url.host_str()),
                    ("tauri", Some("localhost")) | ("http" | "https", Some("tauri.localhost")))
                    && url.path() == "/boot.html";
                if boot {
                    return true;
                }
                let Some(port) = url.port() else { return false };
                if url.scheme() != "http" || url.host_str() != Some("127.0.0.1")
                    || !navigation_engine.owns_port(port) {
                    return false;
                }
                let mut ports = permitted_ports.lock().unwrap_or_else(|e| e.into_inner());
                if !ports.contains(&port) {
                    let capability = tauri::ipc::CapabilityBuilder::new(format!("studio-{port}"))
                        .local(false).window("main")
                        .remote(format!("http://127.0.0.1:{port}/*"))
                        .permission("core:default").permission("core:window:allow-destroy");
                    if webview.add_capability(capability).is_err() {
                        return false;
                    }
                    let capture = tauri::ipc::CapabilityBuilder::new(format!("studio-capture-{port}"))
                        .local(false).window("main")
                        .remote(format!("http://127.0.0.1:{port}/"))
                        .permission("allow-capture-window");
                    if webview.add_capability(capture).is_err() {
                        return false;
                    }
                    ports.insert(port);
                }
                true
            }).build())
        .manage(engine)
        .manage(CaptureState::default())
        .invoke_handler(tauri::generate_handler![engine_status, retry_engine, capture::capture_app_window])
        .setup(|app| {
            // A Steam Deck's 1280x800 screen is smaller than the window's default size.
            if polysprite::studio::settings::is_steam_deck() {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.maximize();
                }
            }
            Ok(())
        })
        .build(context)
        .expect("error while building the Polysprite window");
    app.run(move |_app, event| {
        if let tauri::RunEvent::Exit = event {
            on_exit.stop();
        }
    });
}
