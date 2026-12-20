//! Capture the app's Chromium surface using the same DevTools command on both shells.

use std::sync::{mpsc, Mutex};
#[cfg(all(target_os = "linux", polysprite_cef))]
use std::sync::Arc;
use std::time::Duration;

use polysprite::shell::Engine;
use tauri::WebviewWindow;

#[cfg(all(target_os = "linux", polysprite_cef))]
const METHOD: &str = "Page.captureScreenshot";
const UNAVAILABLE: &str = "Couldn't capture the app window.";
type Reply = Result<String, String>;
type Sender = mpsc::SyncSender<Reply>;

#[derive(Default)]
pub(crate) struct CaptureState {
    in_progress: Mutex<bool>,
    #[cfg(all(target_os = "linux", polysprite_cef))]
    cef: Arc<Mutex<CefCapture>>,
}

#[cfg(all(target_os = "linux", polysprite_cef))]
#[derive(Default)]
struct CefCapture {
    observing: bool,
    pending: Option<(i32, Sender)>,
}

pub(crate) trait CaptureRuntime: tauri::Runtime {
    fn begin_capture(window: &WebviewWindow<Self>, state: &CaptureState, tx: Sender) -> Result<(), String>;
}

#[tauri::command]
pub(super) async fn capture_app_window<R: CaptureRuntime>(
    window: WebviewWindow<R>, engine: tauri::State<'_, Engine>, state: tauri::State<'_, CaptureState>,
) -> Reply {
    let url = window.url().map_err(|_| UNAVAILABLE)?;
    if window.label() != "main" || url.scheme() != "http" || url.host_str() != Some("127.0.0.1") || url.path() != "/"
        || !url.port().is_some_and(|port| engine.owns_port(port))
    {
        return Err(UNAVAILABLE.into());
    }
    {
        let mut busy = state.in_progress.lock().map_err(|_| UNAVAILABLE)?;
        if *busy { return Err("A screenshot is already being captured.".into()); }
        *busy = true;
    }
    struct Finish<'a>(&'a CaptureState);
    impl Drop for Finish<'_> {
        fn drop(&mut self) {
            #[cfg(all(target_os = "linux", polysprite_cef))]
            if let Ok(mut cef) = self.0.cef.lock() { cef.pending = None; }
            if let Ok(mut busy) = self.0.in_progress.lock() { *busy = false; }
        }
    }
    let _finish = Finish(&state);
    let (tx, rx) = mpsc::sync_channel(1);
    R::begin_capture(&window, &state, tx)?;
    tauri::async_runtime::spawn_blocking(move || {
        rx.recv_timeout(Duration::from_secs(10)).map_err(|_| UNAVAILABLE.to_string())?
    }).await.map_err(|_| UNAVAILABLE.to_string())?
}

#[cfg(any(all(windows, not(polysprite_cef)), all(target_os = "linux", polysprite_cef)))]
fn png_data(json: &[u8]) -> Reply {
    let result: serde_json::Value = serde_json::from_slice(json).map_err(|_| UNAVAILABLE)?;
    match result["data"].as_str() {
        Some(data) if data.starts_with("iVBORw0KGgo") && data.len() <= 32 * 1024 * 1024 => Ok(data.to_owned()),
        _ => Err(UNAVAILABLE.into()),
    }
}

#[cfg(all(windows, not(polysprite_cef)))]
impl<R: tauri::Runtime> CaptureRuntime for R {
    fn begin_capture(window: &WebviewWindow<Self>, _: &CaptureState, tx: Sender) -> Result<(), String> {
        use webview2_com::CallDevToolsProtocolMethodCompletedHandler;
        use windows::core::w;

        window.with_webview(move |view| {
            let send = tx.clone();
            let task = CallDevToolsProtocolMethodCompletedHandler::create(Box::new(move |status, json| {
                let _ = send.try_send(status.map_err(|_| UNAVAILABLE.to_string()).and_then(|_| png_data(json.as_bytes())));
                Ok(())
            }));
            let result = unsafe {
                view.controller().CoreWebView2().and_then(|webview|
                    webview.CallDevToolsProtocolMethod(w!("Page.captureScreenshot"),
                        w!("{\"format\":\"png\",\"fromSurface\":true,\"captureBeyondViewport\":false}"), &task))
            };
            if result.is_err() { let _ = tx.try_send(Err(UNAVAILABLE.into())); }
        }).map_err(|_| UNAVAILABLE.into())
    }
}

#[cfg(all(target_os = "linux", polysprite_cef))]
impl<R: tauri::Runtime> CaptureRuntime for R
where R::WebviewDispatcher: tauri_runtime_cef::AsCefWebviewDispatcher,
{
    fn begin_capture(window: &WebviewWindow<Self>, state: &CaptureState, tx: Sender) -> Result<(), String> {
        use cef::{ImplBrowser, ImplBrowserHost, ImplDictionaryValue};
        use tauri_runtime_cef::{allocate_devtools_message_id, DevToolsProtocol, WebviewCefExt};

        let id = allocate_devtools_message_id().map_err(|_| UNAVAILABLE)?;
        let observing = state.cef.lock().map_err(|_| UNAVAILABLE)?.observing;
        if !observing {
            let state = Arc::clone(&state.cef);
            let observer = Arc::clone(&state);
            window.on_dev_tools_protocol(move |event| {
                if let DevToolsProtocol::MethodResult {message_id, success, result} = event {
                    let Ok(mut state) = observer.lock() else { return };
                    if state.pending.as_ref().is_some_and(|(id, _)| *id == message_id) {
                        let (_, tx) = state.pending.take().unwrap();
                        let _ = tx.try_send(if success { png_data(&result) } else { Err(UNAVAILABLE.into()) });
                    }
                }
            }).map_err(|_| UNAVAILABLE)?;
            state.lock().map_err(|_| UNAVAILABLE)?.observing = true;
        }
        state.cef.lock().map_err(|_| UNAVAILABLE)?.pending = Some((id, tx.clone()));
        window.with_cef_webview(move |view| {
            let executed = view.browser().host().zip(cef::dictionary_value_create()).is_some_and(|(host, mut params)| {
                params.set_string(Some(&"format".into()), Some(&"png".into()));
                params.set_bool(Some(&"fromSurface".into()), 1);
                params.set_bool(Some(&"captureBeyondViewport".into()), 0);
                host.execute_dev_tools_method(id, Some(&METHOD.into()), Some(&mut params)) == id
            });
            if !executed { let _ = tx.try_send(Err(UNAVAILABLE.into())); }
        }).map_err(|_| UNAVAILABLE.into())
    }
}

#[cfg(not(any(all(windows, not(polysprite_cef)), all(target_os = "linux", polysprite_cef))))]
impl<R: tauri::Runtime> CaptureRuntime for R {
    fn begin_capture(_: &WebviewWindow<Self>, _: &CaptureState, _: Sender) -> Result<(), String> {
        Err(UNAVAILABLE.into())
    }
}
