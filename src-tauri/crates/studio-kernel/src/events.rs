//! Server-sent event bus for live studio notifications and graceful shutdown.

use std::convert::Infallible;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::response::sse::{Event as SseEvent, Sse};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::broadcast;

const BUS_CAPACITY: usize = 256;

/// Request metadata captured by HTTP middleware for SSE state-change attribution.
#[derive(Clone, Debug, Default)]
pub struct RequestMeta {
    pub client: Option<String>,
    pub actor: Option<String>,
    pub path: Option<String>,
}

tokio::task_local! {
    pub static CURRENT_REQ_META: RequestMeta;
}

/// The request metadata of the running task, if any. Capture it before spawning work that outlives
/// the request (jobs, project actions) and re-scope it there with [`with_meta`].
pub fn current_meta() -> Option<RequestMeta> {
    CURRENT_REQ_META.try_with(|m| m.clone()).ok()
}

/// Run `fut` with `meta` as the task's request metadata (state events then name its client/actor/path).
pub async fn with_meta<F: std::future::Future>(meta: Option<RequestMeta>, fut: F) -> F::Output {
    match meta {
        Some(m) => CURRENT_REQ_META.scope(m, fut).await,
        None => fut.await,
    }
}

/// One event emitted over the kernel event bus (`/api/lite/events`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelEvent {
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<u64>,
    #[serde(default)]
    pub data: Value,
}

impl KernelEvent {
    pub fn new(kind: impl Into<String>, version: Option<u64>, data: Value) -> Self {
        Self {
            kind: kind.into(),
            version,
            data,
        }
    }

    pub fn to_sse(&self) -> SseEvent {
        let payload = json!({
            "kind": self.kind,
            "version": self.version,
            "data": self.data,
        });
        SseEvent::default()
            .event(self.kind.as_str())
            .data(payload.to_string())
    }
}

/// Broadcast bus feeding `/api/lite/events` SSE clients.
pub struct EventBus {
    tx: broadcast::Sender<KernelEvent>,
    closed: AtomicBool,
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new()
    }
}

impl EventBus {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(BUS_CAPACITY);
        Self {
            tx,
            closed: AtomicBool::new(false),
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    pub fn emit(&self, kind: impl Into<String>, version: Option<u64>, data: Value) {
        if self.is_closed() {
            return;
        }
        let _ = self.tx.send(KernelEvent::new(kind, version, data));
    }

    pub fn emit_state_changed(&self, version: u64) {
        let mut payload = serde_json::Map::new();
        payload.insert("version".into(), json!(version));
        let _ = CURRENT_REQ_META.try_with(|meta| {
            if let Some(ref c) = meta.client {
                payload.insert("client".into(), json!(c));
            }
            if let Some(ref a) = meta.actor {
                payload.insert("actor".into(), json!(a));
            }
            if let Some(ref p) = meta.path {
                payload.insert("path".into(), json!(p));
            }
        });
        self.emit("state", Some(version), Value::Object(payload));
    }

    pub fn emit_job(&self, job: Value) {
        self.emit("job", None, job);
    }

    pub fn emit_plugins_changed(&self, version: u64) {
        self.emit("plugins", Some(version), json!({ "version": version }));
    }

    pub fn emit_settings_changed(&self) {
        self.emit("settings", None, json!({}));
    }

    pub fn subscribe(&self) -> broadcast::Receiver<KernelEvent> {
        self.tx.subscribe()
    }

    /// Gracefully end all open SSE streams by sending a `bye` event.
    pub fn close_all(&self) {
        if !self.closed.swap(true, Ordering::SeqCst) {
            let _ = self.tx.send(KernelEvent::new("bye", None, json!({})));
        }
    }

    /// Build an Axum SSE response stream starting with `hello` and stopping cleanly on `bye`.
    /// `version` is read after subscribing, so no change between the `hello` and the first event is lost.
    pub fn sse_response(
        self: &Arc<Self>,
        version: impl FnOnce() -> u64,
    ) -> axum::response::Response {
        use axum::response::IntoResponse;
        let bus = Arc::clone(self);
        let rx = bus.subscribe();
        let initial_version = version();
        let closed_now = bus.is_closed();

        let stream = futures_util::stream::unfold(
            (false, closed_now, rx, bus, initial_version),
            |(sent_hello, mut done, mut rx, bus, init_v)| async move {
                if done {
                    return None;
                }
                if !sent_hello {
                    let hello = KernelEvent::new("hello", Some(init_v), json!({ "version": init_v }))
                        .to_sse();
                    // Subscribed before any close, so the `bye` (and everything before it) still arrives.
                    return Some((Ok(hello), (true, false, rx, bus, init_v)));
                }
                let event = match tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
                    Ok(Ok(event)) => {
                        done = event.kind == "bye";
                        event
                    }
                    Ok(Err(broadcast::error::RecvError::Lagged(skipped))) => {
                        KernelEvent::new("lagged", None, json!({ "skipped": skipped }))
                    }
                    Ok(Err(broadcast::error::RecvError::Closed)) => return None,
                    Err(_) => KernelEvent::new("ping", None, json!({})),
                };
                Some((Ok(event.to_sse()), (true, done, rx, bus, init_v)))
            },
        );

        let boxed: Pin<Box<dyn Stream<Item = Result<SseEvent, Infallible>> + Send>> =
            Box::pin(stream);
        Sse::new(boxed).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn emits_and_closes_streams_with_bye() {
        let bus = Arc::new(EventBus::new());
        let mut rx = bus.subscribe();
        bus.emit_state_changed(7);
        let ev = rx.recv().await.unwrap();
        assert_eq!(ev.kind, "state");
        assert_eq!(ev.version, Some(7));

        bus.close_all();
        assert!(bus.is_closed());
        let bye = rx.recv().await.unwrap();
        assert_eq!(bye.kind, "bye");
    }

    #[tokio::test]
    async fn sse_reads_the_version_after_subscribing() {
        let bus = Arc::new(EventBus::new());
        let b2 = Arc::clone(&bus);
        // A change lands between reading the version and the first event: it must still arrive.
        let resp = bus.sse_response(move || {
            b2.emit_state_changed(5);
            4
        });
        bus.close_all();
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        let text = String::from_utf8_lossy(&body).replace("event: ", "event:");
        let hello = text.find("event:hello").expect(&text);
        let state = text.find("event:state").expect("the change was lost");
        assert!(hello < state);
        assert!(text.contains("\"version\":5"));
    }

    #[tokio::test]
    async fn state_events_carry_meta_scoped_into_spawned_work() {
        let bus = Arc::new(EventBus::new());
        let mut rx = bus.subscribe();
        let meta = RequestMeta {
            client: Some("win-1".into()),
            actor: Some("agent".into()),
            path: Some("/api/plugins/x/run".into()),
        };
        let captured = CURRENT_REQ_META
            .scope(meta, async { current_meta() })
            .await;
        let b2 = Arc::clone(&bus);
        tokio::spawn(with_meta(captured, async move { b2.emit_state_changed(3) }))
            .await
            .unwrap();
        let ev = rx.recv().await.unwrap();
        assert_eq!(ev.data["client"], "win-1");
        assert_eq!(ev.data["actor"], "agent");
        assert_eq!(ev.data["path"], "/api/plugins/x/run");
        assert!(current_meta().is_none());
    }
}
