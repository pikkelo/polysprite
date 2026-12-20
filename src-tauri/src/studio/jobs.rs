//! Native GPU serialization and request cancellation. The studio kernel owns jobs and their policy.
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::Notify;

static GPU_LOCK: OnceLock<Arc<tokio::sync::Mutex<()>>> = OnceLock::new();
static STUDIO_STOP: AtomicBool = AtomicBool::new(false);
tokio::task_local! { pub static CALL_CANCEL: CallCancel; }

pub fn gpu_lock() -> Arc<tokio::sync::Mutex<()>> {
    Arc::clone(GPU_LOCK.get_or_init(|| Arc::new(tokio::sync::Mutex::new(()))))
}
pub fn studio_stop_reset() { STUDIO_STOP.store(false, Ordering::SeqCst); }
pub fn studio_stop_request() { STUDIO_STOP.store(true, Ordering::SeqCst); }
pub fn studio_stop_requested() -> bool { STUDIO_STOP.load(Ordering::SeqCst) }

#[derive(Clone, Default)]
pub struct CallCancel(Arc<CallCancelInner>);

#[derive(Default)]
struct CallCancelInner {
    flag: AtomicBool,
    notify: Notify,
}

impl CallCancel {
    pub fn cancel(&self) {
        self.0.flag.store(true, Ordering::SeqCst);
        self.0.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.flag.load(Ordering::SeqCst)
    }

    /// Resolves once cancelled.
    pub async fn cancelled(&self) {
        loop {
            let n = self.0.notify.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.is_cancelled() {
                return;
            }
            n.await;
        }
    }
}

static CALLS: OnceLock<Mutex<HashMap<String, (CallCancel, usize)>>> = OnceLock::new();

fn calls() -> &'static Mutex<HashMap<String, (CallCancel, usize)>> {
    CALLS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Keeps a request id's token registered while its call runs (nested calls share one token).
pub struct CallRegistration(String);

impl Drop for CallRegistration {
    fn drop(&mut self) {
        let mut g = calls().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = g.get_mut(&self.0) {
            entry.1 = entry.1.saturating_sub(1);
            if entry.1 == 0 {
                g.remove(&self.0);
            }
        }
    }
}

/// Register a call under `request_id`: run it inside `CALL_CANCEL.scope(token, ...)`.
pub fn register_call(request_id: &str) -> (CallCancel, CallRegistration) {
    let mut g = calls().lock().unwrap_or_else(|e| e.into_inner());
    let entry = g.entry(request_id.to_string()).or_insert_with(|| (CallCancel::default(), 0));
    entry.1 += 1;
    (entry.0.clone(), CallRegistration(request_id.to_string()))
}

/// Stop the in-flight calls made under `request_id`. False when none is running.
pub fn cancel_call(request_id: &str) -> bool {
    let g = calls().lock().unwrap_or_else(|e| e.into_inner());
    match g.get(request_id) {
        Some((tok, _)) => {
            tok.cancel();
            true
        }
        None => false,
    }
}

/// The current call's token, inside an in-process call that has one.
pub fn current_call_cancel() -> Option<CallCancel> {
    CALL_CANCEL.try_with(|c| c.clone()).ok()
}
