//! Polysprite plugin engine: one sandboxed QuickJS-NG runtime per plugin, owned by one OS thread.
//!
//! A plugin is plain JavaScript: the ES modules in its `files`. Its global scope holds only the
//! ECMAScript built-ins and what the prelude (`prelude.js`) adds: `definePlugin`, `ActionError`,
//! `__host(name, args, buffers?)` and `__hostAsync(name, args, buffers?)`. There is no compiler at
//! run time (`eval` and `new Function` throw), no timers, no file, network or process access, and
//! imports resolve only to the plugin's own files.
//!
//! Values cross as JSON. Binary data crosses as separate byte buffers, referenced in the JSON as
//! `{"$buf": index}` in both directions: the engine turns such references into `ArrayBuffer`s, and
//! `ArrayBuffer`s or typed arrays (their viewed bytes) in values the plugin returns or passes to the
//! host into references.
//!
//! The `Engine` handle is `Send + Sync`. Calls are posted to the engine thread; several calls can be
//! in flight at once and interleave at each `await`. The time limit counts time spent running
//! JavaScript for a call; time inside host functions that answer at once counts against a budget of
//! its own (the call's budget, but at least the engine's default limit); waiting for async host
//! functions never counts.

mod alloc;
mod engine;
mod modules;
pub mod nd;
mod wasm;
#[cfg(test)]
mod tests;
#[cfg(test)]
#[path = "nd/tests.rs"]
mod nd_tests;

pub use engine::PRELUDE_SOURCE;
pub use nd::{NdBuffer, NdDtype, NdView, ALL_DTYPES};
pub const DEFAULT_ND_BYTES: usize = nd::arrays::DEFAULT_BYTES;

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::Instant;

/// Call id the host sees for host calls made while the plugin's modules load.
pub const LOAD_CALL_ID: u64 = 0;

/// Bytes crossing between the plugin and the host, referenced from JSON as `{"$buf": index}`.
pub type Buffers = Vec<Vec<u8>>;

/// The functions a plugin can reach through `__host` and `__hostAsync`. The engine calls these on
/// its own thread. `call_id` is the engine call the JavaScript is running for ([`LOAD_CALL_ID`]
/// while loading).
pub trait Host: Send + Sync {
    /// A host function that answers at once (`__host`, or `__hostAsync` on a name that isn't async).
    fn call(&self, name: &str, call_id: u64, args_json: &str, buffers: Buffers)
        -> Result<(String, Buffers), HostError>;
    /// A synchronous call whose tensor arguments borrow the engine's native array storage.
    fn call_with_nd(&self, name: &str, call_id: u64, args: serde_json::Value, buffers: Buffers, tensors: &HashMap<u64, NdView<'_>>)
        -> Result<(String, Buffers), HostError> {
        if !tensors.is_empty() {
            return Err(nd::arrays::action_error("This host does not accept ctx.nd tensors.".into()));
        }
        self.call(name, call_id, &args.to_string(), buffers)
    }
    fn nd_read_blob(&self, _call_id: u64, _blob: &serde_json::Value) -> Result<Arc<Vec<u8>>, HostError> {
        Err(nd::arrays::action_error("This host does not provide ctx.nd blob access.".into()))
    }
    fn nd_write_blob(&self, _call_id: u64, _bytes: Arc<Vec<u8>>) -> Result<serde_json::Value, HostError> {
        Err(nd::arrays::action_error("This host does not provide ctx.nd blob access.".into()))
    }
    /// Starts a host function that waits (`__hostAsync`). The host answers later, from any thread,
    /// with [`Engine::resolve`] and this `token`. It need not, and should not, answer inside `start`.
    fn start(&self, name: &str, call_id: u64, args_json: &str, buffers: Buffers, token: u64);
    /// Whether `name` waits: such names go through `start`; `__host` refuses them.
    fn is_async(&self, name: &str) -> bool;
}

/// A failed host call. With `json` (an object of ActionError fields: code, fix, field, status) the
/// plugin receives an `ActionError`; without, a plain `Error`.
#[derive(Debug, Clone, PartialEq)]
pub struct HostError {
    pub message: String,
    pub json: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EngineError {
    /// The plugin threw, or its promise rejected. For an `ActionError`, `json` holds its fields
    /// (`{"message", "code", "fix"?, "field"?, "status"?}`).
    Thrown { message: String, stack: Option<String>, json: Option<String> },
    /// The call ran JavaScript for longer than its time limit, or spent its budget for sync host
    /// functions.
    TimeLimit,
    /// The plugin ran out of memory. The engine is dead from now on.
    Memory,
    /// The call was cancelled.
    Cancelled,
    /// The engine is closed, ran out of memory or crashed.
    Dead,
    /// Called on the engine's own thread (from inside a host function): that call could never run.
    Reentrant,
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Thrown { message, .. } => write!(f, "{message}"),
            EngineError::TimeLimit => write!(f, "The plugin took too long."),
            EngineError::Memory => write!(f, "The plugin ran out of memory."),
            EngineError::Cancelled => write!(f, "Stopped."),
            EngineError::Dead => write!(f, "The plugin stopped working."),
            EngineError::Reentrant => write!(f, "A plugin can't call itself while it runs."),
        }
    }
}

impl std::error::Error for EngineError {}

pub(crate) type Reply = Sender<Result<(String, Buffers), EngineError>>;

pub(crate) enum Msg {
    Load(Reply),
    Call { fn_ref: String, args_json: String, buffers: Buffers, call_id: u64, budget_ms: Option<u64>, reply: Reply },
    Resolve { token: u64, ok: bool, json: String, buffers: Buffers },
    Cancel(u64),
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Stop {
    TimeLimit,
    Cancelled,
}

/// What the engine thread is running right now; read by the interrupt handler and by `cancel`.
#[derive(Default)]
pub(crate) struct Run {
    /// The call the running JavaScript is attributed to.
    pub call_id: Option<u64>,
    /// When that call's time runs out. None while waiting on a sync host function or idle.
    pub deadline: Option<Instant>,
    /// Set to interrupt the running JavaScript.
    pub stop: Option<Stop>,
    /// Calls cancelled whose cancel the engine thread hasn't handled yet, or that it hasn't seen.
    pub cancelled: HashSet<u64>,
    pub closing: bool,
    /// Async host calls in flight per call id: a call with some waits on the host, not on itself.
    pub waits: HashMap<u64, usize>,
}

#[derive(Default)]
pub(crate) struct Shared {
    pub run: Mutex<Run>,
    pub dead: AtomicBool,
    pub wasm_engine: OnceLock<wasmtime::Engine>,
    /// Bytes the runtime holds right now (its allocator keeps this up to date).
    pub memory: Arc<AtomicUsize>,
}

impl Shared {
    pub fn run(&self) -> MutexGuard<'_, Run> {
        self.run.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn interrupt_wasm(&self) {
        if let Some(engine) = self.wasm_engine.get() {
            engine.increment_epoch();
        }
    }
}

pub(crate) struct Config {
    pub files: HashMap<String, String>,
    pub main: String,
    pub memory_limit: usize,
    pub nd_bytes: usize,
    pub call_time_limit_ms: u64,
    pub host: Arc<dyn Host>,
}

/// One plugin's runtime. Dropping it closes it.
pub struct Engine {
    tx: Sender<Msg>,
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
    thread_id: Option<ThreadId>,
}

impl Engine {
    /// Starts the engine thread with an empty runtime. Nothing of the plugin runs until [`load`].
    /// `files` maps file names (`/`-separated, relative to the plugin folder, e.g. "lib/util.js") to
    /// their source; `main` is the module to evaluate. `memory_limit_bytes` bounds everything the
    /// runtime allocates; `call_time_limit_ms` is the default JavaScript time per call.
    ///
    /// [`load`]: Engine::load
    pub fn new(
        name: &str,
        files: HashMap<String, String>,
        main: &str,
        memory_limit_bytes: usize,
        call_time_limit_ms: u64,
        host: Arc<dyn Host>,
    ) -> Engine {
        Self::with_nd_limit(name, files, main, memory_limit_bytes, DEFAULT_ND_BYTES, call_time_limit_ms, host)
    }

    /// Starts an engine with distinct JavaScript and native array budgets.
    pub fn with_nd_limit(
        name: &str,
        files: HashMap<String, String>,
        main: &str,
        memory_limit_bytes: usize,
        nd_bytes: usize,
        call_time_limit_ms: u64,
        host: Arc<dyn Host>,
    ) -> Engine {
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared::default());
        let cfg = Config {
            files,
            main: main.to_string(),
            memory_limit: memory_limit_bytes,
            nd_bytes,
            call_time_limit_ms,
            host,
        };
        let thread_shared = shared.clone();
        let spawned = thread::Builder::new()
            .name(format!("plugin {name}"))
            .stack_size(engine::THREAD_STACK)
            .spawn(move || engine::thread_main(cfg, thread_shared, rx));
        let (thread_id, handle) = match spawned {
            Ok(h) => (Some(h.thread().id()), Some(h)),
            Err(_) => {
                shared.dead.store(true, Ordering::SeqCst);
                (None, None)
            }
        };
        Engine { tx, shared, thread: Mutex::new(handle), thread_id }
    }

    /// Evaluates the plugin's modules and returns the JSON of the object passed to `definePlugin`,
    /// with each function replaced by `{"$fn": ref}`. `ref` is the function's JSON Pointer in that
    /// object (e.g. "/actions/paint/run"), stable for the same source, and what [`call`] takes.
    ///
    /// [`call`]: Engine::call
    pub fn load(&self) -> Result<String, EngineError> {
        self.post(|reply| Msg::Load(reply)).map(|(json, _)| json)
    }

    /// Calls a declared function with `args_json` (a JSON array, spread as its arguments) and
    /// blocks until its result settles, awaiting it when it returns a promise. `budget_ms` replaces
    /// the default time limit for this call. Host calls made by this call see `call_id`.
    pub fn call(
        &self,
        fn_ref: &str,
        args_json: &str,
        buffers: Buffers,
        call_id: u64,
        budget_ms: Option<u64>,
    ) -> Result<(String, Buffers), EngineError> {
        self.post(|reply| Msg::Call {
            fn_ref: fn_ref.to_string(),
            args_json: args_json.to_string(),
            buffers,
            call_id,
            budget_ms,
            reply,
        })
    }

    /// Cancels call `call_id`: interrupts its JavaScript if it is running now, rejects its pending
    /// async host calls with a cancelled `ActionError`, and makes [`call`] return `Cancelled`.
    /// The host stops its own work for that call itself. A call cancelled before the engine has it
    /// (cancel and call racing from two threads) returns `Cancelled` as soon as it comes; cancelling
    /// a call that has finished does nothing.
    ///
    /// [`call`]: Engine::call
    pub fn cancel(&self, call_id: u64) {
        let mut interrupt = false;
        {
            let mut run = self.shared.run();
            run.cancelled.insert(call_id);
            if run.call_id == Some(call_id) {
                run.stop = Some(Stop::Cancelled);
                interrupt = true;
            }
        }
        if interrupt {
            self.shared.interrupt_wasm();
        }
        let _ = self.tx.send(Msg::Cancel(call_id));
    }

    /// Completes the async host call `token` from any thread. With `ok == false`, `result_json` is
    /// `{"message", ...ActionError fields}`. Unknown, cancelled or already settled tokens are ignored.
    pub fn resolve(&self, token: u64, ok: bool, result_json: &str, buffers: Buffers) {
        let _ = self.tx.send(Msg::Resolve { token, ok, json: result_json.to_string(), buffers });
    }

    /// Stops the engine: interrupts running JavaScript, fails calls in flight with `Dead` and frees
    /// the runtime. Safe to call more than once, and after the engine died.
    pub fn close(&self) {
        self.close_without_waiting();
        if self.on_engine_thread() {
            return; // a host function closing its own engine: the thread ends after this message
        }
        let handle = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }

    /// [`close`](Self::close) without waiting for the engine's thread, for an engine stuck in a sync
    /// host function: its thread ends when that function returns. The engine counts as dead at once,
    /// so it takes no new calls.
    pub fn close_without_waiting(&self) {
        {
            let mut run = self.shared.run();
            run.closing = true;
        }
        self.shared.dead.store(true, Ordering::SeqCst);
        self.shared.interrupt_wasm();
        let _ = self.tx.send(Msg::Close);
    }

    /// Whether call `call_id` waits on async host calls right now (none of its own JavaScript or
    /// sync host functions run for it then). Lets the host bound the time a call waits on nothing.
    pub fn waiting_on_host(&self, call_id: u64) -> bool {
        self.shared.run().waits.contains_key(&call_id)
    }

    /// Bytes the engine's runtime holds. Once the engine's thread has ended ([`close`] waits for it)
    /// this is what freeing the runtime left behind.
    ///
    /// [`close`]: Engine::close
    pub fn memory_in_use(&self) -> usize {
        self.shared.memory.load(Ordering::SeqCst)
    }

    /// True once the engine can't run anything again (closed, out of memory or crashed).
    pub fn is_dead(&self) -> bool {
        self.shared.dead.load(Ordering::SeqCst)
    }

    fn on_engine_thread(&self) -> bool {
        self.thread_id == Some(thread::current().id())
    }

    fn post(&self, msg: impl FnOnce(Reply) -> Msg) -> Result<(String, Buffers), EngineError> {
        if self.on_engine_thread() {
            return Err(EngineError::Reentrant);
        }
        if self.is_dead() {
            return Err(EngineError::Dead);
        }
        let (reply, rx) = mpsc::channel();
        self.tx.send(msg(reply)).map_err(|_| EngineError::Dead)?;
        rx.recv().unwrap_or(Err(EngineError::Dead))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.close();
    }
}
