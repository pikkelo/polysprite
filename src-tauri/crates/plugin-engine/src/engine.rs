//! The engine thread: owns the QuickJS runtime and runs every piece of the plugin's JavaScript.
//!
//! JavaScript runs in *segments*: starting a call, settling an async host call, or rejecting the
//! host calls of a cancelled call, each followed by running the job queue until it is empty.
//! A segment runs on behalf of one call, whose time budget it spends (minus time inside sync host
//! functions, which spends the call's separate host budget) and whose id host functions see. Jobs
//! queued by one call but run in another call's segment (promises shared between calls) count
//! against the call whose segment runs them.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::mem;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rquickjs::context::intrinsic;
use rquickjs::{Array, ArrayBuffer, Context, Ctx, Exception, Function, IntoJs, Module, Object, Persistent, Runtime, TypedArray, Value};

use crate::alloc::LimitedAllocator;
use crate::modules::{self, BytecodeLoader, Compiled, FileResolver, PRELUDE};
use crate::wasm::{WasmError, WasmRuntime};
use crate::nd::arrays;
use crate::{Buffers, Config, EngineError, Host, HostError, Msg, Reply, Shared, Stop, LOAD_CALL_ID};

pub(crate) const THREAD_STACK: usize = 16 << 20;
const JS_STACK: usize = 8 << 20;
/// The JS the engine runs before every plugin: `definePlugin`, `ActionError` and the removed globals.
pub const PRELUDE_SOURCE: &str = include_str!("prelude.js");
const CANCELLED_JSON: &str = r#"{"message":"Stopped.","code":"cancelled","status":409}"#;
/// How many finished call ids the engine remembers, to tell a late cancel from an early one.
const FINISHED_KEPT: usize = 256;
const SPENT: &str = "The plugin's call spent all its time in the app's functions.";

/// ECMAScript built-ins only. No `Eval` (no compiler at run time), no `Performance` (a timer).
type Intrinsics = (
    intrinsic::Date,
    intrinsic::RegExpCompiler,
    intrinsic::RegExp,
    intrinsic::Json,
    intrinsic::Proxy,
    intrinsic::MapSet,
    intrinsic::TypedArrays,
    intrinsic::Promise,
    intrinsic::WeakRef,
);

type Outcome = Result<(String, Buffers), EngineError>;

struct Seg {
    seq: u64,
    call_id: u64,
    left: Duration,
    since: Option<Instant>,
    /// Time the call may still spend inside sync host functions, and when the current one began.
    host_left: Duration,
    host_since: Option<Instant>,
}

/// Engine-thread state the native functions handed to the prelude share with the loop.
struct State {
    host: RefCell<Option<Arc<dyn Host>>>,
    shared: Arc<Shared>,
    memory_limit: usize,
    alloc_used: Arc<AtomicUsize>,
    wasm: RefCell<WasmRuntime>,
    nd: RefCell<arrays::Runtime>,
    nd_active: Cell<Option<u64>>,
    seg: RefCell<Option<Seg>>,
    outcomes: RefCell<Vec<(u64, Outcome)>>,
    /// Async host calls in flight: token -> (seq, call id) of the call that started them.
    tokens: RefCell<HashMap<u64, (u64, u64)>>,
    next_token: Cell<u64>,
}

impl State {
    fn begin(&self, seq: u64, call_id: u64, left: Duration, host_left: Duration) {
        let now = Instant::now();
        *self.seg.borrow_mut() = Some(Seg { seq, call_id, left, since: Some(now), host_left, host_since: None });
        let mut run = self.shared.run();
        run.call_id = Some(call_id);
        run.deadline = now.checked_add(left);
        run.stop = None;
    }

    /// Stops the clock.
    fn pause(&self) {
        if let Some(s) = self.seg.borrow_mut().as_mut() {
            if let Some(t) = s.since.take() {
                s.left = s.left.saturating_sub(t.elapsed());
            }
        }
        self.shared.run().deadline = None;
    }

    /// The JavaScript waits for a sync host function: its clock stops and the host budget's runs.
    fn host_begin(&self) {
        self.pause();
        if let Some(s) = self.seg.borrow_mut().as_mut() {
            s.host_since = Some(Instant::now());
        }
    }

    /// The sync host function answered. When it used up the host budget the call is stopped, as if
    /// its JavaScript had run too long (`host_spent` refuses further sync host calls meanwhile).
    fn host_end(&self) {
        let spent = {
            let mut seg = self.seg.borrow_mut();
            let Some(s) = seg.as_mut() else { return };
            if let Some(t) = s.host_since.take() {
                s.host_left = s.host_left.saturating_sub(t.elapsed());
            }
            s.host_left.is_zero()
        };
        self.resume();
        if spent {
            self.shared.run().stop = Some(Stop::TimeLimit);
        }
    }

    fn host_spent(&self) -> bool {
        self.seg.borrow().as_ref().is_some_and(|s| s.host_left.is_zero())
    }

    fn resume(&self) {
        if let Some(s) = self.seg.borrow_mut().as_mut() {
            let now = Instant::now();
            s.since = Some(now);
            self.shared.run().deadline = now.checked_add(s.left);
        }
    }

    /// What is left of a segment after its call ended runs with a fresh budget.
    fn restart(&self, left: Duration) {
        if let Some(s) = self.seg.borrow_mut().as_mut() {
            let now = Instant::now();
            s.left = left;
            s.host_left = left;
            s.since = Some(now);
            self.shared.run().deadline = now.checked_add(left);
        }
    }

    fn end(&self) -> Option<Seg> {
        self.pause();
        let mut run = self.shared.run();
        run.call_id = None;
        run.stop = None;
        drop(run);
        self.seg.borrow_mut().take()
    }

    fn current(&self) -> (u64, u64) {
        self.seg.borrow().as_ref().map(|s| (s.seq, s.call_id)).unwrap_or((0, LOAD_CALL_ID))
    }

    fn check_nd(&self) -> Result<(), String> {
        let mut run = self.shared.run();
        if run.closing || run.stop == Some(Stop::Cancelled) {
            return Err("Stopped.".into());
        }
        let host_expired = self.seg.borrow().as_ref().is_some_and(|seg| {
            seg.host_since.is_some_and(|start| start.elapsed() >= seg.host_left)
        });
        if run.stop == Some(Stop::TimeLimit) || run.deadline.is_some_and(|d| Instant::now() >= d) || host_expired {
            run.stop = Some(Stop::TimeLimit);
            return Err("The plugin took too long.".into());
        }
        Ok(())
    }

    fn host(&self) -> Option<Arc<dyn Host>> {
        self.host.borrow().clone()
    }

    /// An async host call `token` started for call `call_id` (seq `seq`): the call waits on the host.
    fn track(&self, token: u64, seq: u64, call_id: u64) {
        self.tokens.borrow_mut().insert(token, (seq, call_id));
        *self.shared.run().waits.entry(call_id).or_insert(0) += 1;
    }

    /// The async host call `token` is answered or abandoned. Returns whom it was for.
    fn untrack(&self, token: u64) -> Option<(u64, u64)> {
        let (seq, call_id) = self.tokens.borrow_mut().remove(&token)?;
        let mut run = self.shared.run();
        if let Some(n) = run.waits.get_mut(&call_id) {
            *n -= 1;
            if *n == 0 {
                run.waits.remove(&call_id);
            }
        }
        Some((seq, call_id))
    }
}

struct CallRec {
    call_id: u64,
    reply: Reply,
    left: Duration,
    /// Time left inside sync host functions: the call's budget, but never less than the engine's
    /// default limit (a short budget bounds the call's JavaScript, not the app's work for it).
    host_left: Duration,
}

#[derive(PartialEq)]
enum LoadState {
    NotLoaded,
    Loading(u64),
    Ready,
    Failed,
}

struct Thread {
    state: Rc<State>,
    limit: Duration,
    calls: HashMap<u64, CallRec>,
    next_seq: u64,
    /// Async host calls to reject as cancelled: (token, seq, call id).
    reject: Vec<(u64, u64, u64)>,
    /// Ids of the calls answered last: a cancel for one of them is late, not early.
    finished: VecDeque<u64>,
    load: LoadState,
    exhausted: Arc<AtomicBool>,
    internals: Option<Persistent<Object<'static>>>,
}

pub(crate) fn thread_main(cfg: Config, shared: Arc<Shared>, rx: Receiver<Msg>) {
    let Config { files, main, memory_limit, nd_bytes, call_time_limit_ms, host } = cfg;
    let alloc_used = shared.memory.clone();
    let state = Rc::new(State {
        host: RefCell::new(Some(host)),
        shared: shared.clone(),
        memory_limit,
        alloc_used: alloc_used.clone(),
        wasm: RefCell::new(WasmRuntime::new()),
        nd: RefCell::new(arrays::Runtime::new(nd_bytes)),
        nd_active: Cell::new(None),
        seg: RefCell::new(None),
        outcomes: RefCell::new(Vec::new()),
        tokens: RefCell::new(HashMap::new()),
        next_token: Cell::new(1),
    });
    let limit = Duration::from_millis(call_time_limit_ms);
    // A panic (a crash in a host function, or here) ends the engine; callers get Dead. The runtime
    // is freed on every way out of `run`, unwinding included.
    let _ = catch_unwind(AssertUnwindSafe(|| run(&state, files, main, memory_limit, alloc_used, limit, &rx)));
    state.wasm.borrow_mut().close();
    state.host.borrow_mut().take();
    shared.dead.store(true, Ordering::SeqCst);
}

fn run(
    state: &Rc<State>,
    files: HashMap<String, String>,
    main: String,
    memory_limit: usize,
    alloc_used: Arc<AtomicUsize>,
    limit: Duration,
    rx: &Receiver<Msg>,
) {
    let exhausted = Arc::new(AtomicBool::new(false));
    let allocator = LimitedAllocator { used: 0, limit: memory_limit, exhausted: exhausted.clone(), shared_used: alloc_used };
    // Freed however `run` ends: a clean close, running out of memory (QuickJS answers a refused
    // allocation with an exception and stays consistent; `disable-assertions` keeps it from aborting
    // over objects that failed half-way, which stay allocated), or a panic (rquickjs catches it at
    // the C boundary and resumes it in Rust once QuickJS has unwound). Locals drop in reverse
    // order: the thread's values, the context, then the runtime.
    let Ok(rt) = Runtime::new_with_alloc(allocator) else { return };
    rt.set_max_stack_size(JS_STACK);
    let shared = state.shared.clone();
    rt.set_interrupt_handler(Some(Box::new(move || {
        let mut run = shared.run();
        if run.closing || run.stop.is_some() {
            return true;
        }
        if let Some(deadline) = run.deadline {
            if Instant::now() >= deadline {
                run.stop = Some(Stop::TimeLimit);
                return true;
            }
        }
        false
    })));
    let Ok(ctx) = Context::custom::<Intrinsics>(&rt) else { return };
    // Atomics is removed from the plugin's globals; never let anything block the thread either.
    unsafe { rquickjs::qjs::JS_SetCanBlock(ctx.get_runtime_ptr(), false) };

    let mut t = Thread {
        state: state.clone(),
        limit,
        calls: HashMap::new(),
        next_seq: 1,
        reject: Vec::new(),
        finished: VecDeque::new(),
        load: LoadState::NotLoaded,
        exhausted,
        internals: None,
    };
    let mut files = Some(files);
    while let Ok(msg) = rx.recv() {
        match msg {
            Msg::Close => break,
            Msg::Load(reply) => t.load(&rt, &ctx, files.take().unwrap_or_default(), &main, reply),
            msg => ctx.with(|ctx| {
                match msg {
                    Msg::Call { fn_ref, args_json, buffers, call_id, budget_ms, reply } => {
                        t.call(&ctx, fn_ref, args_json, buffers, call_id, budget_ms, reply)
                    }
                    Msg::Resolve { token, ok, json, buffers } => t.resolve(&ctx, token, ok, json, buffers),
                    Msg::Cancel(call_id) => t.cancel(call_id),
                    Msg::Load(_) | Msg::Close => {}
                }
                t.flush_rejects(&ctx);
            }),
        }
        if t.exhausted.load(Ordering::SeqCst) {
            // Dead before any reply goes out, so no later call reaches the runtime.
            state.shared.dead.store(true, Ordering::SeqCst);
            return; // calls in flight are dropped: they get Dead
        }
    }
    state.shared.dead.store(true, Ordering::SeqCst);
}

impl Thread {
    fn next_seq(&mut self) -> u64 {
        self.next_seq += 1;
        self.next_seq
    }

    fn internal<'js>(&self, ctx: &Ctx<'js>, name: &str) -> rquickjs::Result<Function<'js>> {
        let internals = self.internals.clone().ok_or(rquickjs::Error::Unknown)?;
        internals.restore(ctx)?.get(name)
    }

    fn load(&mut self, rt: &Runtime, ctx: &Context, files: HashMap<String, String>, main: &str, reply: Reply) {
        if self.load != LoadState::NotLoaded {
            let _ = reply.send(Err(thrown("The plugin is already loaded.")));
            return;
        }
        self.load = LoadState::Failed;
        let (compiled, main) = match compile_all(rt, files, main) {
            Ok(x) => x,
            Err(message) => {
                let out_of_memory = self.exhausted.load(Ordering::SeqCst);
                if out_of_memory {
                    self.state.shared.dead.store(true, Ordering::SeqCst); // before the reply, as in segment
                }
                let _ = reply.send(Err(if out_of_memory { EngineError::Memory } else { thrown(&message) }));
                return;
            }
        };
        let seq = self.next_seq();
        self.calls.insert(seq, CallRec { call_id: LOAD_CALL_ID, reply, left: self.limit, host_left: self.limit });
        self.load = LoadState::Loading(seq);
        let state = self.state.clone();
        ctx.with(|ctx| {
            let mut saved = None;
            self.segment(&ctx, seq, LOAD_CALL_ID, || {
                let prelude = match compiled.borrow().get(PRELUDE) {
                    // SAFETY: bytecode written by `modules::compile` in this runtime.
                    Some(Ok(bytes)) => unsafe { Module::load(ctx.clone(), bytes)? },
                    _ => return Err(rquickjs::Error::Unknown),
                };
                let (prelude, _) = prelude.eval()?;
                let init: Function = prelude.get("init")?;
                let internals: Object = init.call((natives(&ctx, &state)?,))?;
                saved = Some(Persistent::save(&ctx, internals.clone()));
                // Imported like any module, so its own imports resolve through the loader.
                let evaluated = Module::import(&ctx, format!("./{main}"))?;
                let load: Function = internals.get("load")?;
                load.call((seq as f64, evaluated))
            });
            self.internals = saved;
            self.flush_rejects(&ctx);
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn call(
        &mut self,
        ctx: &Ctx<'_>,
        fn_ref: String,
        args_json: String,
        buffers: Buffers,
        call_id: u64,
        budget_ms: Option<u64>,
        reply: Reply,
    ) {
        if self.load != LoadState::Ready {
            let _ = reply.send(Err(thrown("The plugin isn't loaded.")));
            return;
        }
        if self.state.shared.run().cancelled.remove(&call_id) {
            // cancelled before it came (its cancel message may have been handled already)
            self.remember_finished(call_id);
            let _ = reply.send(Err(EngineError::Cancelled));
            return;
        }
        let f = match self.internal(ctx, "call") {
            Ok(f) => f,
            Err(_) => {
                let _ = reply.send(Err(EngineError::Dead));
                return;
            }
        };
        let seq = self.next_seq();
        let left = budget_ms.map(Duration::from_millis).unwrap_or(self.limit);
        self.calls.insert(seq, CallRec { call_id, reply, left, host_left: left.max(self.limit) });
        self.segment(ctx, seq, call_id, || {
            let bufs = make_buffers(ctx, buffers)?;
            f.call((seq as f64, fn_ref, args_json, bufs))
        });
    }

    fn resolve(&mut self, ctx: &Ctx<'_>, token: u64, ok: bool, json: String, buffers: Buffers) {
        let Some((seq, call_id)) = self.state.untrack(token) else { return };
        self.settle(ctx, token, seq, call_id, ok, json, buffers);
    }

    #[allow(clippy::too_many_arguments)]
    fn settle(&mut self, ctx: &Ctx<'_>, token: u64, seq: u64, call_id: u64, ok: bool, json: String, buffers: Buffers) {
        let Ok(f) = self.internal(ctx, "settle") else { return };
        self.segment(ctx, seq, call_id, || {
            let bufs = make_buffers(ctx, buffers)?;
            f.call((token as f64, ok, json, bufs))
        });
    }

    /// A cancel for a call that is running or waiting ends it; one for a call that finished does
    /// nothing; one for a call that hasn't come yet stays in `cancelled` until it comes (`call`).
    fn cancel(&mut self, call_id: u64) {
        let seqs: Vec<u64> = self.calls.iter().filter(|(_, c)| c.call_id == call_id).map(|(s, _)| *s).collect();
        if seqs.is_empty() && !self.finished.contains(&call_id) {
            return;
        }
        self.state.shared.run().cancelled.remove(&call_id);
        for seq in seqs {
            self.finish(seq, Err(EngineError::Cancelled), true);
        }
    }

    fn remember_finished(&mut self, call_id: u64) {
        if self.finished.len() >= FINISHED_KEPT {
            self.finished.pop_front();
        }
        self.finished.push_back(call_id);
    }

    /// Rejects the async host calls of calls that were cancelled or stopped.
    fn flush_rejects(&mut self, ctx: &Ctx<'_>) {
        while !self.reject.is_empty() && !self.exhausted.load(Ordering::SeqCst) {
            for (token, seq, call_id) in mem::take(&mut self.reject) {
                self.settle(ctx, token, seq, call_id, false, CANCELLED_JSON.to_string(), Vec::new());
            }
        }
    }

    /// Answers call `seq`. `abandon`: its JavaScript was stopped, so its pending async host calls
    /// are rejected too (the host stops their work when the call returns Cancelled or TimeLimit).
    fn finish(&mut self, seq: u64, outcome: Outcome, abandon: bool) {
        let Some(call) = self.calls.remove(&seq) else { return };
        self.state.nd.borrow_mut().finish(seq);
        if self.state.nd_active.get() == Some(seq) { self.state.nd_active.set(None); }
        if self.load == LoadState::Loading(seq) {
            self.load = if outcome.is_ok() { LoadState::Ready } else { LoadState::Failed };
        }
        if call.call_id != LOAD_CALL_ID {
            self.remember_finished(call.call_id);
        }
        let _ = call.reply.send(outcome);
        if abandon {
            let mine: Vec<u64> =
                self.state.tokens.borrow().iter().filter(|(_, (s, _))| *s == seq).map(|(t, _)| *t).collect();
            for token in mine {
                self.state.untrack(token);
                self.reject.push((token, seq, call.call_id));
            }
        }
    }

    fn take_outcomes(&mut self) {
        let outcomes = mem::take(&mut *self.state.outcomes.borrow_mut());
        for (seq, outcome) in outcomes {
            self.finish(seq, outcome, false);
        }
    }

    /// Runs `f` for call `seq`, then the job queue until it is empty.
    fn segment(&mut self, ctx: &Ctx<'_>, seq: u64, call_id: u64, f: impl FnOnce() -> rquickjs::Result<()>) {
        let (left, host_left) = self.calls.get(&seq).map(|c| (c.left, c.host_left)).unwrap_or((self.limit, self.limit));
        self.state.begin(seq, call_id, left, host_left);
        self.state.nd_active.set((call_id != LOAD_CALL_ID && self.calls.contains_key(&seq)).then_some(seq));
        let mut failed = f().err().map(|e| error_text(ctx, e));
        loop {
            if self.exhausted.load(Ordering::SeqCst) {
                // Dead before the reply goes out: whoever gets "memory" already sees is_dead().
                self.state.shared.dead.store(true, Ordering::SeqCst);
                let (cur, _) = self.state.current();
                self.finish(cur, Err(EngineError::Memory), false);
                break;
            }
            if self.state.shared.run().closing {
                break;
            }
            let stop = self.state.shared.run().stop.take();
            if stop.is_some() || failed.is_some() {
                // Interrupted, or an error no JavaScript can catch: the running call ends here.
                let err = match (stop, failed.take()) {
                    (Some(Stop::TimeLimit), _) => EngineError::TimeLimit,
                    (Some(Stop::Cancelled), _) => EngineError::Cancelled,
                    (None, Some((message, stack))) => EngineError::Thrown { message, stack, json: None },
                    (None, None) => unreachable!(),
                };
                let (cur, _) = self.state.current();
                self.finish(cur, Err(err), true);
                self.state.restart(self.limit);
            }
            self.take_outcomes();
            match ctx.drain_jobs() {
                Ok(()) if self.state.shared.run().stop.is_none() => break,
                Ok(()) => {}
                Err(e) => {
                    failed = Some(match e.into_value(ctx) {
                        Ok(v) => modules::exception_text(ctx, v),
                        Err(_) => ("The plugin's code failed.".to_string(), None),
                    })
                }
            }
        }
        if let Some(seg) = self.state.end() {
            if let Some(c) = self.calls.get_mut(&seg.seq) {
                c.left = seg.left;
                c.host_left = seg.host_left;
            }
        }
        self.take_outcomes();
        self.state.nd_active.set(None);
    }
}

/// Compiles the prelude and every module of the plugin, in a context that has the compiler and is
/// dropped before any plugin code runs, and installs the loader. Returns the bytecode and the main
/// module's name.
fn compile_all(rt: &Runtime, files: HashMap<String, String>, main: &str) -> Result<(Compiled, String), String> {
    let mut clean = HashMap::new();
    for (name, source) in files {
        let name = modules::clean_name(&name)?;
        if clean.insert(name.clone(), source).is_some() {
            return Err(format!("The plugin has two files named \"{name}\"."));
        }
    }
    let main = modules::clean_name(main)?;
    if !clean.contains_key(&main) {
        return Err(format!("The plugin has no file \"{main}\"."));
    }
    if !modules::is_module(&main) {
        return Err(format!("\"{main}\" is not a JavaScript module (.js or .mjs)."));
    }
    let mut names: Vec<String> = clean.keys().cloned().collect();
    names.sort();
    let sources = Rc::new(clean);
    let compiled: Compiled = Rc::default();
    let compiling = Rc::new(Cell::new(true));
    rt.set_loader(
        FileResolver { names: Rc::new(names.clone()) },
        BytecodeLoader { sources: sources.clone(), compiled: compiled.clone(), compiling: compiling.clone() },
    );
    // The parser compiles regular expression literals, so the compiling context needs the RegExp compiler.
    let compiler = Context::custom::<(intrinsic::Eval, intrinsic::RegExpCompiler)>(rt).map_err(|e| e.to_string())?;
    compiler.with(|ctx| {
        let prelude = modules::compile(&ctx, PRELUDE, PRELUDE_SOURCE);
        compiled.borrow_mut().insert(PRELUDE.to_string(), prelude);
        for name in names.iter().filter(|n| modules::is_module(n)) {
            if compiled.borrow().contains_key(name) {
                continue; // compiled already, as an import of an earlier module
            }
            let result = modules::compile(&ctx, name, &sources[name]);
            compiled.borrow_mut().insert(name.clone(), result);
        }
    });
    drop(compiler);
    compiling.set(false);
    let compiled_ref = compiled.borrow();
    if let Some(Err(e)) = compiled_ref.get(PRELUDE) {
        return Err(format!("The plugin prelude doesn't compile: {e}"));
    }
    if let Some(Err(e)) = compiled_ref.get(&main) {
        return Err(e.clone());
    }
    drop(compiled_ref);
    Ok((compiled, main))
}

/// The functions the prelude reaches Rust through: host (sync), start (async) and done (a call's
/// result).
fn natives<'js>(ctx: &Ctx<'js>, state: &Rc<State>) -> rquickjs::Result<Object<'js>> {
    let native = Object::new(ctx.clone())?;

    let st = state.clone();
    let host = Function::new(
        ctx.clone(),
        move |ctx: Ctx<'js>, name: String, json: String, bufs: Array<'js>| -> rquickjs::Result<Array<'js>> {
            let buffers = read_buffers(&bufs)?;
            let result = match st.host() {
                None => Err(host_error("The plugin is closing.")),
                Some(host) if host.is_async(&name) => {
                    Err(host_error(&format!("\"{name}\" waits for its answer: call it with __hostAsync.")))
                }
                Some(_) if st.host_spent() => Err(host_error(SPENT)),
                Some(host) => {
                    let (seq, call_id) = st.current();
                    st.host_begin();
                    let r = guarded(&name, || {
                        if matches!(name.as_str(), "kernels.run" | "nd.fromImage" | "nd.toImage" | "nd.fromBlob" | "nd.toBlob") {
                            if st.nd_active.get() != Some(seq) {
                                return Err(arrays::action_error(arrays::EXPIRED.into()));
                            }
                            st.nd.borrow_mut().host_call(seq, call_id, host.as_ref(), &name, &json, buffers, &|| st.check_nd())
                        } else {
                            host.call(&name, call_id, &json, buffers)
                        }
                    });
                    st.host_end();
                    r
                }
            };
            answer(&ctx, result)
        },
    )?;
    native.set("host", host)?;

    let st = state.clone();
    let nd = Function::new(
        ctx.clone(),
        move |ctx: Ctx<'js>, op: String, json: String, bufs: Array<'js>| -> rquickjs::Result<Array<'js>> {
            let Some(seq) = st.nd_active.get() else {
                return answer(&ctx, Err(arrays::action_error(arrays::EXPIRED.into())));
            };
            let result = match serde_json::from_str::<Vec<serde_json::Value>>(&json) {
                Ok(args) => st.nd.borrow_mut().run(seq, &op, args, read_buffers(&bufs)?, &|| st.check_nd()),
                Err(_) => Err(arrays::action_error("Invalid ctx.nd arguments.".into())),
            };
            answer(&ctx, result)
        },
    )?;
    native.set("nd", nd)?;

    let st = state.clone();
    let start = Function::new(
        ctx.clone(),
        move |ctx: Ctx<'js>, name: String, json: String, bufs: Array<'js>| -> rquickjs::Result<Value<'js>> {
            let buffers = read_buffers(&bufs)?;
            let Some(host) = st.host() else {
                return Ok(answer(&ctx, Err(host_error("The plugin is closing.")))?.into_value());
            };
            let (seq, call_id) = st.current();
            if !host.is_async(&name) && st.host_spent() {
                return Ok(answer(&ctx, Err(host_error(SPENT)))?.into_value());
            }
            st.host_begin();
            if !host.is_async(&name) {
                let r = guarded(&name, || host.call(&name, call_id, &json, buffers));
                st.host_end();
                return Ok(answer(&ctx, r)?.into_value());
            }
            let token = st.next_token.get();
            st.next_token.set(token + 1);
            st.track(token, seq, call_id);
            let started = guarded(&name, || {
                host.start(&name, call_id, &json, buffers, token);
                Ok((String::new(), Vec::new()))
            });
            st.host_end();
            if let Err(e) = started {
                st.untrack(token);
                return Ok(answer(&ctx, Err(e))?.into_value());
            }
            (token as f64).into_js(&ctx)
        },
    )?;
    native.set("start", start)?;

    let st = state.clone();
    let done = Function::new(
        ctx.clone(),
        move |seq: f64, ok: bool, json: String, bufs: Array<'js>| -> rquickjs::Result<()> {
            let outcome = if ok { Ok((json, read_buffers(&bufs)?)) } else { Err(thrown_from_json(&json)) };
            st.outcomes.borrow_mut().push((seq as u64, outcome));
            Ok(())
        },
    )?;
    native.set("done", done)?;

    let st = state.clone();
    let wasm_has = Function::new(
        ctx.clone(),
        move |name: String| -> rquickjs::Result<bool> {
            Ok(st.wasm.borrow().has(&name))
        },
    )?;
    native.set("wasmHas", wasm_has)?;

    let st = state.clone();
    let wasm_compile = Function::new(
        ctx.clone(),
        move |ctx: Ctx<'js>, name: String, bytes: TypedArray<'js, u8>| -> rquickjs::Result<()> {
            // SAFETY: bytes are copied out before any JS runs again.
            let slice = unsafe { bytes.as_bytes() }.unwrap_or(&[]).to_vec();
            match st.wasm.borrow_mut().compile(&name, &slice, &st.shared) {
                Ok(()) => Ok(()),
                Err(e) => Err(wasm_throw(&ctx, e)),
            }
        },
    )?;
    native.set("wasmCompile", wasm_compile)?;

    let st = state.clone();
    let wasm_call = Function::new(
        ctx.clone(),
        move |ctx: Ctx<'js>, name: String, export: String, input: TypedArray<'js, u8>, opts_json: String| -> rquickjs::Result<ArrayBuffer<'js>> {
            // SAFETY: bytes are copied out before entering Wasmtime.
            let input_vec = unsafe { input.as_bytes() }.unwrap_or(&[]).to_vec();
            let qjs_used = st.alloc_used.load(Ordering::Relaxed);
            let max_output = st.memory_limit.saturating_sub(qjs_used);
            match st.wasm.borrow_mut().call(&name, &export, &input_vec, &opts_json, max_output, &st.shared) {
                Ok(out) => ArrayBuffer::new_copy(ctx.clone(), &out),
                Err(e) => Err(wasm_throw(&ctx, e)),
            }
        },
    )?;
    native.set("wasmCall", wasm_call)?;

    let st = state.clone();
    let wasm_drop = Function::new(
        ctx.clone(),
        move |name: String| -> rquickjs::Result<bool> {
            Ok(st.wasm.borrow_mut().drop_module(&name))
        },
    )?;
    native.set("wasmDrop", wasm_drop)?;

    Ok(native)
}

fn wasm_throw(ctx: &Ctx<'_>, err: WasmError) -> rquickjs::Error {
    let msg = err.message();
    match err {
        WasmError::Interrupted(_) => Exception::throw_internal(ctx, &msg),
        WasmError::MemoryLimit(_) | WasmError::OutputLimit(_) => Exception::throw_range(ctx, &msg),
        WasmError::Invalid(_) | WasmError::ModuleError(_) | WasmError::Trap(_) => {
            Exception::throw_message(ctx, &msg)
        }
    }
}

/// [ok, json, [ArrayBuffer...]] for the prelude.
fn answer<'js>(ctx: &Ctx<'js>, result: Result<(String, Buffers), HostError>) -> rquickjs::Result<Array<'js>> {
    let out = Array::new(ctx.clone())?;
    match result {
        Ok((json, buffers)) => {
            out.set(0, true)?;
            out.set(1, json)?;
            out.set(2, make_buffers(ctx, buffers)?)?;
        }
        Err(e) => {
            out.set(0, false)?;
            out.set(1, host_error_json(&e))?;
            out.set(2, Array::new(ctx.clone())?)?;
        }
    }
    Ok(out)
}

/// Runs a host function; a panic in it (a bug in the app) fails only that host call.
fn guarded(name: &str, f: impl FnOnce() -> Result<(String, Buffers), HostError>) -> Result<(String, Buffers), HostError> {
    catch_unwind(AssertUnwindSafe(f))
        .unwrap_or_else(|_| Err(host_error(&format!("The app failed while doing \"{name}\" for the plugin."))))
}

fn host_error(message: &str) -> HostError {
    HostError { message: message.to_string(), json: None }
}

/// {"message", ...fields}. A HostError with `json` always arrives as an ActionError, so it gets a
/// code when its fields have none.
fn host_error_json(e: &HostError) -> String {
    let mut obj = serde_json::Map::new();
    if let Some(json) = &e.json {
        if let Ok(serde_json::Value::Object(fields)) = serde_json::from_str(json) {
            obj = fields;
        }
        if !["code", "fix", "field", "status"].iter().any(|k| obj.get(*k).is_some_and(|v| !v.is_null())) {
            obj.insert("code".into(), "bad_request".into());
        }
    }
    obj.insert("message".into(), e.message.clone().into());
    serde_json::Value::Object(obj).to_string()
}

fn thrown(message: &str) -> EngineError {
    EngineError::Thrown { message: message.to_string(), stack: None, json: None }
}

fn thrown_from_json(json: &str) -> EngineError {
    let v: serde_json::Value = serde_json::from_str(json).unwrap_or(serde_json::Value::Null);
    let text = |k: &str| v.get(k).and_then(|s| s.as_str()).map(str::to_string);
    EngineError::Thrown {
        message: text("message").unwrap_or_else(|| "The plugin failed.".into()),
        stack: text("stack"),
        json: text("error"),
    }
}

fn error_text(ctx: &Ctx<'_>, e: rquickjs::Error) -> (String, Option<String>) {
    match e {
        rquickjs::Error::Exception => modules::exception_text(ctx, ctx.catch()),
        e => (e.to_string(), None),
    }
}

/// Engine-allocated ArrayBuffers (copied into the runtime's memory, so they count against its limit).
fn make_buffers<'js>(ctx: &Ctx<'js>, buffers: Buffers) -> rquickjs::Result<Array<'js>> {
    let out = Array::new(ctx.clone())?;
    for (i, b) in buffers.iter().enumerate() {
        out.set(i, ArrayBuffer::new_copy(ctx.clone(), b)?)?;
    }
    Ok(out)
}

fn read_buffers(arr: &Array<'_>) -> rquickjs::Result<Buffers> {
    let mut out = Vec::with_capacity(arr.len());
    for v in arr.iter::<Value>() {
        let view = TypedArray::<u8>::from_value(v?)?;
        // SAFETY: the bytes are copied before any JavaScript runs again.
        let bytes = unsafe { view.as_bytes() }.unwrap_or(&[]);
        out.push(bytes.to_vec());
    }
    Ok(out)
}
