//! Pure-compute WebAssembly sandbox (Wasmtime + Cranelift JIT) for Polysprite plugins.
//!
//! Security & resource invariants:
//! - Pure compute ONLY: zero WASI, zero host imports (`module.imports()` must be empty).
//! - Compiled modules are cached per plugin engine (at most `MAX_MODULES`, together at most
//!   `MAX_WASM_BYTES` of `.wasm`; compiled code is ~3.5x that); each call runs
//!   in a fresh, isolated `Store` + `Instance` so no linear-memory state leaks across calls.
//! - Linear memory is hard-capped per call via `ResourceLimiter` at `MEMORY_LIMIT`, apart from the
//!   JavaScript heap's limit; the output is copied into that heap, so it must fit in what the heap has left.
//!   The limits only stop runaway plugins: one plugin at its worst (JS heap, a call's memory, compiled
//!   code) stays near 1.5 GB, well inside the app's 8 GB minimum.
//! - Deterministic timeout & Stop-button cancellation via Wasmtime epoch interruption:
//!   `Engine::cancel` / `Engine::close` immediately increment the epoch; a lazy condvar watchdog
//!   thread increments the epoch if the active call's deadline expires.
//!
//! Flat binary ABI exported by a `.wasm` module:
//! - `memory`: linear memory (single memory, no threads)
//! - `alloc(size: i32) -> i32`: allocates `size` bytes in linear memory, returning pointer (0 on OOM)
//! - `<export>(in_ptr: i32, in_len: i32, opts_ptr: i32, opts_len: i32) -> i64`:
//!     Packed return value:
//!     - bit 63 == 0 (non-negative): success! `ptr = ret as u32`, `len = ((ret as u64) >> 32) as u32`.
//!     - bit 63 == 1 (negative): module error! `ptr = ret as u32`,
//!       `len = (((ret as u64) >> 32) & 0x7FFF_FFFF) as u32` points to UTF-8 error text.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use wasmtime::{Config, Engine as WasmEngine, ExternType, Instance, Module, OptLevel, ResourceLimiter, Store, Trap, ValType};

use crate::{Shared, Stop};

pub(crate) const MAX_MODULES: usize = 16;
/// The `.wasm` bytes one plugin may have loaded at once, all modules together.
pub(crate) const MAX_WASM_BYTES: usize = 64 << 20;
/// The linear memory one call may grow to.
pub(crate) const MEMORY_LIMIT: usize = 1 << 30;
const MAX_WASM_STACK: usize = 1 << 20;
const MAX_TABLES: usize = 2;
const MAX_TABLE_ELEMENTS: usize = 10_000;
const MEMORY_RESERVATION: u64 = 64 << 20;
const MEMORY_GUARD_SIZE: u64 = 64 << 10;

#[derive(Debug)]
pub(crate) enum WasmError {
    Invalid(String),
    MemoryLimit(usize),
    OutputLimit(usize),
    Interrupted(Option<Stop>),
    ModuleError(String),
    Trap(String),
}

impl WasmError {
    pub fn message(&self) -> String {
        match self {
            WasmError::Invalid(m) | WasmError::ModuleError(m) | WasmError::Trap(m) => m.clone(),
            WasmError::MemoryLimit(limit) => {
                let mb = (*limit as f64) / (1024.0 * 1024.0);
                format!("WASM module exceeded its memory limit ({mb:.1} MB).")
            }
            WasmError::OutputLimit(len) => {
                let mb = (*len as f64) / (1024.0 * 1024.0);
                format!("The WASM output ({mb:.1} MB) is larger than the plugin's memory has room for.")
            }
            WasmError::Interrupted(Some(Stop::TimeLimit)) => "The plugin took too long.".into(),
            WasmError::Interrupted(Some(Stop::Cancelled)) => "Stopped.".into(),
            WasmError::Interrupted(None) => "The plugin is closing.".into(),
        }
    }
}

struct Limiter {
    max_memory: usize,
    hit_memory_limit: bool,
}

impl ResourceLimiter for Limiter {
    fn memory_growing(&mut self, _current: usize, desired: usize, _maximum: Option<usize>) -> wasmtime::Result<bool> {
        if desired > self.max_memory {
            self.hit_memory_limit = true;
            return Ok(false);
        }
        Ok(true)
    }

    fn table_growing(&mut self, _current: usize, desired: usize, _maximum: Option<usize>) -> wasmtime::Result<bool> {
        Ok(desired <= MAX_TABLE_ELEMENTS)
    }

    fn instances(&self) -> usize {
        1
    }

    fn tables(&self) -> usize {
        MAX_TABLES
    }

    fn memories(&self) -> usize {
        1
    }
}

struct WatchdogState {
    deadline: Option<Instant>,
    gen: u64,
    shutdown: bool,
}

struct Watchdog {
    state: Arc<(Mutex<WatchdogState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl Watchdog {
    fn spawn(shared: Arc<Shared>, engine: WasmEngine) -> Result<Self, WasmError> {
        let state = Arc::new((
            Mutex::new(WatchdogState { deadline: None, gen: 0, shutdown: false }),
            Condvar::new(),
        ));
        let st = state.clone();
        let handle = thread::Builder::new()
            .name("plugin-wasm-watchdog".into())
            .spawn(move || {
                let (lock, cv) = &*st;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if guard.shutdown {
                        return;
                    }
                    let Some(deadline) = guard.deadline else {
                        guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        continue;
                    };
                    let gen = guard.gen;
                    let now = Instant::now();
                    if now >= deadline {
                        guard.deadline = None;
                        drop(guard);
                        trigger_timeout(&shared, &engine);
                        guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                    let wait = deadline.saturating_duration_since(now).min(Duration::from_secs(60));
                    let (g, _) = cv.wait_timeout(guard, wait).unwrap_or_else(|e| e.into_inner());
                    guard = g;
                    if !guard.shutdown && guard.gen == gen && guard.deadline == Some(deadline) && Instant::now() >= deadline {
                        guard.deadline = None;
                        drop(guard);
                        trigger_timeout(&shared, &engine);
                        guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    }
                }
            })
            .map_err(|e| WasmError::Invalid(format!("Failed to start WASM watchdog: {e}")))?;
        Ok(Watchdog { state, handle: Some(handle) })
    }

    fn arm(&self, deadline: Option<Instant>) -> ArmGuard<'_> {
        let (lock, cv) = &*self.state;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        g.gen = g.gen.wrapping_add(1);
        g.deadline = deadline;
        cv.notify_one();
        ArmGuard { watchdog: self, gen: g.gen }
    }
}

struct ArmGuard<'a> {
    watchdog: &'a Watchdog,
    gen: u64,
}

impl Drop for ArmGuard<'_> {
    fn drop(&mut self) {
        let (lock, _cv) = &*self.watchdog.state;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        if g.gen == self.gen {
            g.deadline = None;
        }
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.state;
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g.shutdown = true;
            g.deadline = None;
            cv.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn trigger_timeout(shared: &Shared, engine: &WasmEngine) {
    {
        let mut run = shared.run();
        if run.stop.is_none() {
            run.stop = Some(Stop::TimeLimit);
        }
    }
    engine.increment_epoch();
}

pub(crate) struct WasmRuntime {
    modules: HashMap<String, (Module, usize)>,
    watchdog: Option<Watchdog>,
}

impl WasmRuntime {
    pub fn new() -> Self {
        WasmRuntime { modules: HashMap::new(), watchdog: None }
    }

    fn ensure_engine(&mut self, shared: &Arc<Shared>) -> Result<WasmEngine, WasmError> {
        if let Some(engine) = shared.wasm_engine.get() {
            return Ok(engine.clone());
        }
        let mut cfg = Config::new();
        cfg.cranelift_opt_level(OptLevel::Speed);
        cfg.epoch_interruption(true);
        cfg.max_wasm_stack(MAX_WASM_STACK);
        cfg.wasm_multi_memory(false);
        cfg.wasm_gc(false);
        cfg.memory_reservation(MEMORY_RESERVATION);
        cfg.memory_guard_size(MEMORY_GUARD_SIZE);
        let engine = WasmEngine::new(&cfg)
            .map_err(|e| WasmError::Invalid(format!("Could not start WASM engine: {e}")))?;
        let _ = shared.wasm_engine.set(engine.clone());
        Ok(shared.wasm_engine.get().cloned().unwrap_or(engine))
    }

    fn ensure_watchdog(&mut self, shared: &Arc<Shared>, engine: &WasmEngine) -> Result<&Watchdog, WasmError> {
        if self.watchdog.is_none() {
            self.watchdog = Some(Watchdog::spawn(shared.clone(), engine.clone())?);
        }
        Ok(self.watchdog.as_ref().unwrap())
    }

    pub fn has(&self, name: &str) -> bool {
        self.modules.contains_key(name)
    }

    pub fn drop_module(&mut self, name: &str) -> bool {
        self.modules.remove(name).is_some()
    }

    pub fn close(&mut self) {
        self.watchdog = None;
        self.modules.clear();
    }

    pub fn compile(&mut self, name: &str, bytes: &[u8], shared: &Arc<Shared>) -> Result<(), WasmError> {
        if name.is_empty() || name.len() > 200 {
            return Err(WasmError::Invalid("Invalid WASM module name.".into()));
        }
        if bytes.is_empty() {
            return Err(WasmError::Invalid(format!("WASM module \"{name}\" is empty.")));
        }
        let others: usize = self.modules.iter().filter(|(n, _)| n.as_str() != name).map(|(_, (_, len))| len).sum();
        if others + bytes.len() > MAX_WASM_BYTES {
            return Err(WasmError::Invalid(format!(
                "A plugin's loaded WASM modules may total at most {} MB; \"{name}\" would go past that. Drop one with ctx.wasm.drop first.",
                MAX_WASM_BYTES >> 20
            )));
        }
        if !self.modules.contains_key(name) && self.modules.len() >= MAX_MODULES {
            return Err(WasmError::Invalid(format!(
                "A plugin may load at most {MAX_MODULES} WASM modules at once."
            )));
        }
        let engine = self.ensure_engine(shared)?;
        let module = Module::new(&engine, bytes)
            .map_err(|e| WasmError::Invalid(format!("WASM module \"{name}\" failed to compile: {e}")))?;

        // Pure compute only: zero imports allowed (no WASI, no OS/filesystem/network/host imports).
        if let Some(imp) = module.imports().next() {
            return Err(WasmError::Invalid(format!(
                "WASM module \"{name}\" imports \"{}.{}\"; Polysprite WASM modules must be pure compute with zero imports.",
                imp.module(),
                imp.name()
            )));
        }

        // Validate required flat ABI exports up front.
        let mut has_memory = false;
        let mut has_alloc = false;
        for exp in module.exports() {
            match (exp.name(), exp.ty()) {
                ("memory", ExternType::Memory(_)) => has_memory = true,
                ("alloc", ExternType::Func(f)) => {
                    let params: Vec<ValType> = f.params().collect();
                    let results: Vec<ValType> = f.results().collect();
                    if matches!(params.as_slice(), [ValType::I32]) && matches!(results.as_slice(), [ValType::I32]) {
                        has_alloc = true;
                    }
                }
                _ => {}
            }
        }
        if !has_memory {
            return Err(WasmError::Invalid(format!(
                "WASM module \"{name}\" must export linear memory \"memory\"."
            )));
        }
        if !has_alloc {
            return Err(WasmError::Invalid(format!(
                "WASM module \"{name}\" must export \"alloc(i32) -> i32\"."
            )));
        }

        self.modules.insert(name.to_string(), (module, bytes.len()));
        Ok(())
    }

    pub fn call(
        &mut self,
        name: &str,
        export: &str,
        input: &[u8],
        opts_json: &str,
        max_output: usize,
        shared: &Arc<Shared>,
    ) -> Result<Vec<u8>, WasmError> {
        let Some(module) = self.modules.get(name).map(|(m, _)| m.clone()) else {
            return Err(WasmError::Invalid(format!("WASM module \"{name}\" is not loaded.")));
        };
        if input.len() > i32::MAX as usize || opts_json.len() > i32::MAX as usize {
            return Err(WasmError::MemoryLimit(MEMORY_LIMIT));
        }
        if input.len().saturating_add(opts_json.len()) > MEMORY_LIMIT {
            return Err(WasmError::MemoryLimit(MEMORY_LIMIT));
        }

        let engine = self.ensure_engine(shared)?;
        let mut store = Store::new(&engine, Limiter { max_memory: MEMORY_LIMIT, hit_memory_limit: false });
        store.limiter(|s| s);
        // Capture current epoch BEFORE checking shared.run() so cancel/close cannot race past us.
        store.set_epoch_deadline(1);

        let deadline = {
            let mut run = shared.run();
            if run.closing {
                return Err(WasmError::Interrupted(None));
            }
            if let Some(stop) = run.stop {
                return Err(WasmError::Interrupted(Some(stop)));
            }
            if let Some(d) = run.deadline {
                if Instant::now() >= d {
                    run.stop = Some(Stop::TimeLimit);
                    return Err(WasmError::Interrupted(Some(Stop::TimeLimit)));
                }
            }
            run.deadline
        };

        let watchdog = self.ensure_watchdog(shared, &engine)?;
        let _arm = watchdog.arm(deadline);

        let instance = match Instance::new(&mut store, &module, &[]) {
            Ok(inst) => inst,
            Err(e) => return Err(classify_err(&store, shared, e)),
        };

        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or_else(|| WasmError::Invalid(format!("WASM module \"{name}\" has no \"memory\" export.")))?;
        let alloc = instance
            .get_typed_func::<i32, i32>(&mut store, "alloc")
            .map_err(|_| WasmError::Invalid(format!("WASM module \"{name}\" has invalid \"alloc\" export.")))?;
        let entry = instance
            .get_typed_func::<(i32, i32, i32, i32), i64>(&mut store, export)
            .map_err(|_| {
                WasmError::Invalid(format!(
                    "WASM module \"{name}\" has no export \"{export}(i32, i32, i32, i32) -> i64\"."
                ))
            })?;

        let in_ptr = write_guest(&mut store, &memory, &alloc, input, shared)?;
        let opts_ptr = write_guest(&mut store, &memory, &alloc, opts_json.as_bytes(), shared)?;

        let packed = match entry.call(&mut store, (in_ptr, input.len() as i32, opts_ptr, opts_json.len() as i32)) {
            Ok(v) => v,
            Err(e) => return Err(classify_err(&store, shared, e)),
        };

        let is_err = packed < 0;
        let out_ptr = (packed as u32) as usize;
        let out_len = (((packed as u64) >> 32) & 0x7FFF_FFFF) as usize;

        if out_len > max_output {
            return Err(WasmError::OutputLimit(out_len));
        }
        let mem = memory.data(&store);
        let end = out_ptr.checked_add(out_len).ok_or_else(|| {
            WasmError::Trap(format!("WASM export \"{export}\" returned an out-of-bounds slice."))
        })?;
        if end > mem.len() {
            return Err(WasmError::Trap(format!(
                "WASM export \"{export}\" returned slice {out_ptr}..{end} past linear memory ({} bytes).",
                mem.len()
            )));
        }
        let slice = &mem[out_ptr..end];
        if is_err {
            return Err(WasmError::ModuleError(String::from_utf8_lossy(slice).into_owned()));
        }
        Ok(slice.to_vec())
    }
}

fn write_guest(
    store: &mut Store<Limiter>,
    memory: &wasmtime::Memory,
    alloc: &wasmtime::TypedFunc<i32, i32>,
    bytes: &[u8],
    shared: &Shared,
) -> Result<i32, WasmError> {
    if bytes.is_empty() {
        return Ok(0);
    }
    let ptr = match alloc.call(&mut *store, bytes.len() as i32) {
        Ok(p) => p,
        Err(e) => return Err(classify_err(store, shared, e)),
    };
    if ptr == 0 {
        return Err(WasmError::MemoryLimit(store.data().max_memory));
    }
    let start = (ptr as u32) as usize;
    let end = start.checked_add(bytes.len()).ok_or_else(|| {
        WasmError::Trap("WASM alloc() returned an out-of-bounds pointer.".into())
    })?;
    let mem = memory.data_mut(store);
    if end > mem.len() {
        return Err(WasmError::Trap(format!(
            "WASM alloc({}) returned pointer {} past linear memory ({} bytes).",
            bytes.len(),
            start,
            mem.len()
        )));
    }
    mem[start..end].copy_from_slice(bytes);
    Ok(ptr)
}

fn classify_err(store: &Store<Limiter>, shared: &Shared, err: wasmtime::Error) -> WasmError {
    if let Some(Trap::Interrupt) = err.downcast_ref::<Trap>() {
        let run = shared.run();
        if run.closing {
            return WasmError::Interrupted(None);
        }
        return WasmError::Interrupted(run.stop.or(Some(Stop::TimeLimit)));
    }
    if store.data().hit_memory_limit {
        return WasmError::MemoryLimit(store.data().max_memory);
    }
    let msg = err.to_string();
    if msg.contains("memory minimum size") && msg.contains("exceeds") {
        return WasmError::MemoryLimit(store.data().max_memory);
    }
    WasmError::Trap(format!("WASM trapped: {msg}"))
}
