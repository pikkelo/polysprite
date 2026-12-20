//! Everything an app window needs besides the window: the command-line modes and the supervision of
//! the GPU worker and studio server processes. The desktop shell (`src/main.rs`) and the SteamOS /
//! Linux shell (`cef/`) both run this code.

#[cfg(windows)]
mod win_job;

use crate::studio::enginelog::replace_ci;
use crate::{infer, studio};

use serde::Serialize;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEFAULT_PORT: u16 = 7865;
const LOG_RING_CAP: usize = 180;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// The app's engine: the GPU worker and studio server processes behind the window.
#[derive(Clone)]
pub struct Engine(Arc<Mutex<EngineShared>>);

impl Engine {
    /// Starts the processes, stopping any already running (the startup page's Retry).
    pub fn start() -> Engine {
        let engine = Engine(Arc::new(Mutex::new(EngineShared::new())));
        spawn_engine(&engine.0);
        engine
    }

    pub fn restart(&self) -> EngineStatus {
        spawn_engine(&self.0)
    }

    pub fn owns_port(&self, port: u16) -> bool {
        port != 0 && self.0.lock().is_ok_and(|state| state.port == port && state.running)
    }

    pub fn status(&self) -> EngineStatus {
        match self.0.lock() {
            Ok(g) => g.snapshot(),
            Err(_) => EngineStatus {
                port: 0,
                running: false,
                ready: false,
                exit_code: None,
                error: Some("Internal state lock poisoned".to_string()),
                root_dir: None,
                log_tail: String::new(),
            },
        }
    }

    pub fn stop(&self) {
        if let Ok(mut g) = self.0.lock() {
            g.stop_child();
        }
    }
}

/// The user's folders and account as placeholders, for what the startup page shows and copies.
fn scrub_user_paths(text: &str, root: Option<&str>) -> String {
    let mut pats: Vec<(String, &str)> = Vec::new();
    if let Some(r) = root {
        pats.push((r.trim_start_matches(r"\\?\").to_string(), "<app>"));
    } else if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            pats.push((dir.display().to_string().trim_start_matches(r"\\?\").to_string(), "<app>"));
        }
    }
    for key in ["USERPROFILE", "HOME"] {
        if let Ok(h) = std::env::var(key) {
            pats.push((h, "%USERPROFILE%"));
        }
    }
    pats.retain(|(p, _)| p.trim_end_matches(['\\', '/']).len() >= 4);
    pats.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    let mut out = text.to_string();
    for (p, tag) in &pats {
        let p = p.trim_end_matches(['\\', '/']);
        for variant in [p.to_string(), p.replace('\\', "/"), p.replace('/', "\\"), p.replace('\\', r"\\")] {
            out = replace_ci(&out, &variant, tag, false);
        }
    }
    for (key, tag) in [("USERNAME", "<user>"), ("COMPUTERNAME", "<host>")] {
        if let Ok(v) = std::env::var(key) {
            if v.len() >= 3 {
                out = replace_ci(&out, &v, tag, true);
            }
        }
    }
    out
}

/// What the startup page shows (`app/ui/js/boot.js`).
#[derive(Clone, Serialize)]
pub struct EngineStatus {
    pub port: u16,
    pub running: bool,
    pub ready: bool,
    pub exit_code: Option<i32>,
    pub error: Option<String>,
    pub root_dir: Option<String>,
    pub log_tail: String,
}

struct EngineShared {
    run_id: u64,
    port: u16,
    running: bool,
    ready: bool,
    exit_code: Option<i32>,
    error: Option<String>,
    root_dir: Option<String>,
    log_lines: VecDeque<String>,
    child: Option<Child>,
    #[cfg(windows)]
    job: Option<win_job::JobGuard>,
}

impl EngineShared {
    fn new() -> Self {
        #[cfg(windows)]
        let job = win_job::JobGuard::new_kill_on_close().ok();

        Self {
            run_id: 0,
            port: 0,
            running: false,
            ready: false,
            exit_code: None,
            error: None,
            root_dir: None,
            log_lines: VecDeque::with_capacity(LOG_RING_CAP),
            child: None,
            #[cfg(windows)]
            job,
        }
    }

    fn push_log(&mut self, line: String) {
        if self.log_lines.len() >= LOG_RING_CAP {
            self.log_lines.pop_front();
        }
        self.log_lines.push_back(line);
    }

    fn snapshot(&self) -> EngineStatus {
        let mut log_tail = String::new();
        for (i, line) in self.log_lines.iter().enumerate() {
            if i > 0 {
                log_tail.push('\n');
            }
            log_tail.push_str(line);
        }
        // ENGINE-LOG: the engine's own output is already redacted; the shell's lines carry the
        // app paths, so the boot screen and Copy Log get them placeholdered too.
        let root = self.root_dir.as_deref();
        let scrub = |s: &str| scrub_user_paths(s, root);
        EngineStatus {
            port: self.port,
            running: self.running,
            ready: self.ready,
            exit_code: self.exit_code,
            error: self.error.as_deref().map(scrub),
            root_dir: self.root_dir.as_deref().map(scrub),
            log_tail: scrub(&log_tail),
        }
    }

    /// A killed studio can't remove its port file (`<data>/studio.port`): the shell does.
    fn forget_port_file(&self, studio_pid: u32) {
        if let Some(root) = self.root_dir.as_deref() {
            let data_dir = studio::portfile::data_dir_for_root(Path::new(root));
            studio::portfile::remove_if_pid(&data_dir, studio_pid);
        }
    }

    fn stop_child(&mut self) {
        if let Some(mut child) = self.child.take() {
            let pid = child.id();
            // Ask it to stop (closing its stdin), so open pages and agents hear `bye`; kill it if it
            // hasn't stopped after a moment.
            drop(child.stdin.take());
            let t0 = std::time::Instant::now();
            while t0.elapsed() < STUDIO_STOP_GRACE && matches!(child.try_wait(), Ok(None)) {
                std::thread::sleep(Duration::from_millis(50));
            }
            let _ = child.kill();
            let _ = child.wait();
            self.forget_port_file(pid);
        }
        self.running = false;
    }
}

fn pick_free_port() -> Result<u16, String> {
    // POLYSPRITE_PORT overrides the preferred port (falls back to an ephemeral one if busy).
    let preferred = std::env::var("POLYSPRITE_PORT")
        .ok()
        .and_then(|v| v.trim().parse::<u16>().ok())
        .filter(|p| *p > 0)
        .unwrap_or(DEFAULT_PORT);
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", preferred)) {
        let port = listener.local_addr().map(|a| a.port()).unwrap_or(preferred);
        drop(listener);
        return Ok(port);
    }

    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("Failed to bind local port on 127.0.0.1: {}", e))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to read ephemeral port: {}", e))?
        .port();
    drop(listener);
    Ok(port)
}

fn has_app_root(dir: &Path) -> bool {
    dir.join("app").join("ui").join("index.html").is_file()
}

fn find_app_root() -> Result<PathBuf, String> {
    let mut searched = Vec::new();

    if let Ok(env_root) = std::env::var("POLYSPRITE_ROOT") {
        let trimmed = env_root.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if has_app_root(&p) {
                return Ok(p);
            }
            searched.push(format!("POLYSPRITE_ROOT={}", p.display()));
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1) {
            if has_app_root(anc) {
                return Ok(anc.to_path_buf());
            }
            let res_dir = anc.join("resources");
            if has_app_root(&res_dir) {
                return Ok(res_dir);
            }
            let up_dir = anc.join("resources").join("_up_");
            if has_app_root(&up_dir) {
                return Ok(up_dir);
            }
        }
        searched.push(format!("ancestors of exe ({})", exe.display()));
    }

    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if has_app_root(anc) {
                return Ok(anc.to_path_buf());
            }
        }
        searched.push(format!("ancestors of cwd ({})", cwd.display()));
    }

    Err(format!(
        "Could not find Polysprite UI assets (app/ui/index.html).\n\
         Keep polysprite next to app/ and runtime/, or set POLYSPRITE_ROOT.\n\
         Searched: {}",
        searched.join(", ")
    ))
}

fn probe_health(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(140)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(220)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(140)));

    let req = format!(
        "GET /api/health HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }

    let mut buf = [0u8; 1024];
    let mut resp = Vec::with_capacity(512);
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                resp.extend_from_slice(&buf[..n]);
                if resp.len() >= 4096 {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    let text = String::from_utf8_lossy(&resp);
    let mut lines = text.lines();
    let Some(status_line) = lines.next() else {
        return false;
    };
    (status_line.contains(" 200 ") || status_line.ends_with(" 200")) && text.contains("\"ok\"")
}

fn pipe_reader_thread<R: Read + Send + 'static>(
    reader: R,
    prefix: &'static str,
    run_id: u64,
    shared: Arc<Mutex<EngineShared>>,
) {
    std::thread::spawn(move || {
        let buf = BufReader::new(reader);
        for line_res in buf.lines() {
            let Ok(line) = line_res else {
                break;
            };
            let Ok(mut guard) = shared.lock() else {
                break;
            };
            if guard.run_id != run_id {
                break;
            }
            if prefix.is_empty() {
                guard.push_log(line);
            } else {
                guard.push_log(format!("{} {}", prefix, line));
            }
        }
    });
}

/// How the shell starts the studio server. Kept for restarts, so a restarted studio keeps the same
/// port (the window's URL stays valid); `InferClient` lazily supervises the local GPU worker.
#[derive(Clone)]
struct StudioLaunch {
    root: PathBuf,
    port: u16,
}

/// A studio that stops sooner than this after starting counts as a quick crash.
const STUDIO_QUICK_EXIT: Duration = Duration::from_secs(30);
/// How long a studio asked to stop gets before it is killed.
const STUDIO_STOP_GRACE: Duration = Duration::from_secs(4);
/// After this many quick crashes in a row the shell stops restarting and shows the error.
const STUDIO_MAX_QUICK_EXITS: u32 = 5;

fn spawn_studio(
    launch: &StudioLaunch,
    run_id: u64,
    shared: &Arc<Mutex<EngineShared>>,
    guard: &mut EngineShared,
) -> Result<Child, String> {
    let exe = std::env::current_exe()
        .map_err(|e| format!("Could not find polysprite.exe to start the studio: {}", e))?;
    let mut cmd = Command::new(&exe);
    cmd.arg("--studio-server")
        .arg("--port")
        .arg(launch.port.to_string())
        .env("POLYSPRITE_ROOT", &launch.root)
        // the studio stops cleanly (event streams say bye, the port file goes) when this pipe closes
        .env(studio::server::EXIT_ON_STDIN_EOF_ENV, "1")
        .current_dir(&launch.root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start the studio server: {}", e))?;
    #[cfg(windows)]
    {
        if guard.job.is_none() {
            if let Ok(j) = win_job::JobGuard::new_kill_on_close() {
                guard.job = Some(j);
            }
        }
        if let Some(ref job) = guard.job {
            let _ = job.assign(&child);
        }
    }
    #[cfg(not(windows))]
    let _ = &guard;
    if let Some(out) = child.stdout.take() {
        pipe_reader_thread(out, "[studio]", run_id, Arc::clone(shared));
    }
    if let Some(err) = child.stderr.take() {
        pipe_reader_thread(err, "[studio]", run_id, Arc::clone(shared));
    }
    Ok(child)
}

fn describe_exit(code: Option<i32>) -> String {
    match code {
        // Windows exception codes (0xC0000005 access violation, 0xC0000409 abort ...)
        Some(c) if (c as u32) >= 0xC000_0000 => format!("exit code {:#010X}", c as u32),
        Some(c) => format!("exit code {}", c),
        None => "no exit code".to_string(),
    }
}

/// Watches the studio child and restarts it when it stops, on the same port, with a growing pause
/// (0.5 s, 1 s, 2 s, 4 s, 8 s). After `STUDIO_MAX_QUICK_EXITS` quick crashes in a row it gives up and
/// reports why, and Retry starts everything again. Ends when the shell stops or restarts the engine.
fn watch_studio(launch: StudioLaunch, run_id: u64, shared: Arc<Mutex<EngineShared>>) {
    let mut started = std::time::Instant::now();
    let mut quick_exits: u32 = 0;
    loop {
        std::thread::sleep(Duration::from_millis(250));
        let code = {
            let Ok(mut g) = shared.lock() else {
                return;
            };
            if g.run_id != run_id || !g.running {
                return;
            }
            match g.child.as_mut().map(|c| c.try_wait()) {
                None => return,
                Some(Ok(None)) => continue,
                Some(Ok(Some(status))) => status.code(),
                Some(Err(_)) => None,
            }
        };
        let ran = started.elapsed();
        quick_exits = if ran < STUDIO_QUICK_EXIT { quick_exits + 1 } else { 1 };
        {
            let Ok(mut g) = shared.lock() else {
                return;
            };
            if g.run_id != run_id || !g.running {
                return;
            }
            if let Some(pid) = g.child.take().map(|c| c.id()) {
                g.forget_port_file(pid);
            }
            g.ready = false;
            g.exit_code = code;
            g.push_log(format!(
                "[shell] The studio server stopped ({}) after {:.0} s",
                describe_exit(code),
                ran.as_secs_f64()
            ));
            if quick_exits >= STUDIO_MAX_QUICK_EXITS {
                let why = format!(
                    "The studio server stopped {} times in a row, each time within {} s of starting \
                     (last: {}). Not restarting it again. Details are in logs\\engine.log and logs\\crash.log.",
                    quick_exits,
                    STUDIO_QUICK_EXIT.as_secs(),
                    describe_exit(code)
                );
                g.push_log(format!("[shell] {}", why));
                g.error = Some(why);
                g.running = false;
                return;
            }
        }
        let pause = Duration::from_millis(500u64 << (quick_exits.saturating_sub(1).min(4)));
        std::thread::sleep(pause);
        // The old process is gone; give the OS a moment to free the port before reusing it.
        for _ in 0..25 {
            if TcpListener::bind(("127.0.0.1", launch.port)).is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        let Ok(mut g) = shared.lock() else {
            return;
        };
        if g.run_id != run_id || !g.running {
            return;
        }
        match spawn_studio(&launch, run_id, &shared, &mut g) {
            Ok(child) => {
                g.push_log(format!(
                    "[shell] Restarted the studio server on http://127.0.0.1:{} (pid {})",
                    launch.port,
                    child.id()
                ));
                g.child = Some(child);
                g.exit_code = None;
                started = std::time::Instant::now();
            }
            Err(e) => {
                g.push_log(format!("[shell] {}", e));
                g.error = Some(e);
                g.running = false;
                return;
            }
        }
    }
}

fn spawn_engine(shared: &Arc<Mutex<EngineShared>>) -> EngineStatus {
    let mut guard = shared.lock().unwrap();
    guard.stop_child();
    guard.run_id = guard.run_id.wrapping_add(1);
    let run_id = guard.run_id;

    guard.port = 0;
    guard.running = false;
    guard.ready = false;
    guard.exit_code = None;
    guard.error = None;
    guard.root_dir = None;
    guard.log_lines.clear();

    let root = match find_app_root() {
        Ok(r) => r,
        Err(e) => {
            guard.error = Some(e);
            return guard.snapshot();
        }
    };
    guard.root_dir = Some(root.display().to_string());

    let port = match pick_free_port() {
        Ok(p) => p,
        Err(e) => {
            guard.error = Some(e);
            return guard.snapshot();
        }
    };
    guard.port = port;

    // The studio server runs as a child process (`polysprite --studio-server --port <P>`), so a crash
    // in it ends the studio, not the window. `watch_studio` restarts it on the same port, and
    // `InferClient` lazily spawns and supervises the local `--infer-worker` on first GPU use.
    let studio = StudioLaunch {
        root: root.clone(),
        port,
    };
    match spawn_studio(&studio, run_id, shared, &mut guard) {
        Ok(child) => {
            guard.push_log(format!(
                "[shell] Started the studio server on http://127.0.0.1:{} (pid {})",
                port,
                child.id()
            ));
            guard.child = Some(child);
        }
        Err(e) => {
            guard.error = Some(e);
            return guard.snapshot();
        }
    }

    guard.running = true;
    let snap = guard.snapshot();
    drop(guard);

    let watch_shared = Arc::clone(shared);
    std::thread::spawn(move || watch_studio(studio, run_id, watch_shared));

    // Monitor Studio server /api/health readiness in background (ready in <100ms!)
    let mon_shared = Arc::clone(shared);
    std::thread::spawn(move || loop {
        let (active_port, already_ready) = {
            let Ok(g) = mon_shared.lock() else {
                return;
            };
            if g.run_id != run_id || !g.running {
                return;
            }
            (g.port, g.ready)
        };

        if !already_ready && active_port > 0 && probe_health(active_port) {
            if let Ok(mut g) = mon_shared.lock() {
                if g.run_id == run_id && g.running {
                    g.ready = true;
                }
            }
        }

        std::thread::sleep(Duration::from_millis(if already_ready { 750 } else { 80 }));
    });

    snap
}

/// `--pin-plugin`: directs callers to the standalone pinning script.
fn run_pin_plugin_cli(remaining: &[String]) -> i32 {
    if remaining.iter().any(|a| a == "--help" || a == "-h") {
        println!("Use scripts/pin_plugin.py <plugin_dir> [--refresh] to pin plugin model hashes.");
        return 0;
    }
    eprintln!("Use scripts/pin_plugin.py <plugin_dir> [--refresh] to pin plugin model hashes.");
    1
}

/// Parse a CLI flag value in either `--flag VALUE` or `--flag=VALUE` form.
fn flag_val(args: &[String], name: &str) -> Option<String> {
    let prefix = format!("{}=", name);
    for (i, arg) in args.iter().enumerate() {
        if arg == name {
            return args.get(i + 1).cloned();
        }
        if let Some(val) = arg.strip_prefix(&prefix) {
            if !val.is_empty() {
                return Some(val.to_string());
            }
        }
    }
    None
}

/// The modes without a window (`--mcp`, `--pin-plugin`, `--infer-worker`, `--studio-server`): runs
/// the one `args` asks for and returns its exit code, or None for a normal app start.
pub fn run_cli(args: &[String]) -> Option<i32> {
    if args.iter().any(|a| a == "--mcp" || a == "--mcp-server") {
        return Some(studio::mcp::run_mcp_stdio(args));
    }
    if let Some(pos) = args.iter().position(|a| a == "--pin-plugin") {
        return Some(run_pin_plugin_cli(&args[pos + 1..]));
    }
    if let Some(pos) = args.iter().position(|a| a == "--infer-worker") {
        infer::worker::install_crash_report();
        infer::worker::install_panic_abort();
        let port = flag_val(args, "--port")
            .or_else(|| args.get(pos + 2).cloned())
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(7866);
        let host = flag_val(args, "--host").unwrap_or_else(|| "127.0.0.1".to_string());
        let token = flag_val(args, "--token")
            .or_else(|| std::env::var("POLYSPRITE_WORKER_TOKEN").ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if let Some(parent) = flag_val(args, "--parent-pid").and_then(|s| s.parse::<u32>().ok()) {
            infer::worker::exit_when_parent_exits(parent);
        }
        return Some(infer::worker::run_worker_with_opts(&host, port, token));
    }
    if let Some(pos) = args.iter().position(|a| a == "--studio-server") {
        let port = flag_val(args, "--port")
            .or_else(|| args.get(pos + 2).cloned())
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(DEFAULT_PORT);
        let infer_url = std::env::var("POLYSPRITE_INFER_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let root = find_app_root().unwrap_or_else(|_| std::env::current_dir().unwrap());
        return Some(studio::server::run_studio_server(root, port, infer_url));
    }
    None
}

/// A build without a window (`--no-default-features`): the studio server alone.
pub fn run_headless() -> i32 {
    // Headless / Steam Deck standalone mode: launch Studio HTTP server directly on DEFAULT_PORT
    // (or POLYSPRITE_PORT), zero GTK/WebKit2GTK dependency!
    let port = pick_free_port().unwrap_or(DEFAULT_PORT);
    let root = find_app_root().unwrap_or_else(|_| std::env::current_dir().unwrap());
    let infer_url = std::env::var("POLYSPRITE_INFER_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    eprintln!(
        "[POLYSPRITE] Running standalone Rust Studio on http://127.0.0.1:{}",
        port
    );
    studio::server::run_studio_server(root, port, infer_url)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_val_parses_space_and_equals_forms() {
        let a: Vec<String> = ["--studio-server", "--port", "9001"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(flag_val(&a, "--port").as_deref(), Some("9001"));

        let b: Vec<String> = ["--studio-server", "--port=9002"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(flag_val(&b, "--port").as_deref(), Some("9002"));

        let c: Vec<String> = ["--port=9003", "--studio-server"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(flag_val(&c, "--port").as_deref(), Some("9003"));

        let d: Vec<String> = ["--studio-server"].into_iter().map(String::from).collect();
        assert_eq!(flag_val(&d, "--port"), None);
    }
}
