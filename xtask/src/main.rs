//! Polysprite dev tooling, the same on Windows, Linux and SteamOS: `cargo xtask <command> [args]` from the repo root.
//! Each command finds the right Python and hands its arguments to the script that does the work.

use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio, exit};

const USAGE: &str = "\
Usage: cargo xtask <command> [args]

  setup-python [--force | --lock]  make or refresh the shared test venv (.work/venv/tests in the main checkout);
                                   --lock remakes the lockfiles (needs the internet)
  install-hooks                    once per clone: the pre-commit hook (scripts/hooks/pre-commit)
  build [--debug] [--sdcpp]        build this checkout's app and publish it to .work/host/<fingerprint>/ for the
        [--no-sync] [--llm]        tests; in the main checkout it is also the app you start (scripts/build_host.py)
  package [folder]                 Linux: build, then the release folder (default dist/polysprite-steamos)
  clean-builds                     remove the published builds but the newest and the one this checkout uses
  plugin-wasm <plugin> <file>      build a plugin's WebAssembly module from plugins/<plugin>/wasm-src into <file>
  test [args]                      CPU gate: --app, --e2e, --rust (adds Rust to every suite), --rust-only, -k <name> (scripts/run_tests.py)
  affected [args]                  the tests for what this branch changed; names the changes they don't cover
  e2e [args]                       browser smoke suite: -j N, -k <name>, --repeat N, --headed, --keep (tests/e2e/run.py)
  gpu-check [args]                 GPU golden path before committing generation code: --kind, --full, --force, --vram
                                   (scripts/gpu_check.py); uses the GPU for a few minutes, make sure it's free

The test and build commands run on the shared test venv, or on POLYSPRITE_TEST_PYTHON when it is set.
";

fn main() {
    let mut args = env::args().skip(1);
    let command = args.next().unwrap_or_default();
    let rest: Vec<String> = args.collect();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("xtask/ sits in the repo root");

    let code = match command.as_str() {
        "setup-python" => setup_python(root, &rest),
        "install-hooks" => install_hooks(root),
        "build" => run_on_test_python(root, "build", &["-u".into(), "scripts/build_host.py".into()], &rest),
        "clean-builds" => {
            run_on_test_python(root, "clean", &["scripts/native_artifacts.py".into(), "clean".into()], &rest)
        }
        "plugin-wasm" => {
            run_on_test_python(root, "plugin-wasm", &["-u".into(), "scripts/build_plugin_wasm.py".into()], &rest)
        }
        "package" => {
            let script = ["-u".into(), "scripts/build_host.py".into(), "--package".into()];
            run_on_test_python(root, "package", &script, &rest)
        }
        "test" => run_on_test_python(root, "tests", &["scripts/run_tests.py".into()], &rest),
        "affected" => run_on_test_python(root, "affected", &["scripts/run_affected_tests.py".into()], &rest),
        "e2e" => {
            let script = root.join("tests").join("e2e").join("run.py");
            run_on_test_python(root, "e2e", &[script.into_os_string()], &rest)
        }
        "gpu-check" => {
            let script = ["-u".into(), "scripts/gpu_check.py".into(), "run".into()];
            run_on_test_python(root, "gpu-check", &script, &rest)
        }
        "" | "help" | "-h" | "--help" => {
            print!("{USAGE}");
            0
        }
        other => {
            eprint!("[xtask] Unknown command `{other}`.\n\n{USAGE}");
            2
        }
    };
    exit(code);
}

/// Any Python 3.9+ runs scripts/setup_python.py, which makes the venv from one pinned, hash-checked CPython (needs uv).
fn setup_python(root: &Path, rest: &[String]) -> i32 {
    let candidates: &[&[&str]] = if cfg!(windows) { &[&["py", "-3"], &["python"]] } else { &[&["python3"], &["python"]] };
    let script = ["-u", "scripts/setup_python.py"];
    for candidate in candidates {
        if runs(candidate) {
            return run(Command::new(candidate[0]).args(&candidate[1..]).args(script).args(rest).current_dir(root));
        }
    }
    run(Command::new("uv").args(["run", "--no-project", "python"]).args(script).args(rest).current_dir(root))
}

/// Installs scripts/hooks/pre-commit-shim as this clone's pre-commit hook (worktrees share it). The shim only
/// hands over to scripts/hooks/pre-commit, so later changes there apply without reinstalling.
fn install_hooks(root: &Path) -> i32 {
    let out = match Command::new("git").args(["rev-parse", "--git-path", "hooks"]).current_dir(root).output() {
        Ok(out) if out.status.success() => out,
        _ => {
            eprintln!("[hooks] not a Git checkout: {}", root.display());
            return 1;
        }
    };
    let hooks = root.join(String::from_utf8_lossy(&out.stdout).trim());
    let hook = hooks.join("pre-commit");
    if let Ok(existing) = std::fs::read_to_string(&hook) {
        if !existing.contains("scripts/hooks/pre-commit") {
            eprintln!("[hooks] {} exists and isn't ours; not replaced.", hook.display());
            return 1;
        }
    }
    let installed = std::fs::create_dir_all(&hooks)
        .and_then(|()| std::fs::copy(root.join("scripts/hooks/pre-commit-shim"), &hook).map(|_| ()));
    #[cfg(unix)]
    let installed = installed.and_then(|()| {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&hook, std::fs::Permissions::from_mode(0o755))
    });
    match installed {
        Ok(()) => {
            println!("[hooks] pre-commit installed: commits that change generation code need cargo xtask gpu-check to pass.");
            0
        }
        Err(err) => {
            eprintln!("[hooks] could not install {}: {err}", hook.display());
            1
        }
    }
}

fn run_on_test_python(root: &Path, tag: &str, script: &[OsString], rest: &[String]) -> i32 {
    match test_python(root).filter(|python| python.is_file()) {
        Some(python) => run(Command::new(python).args(script).args(rest).current_dir(root)),
        None => {
            eprintln!(
                "[{tag}] The test venv is missing. Run `cargo xtask setup-python` once (needs the internet) \
                 or set POLYSPRITE_TEST_PYTHON."
            );
            2
        }
    }
}

/// POLYSPRITE_TEST_PYTHON, else the venv in the main checkout, which every worktree shares.
fn test_python(root: &Path) -> Option<PathBuf> {
    if let Some(python) = env::var_os("POLYSPRITE_TEST_PYTHON").filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(python));
    }
    let out = Command::new("git")
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .current_dir(root)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let git_dir = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    let venv = git_dir.parent()?.join(".work").join("venv").join("tests");
    Some(if cfg!(windows) { venv.join("Scripts").join("python.exe") } else { venv.join("bin").join("python") })
}

/// True when the command starts and exits cleanly (skips missing tools and the Windows Store `python` stub).
fn runs(command: &[&str]) -> bool {
    Command::new(command[0])
        .args(&command[1..])
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn run(command: &mut Command) -> i32 {
    match command.status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(err) => {
            eprintln!("[xtask] Could not start {}: {err}", command.get_program().to_string_lossy());
            1
        }
    }
}
