# Polysprite Test Guide (`tests/`)

The CPU gate runs offline (`CUDA_VISIBLE_DEVICES=-1`, no models loaded) in isolated temporary sandboxes — nothing is written to `data\`, `projects\`, `logs\`, `exports\`, `settings.json`, or the models folder.

The gate first runs `scripts/check_boundary.py`: only transport/platform routes may live in `src-tauri/src/studio/`, Playtest CSP invariants must hold, and every bundled plugin manifest must declare `api = "1"`.

The suites:

1. **Kernel contract guards and dev security gates** (`tests/kernel/`, `tests/dev/`, pytest): plugin `ps.*` calls matching the frame shim, declared stages and slots being live, the pre-commit and security-diff checks and the hashed locks. No exe needed.
2. **JS plugin tests** (`tests/plugins/*.test.mjs`, Node test runner): every shipped plugin's JavaScript against
   a mocked `ctx`, plus the behaviour tests (`*_main.test.mjs`). No exe needed. `tests/plugins/nd-engine.mjs`
   and `tests/nd/` run plugin code on the real `ctx.nd` module (below).
3. **Rust tests** (`scripts/run_rust_tests.py`): library unit tests and every crate's integration tests
   (`crates/*/tests/*.rs`) of the host, Studio Kernel (`polysprite-studio-kernel`), CPU kernels
   (`polysprite-kernels`), QuickJS plugin engine (`polysprite-plugin-engine`) and the GPU crate's CPU-safe
   tests. `sd_ffi` tests load native GPU libraries and stay in the GPU gate. They run when native or build inputs
   differ from the validated baseline, or always on main or with `--rust`.
4. **Acceptance** (`tests/acceptance/`, pytest): behaviour tests of the app on the plugin architecture. Each test
   starts the real `polysprite.exe --studio-server` in a sandbox with a CPU stand-in worker
   (`tests/parity/stand_in_worker.py`) where inference is involved, and drives the HTTP routes. `acceptance/platform/`
   covers the kernel (plugin host, ctx, lifecycle, agent tools, jobs, frames); the other files cover the character
   workflows (concept, mesh, texture, rig, export, palettes, props ...). A known gap is a strict
   `xfail` with a reason. `cargo xtask test` runs it after the HTTP suites.
5. **HTTP contract suites** (`tests/parity/test_*.py`): `scripts/run_http_tests.py` enumerates them on up to four
   workers, each suite driving its own isolated `polysprite.exe --studio-server`; generation suites substitute
   `stand_in_worker.py` for inference. `test_golden_replay.py` records a synthetic character run and replays it.
6. **Browser E2E** (`tests/e2e/`): Microsoft Edge through Playwright against a sandbox server per worker; added by
   `--e2e`. `gpu_golden_path.py` is the one GPU run (below) and is never part of `cargo xtask e2e`.

HTTP, acceptance and browser tests need this checkout's build: `POLYSPRITE_RUST_EXE`, else the one `cargo xtask build`
published for its native sources (`.work\host\<fingerprint>\`). `polysprite.exe` is self-contained (pure Rust + MSVC CRT DLLs in `runtime\`) and
requires no Python runtime.

## Quick Commands

Run from the repository root:

| Command | What it runs |
|---|---|
| `<test python> scripts\check_boundary.py` | Native route ownership, CSP, and plugin manifest checks |
| `<test python> -m pytest tests\kernel\test_contract_guards.py -v` | Plugin `ps.*` and extension-point guards |
| `<test python> -m pytest tests\dev -q` | Dev security gates: pre-commit scan, security-diff lists, hashed locks |
| `node --import ./tests/plugins/library_paths.mjs --test tests\plugins\*.test.mjs` | Shipped JS plugin tests |
| `POLYSPRITE_RUST_EXE=<exe> <test python> -m pytest tests\acceptance -p no:cacheprovider -q` | The acceptance suite on a real host (add `-k NAME` for one file or test; `POLYSPRITE_TEST_PORT_RANGE=start-end` to run beside another test run) |
| `<test python> scripts\run_http_tests.py` | Every CPU HTTP contract suite on up to four isolated workers |
| `cargo xtask test --rust-only` | All Rust library and integration tests through the locked cache; no installed host needed |
| `cargo xtask test --app` | Boundary check, kernel guards, dev security gates and JS plugin tests only (no exe, no Rust) |
| `cargo xtask test` | Boundary check, kernel guards, dev security gates, JS plugin tests, change-aware Rust tests, then the HTTP parity and acceptance suites |
| `cargo xtask test -k NAME` | Only the Rust tests whose name contains `NAME` (skips the other suites) |
| `cargo xtask test --e2e` | Full gate: fast checks + change-aware Rust tests, browser E2E suite, then HTTP parity and acceptance suites (before a release; kernel, shell and frame changes use the Kernel tier in `AGENTS.md`) |
| `cargo xtask affected --list` | Explain the tests affected by branch and local changes, without running them |
| `cargo xtask affected` | Run the tests for what the branch changed, and name the changes they don't cover |
| `cargo xtask build` | Builds this checkout's app and publishes it to `.work\host\<fingerprint>\` for every worktree |
| `cargo xtask e2e` | The E2E smoke suite on up to four isolated workers |
| `.work\venv\tests\Scripts\python.exe tests\e2e\probes\boot_screen.py` | Startup-page UI contract and 1366×768 screenshots with a stubbed shell bridge; no server or GPU |

## Running subsets

- **Rust tests** run through `cargo xtask test` (it uses `scripts/run_rust_tests.py` and a persistent, locked cache shared by all worktrees; see "Worktrees and caches"). `python scripts/run_rust_tests.py --package polysprite-kernels` tests one package (repeatable); `--show-cache` prints the cache location.
- **Affected tests**: `cargo xtask affected` compares the branch with its merge-base with `main` (committed, staged, working and untracked changes), prints why each test was chosen and runs them; `--list` previews. The mappings are in `tests/affected_tests.json`: rules map paths to suites (`kernel`, `dev`, `plugins`, `unit`, the touched area's `browser`, `http` and `acceptance` files, and `rust` Cargo packages run through `scripts/run_rust_tests.py --package`). Unmapped code gets the fast checks (`kernel`, `dev`, `plugins`) and is listed as not covered, for you to pick targeted tests; doc-only changes select nothing.
- **HTTP suites:** `scripts/run_http_tests.py` (`--test-file NAME.py`, `-k TEXT`, `-j N`, `--list`, `--keep`). Each suite runs as its own process with a private sandbox; logs and results land in `tests/e2e/_artifacts/http/`.
- **E2E:** `cargo xtask e2e` (`-k TEXT`, `--test-file`, `-j N`, `--repeat N`, `--headed`, `--gpu-draw`, `--keep`, `--list`). Each worker owns a server, a browser and a sandbox; artifacts land in `tests/e2e/_artifacts/`. `--gpu-draw` (or `POLYSPRITE_E2E_GPU_DRAW=1`, which `cargo xtask affected` also follows) draws on the GPU: quicker and far less CPU while you work. Leave it off for the full gate, where pixels must be the same on every machine.
- Runner self-checks: `python -m unittest discover -s tests -p "test_*runner*.py"`, `test_native_artifacts.py`, `test_rust_test_cache.py`, and `test_affected_tests.py`; the dev security gates: `<test python> -m pytest tests\dev`.

**Which exe and checkout are tested:** an explicit `POLYSPRITE_RUST_EXE` is authoritative; otherwise verified published or stamped builds are discovered, never rebuilt. The runners (`tests/checkout_env.py`) set the checkout root, ORT, and sandbox temp folders themselves, and every test server refuses to serve another checkout (`POST /api/open-folder` `{"which":"licenses"}`).

---

## Testing plugin code with real arrays

The plugin-engine Rust tests run the committed NumPy fixture through the real QuickJS API. Run the
focused suite with `python scripts/run_rust_tests.py -p polysprite-plugin-engine nd_` using the test
venv. Regenerate the fixture with `python tests/nd/gen_cases.py`.

Node tests can import `runWithNd(files, args, main)` from `tests/plugins/nd-engine.mjs`. Build the
development runner with `cargo build --manifest-path src-tauri/Cargo.toml -p polysprite-plugin-engine --example nd_runner`.
Set `POLYSPRITE_ND_RUNNER` to the resulting executable. Supply a map of module filenames to source
and a test entry point that passes the real array API to the code under test.

```js
const { result } = runWithNd({
  'math.js': 'export const mask = (ctx, a) => a.gt(127).countNonzero();',
  'test.js': `
    import { mask } from './math.js';
    const nd = globalThis.__nd;
    definePlugin({run() { return mask({nd}, nd.array([4,255], "uint8")); }});
  `,
});
```

The runner takes JSON arguments and returns `{result, buffers}` with typed array results referenced
by buffer index. The runner provides CPU math only. Kernel and blob interop run through the
Studio Kernel runtime suite. Run its Node smoke test with `node --test tests/nd/runner.test.mjs`.
To run the separate timings, build the runner with `--release` and
pass its path to `python tests/nd/bench.py` in the test venv. Set `OPENBLAS_NUM_THREADS=1`
for a single-threaded NumPy reference. Pass `--baseline` with an earlier runner to time both
builds on the same workloads, including the batched barycentric coverage case.

## The Published Build

`cargo xtask build` (`scripts/build_host.py`) builds the release app (Windows: `polysprite.exe` with the MSVC runtime DLLs and `runtime.manifest` in `runtime\` beside it; Linux: `polysprite.bin` with Chromium's runtime) and publishes it with `host.json` to `.work\host\<fingerprint>\` in the main checkout. The fingerprint covers the native inputs (`NATIVE_INPUTS` in `scripts/native_artifacts.py`) and the platform, so every checkout with the same native sources shares one build, and a published folder never changes. The test runners and the GPU check compute the fingerprint and use that folder; when there is none they say to run `cargo xtask build`. `python scripts/native_artifacts.py fingerprint` and `host` print them. Nothing removes old builds on its own: `cargo xtask clean-builds` keeps the newest and the one this checkout uses and removes the rest.

Test proportionally: see `AGENTS.md`.

---

## GPU Check Before Committing Generation Code

The suites above never touch the GPU, so they can't see a broken Generate. The pre-commit hook asks
for the GPU check only when a commit changes code that can change what inference makes:
- In `src-tauri`: the GPU crate, the CPU kernels, the plugin engine, the Studio Kernel files that marshal
  worker calls, find models, talk to the LLM, offer it tools, and its settings, build plugins'
  ctx.gpu / ctx.llm calls and run plugin kernel ops (`gpu.rs`, `models.rs`, `llm.rs`,
  `settings.rs`, `http.rs`, `plugins/host.rs`, `plugins/kernels_bridge.rs`), the Cargo and toolchain inputs,
  and the host files that start, feed and size the worker. The window, shell
  start-up, webguard, mcp, logging and the SteamOS shell are outside it (`SRC_SCOPE` in
  `scripts/gpu_check.py`; a new host file that affects inference must be added there).
- The sd.cpp and SkinTokens patches and the native build and gate scripts.
- Built-in JS plugins whose `plugin.toml` declares the `gpu` or `llm` permission.

To see the covered files: `.work\venv\tests\Scripts\python.exe scripts\gpu_check.py scope`. Docs,
UI text and the rest of the host commit without the check.

Changes after the GPU (UV packing, bake, palette, rig, export) don't need the GPU: the CPU golden
path covers them (below).

| Command | What it does |
|---|---|
| `cargo xtask install-hooks` | Once per clone: installs the pre-commit hook |
| `cargo xtask gpu-check` | Builds `polysprite.exe`, runs the GPU golden path in a sandbox (a character, plus a prop when prop code changed), and records a pass for this exact `src-tauri` and plugin tree. Quick uses Fast MV-Paint and four refinement steps |
| `cargo xtask gpu-check --full` | Standard MV-Paint and the regular refinement settings. Use it for changes to painting, refine or bake, and before a release |
| `cargo xtask gpu-check --kind both` / `--force` | Both kinds / run again although this tree already passed |
| `cargo xtask gpu-check --vram 12` | The app's memory mode in GB (8, 12, 16 or 24). Default: the largest that fits in the VRAM free now. The run waits up to 30 min (`--wait-min`) for that much free VRAM rather than spill into shared memory |

A pass is recorded as one hash of the in-scope `src-tauri` and plugin files. The hook lets the commit
through when the staged code has passed. Otherwise, in a terminal it asks whether the GPU is free;
without a terminal it stops the commit.
`POLYSPRITE_GPU_SMOKE=skip` commits without the check and `=run` runs it without asking.

The optional native AlphaTAE golden tests read external fixtures from these two directories. Each variable points to the directory containing the decoder and its input and expected tensors.

| Environment variable | Files |
|---|---|
| `POLYSPRITE_ALPHA_TAE_FIXTURES` | `alpha_tae.safetensors`, `test_z_alp_768.f32.bin`, `test_rgb_768.f32.bin`, `expected_alp_768.npy`, `expected_rgb_clean_768.npy` |
| `POLYSPRITE_PIXEL_ALPHA_TAE_FIXTURES` | `pixel_alpha_tae.safetensors`, `test_z_alp_512.f32.bin`, `test_rgb_128.f32.bin`, `expected_alp_128.npy` |

Failed requests (5xx), failed jobs and panics are written to `logs\engine.log` as `err` lines with
their reason, so a failure in normal use can be traced from the log. When the GPU worker crashes, the
failure says how it exited (e.g. `0xC0000005 access violation`) and `logs\crash.log` gets the faulting
module and a backtrace. The contract and E2E suites fail a test when the engine logs one of these
during it; a test that causes one on purpose declares it with `allow_engine_error(pattern)`.

When the GPU is free, `cargo xtask gpu-check --kind both --vram auto` exercises
a character and a prop. It generates the concept and character T-pose, runs Hunyuan3D shape on
GGML with GGUF weights, paints with MV-Paint, then refines and bakes. The character path accepts
the learned rig. The prop path aligns, tags parts and renders icons. Both render previews and check the
exported GLBs. With a host built with `--llm` the run also checks language generation and preview vision before unloading the worker.

Auto selects the largest mode whose threshold fits the currently free dedicated VRAM. The
thresholds for 8, 12, 16 and 24 GB mode are 8, 12, 16 and 20.5 GiB, respectively. It waits up to
30 minutes by default for capacity. The check stops if it cannot verify free VRAM and reports
peak dedicated and shared memory after a run. These thresholds select a mode. The actual peak
for the new golden workflow is measured during the approved GPU run.

## The CPU Golden Path

The CPU path runs the same generation and export assertions through the studio using a
stand-in worker with CUDA hidden. It covers local decoding, UVs, bake, palette, rig, clip saving
and export with synthetic inference outputs.

| Command | What it does |
|---|---|
| `.work\venv\tests\Scripts\python.exe tests\e2e\gpu_golden_path.py --kind both --quick --record` | The GPU golden path (requires a free GPU), with a recording proxy between the engine and the worker. Each kind's calls go to `tests\fixtures\worker_recordings\<kind>\`, replacing the old ones only when the whole run passed |
| `.work\venv\tests\Scripts\python.exe tests\e2e\gpu_golden_path.py --cpu --kind both --quick` | Runs the character and prop generation and export checks with synthetic worker replies |
| `.work\venv\tests\Scripts\python.exe -u tests\parity\test_golden_replay.py` | The synthetic golden replay: always records a synthetic character run and replays it on a fresh sandbox (it never skips). It also replays any saved runs in `tests/fixtures/worker_recordings` (made by `--record`) or the directory set by `POLYSPRITE_WORKER_RECORDINGS` |

A recording is a `manifest.json` (each call's endpoint, the golden-path tool, the request with local
folders replaced by `<sandbox>`, `<models>`, `<root>`, `<home>`, the worker's answer, and which files
it wrote) plus those files. Images are stored at most 512 px and scaled back to the size the worker
wrote; meshes and latents are stored whole, xz-compressed.

Record again after the GPU check passes on a change to what is sent to the worker (the recording
then matches the code), when the GPU is free.

## The Dev/CI Test Venv

The test commands are `cargo xtask <command>` (`xtask/`, plain Rust with no dependencies), run from the repo or worktree root; they work the same on Windows, Linux and SteamOS and only find the right Python and hand over to the scripts named below. `cargo xtask help` lists them.

The shared test venv **`.work\venv\tests`** of the main checkout (`.work/venv/tests/bin/python` on POSIX) runs pytest, the HTTP and browser harnesses and the build helper scripts. `cargo xtask setup-python` makes or refreshes it (quick when nothing changed; `--force` remakes it): a pinned, SHA-256-checked CPython unpacked once into `.work\cache\python\`, then exactly `app\requirements-tests.lock` (pytest, numpy, pillow, playwright, trimesh and their dependencies) installed by uv with `--require-hashes` and no source builds; downloads are cached in `.work\cache\uv`. `cargo xtask setup-python --lock` remakes `app\requirements-tests.lock` and `app\requirements-ort.lock` (the ONNX Runtime wheels `scripts\fetch_ort_webgpu.py` unpacks into `runtime\ort\`) from the pins in the scripts. `POLYSPRITE_TEST_PYTHON` points the scripts at another interpreter. `polysprite.exe` itself never uses Python at runtime.

Run the suites directly with it:

```bat
.work\venv\tests\Scripts\python.exe tests\e2e\run.py -k Export
.work\venv\tests\Scripts\python.exe -u tests\parity\test_backend_contracts.py
.work\venv\tests\Scripts\python.exe -u tests\parity\test_generate_stand_in.py
```

The Rust tests need only the Rust build tools. `cargo xtask test` runs them through `scripts/run_rust_tests.py` as `cargo test --workspace --lib --test * -- --skip sd_ffi` (library unit tests plus every crate's `tests/*.rs`; `--test *` is added only when a package in scope has integration tests) with `CUDA_VISIBLE_DEVICES=-1`. One crate: `scripts/run_rust_tests.py --package polysprite-kernels` (or `polysprite-studio-kernel`, `polysprite-plugin-engine`), and a name filter as the last argument. No sd.cpp or GPU build is needed.

---

## Browser Launch (`channel="msedge"`)

No standalone Chromium bundle is downloaded into `ms-playwright` (`playwright install` is not used). Always launch the system-installed Microsoft Edge with `channel="msedge"`:

```python
browser = p.chromium.launch(
    channel="msedge",
    headless=True,
    # Optional: deterministic CPU-only WebGL via Windows WARP (Edge ships no SwiftShader)
    args=["--use-angle=d3d11-warp", "--no-first-run", "--no-default-browser-check"],
)
```

---

## Sandbox & CSP Rules for New Tests and Ad-Hoc Scripts

1. **Never use port `7865` or live app directories:**
   - Port `7865` is reserved for the live desktop app. Never connect tests to it or kill processes on it.
   - Never write to the repo's `data\`, `projects\`, `logs\`, `exports\`, `settings.json`, or models folder.
   - Use `tests/e2e/harness.py` (`Engine`, `free_port()`, `choose_models_root()`, `find_rust_exe()`): it starts `polysprite.exe --studio-server --port <free port>` with temp `POLYSPRITE_*` folders, `CUDA_VISIBLE_DEVICES=-1` and Hugging Face offline. Always stop the engine and delete the temp folder in `finally:`.
2. **Connect to `http://127.0.0.1:<port>`:**
   - The studio server listens on `127.0.0.1`, and `src-tauri/src/studio/webguard.rs` checks the `Host`, `Origin` and `Sec-Fetch-Site` headers: a wrong host or port, or a cross-site request (for example a page on `localhost` calling `127.0.0.1`), gets `403`.
3. **Strict CSP (`script-src 'self'`, no `'unsafe-eval'`):**
   - `webguard.rs` serves a strict `Content-Security-Policy` without `'unsafe-eval'` and allows only the hashed startup `<script>` blocks in `app/ui/index.html` and `app/ui/boot.html`.
   - String-eval `page.wait_for_function("...")` is blocked by CSP (`EvalError`). Pass a JS function (`() => ...` via `page.evaluate("() => ...")`) or use `E2ETest.wait_js(...)` in `tests/e2e/harness.py`, which polls `page.evaluate` cleanly.
   - Never add inline `<script>` tags, `on*=""` attributes, or `?v=` cache-busting query strings (`Cache-Control: no-store` is already set on every UI asset).

Sync Playwright only serves the browser while the test thread is inside Playwright: while a page or frame loads, don't block the thread with `time.sleep` or a blocking HTTP call; run the call in a thread and wait with `wait_until` / `page.wait_for_timeout`.

For an ad-hoc browser check, copy the pattern of `tests/e2e/probes/boot_screen.py` or any `tests/e2e/test_*.py`: start `H.Engine(...)` on a free port, drive it with Playwright on `channel="msedge"`, and stop the engine and delete the sandbox in `finally`.

---

## Layout

- `tests/kernel/`: Studio Kernel contract guards (pytest).
- `tests/dev/`: dev security gates (pytest): `scripts/pre_commit_check.py`, `scripts/check_security_diff.py`, the hashed ORT and test-venv locks.
- `tests/plugins/`: shipped JS plugin tests (`node --test`), with fixtures and the `nd-engine.mjs` helper.
- `tests/nd/`: the NumPy-generated `ctx.nd` fixture (`gen_cases.py`, `numpy_cases.json`), the runner smoke test and benchmarks.
- `tests/acceptance/`: app tests against a real host with a CPU stand-in worker; `platform/` holds the kernel and plugin-host tests.
- `tests/parity/`: HTTP contract suites against a sandbox `polysprite.exe --studio-server`, the stand-in GPU worker (`stand_in_worker.py`) and the golden replay.
- `tests/e2e/`: browser tests (`run.py`, `harness.py`), fixtures, probes, and `gpu_golden_path.py` (needs a GPU; `cargo xtask gpu-check` runs it, `cargo xtask e2e` never does).
- `tests/fixtures/`: shared kernel and worker recording fixtures. `tests/gpu/` holds a native precision check.
- Top-level `tests/test_*.py` are self-checks of the runners and caches (run through `unittest`).
- Rust unit tests live in `#[cfg(test)]` modules under `src-tauri/`, integration tests in `src-tauri/crates/*/tests/`.

## Worktrees and caches

A single clone is enough. Linked Git worktrees share caches under the primary checkout’s `.work/` folder.

**Setup is automatic.** `cargo xtask test` from the worktree finds main's test venv and ORT
(this checkout's `runtime\ort\` when it has one) and the published build of the worktree's native sources:
a new worktree shares main's, so it needs no build. When a task changes native inputs (Rust, the build
scripts, the patches), the runners say so; run `cargo xtask build` once in the worktree and again after
further native changes. Finding the build never compiles, and `POLYSPRITE_RUST_EXE` overrides it as given.
The CPU gate sets sandbox paths and `CUDA_VISIBLE_DEVICES=-1` itself.

**Native validation.** Test proportionally (see `AGENTS.md`); reserve the full gate for releases. In a worktree,
Rust tests run only when native or build inputs differ from the validated `main` baseline (branch
commits, staged and unstaged changes, deletions, untracked files); main always runs them. `--base <ref>`
picks another baseline, `--rust` forces the native tests, `--rust-only` runs them alone, `-k <name>`
filters them. A missing Git baseline is an error. HTTP suites have a 600 s deadline (`--suite-timeout N`). Rust tests and every browser, HTTP or acceptance run with more than one worker hold the one machine-wide test slot in `<repo>\.work\cache\test-slots` (`POLYSPRITE_TEST_SLOTS` sets the number); the next one says which run it waits for. Single-worker runs don't wait. Test runs and builds have below normal priority, so the desktop stays usable.

**Rust test cache rules.**
- Run Rust tests through `cargo xtask test` (it calls `scripts/run_rust_tests.py`) or with an isolated `CARGO_TARGET_DIR`; never run bare `cargo` directly against `.work/cache/rust-test`.
- Never use a native build directory being modified by another build. If the wrapper reports changed native inputs, build matching libraries and set `POLYSPRITE_SDCPP_BUILD_DIR` / `POLYSPRITE_SKINTOKENS_BUILD_DIR`; don't silence it by selecting incompatible main artifacts.
- The wrapper touches every `src-tauri` file whose content differs from the bucket's last build (`sources.json`), because all checkouts share one bucket and Cargo judges sources by mtime.
- New build scripts must declare their inputs with `cargo:rerun-if-changed` / `cargo:rerun-if-env-changed`; a new test category must be wired into the gate explicitly (the native phase runs workspace library and integration tests, minus GPU-only `sd_ffi`; doc tests and examples don't run).

**Native artifacts.** SkinTokens is statically linked into the host. `scripts/build_skintokens.py` builds it, with the shared patched GGML libraries, into `.work/cache/native/skintokens/<source-and-toolchain-key>`; complete-file checksums are recorded after a successful build and damaged or mismatched artifacts are rejected. A host rebuild needs those libraries, the pinned sd.cpp GGML source (`POLYSPRITE_SDCPP_BUILD_DIR`) and an explicit `VULKAN_SDK`; there is no SDK fallback. The builder patches an isolated GGML copy: never modify the live `third_party\sd.cpp` checkout to prepare a worktree. Model weights are separate: CPU tests use the stand-in worker; GPU checks use the configured models root (`POLYSPRITE_MODELS_ROOT`). Don't copy or modify live `data\`.

**Build targets.** `cargo xtask build` in a worktree links the main checkout's prebuilt sd.cpp and SkinTokens libraries while its native inputs match main's (they are gitignored, so a worktree has none) and compiles in one of two shared build slots, `<repo>\.work\cache\build\<n>`: dependencies compile once per slot, not once per worktree, and a third build waits for a free slot, so no more than two run on the machine (`POLYSPRITE_BUILD_SLOTS` sets the number of slots; Cargo's `CARGO_BUILD_JOBS` caps the cores each build uses). Don't delete a slot to free disk while a build runs; `CARGO_TARGET_DIR` set by hand is used instead of a slot.

**Before deleting any sandbox, run folder or worktree, unlink its junctions.** Sandboxes may junction live `data\models` folders, and a recursive delete that follows a junction (PowerShell 5.1 `Remove-Item -Recurse` can) destroys the live files. Remove each link with `cmd /c rmdir <link>`, then delete the folder.

Keep `.work/cache/rust-test` and `.work/cache/native` when removing worktrees; clean a bucket only when no runner uses it.
