# Contributing to Polysprite

Thanks for contributing! Polysprite is a local-first desktop app built on a pure-Rust Studio Kernel + CPU/GPU crates (`src-tauri/`), sandboxed JS plugins (`plugins/`), and a vanilla JS UI (`app/ui/`).

## Quick Setup

1. Install the [build prerequisites](docs/SETUP.md#prerequisites) for your platform and Node.js for the plugin tests.
2. Make the tools' Python venv once, then build the app (the first build also builds sd.cpp and SkinTokens):
   ```
   cargo xtask setup-python
   cargo xtask build
   ```
3. Optionally install the pre-commit hook (`cargo xtask install-hooks`). It runs fast offline checks (path/secret hygiene) for everyone and skips the local GPU check automatically when no model weights are installed.

## Running Tests (No GPU Required)

All CPU test suites run offline in isolated temporary sandboxes (`CUDA_VISIBLE_DEVICES=-1`):

- Boundary check, kernel guards & JS plugin tests: `cargo xtask test --app`
- JS plugin unit tests directly: `node --import ./tests/plugins/library_paths.mjs --test tests\plugins\*.test.mjs`
- Rust unit tests: `cargo xtask test --rust-only`
- JS syntax check: `node --check app\ui\js\<file>.js`
- Full CPU + browser gate: `cargo xtask test --e2e`

See [tests/README.md](tests/README.md) for details, including the optional GPU golden-path check (`cargo xtask gpu-check`) when changing inference payloads or native GPU code.

## Pull Request Guidelines

- **Keep changes focused and simple.** Prefer straightforward procedural code over heavy abstractions.
- **Avoid unnecessary dependencies.** New or bumped Rust crates, vendored JS files (`app/ui/vendor/`), or `third_party/` changes need clear justification.
- **Security boundaries.** Before opening a PR, run:
  ```bat
  .work\venv\tests\Scripts\python.exe scripts\check_security_diff.py
  ```
  Changes touching listed dependency manifests or core sandbox/host boundary files receive extra review and should include targeted tests.
- **No machine-local paths or secrets.** Never commit local paths, `.env`, `secrets.json`, or `dev.local`.
- **UI changes:** Follow [docs/UX_BAR.md](docs/UX_BAR.md) and keep `app/ui/` CSP-clean (no inline `<script>` or `on*=""` attributes).
- **Architecture:** See [AGENTS.md](AGENTS.md) for contracts and rebuild rules.
