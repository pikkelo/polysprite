# Setup and packaging

Building and packaging notes for developers. For the overview and quick start see [README.md](../README.md);
for what users get (install, first run, folders, privacy) see [INSTALL.txt](../INSTALL.txt); for tests see
[tests/README.md](../tests/README.md).

Polysprite runs from `polysprite.exe`. The executable embeds the Studio Kernel (`polysprite-studio-kernel`),
CPU kernels (`polysprite-kernels`), QuickJS-NG plugin sandbox (`polysprite-plugin-engine`), and studio HTTP server,
loading all domain workflows from `plugins/` and UI assets from `app/ui/`. It starts a second copy of itself as the
GPU worker (`--infer-worker`). The same exe is the MCP server (`--mcp`), and `--studio-server --port N` runs only
the studio server. The build and test tools use Python. The app runs without it.

## Prerequisites

Build from a Git checkout (the scripts use Git to find shared tools and native inputs). You need Windows
10/11 x64, Rust (`cargo`), LLVM with `libclang` (set `LIBCLANG_PATH` to its directory if undetected), Visual Studio 2022 Build Tools (*Desktop
development with C++*, including the x64 CRT and OpenMP redistributables), CMake and Ninja on PATH, and the LunarG Vulkan SDK with `glslc` and SPIRV-Headers (`VULKAN_SDK` must point at an installed SDK;
the shader compiler must support `GL_EXT_integer_dot_product`). Node.js 22.7 or newer runs the JS plugin unit tests (`node --test`). The build and test tools
(`cargo xtask`, from the repo root) run in a Python environment pinned by `app/requirements-tests.lock`: make it once with
`cargo xtask setup-python` (install uv on PATH). The launcher tries `py -3` or `python` on Windows, then falls back to uv. Setup downloads pinned CPython.
The first setup and build need internet access for dependencies and pinned sources under `third_party/` (sd.cpp with submodules, SkinTokens and, with `--llm`, llama.cpp).

## Building

| Command | What it does |
|---|---|
| `cargo xtask build` | Release build of `polysprite.exe` with machine paths mapped out and the MSVC `runtime\` staged beside it, published to `.work\host\<fingerprint>\` for the tests (every worktree shares them) and, in the main checkout, copied to the app root. The first build also builds the sd.cpp fork; `--sdcpp` rebuilds it after changing `third_party\patches\sd_cpp_anima.patch`. `--debug` makes a debug build in the Cargo target folder only |
| `.work\venv\tests\Scripts\python.exe scripts\runtime_dlls.py stage <exe_dir>` | Stages the MSVC CRT/OpenMP DLLs and `runtime.manifest` into `<exe_dir>\runtime\` |
| `.work\venv\tests\Scripts\python.exe scripts\fetch_ort_webgpu.py` | Fetches the ONNX Runtime + WebGPU plugin shared libraries into `runtime\ort\` |

`runtime\ort\` (ONNX Runtime and the WebGPU plugin) is fetched by the Linux build. On Windows run the fetch command above before using plugin models.
`POLYSPRITE_ORT_DIR` points the app at another copy. Which build a change needs is in the table in
`AGENTS.md`.

**A GPU maker's ONNX Runtime (optional).** Plugin ONNX models run on WebGPU. To run them on a vendor's
runtime instead (NVIDIA CUDA, AMD MIGraphX, Intel OpenVINO), put that vendor's ONNX Runtime package, of the
same version as `runtime\ort\`, in `runtime\ort\vendor\` (`POLYSPRITE_ORT_VENDOR_DIR` names another
folder): its core library (`onnxruntime.dll`), `onnxruntime_providers_shared.dll`, its
`onnxruntime_providers_<name>.dll` and the libraries those need (for CUDA, the CUDA and cuDNN DLLs), all in
that one folder. A vendor's provider only works with the core from its own package, so the worker then loads
that core instead of the bundled one, keeps the bundled WebGPU plugin, and tries the vendor's GPU first,
WebGPU next, then the CPU. The worker's log lines (`[ORT] Using the vendor ONNX Runtime`, `[ORT] Binding`)
show what was picked.

**Model accelerators.** A few plugin ONNX models also have a native version, built into sd.cpp's library from
`third_party\sd_accel\` (one `.cpp` per model). When a plugin runs one of those exact files (matched by size and
sha256 in `src-tauri\crates\gpu\src\accel.rs`) on the GPU, the worker runs the native version instead of ONNX
Runtime, with the same inputs and outputs; the log says `[ACCEL] <file> runs natively`. Anything else, or any
failure, stays on ONNX Runtime. `POLYSPRITE_ACCEL=0` turns them off; `POLYSPRITE_ACCEL_INT8=0` keeps their
weights in fp16 instead of int8. To add one: write `third_party\sd_accel\<model>.cpp` (an `Accel` subclass, see
`accel_internal.hpp`), add it to `registry.cpp`, list the file's size and sha256 in `accel.rs`, rebuild sd.cpp
and the app, and compare its outputs with ONNX Runtime's before shipping.

## Developer mode and overrides

Developer mode is on when `dev.local` (gitignored) exists in the app root or `POLYSPRITE_DEV=1` is set
(`POLYSPRITE_DEV=0` forces portable behaviour). Models always come from the models root (default `data\`).
Path overrides: `POLYSPRITE_ROOT`, `POLYSPRITE_PORT`, `POLYSPRITE_DATA_DIR`, `POLYSPRITE_PROJECTS_DIR`,
`POLYSPRITE_LOGS_DIR`, `POLYSPRITE_EXPORTS_DIR`, `POLYSPRITE_SETTINGS_PATH`, `POLYSPRITE_MODELS_ROOT`.

From a linked worktree, `scripts\run_worktree_app.ps1` runs the worktree's plugins and UI with the shared
published host (data and settings in `<base-repo>\.work\run\<task>`, a sandbox models folder unless
`-ModelsRoot` is given, port 7866 or the next free one; `7865` is the live app's). `-DryRun` checks paths.

## Models

Model sources, revisions and pinned hashes live in the bundled plugin manifests (`plugins/*/plugin.toml`)
and the setup catalog behind **Settings › Models**. `scripts/pin_plugin.py <plugin_dir> [--refresh]` pins
HuggingFace revisions and SHA-256 digests directly in `plugin.toml`. `scripts/squeeze_models.py --src <input> --out <output>`
converts stock weights to reduced-size GGUF and ONNX weights offline.

**Model file checks.** Before the GPU worker hands a model file to sd.cpp/ggml, llama.cpp or SkinTokens,
`src-tauri/crates/gpu/src/model_check.rs` reads its header and refuses it unless the extension and content
agree on `.safetensors` or `.gguf` and the header is well formed. Pickle, zip and other formats are refused;
ONNX models go through the scan in `onnx_plugin.rs`. A refused file fails its request naming the file.

## GPU memory and language models

The GPU memory tier is chosen in Settings; `POLYSPRITE_GPU_MEMORY_TIER` (8, 12, 16, 24) and
`POLYSPRITE_VRAM_CAP_GB` override it for a test run, and `POLYSPRITE_ANIMA_TE_CPU=1` /
`POLYSPRITE_ANIMA_LOW_VRAM=1` exercise the 8 GB options individually.

`cargo xtask build --llm` includes the experimental built-in language engine on Windows and Linux.
Settings > Agents shows language model controls when an enabled plugin declares a language task.
MCP permissions are always available. The endpoint supports llama.cpp (default `http://127.0.0.1:8080/v1`) and custom OpenAI-compatible
endpoints. With llama.cpp and `Auto` eviction, Polysprite saves the idle slot and unloads the model
around GPU steps, then restores it; the server needs slot saving enabled (`--slots`, `--slot-save-path`).

## Release packaging

Run **Native** on main to warm the caches, then **Release** manually for a dry run with downloadable artifacts.
Push `v<version>` matching `src-tauri/tauri.conf.json` for an attested draft. Download it, check
`SHA256SUMS.txt`, and run `scan_release.py` on both archives here before publishing the draft manually.

Set the default Actions token to read-only and require approval for **all outside contributors**.
Protect `main` from force pushes and deletion, and restrict creation, updates and deletion of `v*` tags to release maintainers.
Create the `itch` environment with a required reviewer and **tags only** matching `v*`. Set its variable
`ITCH_PROJECT` to `owner/project-slug` and store `BUTLER_API_KEY` only as an environment secret.
Review the tagged workflow and runner before approving uploads. Publishing sends the app to itch.io and
refreshes both model channels when pins change. To force a refresh, run **itch.io** from the published
tag and enter that same tag.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\package_release.ps1
```

Builds `polysprite.exe`, stages MSVC CRT/OpenMP DLLs + `runtime.manifest` + `runtime\ort\`, and
writes `Polysprite-<version>-win64.zip` (`polysprite.exe`, `runtime\`, `app\`, `plugins\`, licences, README,
INSTALL.txt, `docs\API.md`), checksums, and a privacy and path scan into `dist\`. Packaging fails if a
shipped file is untracked, a Git LFS pointer, an unfinished download, or contains this machine's paths or
the git identity. `-IncludeDocs` adds the plugin and setup guides, `-OutDir` picks the output folder,
`-ModelsDir` includes weights.

## Engine log

`src-tauri/src/studio/enginelog.rs` redacts every line before it reaches the console or `logs\engine.log`
(and writes `trace.log` and `crash.log`). What is kept and how users turn it off is in INSTALL.txt.
`POLYSPRITE_ENGINE_LOG=0` disables the file; `POLYSPRITE_LOG_CONSOLE_RAW=1` prints raw lines for debugging.

## Learned rigging runtime

Character Auto-Rig (SkinTokens) is statically linked into the `--infer-worker` alongside sd.cpp, and both
use one patched GGML. `cargo xtask build` builds the static libraries
through `scripts\build_skintokens.py` (it needs CMake, Ninja, MSVC and the Vulkan SDK with `SPIRV-Headers`),
into the persistent cache `.work/cache/native/skintokens/<key>`; patches are in `third_party/patches/`. None
of these artifacts are runtime files, and releases need no rigging DLLs. The rig models (mesh encoder,
skeleton model, skin weights) are optional downloads under **Models**, verified against pinned hashes.

After SkinTokens or shared-GGML numerical changes, confirm the GPU is free and run
`python scripts/build_skintokens.py --check-precision` before the normal GPU gate.

## SteamOS / Linux

SteamOS has no WebKitGTK, so its app (`src-tauri/cef`) is the desktop app with a bundled Chromium; both share
the startup, process and window code. Build on Linux (Ubuntu 24.04 package names). SteamOS itself is read-only:
build there in an Ubuntu 24.04 container (`distrobox create -n polysprite -i ubuntu:24.04`, then
`distrobox enter polysprite`) and start the app outside it:

```bash
sudo apt install build-essential cmake ninja-build clang libclang-dev pkg-config git curl python3 \
    libvulkan-dev glslc spirv-headers libgtk-4-dev libssl-dev libnss3 libnspr4 libasound2t64 \
    libatk-bridge2.0-0t64 libcups2t64 libdrm2 libgbm1 libxkbcommon0 libxcomposite1 libxdamage1 \
    libxfixes3 libxrandr2 libpango-1.0-0 libcairo2 libx11-xcb1 libxshmfence1
```

Also Rust (`rust-toolchain.toml` picks the version), Python 3, uv, and the LunarG Vulkan SDK for Linux with `VULKAN_SDK` pointing at its `x86_64` folder. Distribution `glslc` is too old
for the int8 shaders (Ubuntu 24.04's lacks `GL_EXT_integer_dot_product`), and without them the app builds
but runs several times slower on GPUs without cooperative matrices, such as the Steam Deck's;
`scripts/build_sdcpp.py` refuses to build with such a `glslc`. Then, from the repository:

```bash
export VULKAN_SDK="<SDK installation>/x86_64"
cargo xtask setup-python          # once: the venv the build and test tools run on
cargo xtask build                 # the app; ./run_polysprite.sh starts it
cargo xtask package               # the release package (default dist/polysprite-steamos)
```

`cargo xtask build` fetches ONNX Runtime into `runtime/ort/`, builds sd.cpp and SkinTokens, builds the CEF app
with its Rust kernels and publishes it with Chromium's runtime to `.work/host/<fingerprint>/`. In the main
checkout `./run_polysprite.sh` starts that build with the checkout's `data/` and `projects/`, as `polysprite.exe`
does on Windows. `cargo xtask package` then makes the release folder with `package_steamos.sh`. The build maps
this machine's folders out of the binaries (Rust panic locations, C/C++ `__FILE__`), as on Windows;
`package_steamos.sh` checks the package with `scan_release.py`, so a build made by hand without those maps
fails there.

Hunyuan3D shape uses the three Q8_0 GGUF files in `models/hy3d_shape/`. `POLYSPRITE_HY3D_SHAPE_DIR` can name an existing installation. Setup also checks `hy3d_shape/` in the model cache root.

The package is laid out like the Windows release (`polysprite`, `runtime/`, `app/`, `plugins/`, Chromium files
beside the exe). Run `polysprite` directly; its rpath finds the libraries. Under WSL, WebGL needs
`GALLIUM_DRIVER=d3d12`.
