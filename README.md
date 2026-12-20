<p align="center">
  <img src="app/ui/vendor/brand/lockup.svg" alt="Polysprite" width="320" />
</p>

<p align="center">
  <strong>Local-first 2D &amp; 3D pixel-art studio for characters, props, and vehicles.</strong><br />
  Generate concepts, low-poly <code>.glb</code> meshes, palette-locked textures, rigs, animations, and portraits — all on your own GPU.
</p>

---

## What You Can Make

- **Characters** — Go from a text prompt or reference image to a pixel-art concept, clean T-pose (with multi-outfit swaps), low-poly `.glb` mesh, multi-view baked texture, 22-bone Mixamo skeletal rig with animation clips, and matching 2D portraits & scene CGs.
- **Props & Vehicles** — Build furniture, weapons, items, and vehicles with automatic front alignment, real-world metre sizing (with a banana for scale!), movable parts & clips, and multi-size inventory icons.
- **Built-in 3D Touch-Up & Palette Studio** — Paint, Fill, Line, Erase, See-through, Push/Smooth/Grab sculpt, 3D Cut planes, Shape & Texture Density, Weight Painting, and a live **3D Palette** editor.
- **100% Local & Offline-Ready** — One native Windows app, `polysprite.exe`: a Tauri v2 window with the studio server and the GPU engine (stable-diffusion.cpp / ggml on Vulkan, and ONNX Runtime on WebGPU for plugin models) built in. No cloud subscriptions and no telemetry.
- **AI Agent Ready (MCP)** — Connect any MCP-compatible AI agent to the built-in MCP server (`polysprite.exe --mcp`) to build, inspect, and iterate on assets right inside the open studio.

## Requirements

| | Minimum | Recommended |
|---|---|---|
| **OS** | Windows 10 / 11 (64-bit) | Windows 10 / 11 (64-bit) |
| **GPU** | GPU with current Vulkan drivers and **8 GB VRAM** (full 2D, 3D, texture &amp; rig pipeline) | **16–24 GB VRAM** (e.g. RTX 3090 / 4090) to keep models resident between steps |
| **Disk** | ~8 GB (app ~220 MB + ~7.7 GB models) | ~15 GB (with project space) |

## Quick Start

### From a Release Zip
1. Unzip `Polysprite-<version>-win64.zip` anywhere on Windows (the folder is completely portable).
2. Double-click **`polysprite.exe`**.
3. If models are missing on first launch, **Settings › Models** opens — select an existing models folder or download the available models.

### From Source
Run `git clone https://github.com/pikkelo/polysprite.git` and change into `polysprite`. Windows needs uv, Rust (`cargo`), LLVM (libclang), Visual Studio 2022 Build Tools (*Desktop development with C++*), CMake, Ninja and the Vulkan SDK (`VULKAN_SDK`). See [docs/SETUP.md](docs/SETUP.md) for details.

```bat
rem 1. Once: the Python venv the build and test tools run on (needs uv)
cargo xtask setup-python

rem 2. Build polysprite.exe (the first build also builds the sd.cpp fork)
cargo xtask build

rem Fetch ONNX Runtime for plugin models, then launch
.work\venv\tests\Scripts\python.exe scripts\fetch_ort_webgpu.py
polysprite.exe
```

`cargo xtask build` rebuilds what changed and updates `polysprite.exe` in the app folder; `--sdcpp` also rebuilds the sd.cpp fork after you change it. On Linux and SteamOS the same `cargo xtask build` builds the app, and `./run_polysprite.sh` starts it. The ONNX Runtime libraries in `runtime\ort\` are not in git; see [docs/SETUP.md](docs/SETUP.md). `polysprite.exe --studio-server --port N` runs only the studio server, for use in a browser at `http://127.0.0.1:N`.

## Drive Polysprite via MCP

Point any MCP client at `polysprite.exe --mcp` so an agent can generate, preview, and export right alongside you:

```json
{
  "mcpServers": {
    "polysprite": {
      "command": "C:\\Polysprite\\polysprite.exe",
      "args": ["--mcp"]
    }
  }
}
```

- Open Polysprite before or after the client: the server finds the running app by itself (`data\studio.port`, else `http://127.0.0.1:7865`) and its tools appear once the app is running. `--url` or `POLYSPRITE_URL` are only for unusual setups.
- In JSON, write paths with doubled backslashes (`C:\\Polysprite\\polysprite.exe`) or forward slashes (`C:/Polysprite/polysprite.exe`).
- GPU steps take from seconds to a few minutes. When one is still running after 55 s, the call returns a `job_id` and the agent continues with `wait_job`. If your client gives tools less time than that, add `"--max-wait", "20"` (seconds) to `args`; with longer tool timeouts, `"--max-wait", "600"` saves the extra calls.

Then try asking: *"Make a pixel-art knight with a blue cape, rig it with the core clips, and export for Godot."*

## Project Structure & Docs

- `src-tauri/` — Pure-Rust native application (`polysprite.exe`): Tauri window, HTTP/security and MCP transport (`src/studio/`), domain-agnostic Studio Kernel (`crates/studio-kernel/`), QuickJS-NG plugin sandbox (`crates/plugin-engine/`), stateless CPU kernels (`crates/kernels/`), and GPU worker (`crates/gpu/`).
- `plugins/` — Built-in JavaScript plugins implementing characters, props, palettes, concepts, meshes, textures, rigs, animations, portraits, and export.
- `third_party/` — Polysprite's patch to stable-diffusion.cpp (`patches/sd_cpp_anima.patch`); `scripts/build_sdcpp.py` clones and builds the fork into `third_party/sd.cpp/`.
- `app/ui/` — Offline-ready studio frontend (Three.js + crisp pixel-art 9-slice theme): interaction, viewports and pending edit buffers. The Studio Kernel coordinates applying edits and rebuild/rebake.
- `app/assets/palettes/` — Built-in pixel-art palette strips.
- `tests/` — Kernel guards, JS plugin tests, Rust unit tests, HTTP contract suites (`cargo xtask test`), and the Playwright E2E smoke suite (`cargo xtask e2e`).

`scripts\check_boundary.py` verifies the Studio Kernel, host transport, and plugin boundaries.

**More documentation:**
- [Setup and Packaging](docs/SETUP.md)
- [HTTP & Agent Jobs API](docs/API.md)
- [Test & Playwright Guide](tests/README.md)
- [Known UX Issues](docs/UX_ISSUES.md)

## Licence

Polysprite — Copyright (C) 2026 Polysprite contributors.

Polysprite’s own source code is available under the MIT License. Bundled third-party code, assets, and model weights have their own terms. Find them in **Settings › About** and the [third-party notices](THIRD_PARTY_NOTICES.md). [MIT License](LICENSE) · [License texts](LICENSES/)

- **Anima** and LoRAs/adapters built on it: CircleStone Labs Non-Commercial License v1.2 (non-commercial model use; generated outputs may be used commercially). Built on NVIDIA Cosmos.
- **Hunyuan3D** (the background-removal port, 3D shape model and Hunyuan3D-2 Paint texture model): [Tencent Hunyuan 3D 2.0 Community License](LICENSES/Tencent-Hunyuan3D-2.0-Community-License.txt). Polysprite is not affiliated with or endorsed by Tencent.
