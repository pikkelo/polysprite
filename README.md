<p align="center">
  <img src="app/ui/vendor/brand/symbol.svg" alt="Polysprite icon" width="64" height="64" />
</p>

<h1 align="center">Polysprite</h1>

<p align="center">
  <strong>Free, open-source desktop studio for generating and editing 2D pixel art and low-poly 3D models on your GPU.</strong><br />
  Local generative models + built-in 2D/3D editors in one portable app — less time juggling Python and ComfyUI, more time making things.
</p>

<!-- Update the itch.io and Civitai links below once those listings are live -->
<p align="center">
  <a href="https://pikkelo.itch.io/polysprite"><img src="https://img.shields.io/badge/itch.io-Download_App-FA5C5C?style=flat-square&logo=itchdotio&logoColor=white" alt="Download on itch.io" /></a>
  <a href="https://huggingface.co/pikkelo/polysprite-models"><img src="https://img.shields.io/badge/Hugging_Face-Models-FFD21E?style=flat-square&logo=huggingface&logoColor=19121c" alt="Models on Hugging Face" /></a>
  <a href="https://civitai.com/user/pikkelo"><img src="https://img.shields.io/badge/Civitai-Pixel_Art_LoRAs-1971C2?style=flat-square&logoColor=white" alt="Pixel Art LoRAs on Civitai" /></a>
  <a href="https://github.com/pikkelo/ComfyUI-Polysprite"><img src="https://img.shields.io/badge/ComfyUI-Custom_Nodes-2A9D8F?style=flat-square&logo=github&logoColor=white" alt="ComfyUI-Polysprite Nodes" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-6B5375?style=flat-square" alt="MIT License" /></a>
</p>

<p align="center">
  <img src="docs/screenshots/3d-character-studio.png" alt="Polysprite 3D Character Studio — Comic Rogue" width="880" />
</p>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshots/concept-palette-swap.png" alt="2D Concept tool previewing a live Kirokaze Gameboy palette swap with Before/After split" width="430" /><br />
      <sub><strong>2D Concept</strong> — Pixel-art generation, transparent cutouts, inpainting &amp; palette swapping</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshots/3d-prop-studio.png" alt="3D Prop studio with 6-angle texture painting" width="430" /><br />
      <sub><strong>Low-Poly 3D</strong> — Low-poly meshes, 6-angle textures &amp; 3D touch-up</sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="docs/screenshots/pipeline-comic-rogue.png" alt="Concept to T-pose to rigged 3D turnaround" width="860" /><br />
      <sub><strong>End-to-end character flow</strong> — 2D concept → front T-pose → rigged 3D front, 3/4, and back views</sub>
    </td>
  </tr>
</table>

<!-- Sprites workbench & Export screenshots can be added here once their UI pass finishes -->

---

## What It Does

- **Low-poly 3D characters** — Concept → front T-pose → `.glb` mesh → 6-angle pixel texture → auto-rigging to a Mixamo rig with animation clips, plus extra outfits on the same body.
- **Props & vehicles** — Weapons, chests, furniture, and vehicles sized in real-world metres (with a banana for scale), movable parts, and inventory icons.
- **2D sprites, portraits & scenes** — 1:1 pixel sprites, expression portraits, paper-doll outfit layers, and scenes with transparent cutouts and brush redrawing.
- **Built-in 3D & pixel editing** — Paint, fill, erase, sculpt, cut geometry, tune polygon/pixel density, paint bone weights, or swap colors live across 57 Lospec palettes (or your own).
- **Exports** — Rigged or static `.glb` models, nearest-neighbor textures, shaders, clips, and icons for **Godot**, **Unity**, and **Three.js**.
- **Portable & offline** — Runs locally from one folder (`polysprite.exe`) with no Python setup and no telemetry.

---

## What Your PC Needs

| | Minimum | Comfortable | Recommended |
|---|---|---|---|
| **OS** | Windows 10 / 11 (64-bit) or Linux / SteamOS (x64) | Windows 10 / 11 (64-bit) or Linux / SteamOS (x64) | Windows 10 / 11 (64-bit) or Linux / SteamOS (x64) |
| **Graphics Card** | Vulkan-capable GPU with **8 GB VRAM** *(runs the full 2D, 3D, texture & rig pipeline; close other GPU apps)* | **12–16 GB VRAM** *(fewer model swaps between steps)* | **24 GB VRAM** *(e.g. RTX 3090 / 4090 — keeps models loaded unless a step needs the whole card)* |
| **Storage** | About **9 GB** for the app and default models, plus your projects *(optional HyPaint adds **3.2 GB**)* | SSD recommended for faster model loading | SSD recommended |

> **Note:** An up-to-date graphics driver from NVIDIA, AMD, or Intel helps Vulkan run without issues.

---

## Getting Started

1. **Unzip to a short folder path**
   Download the Windows zip from itch.io and extract it somewhere short, like `C:\Polysprite` or `D:\Polysprite` *(very long Windows folder paths can break zip extraction)*.
2. **Open `polysprite.exe`**
   Double-click **`polysprite.exe`**. Windows needs WebView2 (included in Windows 11 and current Windows 10).
   *(If Windows SmartScreen warns about an unknown publisher, click **More info** and then **Run anyway** — the app isn't code-signed.)*
3. **Get the AI models**
   On first launch, **Settings › Models** opens automatically if models are missing:
   - **Inside the app:** Click **Download** to fetch the models straight into `data\models\`.
   - **From itch.io model zips:** If you downloaded the `models` (or `models-extra`) archive on itch.io, extract it into the same `Polysprite` folder so the files land in `data\models\`.
   - **Existing folder:** If you already have the models on another drive, point **Settings › Models** at that folder.

<details>
<summary><strong>Where files are stored &amp; how to uninstall</strong></summary>

By default, your files go inside your `Polysprite` folder:

- `projects\` — your saved characters, props, and sprites
- `exports\` — your exports
- `data\` — working files and downloaded AI models (`data\models\`)
- `logs\` — local engine logs (prompts and personal names are replaced with placeholders)
- `settings.json` — your chosen models folder and GPU memory tier

*(Windows WebView2 also keeps a browser cache in `%LOCALAPPDATA%\com.polysprite.studio`.)*

You can move or back up Polysprite by copying the folder, and uninstall it by deleting the folder.

</details>

<details>
<summary><strong>Linux &amp; SteamOS</strong></summary>

Unpack `Polysprite-<version>-steamos.tar.gz` (or the zip you download from itch.io) and run `./polysprite`. You can add it to Steam as a non-Steam game. Model setup works the same way under **Settings › Models**.

</details>

---

## Optional: Connecting an AI Assistant (MCP)

If you use an MCP client (like Claude Desktop, Cursor, or Antigravity), `polysprite.exe --mcp` lets it talk to your open Polysprite window to run steps, inspect previews, and export files:

```json
{
  "mcpServers": {
    "polysprite": {
      "command": "C:/Polysprite/polysprite.exe",
      "args": ["--mcp"]
    }
  }
}
```

- You can open Polysprite before or after the client — it finds the running app automatically (`data\studio.port`, else `http://127.0.0.1:7865`).
- Example prompt: *"Make a pixel-art knight with a blue cape, rig it with the core clips, and export for Godot."*

<details>
<summary><strong>Timeout &amp; port flags</strong></summary>

- GPU steps can take from a few seconds to a couple of minutes. After 55 seconds, a still-running call returns a `job_id` and continues through `wait_job`.
- If your client has a shorter tool timeout, add `"--max-wait", "20"` (seconds) to `"args"`. With longer timeouts, `"--max-wait", "600"` skips the extra polling calls.
- `--url` or `POLYSPRITE_URL` points `--mcp` at a custom address, and `polysprite.exe --studio-server --port N` runs just the studio server for use in a browser at `http://127.0.0.1:N`.

</details>

---

## Building from Source & Docs

Polysprite is a Rust + Tauri v2 app with `stable-diffusion.cpp` / `ggml` (Vulkan) and ONNX Runtime (WebGPU) built in. Python is only used by the build and test scripts, not by the finished app.

<details>
<summary><strong>Build commands &amp; folder layout</strong></summary>

Building on Windows requires `uv`, Rust (`cargo`), LLVM (`libclang`), Visual Studio 2022 Build Tools (*Desktop development with C++*), CMake, Ninja, and the LunarG Vulkan SDK (`VULKAN_SDK`). See **[docs/SETUP.md](docs/SETUP.md)** for full details and Linux instructions.

```bat
rem 1. Once: set up the Python venv for build and test scripts (needs uv)
cargo xtask setup-python

rem 2. Build polysprite.exe (first build also builds the patched sd.cpp fork)
cargo xtask build

rem 3. Fetch ONNX Runtime + WebGPU for plugin models, then run
.work\venv\tests\Scripts\python.exe scripts\fetch_ort_webgpu.py
polysprite.exe
```

`cargo xtask build` rebuilds what changed (`--sdcpp` also rebuilds the `stable-diffusion.cpp` fork). On Linux / SteamOS, `cargo xtask build` stages the runtime and `./run_polysprite.sh` launches the app.

**Folders:**
- `src-tauri/` — Native Rust host: Tauri window, HTTP/SSE and MCP transport (`src/studio/`), Studio Kernel (`crates/studio-kernel/`), QuickJS-NG plugin sandbox (`crates/plugin-engine/`), CPU math kernels (`crates/kernels/`), and GPU worker (`crates/gpu/`).
- `plugins/` — Built-in JavaScript plugins for concepts, 2D sprites, low-poly 3D characters and props, palettes, Anima, Hunyuan3D, SkinTokens rigging, and exports.
- `app/ui/` — Studio frontend (vanilla JS + Three.js) and 57 pixel palettes in `app/assets/palettes/`.
- `third_party/` — Patch and native accelerators for `stable-diffusion.cpp`.
- `tests/` — Boundary guards, JS plugin tests, Rust unit tests, HTTP suites (`cargo xtask test`), and Playwright browser tests (`cargo xtask e2e`).

</details>

**More docs:** [Setup & Packaging](docs/SETUP.md) · [HTTP & Agent Jobs API](docs/API.md) · [Testing Guide](tests/README.md) · [Known UX Issues](docs/UX_ISSUES.md)

---

## Licences

Polysprite — Copyright (C) 2026 Polysprite contributors.

- **Polysprite's code:** **[MIT License](LICENSE)**.
- **Third-party libraries, palettes & AI models:** Each carries its own terms — see **Settings › About**, **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**, and **[LICENSES/](LICENSES/)**:
  - **Anima** *(2D generation, pixel-art & style LoRAs, T-pose, transparency, and Anima multi-view painting)*: **CircleStone Labs Non-Commercial License v1.2** (built on NVIDIA Cosmos under the NVIDIA Open Model License). The model weights are for non-commercial, non-production use. **Generated images and textures may be used commercially** under CircleStone's terms.
  - **Hunyuan3D** *(3D shape generation, background-removal port, and optional Hunyuan3D-2 Paint)*: **[Tencent Hunyuan 3D 2.0 Community License](LICENSES/Tencent-Hunyuan3D-2.0-Community-License.txt)** *(excludes the EU, UK, and South Korea, and restricts training non-Hunyuan models on outputs; Polysprite is not affiliated with or endorsed by Tencent)*.
  - **SkinTokens** *(auto-rigging)*: **MIT License**. **Qwen3 & Qwen-Image VAE**: **Apache-2.0**.
