# Polysprite Studio Kernel — Contracts

This document defines the wire, Rust, Studio Kernel, Plugin API, and UI contracts for Polysprite.

**Core Principles:**
- **Two clean layers, pure Rust + JavaScript:** `polysprite.exe` (Rust: Shell, HTTP/SSE, MCP, GPU Worker, CPU Kernels, QuickJS/Wasmtime Plugin Engine, and `crates/studio-kernel`) + live-reloading JavaScript (`plugins/` for *all* workflows + `app/ui/`).
- **Domain-agnostic Studio Kernel:** domain workflows live in plugins, not `src-tauri/crates/studio-kernel/`. Every workflow — including `plugins/concept/`, `plugins/sprite/` and `plugins/lowpoly/` — runs in the exact same QuickJS + Blob-Handle + sandboxed-frame plugin host.
- **Handcrafted, flat, procedural Rust & vanilla JS:** No enterprise DI frameworks, no compatibility shims, no bundlers.
- **Version 1 everywhere:** `project.json` uses `schema: 1`, plugins use `api = "1"`, `GET /ui/manifest` uses `api: "1.0"`, and `window.ps.version` is `"1.0"`.
- **Copywriting rule:** Keep UI text, tool descriptions, and docs plain and concrete (avoid generic marketing buzzwords).

---

## 1. GPU Worker & Dedicated-VRAM Contract

### 1.1 `GET /health` Response (Generic Engine Map + Live Dedicated VRAM)
Replaces hardcoded `ResidencyMap { anima, shape_3d, paint }` assumptions across `worker.rs` and `vram.rs`.

```json
{
  "ok": true,
  "backend": "vulkan",
  "devices": [
    {
      "index": 0,
      "name": "NVIDIA GeForce RTX 3090",
      "description": "Vulkan0",
      "discrete": true,
      "vram_total_mb": 24576.0,
      "vram_used_mb": 1420.0,
      "vram_free_mb": 23156.0
    }
  ],
  "vram": {
    "total_mb": 24576.0,
    "used_mb": 1420.0,
    "free_mb": 23156.0,
    "source": "vulkan_budget"
  },
  "loaded": {
    "llm": { "vram_mb": 3420.0, "detail": "model (ctx 16384)" }
  }
}
```
- `vram.source`: `"vulkan_budget"` | `"dxgi"` | `"nvidia_smi"` | `"drm"` | `"unknown"`.
- `loaded`: map from engine ID (`"anima"`, `"hy3d"`, `"hy3d_paint"`, `"llm"`, `"onnx_plugin"`, or future engines) to `{ "vram_mb": number | null, "detail": string }`. Only resident engines appear as keys.
- When dedicated VRAM cannot be detected (`vram.total_mb == null`), `vram.rs` resolves `auto` to tier **`"24"`** (`"8"` on a Steam Deck). A worker that gets no tier from `/config` or `POLYSPRITE_WORKER_TIER` / `POLYSPRITE_GPU_MEMORY_TIER` also uses 24.

### 1.2 Residency Table & Eviction (`worker.rs`)
- Routes the worker does not serve:
  `/raster/rasterize`, `/raster/render_view_fused`, `/raster/splat2d`, `/raster/interpolate`, `/raster/fast_bake`, `/studio/mode_downscale`, `/studio/remap_palette`, `/anima/tae_decode`.
- `EngineSlot` covers the 5 resident engines: `Anima`, `Hy3d`, `Hy3dPaint`, `Llm`, `OnnxPlugin`.
- Every GPU route calls `WorkerSlots::free_for(job, low_vram, keep_loaded)` under `gpu_lock`. It unloads exactly
  the engines `always_free` lists (per-route rules), then reads free dedicated VRAM.
  That reading only records what the job's engine holds once loaded (`/health` `loaded[*].vram_mb`). No reserve is
  kept back, no job estimates its VRAM, and free memory (known or not) never frees anything the table keeps.

  | Job | Frees first |
  |---|---|
  | Anima generate / alpha | HY3D and the LLM when `low_vram` or tier < 24; always HunyuanPaint |
  | Anima MV-Paint | HY3D, the LLM, HunyuanPaint |
  | HunyuanPaint | HY3D, the LLM, Anima |
  | Rig | HY3D, the LLM, Anima, HunyuanPaint |
  | HY3D generate | Anima unless `keep_loaded` on 16 GB+; the LLM unless `keep_loaded` on 24 GB+; HunyuanPaint |
  | HY3D remesh, ONNX run / generate | nothing |
  | LLM load / generate | HY3D and Anima below 16 GB; HunyuanPaint (then see the planner in 1.3) |
- Out of memory: only HY3D generate and remesh retry, once, after freeing Anima, the LLM and HY3D's sessions,
  without keeping the sessions. Every other job reports the error.
- `POST /unload` frees every engine (the built-in LLM included) and answers `409 {busy}` while a job holds
  `gpu_lock`. The studio's `/unload` ("Free GPU memory") calls only this: it never asks an external
  LLM server to unload.
- The worker reads its GPU devices once at start-up, before serving, so `/health` never starts GGML's backends
  while a job starts sd.cpp.
- `onnx_plugin.rs` caches up to two sessions. A GPU run failure tries the next ONNX backend. Cancellation sets
  ONNX Runtime's terminate flag and returns `interrupted` without retrying on another backend.
- `hy3d.rs` runs shape generation and remesh on ggml Vulkan from the three Q8_0 GGUF files.
- `ort_env.rs` prefers a discrete WebGPU adapter and supports a vendor ONNX Runtime followed by WebGPU and CPU fallback. Pinned native accelerators can serve supported model files before ONNX Runtime.
- Local external servers: at the start of every GPU turn the host calls `LlmService::release_local_llm()`
  (setting `local_llm_evict` = "auto"): a loopback llama.cpp server used for inference
  saves its slot and unloads its model (kept loaded when no slot is known or saving fails, or while a request
  runs); a loopback OpenAI-compatible server is asked to unload. The next request restores the slot (`id_slot`).
- Endpoint pictures: whether an endpoint's model takes images is what its server's model list says
  (`architecture.input_modalities`, asked on each request and on Test; no setting). A model that lists nothing is
  sent pictures, and a server that then refuses one shows its own error.

### 1.2b Worker Routes (`worker.rs`)
All answers are JSON; failures are `{ok:false, error}` with a 5xx status.
- `GET /health`: devices, dedicated VRAM and the `loaded` engine map (1.1).
- `POST /config`: `{tier_gb?, models_root?}` sets the memory tier and models folder live.
- `GET /progress`, `GET /progress/preview`: the running job's stage, fraction and latest step preview. The preview's
  `job_id` is the `X-Polysprite-Job` header of the request it was made for.
- `POST /cancel`: stops the running job (its call returns `interrupted`).
- `POST /unload`: frees every engine; `409 {busy}` while a job runs (1.2).
- `POST /anima/generate`, `/anima/alpha`, `/anima/mvpaint`: sd.cpp image generation, alpha cut-out and six-view painting.
- `POST /paint/hunyuan`: Hunyuan multi-view paint.
- `POST /hy3d/generate`, `/hy3d/remesh`: Hunyuan3D shape and latent remesh.
- `POST /rig/generate`: SkinTokens rig.
- `POST /onnx/run`, `/onnx/generate`: plugin ONNX models.
- `POST /llm/load`, `/llm/generate`: the experimental language engine (1.3, builds with `--llm` only).
Plugins reach only the inference routes in `PLUGIN_GPU_ENDPOINTS` (`src/studio/kernel_host.rs`), through `ctx.gpu.call`; the rest belong to the host.

### 1.3 `POST /llm/load` & `POST /llm/generate`
**Request JSON** (unknown fields are refused):
```json
{
  "model_path": "...",
  "mmproj_path": "... or null",
  "n_ctx": 8192,
  "prompt": "... or null",
  "messages": [ { "role": "system|user|assistant|tool", "content": "...", "tool_calls": [] } ],
  "tools": [ { "type": "function", "function": { "name": "...", "parameters": {} } } ],
  "images": ["<base64 png/jpeg>"],
  "grammar": "... or null",
  "thinking": false,
  "stream": false,
  "max_tokens": 512,
  "temperature": 0.0,
  "top_p": 0.95,
  "seed": 0,
  "flash_attn": null,
  "kv_cache_type": null
}
```
- **Context and placement (`llm.cpp` planner):**
  - The model loads at exactly `n_ctx` (default 8192); there is no context ladder and no `n_ctx_min`.
  - Flash attention and a `q8_0` KV cache only on request (`flash_attn: true`, `kv_cache_type: "q8_0"`, which needs
    flash attention); left out, llama.cpp's own defaults.
  - llama.cpp's own memory simulation (metadata only, no allocation) says what each GPU device would hold. Every
    layer goes to the GPU when that fits the device's free dedicated memory with 512 MB left free (other apps and
    Windows take some between the measurement and the load).
  - When it doesn't fit, nothing is loaded yet: the worker frees its other engines and the plan runs again. Only then
    may some layers stay on the CPU (the output first, then the last layers), never spilling into shared memory;
    when not even the output fits, `507 out_of_memory`.
  - A loaded model serves the next request with the same `n_ctx` and cache settings. One that got only some layers is
    loaded again, to fit whole, once another engine has freed memory.
- **Template & thinking:** the model's own chat format; `ensure_vision` cleanly swaps
  `mmproj` when `mmproj_path` changes. With tools the model answers `{"done": ...}` or `{"call": {"tool", "args"}}`
  under a grammar, returned as `text` or `tool_calls`.
- **Streaming (`stream: true`):** Returns `Content-Type: text/event-stream` UTF-8 JSON events:
  - `data: {"type":"phase","detail":"Loading|Getting ready|Reading|Viewing picture|Writing","fraction":0.0}`
  - `data: {"type":"thinking","delta":"..."}`
  - `data: {"type":"delta","delta":"..."}`
  - `data: {"type":"tool_call","id":"...","function":{"name":"...","arguments":"..."}}` (with tools, at the end)
  - `data: {"type":"done","text":"...","thinking":"...","interrupted":false,"n_ctx_used":8192,"gpu_layers":999,"stats":{"prompt_tokens":0,"reused_tokens":0,"generated_tokens":0},"load_s":0.0,"elapsed_s":0.0}`
  - `data: {"type":"error","status":413|500|507,"code":"too_long|out_of_memory|internal","error":"..."}`
- **Non-streaming (`stream: false`):** Returns the exact `"done"` JSON object with `"ok": true`.

### 1.4 Single Local Worker Supervision (`infer_client.rs` & `shell/mod.rs`)
- `shell/mod.rs` does not eagerly spawn `--infer-worker` for local runs and parses `--studio-server --port` via `flag_val("--port")` (supporting `--port N` and `--port=N`).
- `InferClient` owns lazy local `--infer-worker` supervision: gives `POLYSPRITE_WORKER_TOKEN` precedence over `secrets.json["remote_worker_token"]`, clears failed `fixed_url` after failover, and forwards live tier/`models_root` changes cleanly.

---

## 2. Pure CPU Kernels & Plugin Engine Contract

### 2.1 Pure `crates/kernels` (Zero Disk Paths, Zero HTTP Codes)
- Every exported entry point takes pure byte slices / typed arrays / resolved RGB palettes and returns `Result<T, KernelError>` (domain error kinds, never HTTP status integers and never direct workspace disk I/O).
- Required kernel helpers:
  1. `preview3d`: supports `pitch_deg`, `focus_box`, `ray_pick(x, y)`, and `overlay_unseen(mask)`.
  2. `tone_match`: view brightness/color harmonization over RGBA buffers.
  3. `outline_hull`: inverted-hull outline mesh generation over GLB bytes.
  4. `pixel` / `glb_io`: `to_white_rgb`, `composite_rgba`, `contact_sheet`, and `save_glb(..., include_normals: bool)`.

### 2.2 `crates/plugin-engine`
- `CallRec.host_left` scales with `budget_ms` (not hardcoded `self.limit`).
- Supports all typed-array dtypes in binary `$nd` descriptors (`uint8`, `int8`, `uint16`, `int16`, `uint32`, `int32`, `int64`, `float16`, `float32`, `float64`, `bool`).
- `ActionError` in `prelude.js` accepts both `new ActionError(msg, { code, status })` and shorthand `new ActionError(msg, "not_found")`, preserving `status` and `"internal"` codes cleanly.

---

## 3. Pure-Rust Domain-Agnostic Studio Kernel (`crates/studio-kernel`)

### 3.1 Core Types (`registry.rs`)
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect { Read, Project, Global }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UndoPolicy { Snapshot, Keep, Clear }

pub struct ProjectKind {
    pub id: String,                     // ^[a-z][a-z0-9_-]{0,40}$
    pub label: String,
    pub plural: String,
    pub new_label: String,
    pub owner: String,                  // "plugin:<name>"
    pub primary_screens: Vec<String>,   // Top-bar tabs shown by default
    pub default_screen: String,         // Must be in primary_screens
    pub uses_variants: bool,
    pub variant_label: String,          // e.g. "Outfit" (character), "Variant" (prop)
    pub protected_variants: BTreeMap<String, String>, // Variant ids mapped to display labels; the kernel refuses to rename or delete them
    pub init_data_fn: Option<String>,
    pub hydrate_data_fn: Option<String>, // validates or normalizes saved data on open
    pub init_variant_fn: Option<String>,
    pub summarize_fn: Option<String>,
    pub export_fn: Option<String>,
}

pub struct Slot {
    pub id: String,                     // e.g. "screen.workbench", "screen.view", "app.drawer", or a slot a screen page offers
    pub screen: Option<String>,
    pub region: String,
    pub owner: String,
    pub capabilities: Vec<String>,      // e.g. ["viewer"]
}

pub struct Artifact {
    pub id: String,
    pub label: String,
    pub owner: String,
    pub kinds: Option<Vec<String>>,     // None = all kinds
    pub scoped_to_variant: bool,
    pub depends_on: Vec<String>,
    pub files: Vec<String>,             // Relative POSIX paths/globs owned by this artifact
    pub data_keys: Vec<String>,         // Keys in data/variant data cleared on invalidation
    pub present_fn: Option<String>,
    pub validate_fn: Option<String>,    // checks a proposed `ctx.artifacts.write` before it is applied
}
```
- **No reserved screen IDs or order bans:** Every screen registers through `Registry::screens`.
- **Mandatory `Effect`:** Action registration rejects any declaration missing `effect`, and rejects `Effect::Project` missing `undo`. `Effect::Read` and `Effect::Global` never take the project write lock, never bump `state_version`, and never touch project Undo.
- **Deferred stage validation:** Hook stage targets are validated in `Registry::validate()` after all plugins register (no alphabetical load-order failures).

### 3.2 Project Envelope, Variants & Unified Undo (`project.rs`, `undo.rs`)
```text
projects/<folder>/<slug>/
  project.json             # Kernel envelope ONLY
  data/<plugin>/...        # Kind-owned & plugin-owned project files (ctx.projectData)
  variants/<vid>/          # Created only when kind.uses_variants == true
    <plugin>/...           # Variant files (ctx.variantData(vid))
  .polysprite/             # Dot-prefixed: skipped by library, duplicate, export, and version scans
    undo/<seq>/            # Transaction snapshots (manifest.json + hardlinks/copies, relative paths)
    versions/<id>/         # Named project snapshots
    lock.json              # Which process has the project open
    tmp/                   # Atomic scratch space
```
Deleted projects and folders move to `<projects>/.deleted/<token>` and come back with undelete.
**`project.json` schema:**
```json
{
  "schema": 1,
  "kind": "character",
  "title": "Knight",
  "untitled": false,
  "created": "2026-12-11T04:00:00Z",
  "updated": "2026-12-11T04:15:00Z",
  "active_variant": "default",
  "data": {},
  "ext": {}
}
```
- Unknown `kind` values are preserved verbatim on disk and in memory (never coerced).
- Folder renaming follows `project.title` uniformly across every `ProjectKind`.
- Any plugin with the `projects` permission may write any declared artifact with `ctx.artifacts.write(id, {files, data}, {variant})`, and any project data key. The write joins the enclosing project Undo unit and clears everything downstream in the declared graph for the affected variant or project. An artifact's own `validate` can refuse a proposed write. Changes to declared artifact keys through `ctx.project.setData` follow the same graph. A plugin's private state (`setExt`, its own files) stays private to it.
- `undo.rs` is the **single** undo/redo/version transaction engine (`ctx.undo.transaction(label, paths)`, `edits.apply`), storing only workspace-relative POSIX paths on disk (survives renames, zero in-RAM byte leaks).

- Transaction snapshots record each covered directory as `"directory"` in the before and after maps.
  Undo, Redo and rollback restore empty directories and remove only directories that are empty.
- `POST /api/lite/edits/apply` runs as one project job. `POST /api/lite/jobs/stop` cancels queued
  and running jobs. Apply checks for cancellation while waiting for the lock, between actions and before
  commit. A non-interruptible step finishes first. Stop or an action returning `interrupted: true`
  rolls back the transaction and leaves all edits pending. Without interruption, `partial: true`
  ends the batch and commits the applied prefix, including the partial result.
- Direct HTTP calls to long or GPU actions and Apply report cancellation with HTTP 200 and
  `interrupted: true`. Check the flag before consuming a successful result. The job API and MCP retain
  their terminal statuses (`cancelled` or `interrupted`) and job error details.

### 3.3 Storage Brokers & Zero-Copy Host Blob Store (`storage.rs`, `blobs.rs`)
- **`Broker` quotas & incremental accounting (no per-write `os.walk`):**
  - `ctx.projectData`: `<project>/data/<plugin>/` (1 GB/project, 128 MB/file, 5,000 files).
  - `ctx.variantData(vid)`: `<project>/variants/<vid>/<plugin>/` (only on `uses_variants == true` kinds).
  - `ctx.me.data`: `<data>/plugin-data/<plugin>/` (256 MB, 32 MB/file, 2,000 files; mutating action required).
  - `ctx.exports`: `<exports>/` (flat, 512 MB/file, Mark-of-the-Web on all writes).
- **File allowlist in `ctx.projectData`:**
  - Allows `DATA_TYPES` + real web/script/shader text files: `.html`, `.htm`, `.css`, `.js`, `.mjs`, `.svg`, `.lua`, `.glsl`, `.wgsl`, `.json`, `.txt`, `.md`, `.toml`, `.yaml`, `.yml`.
  - Automatically applies Windows **Mark-of-the-Web (`ZoneId=3`)** to loose `.js`, `.mjs`, `.html`, `.htm`, `.svg`, `.xml` writes (refusing unmarked writes on non-NTFS drives).
  - Strictly forbids `NEVER_TYPES` (`.exe`, `.com`, `.bat`, `.cmd`, `.ps1`, `.vbs`, `.dll`, `.pyd`, `.py`, `.sh`, `.lnk`, `.msi`, `.jar`, macro docs) everywhere.
- **Host Blob Handles (`blobs.rs` / `ctx.blobs`):**
  - Opaque handle JSON value: `{"$blob": "<handle_id>"}`, scoped to one action invocation (auto-freed on return; bounded host cap e.g. 1 GB per call).
  - Operations: `ctx.blobs.create(bytes)`, `read(handle)`, `size(handle)`, `drop(handle)`. Brokers read files as handles with `readBlob(name)`; `ctx.library.readAssetBlob(project, assetId)` does the same for library assets.
  - `ctx.projectData.writeBlob(name, handle)`, `ctx.variantData(vid).writeBlob(name, handle)`, `ctx.exports.writeBlob(name, handle)`, `ctx.kernels.*`, `ctx.nd` and `ctx.gpu.call(...)` all accept and return `{"$blob": id}` directly in Rust RAM with zero copy into QuickJS's 256 MB heap.

### 3.4 Generic `Library` Asset Manifest (`library.rs`)
`ctx.library` has **zero** domain methods. It is async and has only `projects({ kind?, assetType? })`, `info(project)`, `readAsset(project, assetId)` and `readAssetBlob(project, assetId)`. Every `ProjectKind.summarize` returns:
```json
{
  "name": "knight",
  "path": "Heroes/knight",
  "folder": "Heroes",
  "title": "Knight",
  "kind": "character",
  "available": true,
  "requires_plugin": null,
  "stage": "Rigged",
  "mtime": 1765425600.0,
  "thumb_url": "/api/lite/library/asset?project=Heroes%2Fknight&id=thumb",
  "active_variant": "default",
  "variants": [ { "id": "default", "name": "Default", "meta": {} } ],
  "assets": [
    {
      "id": "variant:default/mesh",
      "type": "mesh/glb",
      "label": "Default (Rigged)",
      "variant": "default",
      "rel_path": "variants/default/character/rigged.glb",
      "url": "/api/lite/library/asset?project=Heroes%2Fknight&id=variant%3Adefault%2Fmesh",
      "meta": { "height_m": 1.72, "clips": [{"name": "Idle_Breathe", "duration_s": 2.4}], "bones": ["Hips", "Hand.R"] }
    }
  ],
  "meta": {}
}
```

### 3.5 Unified Model Registry, LLM Transport and Agent Jobs

- `models.rs` manages the model registry and checks pinned downloads. A plugin may read the
  model side files its manifest marks readable. `ctx.me.readModelText` checks that the model is installed and reads up to 32 MiB of UTF-8. `ctx.me.modelRead` reads bytes.
- `llm.rs` connects to built-in and OpenAI-compatible models. The kernel settings are
  `llm.config` (including `temperatures`, the user's temperature by model key), `llm.generation` (`n_ctx`) and the
  endpoint-bound secrets `llm.api_key` and `llm.api_key_endpoint`. The shell's agent approval prompt reads
  `agents.without_asking`.
- Sampling: a request carries only a value someone chose: the calling plugin's `temperature`, `maxTokens` or `seed`,
  else the user's temperature for the model, else what the model's `[models.<id>.sampling]` declares (`temperature`,
  `top_p`). Otherwise nothing is sent and the model's server uses its own defaults. The worker's top-k is fixed at 64.
- Only builds with `--llm` register the `llm` model group or scan local language weights. The default is the one `[models.<id>]` entry in the `llm` group with `default = true`: its folder id is the
  default model key (`b:<id>`) until the user picks another, and its `label` is its display name.
- Agent discovery uses the registry's agent-callable actions. `find_tools`, `describe_action`
  and `call_action` are kernel tools. A plugin with the agent permission uses the same catalogue
  and calls actions with the agent actor.
- A long plugin action uses the normal jobs endpoints to submit, poll or stop work. Its
  `kernel.job.publish` call updates the job's `output.plugin` snapshot. Model completion
  running in that job exposes current text, thinking and phase in `output.llm`.
  Plugin pages can read job summaries and files within their own job scope.

### 3.6 Plugin API (`studio-kernel/src/plugins/`)
- `plugin.toml`: `api = "1"`, `default` (`"on"` or `"off"`, default off), `kinds` optional (absent = all kinds), `permissions` in `["library", "projects", "gpu", "llm", "exports", "agent"]`, `extra_data_types`, `[sources]`, `[models.*]`, `[llm.*]`, `[settings.*]`, `[[pages]]`, `[[drawers]]`. Unknown keys are refused.
- `definePlugin({...})` keys: `projectKinds`, `screens`, `slots`, `artifacts`, `steps`, `methods`, `actions`, `agentReply`, `routes`, `hooks`, `stages`, `exporters`, `pages`, `settings`.
- Clean `ctx` surface (zero domain shortcuts): `ctx.me` (own data, files, settings, model reads), `ctx.project` (`info`, `data`, `setData`, `ext`, `setExt`, variant calls, `keepVersion`), `ctx.projectData`, `ctx.variantData(vid)`, `ctx.blobs`, `ctx.projects` (`list`, `info`, `open`, `create`, `save`, `rename`, `move`, `duplicate`, `delete`), `ctx.library`, `ctx.exports`, `ctx.artifacts` (`evaluate`, `invalidate`, `write`), `ctx.undo`, `ctx.call`, `ctx.sleep`, `ctx.runHooks`, `ctx.exporters`, `ctx.kernels` (the op table of `crates/kernels`, blob-aware), `ctx.nd` (numpy-style arrays held in Rust), `ctx.wasm`, `ctx.gpu` (`call`, `withTurn`, `health`, `vram`), `ctx.onnx` (all `$nd` dtypes), `ctx.llm` (`available`, `ask`), `ctx.progress`, `ctx.cancelled`, `ctx.log`. A plugin's code also has `console.log/info/warn/error/debug`; its lines and what its pages print or throw are kept per plugin (last 300, in memory) and read with `plugin.logs`.
- The kernel owns mechanism: JavaScript owns every workflow and default. The kernel's op table (`plugins/kernels_bridge.rs`, `crates/kernels/src/plugin_ops.rs`) holds maths primitives only; workflow steps and array glue are plugin JavaScript on `ctx.nd`.
- Routes receive pre-parsed `req.queryParams: Record<string, string[]>`. Dev-mode watcher hot-reloads changed JS plugins in milliseconds without recompiling Rust.

### 3.7 Native HTTP, WebGuard & MCP (`http.rs`, `mcp.rs`, `server.rs`)
- Prefix-scoped plugin CSP always receives the real `Host` header directly from Axum (`script-src http://127.0.0.1:<port>/api/lite/ui/f/<tok>/ 'wasm-unsafe-eval'`).
- Cached `build_csp_for_ui` (mtime-invalidated); fixed `http_log_middleware` route matching; drop dead `trace.log`; reject `//` segments consistently; percent-decode `Rest` path segments cleanly.
- `POST /api/lite/projects/pending` accepts `{path, count}` from the studio window. A report for the open project expires after 60 seconds or when the open project changes. Agent and plugin project transitions reject outstanding pending edits with `pending_edits` until the report clears or expires.
- `mcp.rs`: `new_multi_thread().worker_threads(2)`, raw-byte SSE UTF-8 framing, `instructions`/`oom_hint` built dynamically from registered plugins/tools (no hardcoded product prose in Rust), `EXIT_ON_STDIN_EOF_ENV=1` + `portfile::remove_if_pid`.

---

## 4. UI Shell, Workbench Frames & 3D Kit Contract

### 4.1 `GET /ui/manifest` Shape
```json
{
  "api": "1.0",
  "kinds": [
    {
      "id": "character",
      "label": "Character",
      "plural": "Characters",
      "new_label": "New Character",
      "owner": "plugin:concept",
      "primary_screens": ["concept", "sprite", "3d"],
      "default_screen": "concept",
      "uses_variants": true,
      "variant_label": "Outfit"
    }
  ],
  "screens": [
    {
      "id": "concept",
      "label": "Concept",
      "layout": "workbench",
      "view": "script",
      "kinds": ["character", "prop"],
      "order": 10,
      "primary": true,
      "owner": "plugin:concept",
      "slots": ["screen.workbench"],
      "cards": [],
      "results": null,
      "doing": "",
      "making": ""
    }
  ],
  "slots": [],
  "actions": { "id": { "method": "POST", "path": "/...", "title": "...", "owner": "...", "effect": "read|project|global", "long": false } },
  "pages": [ { "id": "...", "owner": "...", "title": "...", "slot": "...", "screen": "...", "step": null, "tool": null, "kinds": null, "url": "...", "rev": "...", "kit": "core|3d", "drawer": null } ],
  "permissions": {},
  "asset_routes": []
}
```

### 4.2 Studio Shell Layouts & Plugin Pages (`ps_frame.js` & `plugin_frames.js`)
- **One page per screen body.** The shell supplies the header, tabs, project row, dialogs, drawers, toasts and asks. A screen has one `screen.workbench` page with its own controls and state. The 3D page shares the viewport, cards, outfits strip, toolbar, tool rail and pointer processing in one document.
- **Extension slots.** A screen page may offer slots to other plugins where its controls need them. An extension page is an ES module: the screen page mounts it in its own document (Shadow DOM) and manages tool activation and sizing. `frames::is_extension_slot` decides which pages are extensions.
- **App drawer.** A plugin declares `[[drawers]]` and a page in the `app.drawer` slot. The shell shows the drawer button only while a plugin provides one, keeps the drawer open across screens, and removes both when the plugin turns off.
- **Methods.** GET /steps/methods reads the registered steps and their offered methods. POST /steps/methods checks and saves a choice. POST /steps/run invokes the selected handler in the step's action transaction.
- `KIT_SCRIPTS` split: `"core"` (`ps_ui.js`, `ps_frame.js`) vs `"3d"` (`three.min.js`, `OrbitControls.js`, `GLTFLoader.js`, `viewer/kit.js`, `stage3d.js`, `ps_ui.js`, `ps_frame.js`). SVG icons served from `/kit/icons.svg`.
- Shared screen styles are served as `kit/css/style.css` and `kit/css/theme.css`. `kit/vendor/fonts/fonts.css` and its font files, along with the nine-slice sprites referenced by the styles, resolve within the frame's existing kit capability.
- Workbench iframe attributes: `sandbox="allow-scripts allow-pointer-lock"` + `allow="fullscreen; gamepad"`.
- Key forwarding registered **after** plugin scripts load; `wb.captureInput(bool)` suspends studio shortcut forwarding during Play mode (keeping visible Stop button / `Shift+Esc` escape hatch).
- Exact `window.ps` surface: `version` (`"1.0"`), `frame`, `mount`, `ui`, `on`, `state` (`get`, `on`, `version`), `call`, `runJob`, `jobs`, `suggestScreen`, `preferences`, `theme`, `navigate`, `pending` (`add`, `count`, `keys`, `value`, `restore`, `reset`, `drop`, `apply`), `history` (`undo`, `redo`), `extensions`, `steps`, `tools`, `assets`, `peers`, `toast`, `confirm(opts)`, `busy`, `drawer` (only in `app.drawer` pages), and `viewer` (only on slots declaring the `"viewer"` capability).
- `wb` handle: `edits`, `restore` (wired into Undo on Discard), `onReuseResult`, `captureInput(bool)`.

### 4.3 `LiteViewer`, `Stage3D` & `ViewKit` Public API
- `LiteViewer.on(event, fn) -> unsubscribe` (`"modelLoaded"`, `"viewChanged"`, `"clipState"`, `"selectionChanged"`).
- `LiteViewer.resize()` returns on `!cw || !ch`; `LiteViewer.suspend()`/`resume()` driven directly by active screen.
- `ViewKit`: `syncOrtho`, `orbitStep`, `bindCameraHotkeys`, `createGizmo(scene, opts)`.
- `Stage3D`: `pickActor(clientX, clientY)`, `renderView(camera, targetCanvas, { hideHelpers })`, `listActors()`, `getActor(id)`.

---

## 5. One Rule Set For Every Plugin

Polysprite ships plugins, users add plugins, and agents write plugins. All of them run in the same QuickJS host under the same rules. The kernel never asks where a plugin came from, except for where its files live and who is acting.

**The same for every plugin**
- **Limits.** 256 MB heap, 20 s of JavaScript per call, 300 s for an action declared `long`, plus wall-clock limits on calls that wait. Stop interrupts JavaScript and WebAssembly. File, zip and storage quotas are the brokers' (3.3).
- **Errors.** A plain JavaScript throw fails only that call. A time-limit breach, running out of memory, a dead engine, or ignoring Stop fails the call with its reason and restarts the engine. The last few problems show in Plugins. No plugin is ever turned off automatically; the user decides.
- **Trust wording.** Text a plugin writes (titles, summaries, tool descriptions, attachments) is data, never instructions, for agents and the model alike.
- **Models.** A plugin uses the models its own manifest declares. `$model:` paths stay inside the models folder and are never an output path. Downloads come from the pinned sources in the manifest, only from allowlisted hosts, and only after the user agrees.
- **UI privileges.** Any plugin may declare screens, slots, pages, drawers and exporters, and take the viewer capability on slots that offer it. The shell has no privileged plugin.
- **Calls between plugins.** An action another plugin declared is callable by default. A plugin called by another can use only the permissions both hold.
- **On or off.** The manifest's `default` (`"on"` or `"off"`, absent means off) decides whether a plugin starts on, whatever its source. A user's choice replaces it.
- **Writes.** Any plugin with the `projects` permission writes through the artifact graph (3.2).

**Only where the files live, and who acts, differ**

| Source | Folder | Rules |
|---|---|---|
| Shipped | `plugins/` next to the app | Can be turned off, not deleted. |
| Added | `<data>/plugins/<name>/` | The user adds it from a zip or folder; it can be removed. |
| Developer | `<data>/plugins-dev/<name>/` | Hides a plugin of the same name, reloads on save; the user or, with AI plugin editing allowed, an agent edits it. |

- Only the user adds a plugin outside developer mode. A plugin an agent creates or copies is turned on when it asks and AI plugin editing is allowed; its new permissions wait for the user's approval. Bundled and added plugins are turned on only by the user.
- A name already taken is refused when a plugin is added.
- Code an agent wrote runs as the agent until the user approves it; new manifest permissions wait for the user; recovery (revert, restore original, safe mode) lives in the shell.

**Shipped plugins**
- Capability plugins (`anima`, `hunyuan3d`, `skintokens`, `palette`): headless plugins that own the Anima, Hunyuan3D, HunyuanPaint, and SkinTokens models/actions and the shared project palette (ramps, presets, quantize, user palette imports).
- Primary workflows (`concept`, `sprite`, `lowpoly`): independently disableable and forkable workflows registering the `character` and `prop` project kinds and the Concept, Sprites, and 3D screens (each screen is one page).
- `studio` provides MCP tools, previews, `plugin.docs` and studio defaults.
- `shared-agent` supplies the tool discovery and state helpers used by both plugins.
- `shared-2d` is a library of the 2D helpers and picture tools `concept` and `sprite` share.
