# Plugins

A plugin is a folder with a manifest, `plugin.toml`, and plain JavaScript (ES modules, no TypeScript, no build
step). Its code runs in the app's sandbox, one QuickJS engine per plugin, and reaches the app only through
`ctx`, a set of checked host functions. Its pages run in sandboxed frames and reach the studio only through
messages. A plugin can't open files by path, use the network, start programs, or bring libraries or ML
runtimes of its own; heavy maths can come as pure-compute WebAssembly, which reaches nothing outside its own
memory. There are no Python plugins.

Every workflow in Polysprite is a plugin, including the character studio. The kernel under them knows no
project kind, screen or model by name. A shipped plugin, one the user adds and one an agent writes follow the
same rules; only where the files live and who acts differ ("Where things live" below).

This is an overview. The code is the reference: read the example plugins and the files named below.

## Examples

Use these shipped plugins in `plugins/` as examples.

| Plugin | Shows |
|---|---|
| `anima`, `hunyuan3d`, `skintokens`, `palette` | headless capability plugins: models, GPU/ONNX actions, shared project palette |
| `concept` | primary 2D concept screen, project kinds, inpaint & cutout tools |
| `sprite` | unified 2D Sprites workbench (groups, portraits, scenes, layered outfits, inpaint) |
| `lowpoly` | primary 3D character & prop studio: artifact graph, steps and methods, 3D viewer, export |
| `shared-2d` | shared drawing tools and image helpers |
| `studio` | MCP tools, previews, `plugin.docs`, app-wide settings |
| `shared-agent` | Tool discovery and project state library |

## The folder

```
export-helper/
  plugin.toml
  plugin.js          its code (main); may import other .js files of its own
  lib/...            more modules and .json data
  ui/...             page scripts, styles and pictures; these run in frames, never in the engine
  art/... models/... pictures, models, sound, fonts it comes with (read with me.files)
  compute/*.wasm     pure-compute WebAssembly modules (ctx.wasm)
  wasm-src/...       their source, LICENSE, README: anything else it wants to carry
```

`plugin.toml` names the plugin and what it needs. Unknown keys are rejected; the checks are in
`src-tauri/crates/studio-kernel/src/plugins/manifest.rs`.

```toml
name = "export-helper"         # the same as the folder's name
version = "0.1.0"
api = "1"                      # "1" means >=1.0,<2
title = "Export Helper"
description = "Adds metadata to exports."
kinds = ["character", "prop"]  # the project kinds it's for (default: all; unknown kinds are ignored)
requires = ["lowpoly"]         # other plugins that must be enabled for this plugin to load
default = "off"                # whether it starts on ("on") or off ("off", the default); the user's choice wins
main = "plugin.js"
permissions = ["exports"]      # library, projects, gpu, llm, exports, agent

[settings.effort]              # shown in the Plugins dialog, read with ctx.me.settings()
title = "Effort"
type = "integer"
default = 2
min = 1
max = 6

[sources]
writer = ["https://huggingface.co/example/weights/resolve/0123456789abcdef0123456789abcdef01234567"]

[models.writer]                # model weights it needs (downloaded only when the user agrees)
license = "MIT"
files = [{ path = "writer.onnx", from = "writer:onnx/writer.onnx", size_bytes = 4096, sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" }]

[llm.writer]                   # a language model task the user can pick a model for
label = "Writer"
```

A **library** is a plugin of shared modules: `library = true` and no `main`, `requires`, `permissions`, `models`,
`settings`, `pages`, `drawers`, `llm` or `kinds`. A plugin that lists it in `requires` gets its modules under
`<library>/` (`import { twice } from "./util/math.js"`), where they run with that plugin's own `ctx` and permissions.
A library is edited, forked and reverted like any plugin; an edit is refused when a plugin that requires it no longer
loads, and agent-written library code runs as the agent in every plugin that requires it until the user approves it.
A library's `ui/` files reach the pages of those plugins the same way, extension pages included: a page lists
`<library>/panel.js` in its `scripts` or `styles` and gets the library's `ui/panel.js`, inside that page's own frame. A
library edit is refused when it removes a file such a page lists.

A plugin's `plugin.toml` can also declare `[[pages]]` and `[[drawers]]` (see "Pages") and `extra_data_types`
(file types the plugin may write beyond the standard list).

### Model sources

Name each source in `[sources]` with its primary HTTPS base URL first, followed by any backups.
`from = "<source>:<path>"` appends the remote path to that base. The local `path`, pinned `size_bytes` and
`sha256` apply to every backup. Hugging Face bases use a commit hash after `/resolve/`. A repo move or a
revision bump is one line per source. There is no per-file `url`.

- A pinned file the user installs by hand uses `local_only = true` and has no `from`.
- `pin_sha256 = true` also checks the digest of a hand-installed file when its size matches. The result is
  cached by file size and modification time.
- `required_when = { <setting> = "<value>" }` on a model makes it required only while one of the plugin's own
  settings has that string value. Setup checks again whenever it reports available and missing files.

The app ships its host allowlist and default endpoint in `app/model_sources.json`, replaced on every update.
An optional user file, `<data>/model_sources.json`, is merged over it and never written by the app on its own.
Settings → Models → Edit download sources creates it with an explained empty example and opens it. Settings
shows when custom sources are active. In the user file, `allowed_hosts` adds trusted hosts, `sources` replaces a
named source's URL list, `mirrors` replaces a host, and `repos` moves an `owner/repo` while keeping the
revision. A named replacement supplies the whole base and wins over a mirror or repo move. The
`POLYSPRITE_MODEL_SOURCES` file overlays the user file, and `POLYSPRITE_HF_ENDPOINT` sets the default Hugging
Face endpoint. Downloads are HTTPS only, on allowlisted hosts, with a pinned size and SHA-256 checked on every
request and redirect; a plugin can't add hosts.

A plugin's folder may hold any file except programs, scripts, shortcuts, installers, native libraries and
macro documents (`NEVER_TYPES` in `crates/studio-kernel/src/storage.rs`); those are refused when it's added and
when it loads. The scan includes `__pycache__` folders and rejects `.pyc` files there too.
The engine runs only its `.js` and `.wasm`, and its pages are served only the types they can use.

## What a plugin can declare

`plugin.js` calls `definePlugin({...})` once. Everything is data; functions in it are called by the app.
Every key is optional:

| Key | What it is |
|---|---|
| `projectKinds` | project kinds: labels, screens, variants (such as outfits), protected variants, how a new project starts, how it is summarized and exported, `hydrateData(ctx)` on open |
| `actions`, `routes` | actions (also agent tools and HTTP routes under `/api/plugins/<name>/`) and extra routes |
| `agentReply(answer, args)` | shortens the answers of the plugin's editing actions for agents to what changed; pages and `read` actions keep the full answer |
| `hooks`, `stages` | code that runs at a named point of a pipeline (for example `export.files`), and points of its own |
| `artifacts`, `steps`, `methods` | pipeline pieces: what exists and what it depends on, step cards, alternative ways to run a step. A run from a step's header button sends its card no state event (read again when `busy` ends), and step locks are read again only when an action's answer holds the project state (`character.editor_state`) |
| `exporters` | export formats |
| `screens`, `slots`, `pages` | screens (set `primary: true` on a screen to place it in the main tab bar independently of `projectKinds.primaryScreens`), the slots a screen offers to other plugins, and frame pages in the slots the studio offers (step card, rail tool, screen view, workbench, app drawer ...) |
| `settings` | user settings, merged with the manifest's (read with `ctx.me.settings()`) |

A project kind can declare `hydrateData(ctx)` to validate or normalize saved data on open. It reads the
candidate project through `ctx.project` and `ctx.projectData` and returns the data object to publish. Throw
an `ActionError` to keep the previous project open. Use `await ctx.projects.open(path)` to open a project
from a plugin action. A kind that uses variants can list `protectedVariants`: the kernel refuses to rename or
delete them.

The declaration shapes are in `crates/studio-kernel/src/plugins/loader.rs` and `registry.rs`; arguments and
results use a subset of JSON Schema. Every action declares its `effect`: `read`, `project` (changes the open
project and takes an Undo step) or `global`. Actions that change the project list the artifacts they `writes`,
so their changes go through Apply and Undo.

### Artifacts and open writes

An artifact declares its files, data keys, what it `dependsOn`, and optionally `validate`. These declarations
let other plugins extend the artifact without prior coordination.

Inside a project action, any plugin with the `projects` permission can call
`await ctx.artifacts.write(id, {files, data}, {variant})`, or change a declared data key with
`ctx.project.setData`. File names are relative to the project or variant and must match the artifact
declaration; data keys must be declared there. The kernel writes inside the action's Undo step and removes
everything downstream in the declared graph for that variant or project, as a step in the declaring plugin would. A
`validate(ctx, {id, variant, files, data})` function can check a proposed write with read-only access: return
null to accept or an error message to refuse. A plugin's private state (`ctx.project.setExt`, its own data
folders) stays private to it.

## What code can use

`ctx` is made fresh for each call. Its host functions are in
`crates/studio-kernel/src/plugins/host.rs`; the JavaScript side is `plugins/runtime.js` in the same folder. In
short:

- the open project's state and the plugin's own data, results and per-variant data;
- `ctx.artifacts`, `ctx.undo`, `ctx.blobs` (opaque handles that stay in host memory), `ctx.exports`;
- `ctx.kernels` and `ctx.nd` for pictures, meshes, zips, hashes and array maths (below);
- `ctx.call(actionId, args)` for any action a plugin declared, its own or another's, plus `ctx.runHooks` and `ctx.exporters`. `await ctx.sleep(ms)` waits up to 60 000 ms without using JavaScript time (there are no timers); another call can run meanwhile, and a variable outside `definePlugin` is shared by them until the plugin reloads; the wait counts against the call's wall-clock limit and Stop ends it; An action another plugin declared is callable by default, and the caller's own permissions still apply: a plugin called by another can use only the permissions both hold;
- `ctx.wasm` for WebAssembly modules from its own folder (below);
- its own `[models]`: `ctx.me.modelPath(id)` returns a token for ONNX or the worker. `ctx.me.readModelText(id, file)` reads a declared readable UTF-8 file up to 32 MiB from an installed model. `ctx.me.ensureModel(id)` checks that the model is installed and requests confirmation through Plugins when it is missing. This call requires the `gpu` permission;
- with a permission: `library` (other projects), `projects` (create, open and change projects, write artifacts), `gpu` (a GPU turn, 2D generation, ONNX), `llm` (the language model), `exports` (the exports folder), `agent` (run agent tools as an agent would, with the ask-first prompt).

Rules that apply everywhere:

- **Names, not paths.** Files and models are named, never opened by path; a path in an argument is refused, and what comes back never holds a path on this computer.
- **Permissions are enforced, not asked.** The Plugins dialog lists them as plain lines and turning the plugin on is the switch. A refused call says what to add to `plugin.toml`. The one thing that still asks is a model download, with its size.
- **GPU.** `ctx.gpu.call(endpoint, body)` holds the app's GPU turn for one worker request. Use `await ctx.gpu.withTurn(async () => { ... })` when several calls must share a turn. Await the calls inside the callback so the turn can be released when the callback finishes. Stop ends the turn. Only declared worker endpoints are reachable.
- **ONNX devices.** `ctx.onnx.run(model, inputs, {device})` takes `"auto"` (the default: a vendor ONNX Runtime's GPU when one is installed, see [Setup](SETUP.md), else WebGPU, else the CPU), `"webgpu"` (skips the vendor runtime) or `"cpu"` (for models whose activations overflow fp16, such as T5 encoders). A model that fails to load or run on a GPU backend moves to the next one.

### Worker endpoints for `ctx.gpu.call`

A plugin with the `gpu` permission can call only these worker routes
(`PLUGIN_GPU_ENDPOINTS` in `src-tauri/src/studio/kernel_host.rs`). The worker's control routes (`/health`,
`/config`, `/progress`, `/cancel`, `/unload`) and the language model routes (`/llm/*`) are never reachable;
use `ctx.gpu.health()`, `ctx.gpu.vram()` and `ctx.llm` for those. Every call holds the GPU turn and returns
`{ok: true, elapsed_s, ...}`, or `{ok: true, interrupted: true}` when Stop ended it. The handlers are in
`src-tauri/crates/gpu/src/worker.rs`.

| Endpoint | What it does | Main body fields | Returns |
|---|---|---|---|
| `/anima/generate` | Anima image, with optional reference, init image, control image, alpha pass and pixel decode (`plugins/anima/plugin.js`) | `models` (`dit_path`, `text_path`, `vae_path`), `prompt`, `negative`, `width`, `height`, `steps`, `cfg`, `seed`, `sampler` and `scheduler` (sd.cpp's or ComfyUI's names; an unknown one is an error), `loras`, `init_image_path`, `denoise`, `ref_image_path`, `papify`, `out_path` | `width`, `height`, `channels` |
| `/anima/alpha` | Return a same-size RGBA cutout | `models`, `adapter_path`, `alpha_tae_path` (soft) or `pixel_alpha_tae_path` (1x sprite), `image_path`, `steps`, `seed`, `out_path` | `width`, `height` |
| `/anima/mvpaint` | Paint the six model views at once from position and normal maps (`plugins/anima/plugin.js`) | `models`, `adapter_path`, `ref_adapter_path`, `prompt`, `res`, `steps`, `cfg`, `seed`, `ref_image_path`, `pos_paths`, `nrm_paths`, `out_paths` | `res`, `crop` |
| `/paint/hunyuan` | The same views painted by Hunyuan paint (`plugins/hunyuan3d/plugin.js`) | `model_dir`, `res`, `steps`, `guidance_scale`, `seed`, `ref_image_path`, `normal_paths`, `position_paths`, `camera_info_gen`, `out_paths` | `n_views`, `res` |
| `/rig/generate` | Skin weights and skeleton with SkinTokens (`plugins/skintokens/plugin.js`) | `model_dir`, `mesh_path`, `skeleton_path`, `out_path`, `humanoid`, `beams` | `ok` |
| `/hy3d/generate` | Hunyuan3D shape from one picture (`plugins/hunyuan3d/plugin.js`) | `model_dir`, `image_path`, `out_glb`, `out_latent_bin`, `octree`, `steps`, `seed`, `keep_loaded` | `verts`, `faces` |
| `/hy3d/remesh` | Rebuild a shape from its saved latent, with knife cuts | `model_dir`, `latent_bin`, `out_glb`, `octree`, `cuts_raw`, `keep_loaded` | `verts`, `faces`, `carved` |
| `/onnx/run` | One ONNX model run | `model_path`, `device`, `inputs` | output tensors |
| `/onnx/generate` | Token generation with an ONNX model | `model_path`, `device`, `prompt_ids`, `eos_token_ids`, `max_tokens`, `temperature`, `top_p`, `rep_penalty` | generated token ids |

Plugins never pass paths. A model is `ctx.me.modelPath(id).token` (or a `"$model:<relative path>"` string) inside the
models folder, and it is only ever read. A picture or mesh going in is `{ $blob_file: blob, ext: ".png" }`. A
result coming out is `{ $out_file: ".png" }` (or `{ $out_dir: "views" }` for a set); the answer holds it as a blob. Any
other string that looks like a file or folder is refused. Where one applies, `ctx.onnx` and `ctx.llm` are the
higher-level ways in: they build these calls, pick the device and check the model for you.

Choose **Settings > Models > Style LoRAs > Pixel Art LoRA** or call `anima.pixel_lora.set` with a `file` from `settings.lora_triggers.list` (`all_loras`). Pictures keep the resolved `pixel_lora_file` while presets use `loras/pixel_art.safetensors`.

### Kernel operations with `ctx.kernels`

`ctx.kernels.<op>(args, options)` runs one CPU operation of `crates/kernels`: image, mesh, UV, bake, rig, GLB, zip and hash maths. The op table is `src-tauri/crates/kernels/src/plugin_ops.rs`. The kernel holds maths primitives only; workflows are plugin JavaScript on top of them and `ctx.nd`. An unknown op is `undefined`, so `typeof ctx.kernels.x` tells a plugin whether this app has `x`. Arguments and results can be blob handles or `ctx.nd` arrays, which stay in Rust memory.

### NumPy-style arrays with `ctx.nd`

`ctx.nd` computes on native arrays. Use method calls for operators and camelCase for multi-word names. Shape is an array of dimensions, `ndim` is its length, and `size` is the number of elements.

```js
const { nd } = ctx;
const rgba = nd.fromImage(blob);
const mask = rgba.get("..., 3").gt(127);
const rgb = rgba.get(":, :, 0:3").astype("float32").div(255);
rgb.set(mask.not(), 0);
const [y, x] = mask.nonzero();
const count = mask.countNonzero();
const peak = rgb.max({ axis: -1, keepdims: true });
```

| Task | Calls |
|---|---|
| Create | `array(value, dtype?)`, `asarray(value, dtype?)`, `zeros/ones/empty(shape, dtype?)`, `full(shape, value, dtype?)`, `zerosLike/onesLike/emptyLike(a, {dtype, shape})`, `fullLike(a, value, {dtype, shape})`, `arange(start?, stop, step?, dtype?)`, `linspace(start, stop, {num, endpoint, dtype, axis, retstep})`, `eye(n, m?, k?, dtype?)`, `frombuffer(typed, dtype?, shape?)`. `empty` returns initialized storage. |
| Layout | `astype(dtype)`, `reshape(shape)`, `copy()`, `ravel()`, `transpose(axes?)`, `.T`, `broadcastTo(shape)`. Basic slices and transposes share data. Broadcast views are read-only. |
| Index | `get(index)`, `set(index, value)`, `addAt(index, value)`, `take(indices, {axis, mode})`, `nonzero()`, `nd.where(condition, x?, y?)`. Use slice strings such as `"::-1, ..., None"`, an integer index, one integer index array, or a boolean mask. Single-cell `get` returns a zero-dimensional array. `addAt` applies repeated indices in order. |
| Math | `add sub mul div floorDiv mod fmod pow neg abs sqrt cbrt exp sin cos tanh arccos floor ceil round rint trunc clip maximum minimum hypot copysign isfinite isnan sign`. `round(decimals = 0)` uses ties-to-even. |
| Compare | `eq ne lt le gt ge and or xor not`. The logical methods test truth values. `allclose(b, {rtol, atol, equalNan})` and `arrayEqual(b, {equalNan})` return booleans. |
| Reduce | `sum prod mean max min any all countNonzero argmax argmin median percentile` take `{axis, keepdims}`. Omit the axis for a whole-array reduction. Pass `percentile(q, options)`. `cumsum({axis, dtype})` defaults to flattening. `maximumAccumulate({axis})` defaults to axis 0. |
| Join and sort | `nd.concatenate/stack/vstack/dstack(arrays, {axis})`, `repeat(repeats, {axis})`, `sort/argsort({axis, kind})`, `nd.lexsort(keys, {axis})`, `unique({axis, returnIndex, returnInverse, returnCounts, equalNan})`, `searchsorted(values, {side, sorter})`. `a.sort()` sorts in place. `nd.sort(a)` returns a sorted copy. `unique` returns an array, or a list containing the array and the requested extra arrays in index, inverse, counts order. |
| Linear algebra | `matmul(b)`, `dot(b)`, `cross(b, {axis, axisa, axisb, axisc})`, `nd.linalg.norm(a, {axis, ord, keepdims})`. |
| Random | `nd.rng(seed)` gives a call-scoped generator with `random(size?, {dtype}?)`, `uniform(low?, high?, size?)`, `normal(loc?, scale?, size?)`, and `integers(low, high?, size?, {dtype, endpoint}?)`. Pass `null` for the omitted high bound when supplying size. It is deterministic for the same seed and call sequence. |

The equivalent `nd.fn(a, ...)` form is available for array methods. Dtypes are `bool uint8 int8 uint16 int16 uint32 int32 int64 float16 float32 float64`. JavaScript numbers that are represented as integers act like weak Python integers. Fractional values, NaN, infinity and negative zero act like weak floats. Use `nd.array(value, "float64")` to require a floating dtype for a whole number, or pass a BigInt for an exact int64 input. Array outputs retain their dtype. Scalar reductions and `.item()` return JavaScript numbers or booleans. Unsigned accumulation defaults to `int64` because the API's dtype set ends at `uint32` for unsigned data.

Arrays, their views and generators belong to a single action, route, or hook invocation and survive its awaits. Convert results before returning them or sending them to another invocation. Each engine has a 1 GiB native array budget, a maximum of eight axes, and a 134,217,728-element operation limit. Calls keep their normal time and Stop limits. `.toTyped()` copies up to 16 MiB into the matching typed array (`BigInt64Array` for int64, `Uint8Array` for bool, and `Uint16Array` bits if Float16Array is unavailable). `.toList()` returns nested arrays of numbers or booleans with a 65,536-node limit.

`nd.fromBlob(blob, dtype, shape)` interprets raw little-endian bytes. `a.toBlob()` stores a contiguous snapshot of those bytes. `nd.fromImage(blob)` decodes RGBA as `uint8 [height, width, 4]`. `a.toImage({format: "png" | "jpeg", quality: 90})` returns a blob for grayscale, RGB, or RGBA uint8 input. Pass arrays directly in place of a kernel's `$nd` arguments. Use `ctx.kernels.op(args, {nd: true})` to receive native arrays for its tensor results. Contiguous tensors stay in Rust storage across that call. A strided input is packed when the kernel requires contiguous data. `ctx.nd(dtype, shape, data)` constructs a wire tensor for consumers such as `ctx.onnx`.

`nd.load(blob)` reads C-order arrays from an NPZ archive into an object of named native arrays. An unsupported dtype raises an error that names the entry and its dtype. `nd.savez({name: array})` and `nd.savezCompressed({name: array})` return blob handles for stored and deflated NPZ archives.

`nd.withTemporaryArrays(() => { ... })` releases arrays, views and random generators created by the synchronous callback when it exits. The callback can update arrays created by the caller and return ordinary JavaScript values, typed arrays or blob handles. Use it to bound native allocations across batches.

Mixed NPZ archives can pass options to `nd.load`, `nd.savez`, and `nd.savezCompressed`. On read, `only` selects NPY members and `json` lists extra JSON members to parse alongside them. The `convert` map can request `float32`, `float64`, `string`, `int32-scalar`, `indices` (a list of integer indices), or `index32` (a native int32 vector with values clamped to the nonnegative int32 range) for named members. Mark a numeric member in `flatten` to read its payload as a one-dimensional array. On write, pass JSON files in the `json` map. `json_floats` lists fields to serialize as floating-point values per JSON file, and `float16` marks float32 arrays to store as half precision. A string in the arrays map writes a NumPy Unicode scalar.

`nd.argminAt(indices, values, groupCount, tieBreak?)` takes one-dimensional arrays of equal length. It returns an `int32` array with the position of the smallest value in each group and `-1` for empty groups. Group indices range from zero to `groupCount - 1`. Ties use the smaller optional tie-break value, then the earlier position. NaNs sort after numbers.

### WebAssembly

`ctx.wasm.load("compute/module.wasm")` compiles a `.wasm` file from the plugin's own folder (once; later
loads reuse it) and returns `{name, call(export, bytes, options)}`. `call` takes the input as bytes and the
options as a JSON value, and returns an `ArrayBuffer`. `ctx.wasm.call(file, export, bytes, options)` does
both at once, and `ctx.wasm.drop(file)` unloads a module. The engine is Wasmtime
(`crates/plugin-engine/src/wasm.rs`).

- **Pure compute.** A module with any import, WASI included, is refused, so it can't reach files, the clock,
  the network or the app. Each call runs in a fresh instance: nothing in its memory lasts to the next call.
- **The interface.** A module exports `memory`, `alloc(size: i32) -> i32` (0 when it's out of memory) and
  functions `(in_ptr, in_len, opts_ptr, opts_len: i32) -> i64`. The app writes the input bytes and the
  options' JSON text through `alloc`; the function returns its output as `len << 32 | ptr`. With bit 63 set,
  that slice is a UTF-8 error message, thrown to the plugin's code.
- **Limits.** They are there to stop a runaway plugin, not to ration useful work. A module's time counts
  against the call's time limit (an action declared `long: true` gets more); that limit and Stop end it at
  once, and no code can catch them. A call's memory may grow to 1 GB, apart from the plugin's JavaScript
  memory; its output is copied into that JavaScript memory, so it must fit there. Going past either throws a
  `RangeError`. A plugin may have 16 modules loaded, together at most 64 MB of `.wasm`.
- **Building.** Any language that targets `wasm32-unknown-unknown` with no imports. Rust sources live in
  the plugin's `wasm-src/`; `cargo xtask plugin-wasm my-plugin compute/module.wasm` builds one
  and copies it into the plugin, with this computer's paths kept out of the file.

### File types

One policy covers everything a plugin writes: its data folders, variant data, exports, the entries of zips it
makes, and files its export hooks and exporters add. What it writes lands in folders the user opens, so it's
an allowlist, in `crates/studio-kernel/src/storage.rs`. In short: pictures and textures (`.exr`, `.dds`, `.ktx2` too),
models (`.usdz`, `.3mf` too, but not `.blend`, which can run Python), text and data, palettes, sound, video
previews, fonts and zips are allowed anywhere; web and game-engine files only inside a zip; programs,
scripts, installers and macro documents never. A plugin can declare more types in `extra_data_types`, except
the never-allowed ones. If a useful format is missing, it belongs on the list.
Every zip a plugin writes is rewritten from its checked entries, and everything it puts in the exports folder is marked with the Windows
Mark-of-the-Web so Windows warns before anything in it runs.

## Pages

Top-level pages (`screen.workbench`, `screen.view`, `app.drawer`) run in their own `<iframe sandbox="allow-scripts">`
with an opaque origin and strict CSP (no network, no access to the shell origin or OS routes). Workbench extensions
(`3d.sidebar`, `3d.panel`, `step.card`, `step.body`, `3d.rail`, `rail.tool`, `tool.options`) are served under the host screen's
capability prefix (`/ext/<plugin>/...`) and mounted directly inside the host screen's sandbox as ES modules in open
Shadow DOM (`export function mount(root, ps) { ...; return cleanup; }`), sharing native DOM scrolling, layout, and
in-process `ps.viewer` with zero nested iframes. `plugin.inspect` mounts an extension the same way in a frame of its
own, where `ps.viewer` calls answer empty. Both reach the studio only through `ps`, which scopes calls, pending
edits, preferences, and assets to the owning plugin. Read `app/ui/js/frame/ps_frame.js` (frame side),
`app/ui/js/plugin_frames.js` (studio side), `plugins/lowpoly/ui/editor/extensions.js`, and the `sprite` workbench.

**App drawers.** Declare an app-wide drawer with an id, title, icon from the shell's
sprite, and the id of a page from the same plugin. The page mounts with
`ps.mount("app.drawer", element)` in its usual sandbox. The shell adds a toggle while
the plugin is on, keeps the drawer open across screens, and removes both the toggle
and the frame when the plugin turns off.

```toml
[[pages]]
id = "notes"
title = "Notes"
slot = "app.drawer"
scripts = ["notes.js"]
styles = ["notes.css"]

[[drawers]]
id = "notes"
title = "Notes"
icon = "ps-icon-bubble"
page = "notes"
```

`ps.drawer.onVisibility(fn)` reports whether the drawer is open, and
`ps.drawer.close()` closes it. `ps.drawer.jobs(op, args)` submits an owned action,
finds its active job, reads an owned job, or cancels it. Use `submit` and `active`
with `{action, args?}`, and `get` and `cancel` with `{id}`.

**Screen body.** A screen with its own interface declares one `screen.workbench` page. The shell supplies the
header and navigation. The page supplies the complete workspace, with the controls, toolbar and view running
in the same document and sharing state. `ps.mount("screen.workbench", null, { toolbar: false, mount })` lets the
page render its own toolbar. When `mount` returns a promise, the launch screen waits for it before it shows the
workspace, and a rejection is a failed launch ("Could not open workspace." with Retry). A screen can offer slots for
extensions where its controls need them.

**Shared appearance.** Pages can list `kit/vendor/fonts/fonts.css`, `kit/css/style.css` and `kit/css/theme.css`
in `styles`. The frame bootstrap serves the shell's font files and pixel-frame sprites under the same
capability URL. The bootstrap also provides the shared icon sprite.

**One page per screen.** A screen (Concept, Sprites, 3D Character) is one page filling the screen
body, not several frames for sidebar, viewport, rail and options. The shell owns only the chrome. A screen page
may offer its own slots to other plugins; their extensions run in its sandbox, each in its own Shadow DOM.

**Pending edits.** A page's edit waits in the screen's pending list as data that names an action of its own
plugin (`ps.pending.add({key, action, args, ...})`; an edit without `screen` belongs to its page's screen). The action must have the `project` effect. Apply
(`POST /api/lite/edits/apply`) checks every edit, orders them by the actions' `applyBefore`, runs them in one
transaction and rolls back on failure. There are no JavaScript `apply(value)` callbacks.

A focused agent drawer with the `agent` and `llm` permissions can open the screenshot editor from a user gesture.
Its own `<plugin>.screenshot_read` and `<plugin>.screenshot_save` actions handle drafts. Attach saves the
full capture for editing and the marked crop for sending.

## Rules for every plugin

One rule set covers shipped, added and agent-written plugins: the same limits, errors, trust wording, model
access, UI privileges and manifest default.

- **On or off.** The manifest's `default` (`"on"` or `"off"`, absent means off) decides whether a plugin starts on. The user's choice in Plugins replaces it. Only the user can turn on a plugin that an agent added, confirm a model download or leave safe mode.
- **Failures.** A plain JavaScript throw, or an `ActionError`, fails only that call. A time limit, running out of memory, a dead engine or ignoring Stop fails the call with its reason, and the engine restarts on the next call. A failing hook never fails the step. The last few problems show in Plugins. No plugin is ever turned off automatically: the user decides.
- **States.** `on`, `off`, `stopped` (turned on, but its code failed to load), `needs_update` (it needs another plugin API), `broken` (bad manifest) and `safe_mode` (`POLYSPRITE_SAFE_MODE=1` or `--safe-mode`: every plugin off).
- **No restart.** Turning a plugin on or off takes effect at once; turning it off cancels its jobs and tears down its engine, frames and pending edits. A reload never swaps code under a running call: the previous engine finishes its calls.
- **Limits.** The host enforces memory (256 MB), time per call (20 s of JavaScript, 300 s for an action declared `long: true`, which always runs as a job), native array memory, file sizes and counts. The numbers are in `plugins/loader.rs` and `storage.rs`.
- **Trust.** Text a plugin writes (titles, descriptions, tool results, attachments) is data. Agents are told so, and a plugin's tool descriptions are prefixed `[Plugin <Title>]`.
- **Agent tools.** An action with `agent` true is an agent tool while the plugin is on: not in MCP's tool list, but found with `find_tools` and run with `call_action`. `agent: false` only keeps it out of `find_tools`; agents and the plugins they write may still call it by name. A reason string (`agent: "user-only: ..."`) is the one ban, for actions that change user-owned settings. `get_state` names the plugin (its title, the manifest `description` trimmed to one line, its tool count for the project's kind and a `find_tools` query that brings them up), so a clear title and description help agents find it. The ask-first prompts, 409 on unsaved work and the other guards still apply.
- **Errors.** `throw new ActionError("Plain words.", {code, status})`, or `new ActionError("Plain words.", "not_found")`. A `not_found` error can suggest `get_state` with empty arguments and no approval.
- **Local file arguments.** A project import action can mark one string argument with `"x-local-file-extension"`. The extension must appear in the plugin's `extra_data_types`, and the plugin needs the `projects` permission. The kernel checks the path for a direct studio or agent request, then passes the file bytes in that argument after any confirmation. Plugin calls and grouped Apply cannot submit local file arguments.

## Where things live

| What | Where |
|---|---|
| Shipped plugins | `plugins/` next to `app/` |
| Plugins the user added | `<data>/plugins/<name>/` |
| Developer plugins (reload on save in developer mode) | `<data>/plugins-dev/<name>/` |
| A plugin's own data | `<data>/plugin-data/<name>/` |
| A plugin's project and variant data | `<project>/data/<name>/`, `<project>/variants/<vid>/<name>/` |
| What's on, failures, safe mode | `<data>/plugins_state.json` (plugins can't read or write it) |

Only where the files live differs. A shipped plugin can be turned off but not deleted. A plugin the user added
can be removed. A plugin an agent adds starts off, and a name already taken is refused.

## Adding, removing and writing plugins

- The Plugins dialog's Add button and dropping a zip use `POST /api/lite/plugins/upload` and `/plugins/install {path}` (a .zip or a folder). Everything is checked before anything is written. Only the user adds plugins outside developer mode; an agent never installs from outside.
- `POST /plugins/remove` needs `confirm` and only removes plugins the user added. To stop a shipped plugin, turn it off.
- In developer mode (see [Setup](SETUP.md)), put a plugin in `<data>/plugins-dev/<name>/`; saving a file reloads it. A developer copy hides a shipped or added plugin of the same name.
- With Allow AI plugin editing on (Plugins), agents discover the live extension surface and guides with `plugin.docs` (call with no `topic` for the index, or a category, exact ID, or search words) and create, inspect, and edit developer plugins through the `plugin.*` actions (`docs`, `create` with `workbench` / `gallery` / `hook` / `exporter` / `action` templates, `read_file`, `search`, `patch_file`, `write_file`, `delete_file`, `remove`, `fork`, `check`, `logs`, `revert`; with the switch off each answers what the user must turn on). A plugin an agent creates or copies under that switch is turned on at once (`enable` defaults to true for `create`), so the agent can call what it wrote; `write_file` reloads it. `plugin.fork` accepts `new_name` (or `as`) and optional `title` to clone any bundled or added plugin—even a disabled one—under a new folder name as an independent workflow. Each change is snapshotted and checked in a throwaway engine; a broken write keeps the old version. Code an agent wrote runs as the agent until the user approves it, new manifest permissions wait for the user, and recovery (revert, restore the original, safe mode) lives in the shell, never in the edited plugin. Snapshots hold plugin code, not its stored data.
