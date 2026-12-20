# Working on Polysprite

## Architecture and contracts

- `src-tauri/crates/studio-kernel/` handles dispatch, storage, jobs, settings, frames and Apply/Undo. Keep workflows in `plugins/`. Use one project palette and Anima for 2D generation.
- [Plugin API 1](docs/PLUGINS.md) runs `definePlugin` JS in QuickJS-NG (`src-tauri/crates/plugin-engine/`). Use checked `ctx` calls within manifest permissions. Sandboxed pages use `ps`. Pending edits name plugin actions. The kernel owns rollback and history.
- `src-tauri/crates/kernels/` exposes stateless CPU operations via `ctx.kernels`. For studio-kernel, plugin-engine and kernels, keep fixes small and open an issue before larger changes.
- Shared window behavior belongs in `src-tauri/src/shell/` and `window.rs`. Keep `src-tauri/src/studio/` to transport and platform routes (HTTP/SSE, MCP, security and worker client).
- Declare `gpu` or `llm` in `plugin.toml` for `ctx.gpu`, `ctx.onnx` or `ctx.llm`. Native code manages scheduling, cancellation and the inference worker (`src-tauri/crates/gpu/`).
- Check [kernel contracts](docs/KERNEL_CONTRACTS.md) before changing worker health, storage, Apply, plugin APIs or frame policies. The loop tests include boundary and contract checks.

## Rebuild from the repository root

Follow [setup](docs/SETUP.md) for the first build. Tests reuse a published build with matching native inputs.

| Change | Action |
|---|---|
| Plugin JS, manifest, data or UI | Live reload in developer mode or restart |
| Ordinary `app/ui/` files | Refresh |
| `app/ui/boot.html`, assets it loads or `plugins/studio/docs/api.json` | `cargo xtask build` |
| Rust crates, host, shell, worker, dependencies, build scripts, Tauri config or icons | `cargo xtask build` |
| Native inference libraries or C++ | `cargo xtask build --sdcpp` |

## UI

Read [UX guidelines](docs/UX_BAR.md) first. Propose structural changes and verify sandbox screenshots at 1366×768. Record separate issues in [UX issues](docs/UX_ISSUES.md).
- In `app/ui/` (vanilla JS and Three.js), derive each control’s label, visibility, disabled and primary states together. Resync after busy ends. Route previews to the named view and keep modal edits inside the modal.
- Classic scripts share a global scope. Avoid inline scripts, event attributes and cache queries. Connect to `127.0.0.1`, never `localhost`. Use Edge with `--use-angle=d3d11-warp` for Windows browser tests.

## Tests and contributions

**Use isolated sandboxes.** Never touch the running app’s port `7865`, `data/`, `projects/`, `logs/`, `exports/` or `settings.json`. Stop only processes you started. Set `CUDA_VISIBLE_DEVICES=-1` for CPU runs.

| Tier | Command | Scope |
|---|---|---|
| Loop | `cargo xtask test --app` | Boundary, guards and JS after code edits (<15 s) |
| UI only | Loop plus `cargo xtask e2e -k <Area>` | Changed screens (<1 min) |
| Merge | `cargo xtask affected` | Branch changes (<2 min) |
| Kernel | `cargo xtask affected` | Kernel, engine, host, shell or frame bridge (<20 min) |
| Full | `cargo xtask test --e2e` (Linux `cargo xtask test`) | Release CPU checks (5–15 min) |
| Release | `cargo xtask gpu-check --kind both --full` | Live inference on a free GPU |

See the [test guide](tests/README.md) for targeted checks, parallel runs and GPU checks for inference changes. Cover gaps reported by `affected` directly. Docs alone need no gate. Run changed tests for test-only edits.

Keep patches small and procedural. Update callers together without compatibility shims. Explain why in comments and behavior in tests. Leave history to Git. Add one regression test per bug within the tier budget.
Preserve UTF-8 and line endings. Use a contributor identity and keep personal names, local paths, drive letters and secrets out of commits.
