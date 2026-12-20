# Polysprite Studio Shell UI Scripts (`app/ui/js/`)

Plain classic `<script>` files loaded in exact order by `app/ui/index.html` — no bundler, no ES modules, no `eval`, and no inline scripts (`webguard.rs` enforces `script-src 'self'`).

`app/ui/` is a **100% pure Studio Shell** with zero hardcoded domain panels and zero built-in screen layouts. All domain workspaces (2D concept, 3D modeling, tools, galleries, workbenches) are declared by plugins via `GET /api/lite/ui/manifest`. Each screen is one sandboxed `<iframe>` page filling `#studio-stage`; the shell supplies only the chrome (header, tabs, project row, dialogs, drawers, toasts, asks).

Because classic scripts share one global lexical scope, **load order is part of the contract**:
- `let`/`const` bindings must be declared before any script that evaluates them at parse time.
- Top-level `addEventListener` calls rely on registration order.
- No cache-busting query strings (`?v=`) are used: the studio serves UI assets with `Cache-Control: no-store`.

---

## Overall Load Order (`app/ui/index.html`)

1. `<head>`: `app/backdrop_init.js`, vendor libraries (`three.min.js`, `OrbitControls.js`, `GLTFLoader.js`), and `viewer/kit.js` (`ViewKit` — used by `stage3d.js` for the Getting Started guide and by the `"3d"` frame kit inside sandboxed plugin frames)
2. Launch screen (`<body>`): `startup_screen.js`
3. Studio Shell controller (`app/ui/js/app/*.js`, in the order `index.html` lists them: `core`, `key_dispatch`, `activity`, `project`, `guide_models`, `guide_about`, `busy_nav`, `plugin_screens`, `shell_manifest`, `startup`, `llm_models`, `models_setup`, `plugins_dialog`, `projects_dialog`, `vram_tiers`, `live_sync`, `agent_ask`)
4. Standalone shell modules: `stage3d.js`, `ps_ui.js`, `theme.js`, `ps.js`, then `app/screenshot.js`, then `plugin_frames.js` (after `ps.js`)

---

## 1. Studio Shell Modules (`app/ui/js/app/*.js`)

| # | File | Contents |
|---|---|---|
| 0 | `app/backdrop_init.js` | Applies saved viewport backdrop before first paint (loaded in `<head>`) |
| 1 | `app/core.js` | `$`, `psPipe`, domain-agnostic `uiState`, `toast`, `positionTopOverlays`, `api`, `openAppFolder`, `autoGrowTextarea` |
| 2 | `app/key_dispatch.js` | Layered studio shortcut dispatcher and Play-mode input capture banner (`Shift+Esc` escape hatch) |
| 3 | `app/activity.js` | `uiJobIds`, activity log & header popover (`placeHeaderPopover`), agent job strip, window close guards |
| 4 | `app/project.js` | Project status chip, pending-edit leave guard (`confirmLeaveProject`), `askChoice`, `startNewProject`, `openProjectByPath`, `keepProjectVersion` (`Ctrl+S`) |
| 5 | `app/guide_models.js` | Isolated `Stage3D` Getting Started illustrations and modal cleanup |
| 6 | `app/guide_about.js` | Getting Started guide dialog & About / third-party notices Markdown renderer |
| 7 | `app/busy_nav.js` | `setBusy`, GPU meter (`refreshStatus`), universal Shell Edit Bar (`Undo` / `Redo` / `Discard` / `Apply` + `Ctrl+Z`/`Ctrl+Y`), screen navigation (`requestStudioMode`, `setStudioMode`, `restoreStudioMode`) |
| 8 | `app/plugin_screens.js` | Universal screen host (`workbench`, `gallery`, `split`) inside `#studio-stage`, `More ▾` extra screen tabs, schema cards, and workbench/gallery edit bars |
| 9 | `app/shell_manifest.js` | Manifest-driven shell chrome: `manifest.kinds` (`New ▾`, Projects filters, universal Variant switcher gated on `kind.uses_variants` & `kind.variant_label`) and the primary `.mode-tabs` |
| 10 | `app/startup.js` | Pure shell `applySessionSnapshot`, manifest-first `initializeStudio`, and main `DOMContentLoaded` bootstrap |
| 11 | `app/llm_models.js` | Language model configuration (`llmUi`, `llmLoad`/`llmSave`) for Settings and plugin drawers |
| 12 | `app/models_setup.js` | Settings & Models modal (Models, General, Agents, Logs, About tabs) and setup/download status |
| 13 | `app/plugins_dialog.js` | Plugins manager modal, `.zip` install/drop, Safe Mode toggle, and developer hot-reload |
| 14 | `app/projects_dialog.js` | Projects browser modal, folder tree, drag-and-drop, project/folder menus, versions, and `New ▾` popover |
| 15 | `app/vram_tiers.js` | GPU memory tier selection and status readout |
| 16 | `app/live_sync.js` | `/api/lite/events` SSE live sync (`liveSyncOn`/`liveSyncEmit`), reconnection indicator, and manifest refresh hooks |
| 17 | `app/agent_ask.js` | Shell-owned approval prompt and agent notices |
| 18 | `app/screenshot.js` | Native window capture, crop, and marker overlay for plugin drawers (loaded after `ps.js`) |

---

## 2. Standalone Shell & Frame Kit Scripts (`app/ui/js/`)

- `theme.js` (`window.PolyspriteTheme`) — Sprite Workshop pixel-frame snapping, backdrop presets, dynamic sidebar, split and app drawer resizers (`--ps-side-w-split`), and export celebration UI.
- `stage3d.js` (`window.Stage3D`) — Instantiable multi-actor Three.js viewport built on `ViewKit` (`viewer/kit.js`); used in the Getting Started modal and loaded by the `"3d"` frame kit inside sandboxed plugin iframes.
- `ps_ui.js` (`window.PsUi`) — Shared pixel-frame UI components, listed as `ps.ui.*` in `plugins/studio/docs/api.json`.
- `ps.js` (`window.ps`, `window.psHost`) — Host page runtime: manifest refresh (`psRefreshManifest`), action calls (`call`, `runJob`), non-blocking job queue (`jobs`), split-region tool rail hosting, and the universal pending-edit store (`psPendingApplyAll`, `psPendingDiscardAll`).
- `plugin_frames.js` (`window.psFrames`) — Sandboxed plugin frame host (Page API 1.0):
  - Mounts a screen's `screen.workbench` or `screen.view` page, split-region peer pages, and the `app.drawer` page as sandboxed iframes (never nested), while workbench extensions (`step.card`, `step.body`, `rail.tool`, `tool.options`, `3d.*`) mount directly as ES modules inside the host workbench's Shadow DOM.
- `frame/ps_frame.js` — Loaded only inside sandboxed plugin iframes; exposes `window.ps` over `postMessage` (`v: 2`), provides the in-process `ps.viewer` and `ps.peers` hub for Shadow DOM extensions, converts offscreen `<canvas>` overlay sources to PNG data URLs + transferable `ImageBitmap`, and strictly hides `ps.viewer` (`undefined`) when the slot lacks `"viewer"` capability.
- `viewer/kit.js` — The `ViewKit` library, loaded in the host document (for `stage3d.js`) and as part of the `"3d"` frame kit inside sandboxed plugin iframes.

The Character and Prop 3D editor is one workbench page declared in `plugins/lowpoly/lib/pages_3d.js`. Its classic scripts and viewer state live in `plugins/lowpoly/ui/editor/`. The frame kit supplies Three.js, ViewKit and Stage3D.
