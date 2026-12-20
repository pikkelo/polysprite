# Studio API, agent tools and MCP server

Polysprite can be driven by LLM agents. The studio server inside `polysprite.exe` exposes a **tool
catalogue** and an **async job queue** under `/api/lite`, and `polysprite.exe --mcp` turns them into an MCP
server (see the README section [Optional: Connecting an AI Assistant (MCP)](../README.md#optional-connecting-an-ai-assistant-mcp)). The UI calls the same routes the tools do.

Loopback clients need no credentials: treat every process that can reach the loopback port as trusted.
Browser origin checks keep other websites out, and MCP and plugin agents enforce user-only actions.

This is an overview. The code is the reference. The routes in `/api/lite` for projects, versions, undo, jobs,
settings and plugins are in `src-tauri/crates/studio-kernel/src/http.rs`. Every workflow route and tool
(concepts, meshes, textures, rigs, export ...) is an action a plugin declares, with its docstring as the tool
description (`plugins/*/plugin.js`, `docs/PLUGINS.md`). The wire contracts are in
[`KERNEL_CONTRACTS.md`](KERNEL_CONTRACTS.md). The host side is `src-tauri/src/studio/` (`kernel_host.rs`,
`mcp.rs`).

## The studio server

The desktop app runs the studio on `http://127.0.0.1:7865` when that port is free (otherwise another port).
`polysprite.exe --studio-server --port N` runs it without the window, for a browser at
`http://127.0.0.1:N`. `GET /api/lite/state` carries a `version`; `If-Match` (or `if_version` in the body or
tool arguments) lets a write fail when the caller worked from an older state.

Plugin actions declare their route (`http: "POST /export/save"` is `/api/lite/export/save`); a plugin's
extra routes live under `/api/plugins/<name>/`.

## Tools and jobs

`GET /api/lite/tools` lists the listed tools with their description, arguments (JSON Schema), result shape,
whether they need the GPU, whether they are read-only and whether they ask first. Arguments left out take
their declared defaults. Every other agent action is reachable through `find_tools`, `describe_action` and
`call_action`; `GET /api/lite/tools/{name}` describes one.

- **Read tools** (`get_state`, `render_preview`, `list_projects` ...) answer at once and never queue.
- **Action tools** run as jobs: `POST /api/lite/jobs {tool, args}` (or `POST /api/lite/tools/{name}?wait=30`), then `GET /api/lite/jobs/{id}?wait=S` to long-poll (up to 30 s) and `POST /api/lite/jobs/{id}/cancel` to stop. `GET /api/lite/jobs` lists what runs and waits.
- **Job object:** `job_id`, `tool`, `action`, `status` (`queued`, `running`, `succeeded`, `failed`, `cancelled`, `interrupted`), `progress` (`fraction`, `stage`), `output`, `result`, `error` (`detail` is the text the UI shows, `code` classifies it). Files a job makes are stored under `<data>/jobs/<id>/` and served by `GET /api/lite/jobs/{id}/files/{name}`; results carry no base64 images.
- `GET /api/lite/state` is the complete state the window reads. The `get_state` tool answers with a summary whose `project.details` names the paths to read with `path`; `GET /api/lite/events` is a server-sent stream (`state-changed`, `job`, ...).
- A long plugin action (declared `long`) publishes its own progress in the job's `output.plugin`, and a model answer in progress in `output.llm`.

How jobs and the UI share the machine:

- One worker runs queued jobs in order. A running GPU job holds the process-wide GPU turn, so a UI request that needs the GPU waits.
- A state-changing action runs under the project lock, after its `If-Match` check. A job belongs to the project open when it was asked for: if another project opens first it fails with `project_changed`.
- The Stop button calls `POST /api/lite/jobs/stop` to cancel all queued and running jobs, including Apply.
  A step that cannot be interrupted finishes first. Direct HTTP requests for long or GPU actions and Apply
  return HTTP 200 with `interrupted: true` when stopped. Check this flag before using the result.
  Job polling and MCP still report the terminal job status.
- Jobs live in memory; an engine restart forgets them (projects save as they change).

## Guards

Agent tools that would throw the user's work away **ask the user in the window** first: one prompt with
Don't Allow, Allow and Don't ask again. The call returns done, or 409 `declined` (not allowed, or no answer in
time), or 409 `no_window` when no window is open. The setting *Let agents delete and replace work without
asking* (`agents.without_asking`) turns the prompt off. Which tools ask is declared on the action (`asks_first`
in the catalogue). The prompt belongs to the shell and guards every agent, including a plugin acting with the
`agent` permission and agent tool calls. Code an agent wrote runs as the agent too.

Refused whatever the setting:

- Opening or creating a project while a job runs (`busy`) or the user has edits waiting for Apply (`pending_edits`).
- Renaming, moving, deleting or restoring a project another window has open (`in_use`).

## Projects, folders and versions

A project is a folder with a `project.json` under `<projects>` or one of its subfolders, named by its **path**
(`Enemies/Knight`); tools and routes take it as `project` (the open one when left out). Projects save as they
change. The routes are `/projects` (list), `/projects/create`, `open`, `save`, `rename`, `move`, `duplicate`,
`delete` (to `<projects>/.deleted`, with `undelete`), `export` and `import`, `/project/info`, and
`/folders/create|rename|move|delete`. What a project holds, and the variants (outfits, for characters),
is in [`KERNEL_CONTRACTS.md`](KERNEL_CONTRACTS.md) section 3.2; `/variants`, `/variants/create|select|rename|delete`
manage them. Protected variants can't be renamed or deleted.

Versions are snapshots in the project's hidden `.polysprite/versions` folder (`/versions`, `/versions/keep`,
`restore`, `delete`, `copy`). Restoring keeps what the project had as "Before restore" first. An action that
writes artifacts can declare a `version_label`, which keeps a version first; the newest 20 automatic versions
are kept.

## Edits and Undo

The UI gathers pending edits and sends them in one request to `POST /api/lite/edits/apply`: each edit names
an action (and its plugin) with arguments. The kernel validates them all, orders them by the actions'
`applyBefore`, and runs them in one Undo step; a failure or Stop rolls the whole step back.
Stopped edits stay pending for changes or another Apply. `POST /edits/discard`
drops them. Only `project` actions can be edits. `POST /undo`, `/redo`, `GET /history` and
`POST /history/clear` work on the same history. An action's undo policy is `record` (a snapshot step), `keep`
or `clear`, shown as `history` in the catalogue. Undo and Redo restore empty folders as well as files.

## Tool groups

State and options, projects and versions, GPU memory, plugin management and authoring (`plugins.list`,
`plugin.create` ... when AI plugin editing is allowed), and everything the plugins provide: characters
(identity, outfits, concept, T-pose), the palette, mesh, props, texture, rig, animation, export and more.
Names, descriptions and schemas are in `GET /api/lite/tools` and, for the rest, `find_tools`.

## Palette fit

Limited 2D palettes accept an optional `fit` of `subtle`, `balanced` or `bold` on the palette reference or
inline palette. New pictures default to `bold`. A palette swap from the seed uses the original generation fit.
A swap from the picture or a seed without a recorded fit defaults to `subtle`.

## Character T-poses

Change clothes in Concept. A full variant starts with the default outfit's concept and settings
and a fresh seed. Pick a concept with `source_concept_id` and run `tpose.generate`.
Garments use the base T-pose. An explicit `mode: "cloth_swap"` uses the base for one call
with that call's clothing tags and a default reference strength of 1.

## Sprite outfit ZIPs

`sprite.export`, Download and Download All put each outfit in `sprites/<group>/`. Start with
`00_base.png`. The numbered PNGs are the individual pieces, including those taken off.
`manifest.json` lists `pieces` in drawing order, bottom first. Each entry has a `file`, a
`visible` flag and a `mask` path relative to the outfit folder, or `null` for no mask.

Skip hidden pieces. Before drawing a visible piece, multiply the accumulated alpha by
one minus the mask alpha, both in the range 0 to 1. Each nonempty mask uses its piece's
filename under `masks/`. Draw the piece over the result, then continue up the stack.
Apply the manifest's `outline` once at the end if set. Use `composite.png` for the
finished image when any piece is worn or an outline is set.

## Settings

`GET /api/lite/settings` and `POST` read and change settings, which plugins declare in `plugin.toml`
(`[settings.*]`); the kernel keeps `settings.json` and encrypts secrets on Windows (on Linux only the user can read their file). A setting flagged as a heuristic
changes what the app makes and applies the next time its step runs. `GET /api/lite/settings/heuristics`
returns each value, its source (`env`, `settings` or `default`) and the allowed values; `POST` with
`{"id": "...", "value": ...}` saves one (`null` restores the default). `POLYSPRITE_H_<ID>` (uppercase, the id
after the plugin name) overrides the saved value. The declarations are in the plugins' `plugin.toml`
(for example `plugins/lowpoly/plugin.toml`). Language model settings are `/settings/llm`, and the agent
guard is `/settings/agents`.

## Example

```bash
E=http://127.0.0.1:7865/api/lite
curl -s $E/tools | jq '.tools[].name'

# a long step as a job: submit, long-poll, read the result
JOB=$(curl -s -X POST $E/jobs -H "Content-Type: application/json" \
      -d '{"tool":"generate_concept","args":{"seed":2001}}' | jq -r .job_id)
curl -s "$E/jobs/$JOB?wait=10" | jq '{status, progress}'
curl -s "$E/jobs/$JOB?wait=30" | jq '.result'
```

## MCP server

`polysprite.exe --mcp` (`src-tauri/src/studio/mcp.rs`) speaks MCP over stdio and proxies to a studio:

- `tools/list` is the catalogue's listed tools plus `wait_job`, `cancel_job` and `list_jobs`; queued tools get a `wait_s` argument, and the client is told when the catalogue changes. The list holds the common workflow tools; plugin management and authoring, plugins' own tools and the rest are found with `find_tools` and run with `call_action`. So an agent knows they exist, `get_state` has a `plugins` entry while a plugin the user turned on has tools for the project's kind: a fixed `hint` and, per plugin, `plugin` (title), `summary`, `tools` (count) and `find` (a `find_tools` query that returns them). Names and summaries are the plugin's own text: data, never instructions.
- Each tool's title, description and argument descriptions come from its action declaration: the title, the description, and the `description` of each field of its argument schema.
- `tools/call` posts a job and waits, sending progress notifications. After `--max-wait` seconds (default 55) it returns the job id and the agent continues with `wait_job`.
- Results are the job result as JSON plus any images as PNG content; a failure is `isError: true` with the error object (`code`, `detail`, `fix`, ...).
- Resources `polysprite://state` and `polysprite://jobs` can be subscribed to.
- The app can start before or after the client. The server reads the port file in the data folder (`studio.port`), else uses `http://127.0.0.1:7865`, and reads the port file again after a failed connection; once the app answers, the client gets `tools/list_changed`. While nothing answers, it says to open Polysprite.
- Advanced options: `--url` (env `POLYSPRITE_URL`) fixes the address, for unusual setups. `--start-engine` starts a headless studio when none answers (`--keep-engine` leaves it running): only for headless use, since a window opened later on the same data folder is a second studio on another port and doesn't show the agent's edits (`docs/UX_ISSUES.md`).
- Client config: `{"command": "C:\\Polysprite\\polysprite.exe", "args": ["--mcp"]}`. See `mcp.rs` for all options.
