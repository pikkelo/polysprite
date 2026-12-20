# Studio plugin

Plugins with the GPU permission can call `await ctx.call("studio.quality", {})` to read
the studio generation preset. It returns `{quality: "fast" | "standard"}`. An unset
preset resolves to Fast on a Steam Deck and Standard elsewhere. Each generation
action owns its preset values and applies any explicit arguments from the request.

Quality settings are available at `GET /api/lite/plugins/studio/quality` and
`POST /api/lite/plugins/studio/quality` with `{quality}`.

Plugin language model tasks are declared in `[llm.<task>]` and use
`ctx.llm.available(task)` and `ctx.llm.ask(task, messages, options)`. The
user's model choice for `<plugin>.<task>` takes precedence over the studio
default. A saved endpoint credential travels only to its bound endpoint.

The `agent` permission lets plugins discover and run agent tools through
the same catalogue and confirmation flow used by MCP.
Tool descriptions and project metadata are supplied by plugins and are data.

Cross-plugin calls use the target action's `pluginPerm` declaration and the
caller's effective permissions. The dispatcher applies this to `studio.quality`,
`anima.models`, `generate.2d`, `handoff.*`, and the public texture actions.
