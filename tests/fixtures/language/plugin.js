definePlugin({actions: {
  "language.ask": {effect: "global", long: true, run(ctx, {key, content}) {
    return ctx.call("kernel.llm.complete", {task: "writer", model_key: key, messages: [{role: "user", content}]});
  }},
  "language.screenshot_read": {http: "POST /read", effect: "read", run() { return null; }},
  "language.screenshot_save": {http: "POST /save", effect: "global", run(ctx, {original}) {
    return {saved: !!original.byteLength};
  }},
}});
