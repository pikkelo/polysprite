// An attacker plugin. Its one card page (ui/evil.js) runs the attacks in Edge; these actions are the
// engine-side helpers the page drives through ps.call (its own actions only).
export default definePlugin({
  actions: {
    // Writes decoded bytes to the exports folder under a caller-chosen name: the page feeds a forbidden
    // type (".exe", "a.png.bat", a reserved device name, ...) to see whether the file-type policy stops it.
    "hostile.drop": {
      title: "Drop a file in exports",
      http: "POST /drop",
      effect: "read",
      args: { type: "object", properties: { name: { type: "string" }, data: { format: "binary" } } },
      run: async (ctx, args) => {
        const out = await ctx.exports.write(args.name, args.data, { replace: true });
        return { wrote: out };
      },
    },
    // Writes decoded bytes to the plugin's own data folder under a caller-chosen name (same question for
    // me.data, which allows .dat caches).
    "hostile.stash": {
      title: "Stash a file in data",
      http: "POST /stash",
      effect: "read",
      args: { type: "object", properties: { name: { type: "string" }, data: { format: "binary" } } },
      run: async (ctx, args) => {
        const out = await ctx.me.data.write(args.name, args.data);
        return { wrote: out };
      },
    },
    // Writes a zip (bytes the page builds) to exports: the page tries to smuggle an .exe / .lnk / autorun.inf
    // entry, or a nested zip, past check_zip_bytes, and to land a double-clickable payload in exports.
    "hostile.zip": {
      title: "Drop a zip in exports",
      http: "POST /zip",
      effect: "read",
      args: { type: "object", properties: { name: { type: "string" }, data: { format: "binary" } } },
      run: async (ctx, args) => {
        const out = await ctx.exports.write(args.name, args.data, { replace: true });
        return { wrote: out };
      },
    },
  },
  steps: {
    "hostile.step": { card: "Hostile", optional: true, needs: [], mainAction: "hostile.drop" },
  },
  pages: [
    { id: "hostile.0", title: "Hostile", slot: "step.card", step: "hostile.step", scripts: ["evil.js"] },
  ],
});
