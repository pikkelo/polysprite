import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const PLUGINS = fileURLToPath(new URL("../../plugins/", import.meta.url));

export async function resolve(specifier, context, next) {
  try {
    return await next(specifier, context);
  } catch (error) {
    const relative = specifier.startsWith(".") && context.parentURL;
    if (error?.code !== "ERR_MODULE_NOT_FOUND" || !(relative || specifier.startsWith("file:"))) throw error;
    const parts = path.relative(PLUGINS, fileURLToPath(new URL(specifier, context.parentURL))).split(path.sep);
    const moved = path.join(PLUGINS, ...parts.slice(1));
    if (parts.length < 3 || parts[0] === ".." || !existsSync(path.join(PLUGINS, parts[1], "plugin.toml")) || !existsSync(moved)) throw error;
    return next(pathToFileURL(moved).href, context);
  }
}
