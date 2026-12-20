// The kernel gives a plugin each library it requires at `<plugin>/<library>/`; on disk a library is
// `plugins/<library>/`. Tests load plugin modules from disk, so imports of a library resolve there.
import { register } from "node:module";

register("./library_resolve.mjs", import.meta.url);
