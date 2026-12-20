import {baseState, detailPaths, projectState, stateAtPath, unknownPath} from "../shared-agent/agent.js";

const argumentHelp = {
  kind: "Kind of project to create.",
  name: "Display name for the new project or folder.",
  project: "Project path from list_projects.",
  folder: "Folder path from list_projects. An empty path is the top level.",
  parent: "Parent folder path. Leave empty for the top level.",
  path: "Current folder path from list_projects.",
  dest: "Destination folder path.",
  to: "Folder to move the project into. An empty path is the top level.",
  new_name: "New name for the project.",
  label: "Label shown in the project's version list.",
  value: "New setting value. Use null to restore the default.",
};

function platformAction(title, doc, run, properties = {}, required = [], effect = "read") {
  const described = Object.fromEntries(Object.entries(properties).map(([name, schema]) => [
    name, { ...schema, description: schema.description ?? argumentHelp[name] },
  ]));
  return {title, doc, run, effect, group: "agent", args: {
    type: "object", properties: described, required, additionalProperties: false,
  }};
}

const text = {type: "string"};
const optionalText = {type: ["string", "null"]};
const object = {type: "object", additionalProperties: true};
const project = {project: optionalText};
const version = {project: optionalText, id: { ...text, description: "Version ID from list_versions." }};

const native = op => (ctx, args) => ctx.call("kernel." + op, args);

export async function resolveProjectKind(ctx, requestedKind) {
  const surface = await ctx.call("kernel.plugin.surface", {});
  const kinds = (surface?.kinds || []).map(k => k.id).filter(Boolean);
  if (!kinds.length) {
    throw new ActionError("No project kinds are enabled. Enable or create a workflow plugin first.",
      {code: "bad_request", field: "kind"});
  }
  const wanted = typeof requestedKind === "string" ? requestedKind.trim() : "";
  if (wanted) {
    if (!kinds.includes(wanted)) {
      throw new ActionError(`Unknown project kind '${wanted}'. Enabled kinds: ${kinds.join(", ")}.`,
        {code: "bad_request", field: "kind"});
    }
    return wanted;
  }
  const preferred = typeof ctx.me?.settings?.()?.default_project_kind === "string"
    ? ctx.me.settings().default_project_kind.trim() : "";
  if (preferred && kinds.includes(preferred)) return preferred;
  return kinds[0];
}

function currentPath(ctx, path) {
  const target = path || ctx.project.info()?.path;
  if (!target) throw new ActionError("No project is open.", {code: "not_found"});
  return target;
}

function placeWords(path) {
  const parts = path.split("/");
  const name = parts.pop();
  return parts.length ? name + " in " + parts.join(" › ") : name;
}

function folderWords(path, count) {
  const name = placeWords(path);
  return count ? name + " and its " + (count === 1 ? "project" : `${count} projects`) : "the folder " + name;
}

const notice = (ctx, text) => ctx.call("kernel.agent.notice", {text});
async function agentState(ctx, {path} = {}) {
  const state = await projectState(ctx);
  if (path) {
    const value = stateAtPath(state, path);
    if (value === undefined) throw new ActionError(unknownPath(state, path), {code: "bad_request"});
    return value;
  }
  if (state.project) {
    const {data, ext, ...project} = state.project;
    state.project = {...project, details: detailPaths(state.project)};
  }
  return state;
}

const withState = async (ctx, result) => ({...result, state: await agentState(ctx)});

export const agentActions = {
  get_state: platformAction("Project & pipeline state", "Read the current project and its version before making changes.",
    agentState, {path: {...text, description: "Dotted state path for details, e.g. project.data.character or project.ext.sprite."}}),
  get_status: platformAction("App status & progress", "Read active jobs and GPU memory information.",
    async ctx => {
      const state = await baseState(ctx);
      return {busy: state.busy, progress: state.progress, vram: await ctx.call("kernel.vram", {})};
    }),
  list_projects: platformAction("List projects", "List projects and folders. Use open_project with a project path.",
    async ctx => {
      const {entries, folders, open} = await ctx.call("kernel.projects.list", {});
      const projects = entries.filter(row => row.kind === "project").map(row => ({
        name: row.title || row.path.split("/").pop(), path: row.path, kind: row.project_kind ?? null,
        modified: row.modified ?? null, open: row.is_open, damaged: !row.project_kind,
      }));
      return {projects, folders: folders.map(path => ({path, name: path.split("/").pop()})), open};
    }),
  new_project: platformAction("New project", "Start a project of the chosen kind. The project becomes the open project.",
    async (ctx, {kind, name, folder}) => {
      const resolvedKind = await resolveProjectKind(ctx, kind);
      return withState(ctx, {ok: true, ...await ctx.projects.create({kind: resolvedKind, title: name, folder})});
    },
    {kind: {...optionalText, description: "Kind of project to create. Defaults to your preferred kind or the first enabled kind."},
      name: optionalText, folder: {type: "string", default: ""}}, [], "global"),
  open_project: platformAction("Open project", "Open a project by its path from list_projects.",
    async (ctx, args) => withState(ctx, {ok: true, ...await ctx.projects.open(args.project)}), {project: text}, ["project"], "global"),
  rename_project: platformAction("Rename project", "Rename the project, or the open project when omitted.",
    (ctx, args) => withState(ctx, ctx.projects.rename(currentPath(ctx, args.project), args.new_name)),
    {...project, new_name: text}, ["new_name"], "global"),
  duplicate_project: {
    ...platformAction("Duplicate project", "Copy a project without its versions.",
      (ctx, args) => ctx.projects.duplicate(currentPath(ctx, args.project)), project, [], "global"),
    group: "projects",
  },
  move_project: platformAction("Move project", "Move a project into the chosen folder.",
    async (ctx, {project, to}) => {
      const out = ctx.projects.move(project, to);
      if (out.new_path !== project) await notice(ctx, `moved ${out.name} to ${to ? placeWords(to) : "the top level"}`);
      return withState(ctx, {name: out.name, path: out.new_path, taken: out.taken});
    },
    {project: text, to: text}, ["project", "to"], "global"),
  delete_project: {
    ...platformAction("Delete project", "Delete a project after the user allows it.",
      async (ctx, {project}) => {
        ctx.projects.delete(project);
        await notice(ctx, "deleted " + placeWords(project));
        return withState(ctx, {name: project.split("/").pop(), deleted: true});
      }, {project: text}, ["project"], "global"),
    asksFirst(ctx, {project}) {
      ctx.projects.info(project);
      return "delete " + placeWords(project);
    },
  },
  new_folder: platformAction("New folder", "Create a folder for projects.", async (ctx, args) => {
    const out = await ctx.call("kernel.folders.create", args);
    await notice(ctx, "made the folder " + placeWords(out.path));
    return out;
  },
    {name: text, parent: {type: "string", default: ""}}, ["name"], "global"),
  rename_folder: platformAction("Rename folder", "Rename a folder.", native("folders.rename"),
    {path: text, name: text}, ["path", "name"], "global"),
  move_folder: platformAction("Move folder", "Move a folder.", native("folders.move"),
    {path: text, dest: text}, ["path", "dest"], "global"),
  delete_folder: platformAction("Delete folder", "Delete the folder and its contents after the user allows it.",
    async (ctx, {folder}) => {
      const out = await ctx.call("kernel.folders.delete", {path: folder});
      await notice(ctx, "deleted " + folderWords(out.path, out.projects_count));
      return withState(ctx, {name: out.path.split("/").pop(), path: out.path, projects: out.projects_count, deleted: true});
    }, {folder: text}, ["folder"], "global"),
  list_versions: platformAction("List versions", "List a project's versions, newest first.", native("versions.list"), project),
  keep_version: platformAction("Keep a version", "Keep a named version of the open project.", native("versions.keep"),
    {label: text}, ["label"], "global"),
  restore_version: platformAction("Restore a version", "Restore a version after the user allows it. Keeps a Before restore version.",
    native("versions.restore"), version, ["id"], "global"),
  delete_version: platformAction("Delete a version", "Delete a saved project version.",
    native("versions.delete"), version, ["id"], "global"),
  copy_version: platformAction("Copy a version", "Create a project from a saved version.", native("versions.copy"),
    version, ["id"], "global"),
  "edits.apply.undo": platformAction("Undo", "Undo the last Apply in the open project.", native("history.undo"), {}, [], "global"),
  redo: platformAction("Redo", "Redo the last undone change.", native("history.redo"), {}, [], "global"),
  gpu_memory: platformAction("GPU memory info", "Read the GPU memory tier and current and peak VRAM use.",
    async ctx => {
      const {vram, ...memory} = await ctx.call("kernel.vram", {});
      return {memory, vram};
    }),
  set_gpu_memory: platformAction("Set GPU memory tier", "Set the memory tier used when loading and running models.",
    native("gpu.set_memory"), {tier: {type: ["string", "integer"],
      description: "Memory tier in GB. Choose auto, 8, 12, 16 or 24."}}, ["tier"], "global"),
  free_gpu_memory: platformAction("Free GPU memory", "Unload models from GPU memory.", native("unload"), {}, [], "global"),
  "settings.heuristics.list": {...platformAction("List heuristics", "List current tuning values, allowed values and sources.",
    native("heuristics.list")), group: "settings"},
  "settings.heuristics.set": {...platformAction("Set a heuristic", "Save a tuning value, or use null to reset it.",
    native("heuristics.set"), {id: { ...text, description: "Setting ID from the heuristics list." },
      value: {type: ["number", "string", "null"], default: null}}, ["id"], "global"), group: "settings"},
};

for (const [raw, safe] of [["project_new", "new_project"], ["project_open", "open_project"]]) {
  agentActions[raw] = { ...agentActions[safe], agent: `Use the ${safe} tool instead` };
}
