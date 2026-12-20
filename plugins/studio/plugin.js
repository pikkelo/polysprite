import {agentActions} from "./lib/agent.js";
import {docActions} from "./lib/docs.js";
import {previewActions} from "./lib/preview.js";

// A reason string (not false) bans agents; false only unlists the action from find_tools.
const USER_ONLY_SETTING = "user-only: this changes a setting the user owns.";

function qualityDefault(ctx) {
  return ctx.gpu.vram().steam_deck ? "fast" : "standard";
}

function qualityChoice(ctx) {
  const platformDefault = qualityDefault(ctx);
  return {quality: ctx.me.settings().default_quality || platformDefault, default: platformDefault};
}

async function qualitySettings(ctx) {
  const choice = qualityChoice(ctx);
  let presets;
  try {
    presets = await ctx.call("character.quality_presets", {});
  } catch (error) {
    if (!["not_found", "unavailable"].includes(error.code)) throw error;
    presets = {};
  }
  return {...choice, presets};
}

definePlugin({
  agentReply(answer) {
    if (!answer?.state || !Object.hasOwn(answer.state, "project")) return answer;
    const { project, version } = answer.state;
    const info = project && { path: project.path, title: project.title, kind: project.kind };
    return { ...answer, state: { project: info, version } };
  },
  stages: {
    "project.summarize": {
      doc: "Contribute project summary assets and fallback thumbnail.",
    },
  },
  actions: {
    ...agentActions,
    ...docActions,
    ...previewActions,
    "studio.quality": {
      title: "Default quality",
      doc: "The default generation quality for this studio.",
      effect: "read",
      agent: false,
      pluginPerm: "gpu",
      run(ctx) {
        const {quality} = qualityChoice(ctx);
        return {quality};
      },
    },
    "studio.quality_settings": {
      title: "Quality settings",
      effect: "read",
      agent: false,
      http: "GET /quality",
      run: qualitySettings,
    },
    "studio.set_quality": {
      title: "Set default quality",
      effect: "global",
      agent: USER_ONLY_SETTING,
      http: "POST /quality",
      run(ctx, {quality}) {
        const choice = typeof quality === "string" ? quality.trim().toLowerCase() : "";
        if (choice !== "fast" && choice !== "standard") {
          throw new ActionError(`Unknown quality '${quality}'. Choose 'fast' or 'standard'.`, {field: "quality"});
        }
        ctx.me.setSettings({default_quality: choice});
        return qualitySettings(ctx);
      },
    },
  },
});
