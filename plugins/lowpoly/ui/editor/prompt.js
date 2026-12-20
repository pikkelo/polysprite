const buildRow = { id: "build", left: "Long legs", right: "Chibi", fixed: true, max: 1 };
const tposeBuild = { list: [buildRow], values: {} };
let buildControl;

function restoreTposeBuild({ build = 0, build_sliders = [] } = {}) {
  tposeBuild.list = [buildRow, ...build_sliders.map(({ left, right }) => ({
    id: styleSliderId(left, right), left, right, max: 1,
  }))];
  tposeBuild.values = { build, ...styleValuesFromPayload(build_sliders) };
  buildControl?.render();
}

function tposeBuildArgs() {
  if ($("tpose-build").hidden) return {};
  return {
    build: styleValue(tposeBuild.values, buildRow),
    build_sliders: tposeBuild.list.slice(1).map(s => ({
      left: s.left, right: s.right, value: styleValue(tposeBuild.values, s),
    })),
  };
}

function initAutoTagsFields() {
  buildControl = mountStyleSliders($("tpose-build"), tposeBuild, {
    pixel: () => false, origin: () => 0, pairs: true, rowDefaults: { max: 1 },
    onInput() { buildControl.render(); schedulePromptPreview(); },
  });
  const box = document.createElement("div");
  box.className = "final-prompt";
  box.setAttribute("role", "note");
  box.setAttribute("aria-label", "Final prompt");
  const preview = document.createElement("div");
  preview.id = "tpose-final-prompt";
  preview.className = "final-prompt-text mono-dim";
  box.appendChild(preview);
  $("tpose-advanced").appendChild(box);
  for (const id of ["tpose-auto-tags", "tpose-auto-avoid"]) xsAutoTagsInit(id, schedulePromptPreview);
  for (const id of ["ref-prompt", "ref-negative", "swap-outfit-prompt", "swap-outfit-negative", "ref-style-x", "ref-style-y", "ref-extra-lora-strength"]) {
    $(id).addEventListener("input", schedulePromptPreview);
  }
}

let promptTimer;
function schedulePromptPreview() {
  clearTimeout(promptTimer);
  const variant = uiState.activeOutfit;
  promptTimer = setTimeout(async () => {
    try {
      const args = {
        ...tposeBuildArgs(),
        kind: "tpose", variant, prompt: $("ref-prompt").value, negative: $("ref-negative").value,
        mode: effectiveOutfitTposeMode(getActiveOutfitObj()),
        outfit_prompt: $("swap-outfit-prompt").value,
        outfit_negative: $("swap-outfit-negative").value,
        use_tpose_lora: $("ref-use-tpose-lora").checked,
        use_pixel_lora: $("ref-use-pixel-lora").checked,
        extra_lora_file: $("ref-lora").value,
        extra_lora_strength: effectiveStyleLoraStrength("ref-lora", "ref-extra-lora-strength"),
        style_x: readPixelStyleAxis("ref-style-x"),
        style_y: readPixelStyleAxis("ref-style-y"),
      };
      const override = xsAutoTagsValue("tpose-auto-tags");
      if (override !== undefined) args.auto_tags = override;
      const out = await ps.call("lowpoly.prompt_preview", args);
      if (uiState.activeOutfit !== variant) return;
      xsAutoTagsSync("tpose-auto-tags", out.auto_tags);
      xsAutoTagsSync("tpose-auto-avoid", out.auto_negative);
      const preview = $("tpose-final-prompt");
      const head = document.createElement("div");
      head.className = "final-prompt-head";
      head.textContent = "Final prompt:";
      const body = document.createElement("div");
      body.className = "final-prompt-body";
      body.textContent = out.prompt || "(empty)";
      preview?.replaceChildren(head, body);
    } catch (err) {
      if (uiState.activeOutfit === variant) console.warn(err.message);
    }
  }, 160);
}
