import assert from "node:assert/strict";
import test from "node:test";
import { composeCharacterPrompt } from "../../plugins/shared-2d/prompts.js";

test("test_tpose_prompt_helpers", () => {
  const character = { gender_tag: "1girl", appearance_tags: "red hair, blue eyes" };
  assert.equal(composeCharacterPrompt("portrait", "happy", character), "portrait, 1girl, red hair, blue eyes, happy");
  assert.equal(composeCharacterPrompt("1boy, red hair", "", character), "1boy, red hair, blue eyes");
});
