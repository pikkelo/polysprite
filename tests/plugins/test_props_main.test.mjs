import assert from "node:assert/strict";
import test from "node:test";
import { slugify } from "../../plugins/lowpoly/lib/common.js";

test("test_slugify_matches_rust", () => {
  const cases = [
    ["Toon Tank!", "prop", 40, "toon_tank"],
    ["  ", "prop", 40, "prop"],
    ["Été rouge", "x", 40, "t_rouge"],
    ["a".repeat(30) + " b", "x", 31, "a".repeat(30)],
    ["__x__", "f", 9, "x"],
  ];
  for (const [text, fallback, size, expected] of cases) {
    assert.equal(slugify(text, fallback, size), expected);
  }
});
