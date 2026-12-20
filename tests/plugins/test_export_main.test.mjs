import test from "node:test";
import assert from "node:assert/strict";
import { parseGlbJson, slugify } from "../../plugins/lowpoly/lib/common.js";
import { wiggleUvSets } from "../../plugins/lowpoly/lib/rig_shaders.js";

test("test_slugify", () => {
  for (const [name, expected] of [
    [" Kat  Hero! ", "kat_hero"], ["Über-Grün", "ber_gr_n"], ["___", "fb"],
    ["a".repeat(47) + "_b", "a".repeat(47)], ["日本", "fb"], ["Crate 01", "crate_01"],
  ]) {
    assert.equal(slugify(name, "fb"), expected, name);
  }
});

test("a model for a game engine has its jiggle weights as UV sets too", () => {
  const weights = new Float32Array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
  const glb = (attributes) => {
    const doc = { meshes: [{ primitives: [{ attributes }] }], bufferViews: [{ buffer: 0, byteLength: 24 }],
      accessors: [{ bufferView: 0, componentType: 5126, count: 2, type: "VEC3" }] };
    let json = JSON.stringify(doc);
    json += " ".repeat((4 - (json.length % 4)) % 4);
    const head = new Uint32Array([0x46546c67, 2, 28 + json.length + 24, json.length, 0x4e4f534a]);
    return new Uint8Array(Buffer.concat([Buffer.from(head.buffer), Buffer.from(json),
      Buffer.from(new Uint32Array([24, 0x004e4942]).buffer), Buffer.from(weights.buffer)]));
  };
  const plain = glb({ POSITION: 0 });
  assert.equal(wiggleUvSets(plain), plain);

  const out = wiggleUvSets(glb({ _WIGGLE: 0 }).buffer.slice(0));
  const view = new DataView(out.buffer);
  assert.equal(view.getUint32(8, true), out.length);
  const doc = parseGlbJson(out);
  const read = (name) => {
    const accessor = doc.accessors[doc.meshes[0].primitives[0].attributes[name]];
    const { byteOffset, byteStride } = doc.bufferViews[accessor.bufferView];
    const start = 28 + view.getUint32(12, true) + byteOffset + accessor.byteOffset;
    return [0, 1].map((row) => [0, 4].map((at) => Number(view.getFloat32(start + row * byteStride + at, true).toFixed(3))));
  };
  assert.deepEqual(read("TEXCOORD_1"), [[0.1, 0.2], [0.4, 0.5]]);
  assert.deepEqual(read("TEXCOORD_2"), [[0.2, 0.3], [0.5, 0.6]]);
});
