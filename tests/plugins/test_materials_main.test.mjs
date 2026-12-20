// Painted material repair through the Character plugin's actual GLB rewrite.
import assert from "node:assert/strict";
import test from "node:test";
import { nonmetallicAtlas } from "../../plugins/lowpoly/lib/common.js";

const TAIL = Buffer.from("\x04\0\0\0BIN\0mesh\x04\0\0\0TESTkeep");

function encode(doc) {
  const json = Buffer.from(JSON.stringify(doc));
  const length = Math.ceil(json.length / 4) * 4;
  const bytes = Buffer.alloc(20 + length + TAIL.length, 0x20);
  bytes.write("glTF");
  bytes.writeUInt32LE(2, 4);
  bytes.writeUInt32LE(bytes.length, 8);
  bytes.writeUInt32LE(length, 12);
  bytes.write("JSON", 16);
  json.copy(bytes, 20);
  TAIL.copy(bytes, 20 + length);
  return bytes;
}

test("test_material_repair_preserves_everything_except_textured_metalness", async t => {
  for (const metalness of [undefined, 1, 0.3, 0]) {
    await t.test(metalness === undefined ? "default metalness" : String(metalness), () => {
      const pbr = { baseColorTexture: { index: 0 }, roughnessFactor: 0.9, baseColorFactor: [1, 1, 1, 1] };
      if (metalness !== undefined) pbr.metallicFactor = metalness;
      const doc = {
        asset: { version: "2.0" },
        materials: [
          { pbrMetallicRoughness: pbr, alphaMode: "MASK" },
          { pbrMetallicRoughness: { metallicFactor: 1, baseColorFactor: [0.4, 0.4, 0.4, 1] } },
        ],
        skins: [{ joints: [0] }], animations: [{ name: "Walk" }], extras: { label: "é" },
      };
      const source = encode(doc);
      const fixed = nonmetallicAtlas(source);
      const bytes = Buffer.from(fixed);
      const end = 20 + bytes.readUInt32LE(12);
      const expected = structuredClone(doc);
      expected.materials[0].pbrMetallicRoughness.metallicFactor = 0;
      assert.deepEqual(JSON.parse(bytes.subarray(20, end)), expected);
      assert.deepEqual(bytes.subarray(end), TAIL);
      assert.equal(bytes.readUInt32LE(8), bytes.length);
      assert.deepEqual(nonmetallicAtlas(fixed), fixed);
      if (metalness === 0) assert.deepEqual(fixed, source);
    });
  }
});

test("test_no_materials_stays_byte_identical", () => {
  const source = encode({ asset: { version: "2.0" } });
  assert.equal(nonmetallicAtlas(source), source);
});

test("test_repair_refuses_invalid_glb", () => {
  for (const source of [Buffer.alloc(0), Buffer.from("not glb"), encode({}).subarray(0, -1)]) {
    assert.throws(() => nonmetallicAtlas(source), /GLB/);
  }
});
