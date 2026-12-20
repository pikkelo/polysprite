"""Texture atlas and image operations on GLB and PNG inputs."""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import trimesh

from test_plugin_kernels import binary, png, unpack
from test_projects_manage import api

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/kernels_texture"
ATLAS = "/api/plugins/atlas-probe/run"
RAW = (FIXTURES / "baked_raw.glb").read_bytes()

ATLAS_SCRIPT = """
import { readTextureAtlas, patchTextureAtlas } from "./texture_atlas.js";
const bytes = (ctx, blob) => blob ? ctx.blobs.read(blob) : null;
definePlugin({actions: {"atlas_probe.run": {
  http: "POST /run", effect: "read", async run(ctx, args) {
    const k = ctx.kernels;
    const {op, mesh, atlas, raw, tex_size, cfg} = args;
    const read = (mesh) => readTextureAtlas(ctx, mesh, tex_size);
    if (op === "read") {
      const result = read(mesh);
      return {atlas: bytes(ctx, result.atlas), mask: bytes(ctx, result.mask), size: [result.width, result.height]};
    }
    if (op === "patch") return {body: bytes(ctx, patchTextureAtlas(ctx, mesh, atlas, args.mask))};
    if (op === "decode") {
      const result = k.image_decode_rgba_nd({image: raw});
      return {shape: result.$nd.shape, dtype: result.$nd.dtype, data: Array.from(new Uint8Array(result.data))};
    }
    if (op === "png-roundtrip") return {body: bytes(ctx, k.image_encode_rgba_nd({tensor: k.image_decode_rgba_nd({image: raw})}).blob)};
    if (op === "grey") {
      const result = k.image_resize({image: raw, width: 17, height: 40, filter: "nearest"});
      return {body: bytes(ctx, result.blob)};
    }
    if (op === "resize") return {body: bytes(ctx, k.image_resize({image: raw, ...cfg, filter: "lanczos"}).blob)};
    if (op === "over") return {body: bytes(ctx, k.image_composite({bg: raw, fg: args.foreground, x: -1, y: 3}).blob)};
    throw Error("Unknown fixture operation");
  },
}}});
"""


@pytest.fixture
def atlas_probe(plugin_host):
    source = FIXTURES.parents[2] / "plugins/lowpoly/lib/texture_atlas.js"
    options = {"permissions": ["projects"], "files": {"texture_atlas.js": source.read_bytes()}}
    return plugin_host(("atlas-probe", ATLAS_SCRIPT, options), project=None)


def run(studio, op, **fields):
    return api(studio, "POST", ATLAS, {"op": op, **fields})


def read_atlas(studio, data=RAW, size=0):
    return run(studio, "read", mesh=binary(data), tex_size=size)


def image(data):
    return Image.open(io.BytesIO(unpack(data)))


def test_decode_modes_match_pillow(atlas_probe):
    def noise(channels):
        pixels = np.random.default_rng(1).integers(0, 256, (23,31,channels) if channels > 1 else (23,31), dtype=np.uint8)
        if channels == 4:
            pixels[...,3][pixels[...,3] < 60] = 0
            pixels[:23//3, :, 3] = 255
        return pixels

    rgb, rgba, grey = noise(3), noise(4), noise(1)
    files = [Image.fromarray(rgb), Image.fromarray(rgba), Image.fromarray(grey),
             Image.fromarray(np.stack([grey,rgba[...,3]], -1)), Image.fromarray(rgb).quantize(37)]
    for fixture in files:
        decoded = run(atlas_probe, "decode", raw=binary(png(fixture)))
        assert decoded["shape"] == [23,31,4] and decoded["dtype"] == "uint8"
        assert bytes(decoded["data"]) == fixture.convert("RGBA").tobytes(), fixture.mode


def test_grey_png_round_trips_and_reads_as_pillow_grey(atlas_probe):
    grey = np.random.default_rng(1).integers(0, 256, (40,17), dtype=np.uint8)
    fixture = Image.fromarray(grey)
    raw = binary(png(fixture))
    round_trip = image(run(atlas_probe, "grey", raw=raw)["body"])
    assert round_trip.mode == "L" and round_trip.tobytes() == fixture.tobytes()
    decoded = run(atlas_probe, "decode", raw=raw)
    assert decoded["shape"] == [40,17,4] and decoded["dtype"] == "uint8"
    np.testing.assert_array_equal(np.asarray(decoded["data"], np.uint8).reshape(40,17,4)[..., :3],
                                  np.repeat(grey[...,None], 3, axis=-1))


def test_png_and_glb_atlas(atlas_probe):
    sprite = np.zeros((32,32,4), np.uint8)
    sprite[8:24,12:20] = (60,40,90,255)
    sprite[5:8,12:20] = (190,190,190,140)
    sprite[24:27,12:20] = (200,200,200,60)
    output = run(atlas_probe, "png-roundtrip", raw=binary(png(Image.fromarray(sprite))))["body"]
    np.testing.assert_array_equal(np.asarray(image(output)), sprite)

    texture = Image.new("RGBA", (64,64), (90,30,30,255))
    texture.paste((90,30,30,0), (0,0,8,8))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=texture, alphaMode="MASK")
    uv = trimesh.visual.texture.TextureVisuals(uv=[[0,0],[1,0],[0,1]], material=mat)
    model = trimesh.Trimesh(vertices=[[0,0,0],[1,0,0],[0,1,0]], faces=[[0,1,2]], visual=uv, process=False)
    glb = model.export(file_type="glb")
    atlas = read_atlas(atlas_probe, glb, 32)
    assert image(atlas["atlas"]).size == (32,32) and image(atlas["atlas"]).mode == "RGB"
    mask = np.asarray(image(atlas["mask"]))
    assert mask.shape == (32,32) and mask[0,0] == 0 and mask[31,31] == 255
    edited = Image.new("RGB", (32,32), (10,200,10))
    patched = unpack(run(atlas_probe, "patch", mesh=binary(glb), atlas=binary(png(edited)), mask=atlas["mask"])["body"])
    view = trimesh.load(io.BytesIO(patched), file_type="glb", force="scene", process=False)
    geometry, = view.geometry.values()
    shown = geometry.visual.material.baseColorTexture.convert("RGBA")
    assert shown.size == (32,32) and shown.getpixel((20,20)) == (10,200,10,255) and shown.getpixel((0,0))[3] == 0
    doc = json.loads(patched[20:20 + int.from_bytes(patched[12:16], "little")])
    assert {key: doc["samplers"][0][key] for key in ("magFilter","minFilter")} == {"magFilter":9728,"minFilter":9728}
    assert doc["materials"][0]["alphaMode"] == "MASK"
    plain = trimesh.Trimesh(vertices=[[0,0,0],[1,0,0],[0,1,0]], faces=[[0,1,2]], process=False).export(file_type="glb")
    assert read_atlas(atlas_probe, plain)["atlas"] is None


def test_imageops_basics(atlas_probe):
    values = np.arange(48, dtype=np.uint8).reshape(4,4,3) * 5
    source = binary(png(Image.fromarray(values)))
    same = image(run(atlas_probe, "resize", raw=source, cfg={"width":4,"height":4})["body"])
    np.testing.assert_array_equal(same, values)
    flat = binary(png(Image.new("RGB", (8,8), (77,77,77))))
    scaled = image(run(atlas_probe, "resize", raw=flat, cfg={"width":13,"height":5})["body"])
    assert scaled.size == (13,5) and (np.asarray(scaled) == 77).all()
    canvas = binary(png(Image.new("RGBA", (4,4))))
    foreground = binary(png(Image.new("RGBA", (2,2), (200,100,50,128))))
    output = image(run(atlas_probe, "over", raw=canvas, foreground=foreground)["body"])
    assert output.getpixel((0,3))[3] == 128 and output.getpixel((0,0))[3] == output.getpixel((1,3))[3] == 0
