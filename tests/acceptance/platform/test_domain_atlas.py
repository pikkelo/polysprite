"""Native palette processing against the pinned texture and PNG inputs."""
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import trimesh

from regressions import ExpectedRegression
from test_palette_model import PICO, PALETTES
from test_plugin_kernels import binary, png, unpack
from test_projects_manage import LOWPOLY, api, stage_project

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/kernels_texture"
ATLAS = "/api/plugins/atlas-probe/run"
PREVIEW = LOWPOLY + "/texture/preview"
SETTINGS = LOWPOLY + "/texture/cfg"
RAW = (FIXTURES / "baked_raw.glb").read_bytes()
NONE = {"source": "none"}

ATLAS_SCRIPT = """
import { readTextureAtlas, patchTextureAtlas } from "./texture_atlas.js";
const bytes = (ctx, blob) => blob ? ctx.blobs.read(blob) : null;
const absolute = (rgb) => rgb.map(value => parseInt(value, 16));
const parseHex = (value) => absolute(value.slice(1).match(/../g));
function orderedRows(palette) {
  const colors = [], anchors = [], ramps = [];
  for (const ramp of palette.ramps) {
    ramps.push(ramp.colors.map((_, index) => colors.length + index));
    colors.push(...ramp.colors.map(parseHex));
    anchors.push(...(ramp.anchors || ramp.colors).map(parseHex));
  }
  return {colors, ramps, anchors};
}
definePlugin({actions: {"atlas_probe.run": {
  http: "POST /run", effect: "read", async run(ctx, args) {
    const k = ctx.kernels;
    const {op, mesh, atlas, raw, source, tex_size, palette, cfg} = args;
    const read = (mesh) => readTextureAtlas(ctx, mesh, tex_size);
    const patch = (mesh, atlas) => patchTextureAtlas(ctx, mesh, atlas);
    if (op === "read") {
      const result = read(mesh);
      return {atlas: bytes(ctx, result.atlas), mask: bytes(ctx, result.mask), size: [result.width, result.height]};
    }
    if (op === "patch") return {body: bytes(ctx, patchTextureAtlas(ctx, mesh, atlas, args.mask))};
    if (op === "old-no-limit") {
      const result = k.tex_post({mesh, cfg: {enabled: true, tex_size, palette_mode: "none", nearest_sampler: true}, preset_colors: null});
      return {body: bytes(ctx, result.blob)};
    }
    if (op === "native") {
      const result = await ctx.call("texture.post_raw", {variant: "default", raw});
      return {body: bytes(ctx, result.image)};
    }
    if (op === "legacy-tuner") {
      const {colors, ramps, anchors} = orderedRows(palette);
      const input = read(mesh).atlas;
      const reference = source ? read(source).atlas : input;
      const seeds = k.palette_extract({image: reference, colors: 24, opaque_only: true}).colors;
      const rewritten = k.texture_atlas_tune({atlas: input, seeds, recipe: {enabled: true, ...cfg.shading},
        preset: colors, preset_ramps: ramps, preset_anchors: anchors, preset_name: palette.name,
        dither: cfg.dither, dither_amount: cfg.dither_amount, dither_band: 1, want_labels: false});
      return {body: bytes(ctx, patch(mesh, rewritten.blob)), image: bytes(ctx, rewritten.blob), info: rewritten.info};
    }
    if (op === "decode") {
      const result = k.image_decode_rgba_nd({image: raw});
      return {shape: result.$nd.shape, dtype: result.$nd.dtype, data: Array.from(new Uint8Array(result.data))};
    }
    if (op === "png-roundtrip") return {body: bytes(ctx, k.image_encode_rgba_nd({tensor: k.image_decode_rgba_nd({image: raw})}).blob)};
    if (op === "remove-bg") return {body: bytes(ctx, k.image_remove_bg({image: raw, punch_pockets: true, decontaminate_edges: true}).blob)};
    if (op === "image-post") return {body: bytes(ctx, k.image_process_concept({image: raw, cutout: args.cutout ?? null,
      cfg, manual_cutout: false, already_1x: false, strip_cast_shadows: false, palette: palette ?? null}).blob)};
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


def stage_atlas(studio, title, cfg, **fields):
    files = {"variants/default/lowpoly/baked_raw.glb": RAW}
    stage_project(studio.projects_dir, title, files=files,
                  data={"variants": {"default": {"id": "default", "tex_cfg": cfg, **fields}}})
    studio.open_project(title)


def run(studio, op, **fields):
    return api(studio, "POST", ATLAS, {"op": op, **fields})


def read_atlas(studio, data=RAW, size=0):
    return run(studio, "read", mesh=binary(data), tex_size=size)


def image(data):
    return Image.open(io.BytesIO(unpack(data)))


def colors(palette):
    return {tuple(bytes.fromhex(value[1:])) for ramp in palette["ramps"] for value in ramp["colors"]}


def broken_tuner(status, reply):
    return status == 500 and reply["detail"] == "Character Studio failed: TypeError: cannot read property 'blob' of undefined"


def anchored_pico():
    ramps = [dict(row) for row in PICO["ramps"]]
    ramps[0]["anchors"] = ["#808080", *ramps[0]["colors"][1:]]
    return {**PICO, "edited": True, "ramps": ramps}


def config(size, palette=NONE, dither="none", amount=0.1, shading=None):
    return {"tex_size": size, "palette_swap": palette, "dither": dither, "dither_amount": amount,
            "shading": shading or {"ramps": [], "global": {}}}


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


def blue_figure():
    figure = Image.new("RGB", (64,64), (245,245,245))
    figure.paste((40,80,200), (16,16,48,48))
    return figure


def native_item(studio, raw, cut, config, palette=None):
    return unpack(run(studio, "image-post", raw=raw, cutout=cut, cfg=config, palette=palette)["body"])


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
