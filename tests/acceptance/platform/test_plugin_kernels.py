"""Representative pinned kernel inputs through the native QuickJS bridge."""

import base64
from io import BytesIO
import json
import struct
from zipfile import ZipFile

from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_agent_curated import _make_textured_glb
from test_plugin_ctx_gpu import request

ROUTE = "/api/plugins/kernel-probe/run"
SOURCE = """
const bytes = (ctx, row) => row.blob === null ? null : ctx.blobs.read(row.blob);
const unpack = wire => ({...wire.$nd, data: Array.from(new Uint8Array(wire.data))});
definePlugin({actions: {"kernel_probe.run": {
  http: "POST /run", effect: "read", async run(ctx, {op, args}) {
    const kernels = ctx.kernels;
    if (op === "images") {
      const {grey, rgba, mesh} = args;
      const input = kernels.image_decode_rgba_nd({image: rgba});
      const greys = unpack(kernels.image_decode_rgba_nd({image: grey}));
      const cropped = kernels.image_crop({image: rgba, x: 1, y: 1, width: 2, height: 2});
      const resized = kernels.image_resize({image: rgba, width: 2, height: 2, filter: "box"});
      const optimized = kernels.image_optimize_png({image: rgba, level: 1});
      const q = kernels.image_quantize_median_cut({tensor: ctx.nd("uint8", [1, 4, 3], Uint8Array.of(
        255, 0, 0, 0, 0, 255, 255, 0, 0, 0, 255, 0)), colors: 2});
      const view = kernels.mesh_render_views({mesh, views: ["front"], size: 32, supersample: 1}).views[0];
      const icon = kernels.mesh_render_icons({mesh, sizes: [16], palette: null, yaw_deg: 30, pitch_deg: 20,
        shading: "texture", outline: "none", outline_color: "darken", outline_darken: 0.1, outline_hex: "#000000"});
      return {decoded: unpack(input), greys, cropped: bytes(ctx, cropped), resized: bytes(ctx, resized),
        optimized: bytes(ctx, optimized), texture: bytes(ctx, kernels.mesh_base_texture({mesh})),
        palette: unpack(q.palette), indices: unpack(q.indices), view: ctx.blobs.read(view.blob),
        icon: ctx.blobs.read(icon.icons["16"]), digest: kernels.hash_sha256({data: new TextEncoder().encode("abc")})};
    }
    if (op === "zip") {
      const {blob} = kernels.zip_create({entries: {"a/b.png": Uint8Array.of(1, 2), "c.txt": "hi"}});
      const {entries} = kernels.zip_list({data: blob});
      return {zip: ctx.blobs.read(blob), entries: entries.map(({name, size}) => ({name, size,
        data: bytes(ctx, kernels.zip_read({data: blob, name}))}))};
    }
    if (op === "post") return ctx.call("texture.post_raw", args);
    if (!(op in kernels)) return {type: typeof kernels[op]};
    const result = kernels[op](args);
    return Object.hasOwn(result, "blob") ? {...result, body: bytes(ctx, result)} : result;
  },
}}});
"""


@pytest.fixture
def kernel_probe(plugin_host):
    return plugin_host(("kernel-probe", SOURCE, {"permissions": ["projects"]}))


def binary(value):
    return {"$b64": base64.b64encode(value).decode("ascii")}


def unpack(value):
    return base64.b64decode(value["$b64"], validate=True)


def png(image):
    out = BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def run(studio, operation, args=None, status=200):
    return request(studio, "POST", ROUTE, {"op": operation, "args": args or {}}, status=status)


def test_the_kernel_list_runs_with_checks(kernel_probe, tmp_path):
    grey = Image.new("L", (4, 3))
    grey.putdata(range(12))
    rgba = Image.new("RGBA", (4, 4))
    rgba.paste((9, 8, 7, 255), (1, 1, 3, 3))
    model = _make_textured_glb(tmp_path / "triangle.glb")
    got = run(kernel_probe, "images", {"grey": binary(png(grey)), "rgba": binary(png(rgba)), "mesh": binary(model)})
    assert got["decoded"]["dtype"] == "uint8" and got["decoded"]["shape"] == [4, 4, 4]
    assert bytes(got["decoded"]["data"]) == rgba.tobytes()
    assert got["greys"]["shape"] == [3, 4, 4] and got["greys"]["data"][::4] == list(range(12))
    for key, size, mode in (("cropped", (2, 2), "RGBA"), ("resized", (2, 2), "RGBA"),
                            ("optimized", (4, 4), "RGBA"), ("texture", (16, 16), "RGB"),
                            ("view", (32, 32), "RGB"), ("icon", (16, 16), "RGBA")):
        payload = unpack(got[key])
        assert payload.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(BytesIO(payload)) as image:
            assert image.size == size and image.mode == mode, (key, image.mode)
            if key == "cropped":
                assert image.tobytes() == rgba.crop((1, 1, 3, 3)).tobytes()
            if key == "optimized":
                assert image.tobytes() == rgba.tobytes()
    palette, indices = got["palette"], got["indices"]
    assert palette["dtype"] == indices["dtype"] == "uint8"
    assert palette["shape"][1] == 3 and indices["shape"] == [1, 4]
    colors = [tuple(palette["data"][offset:offset + 3]) for offset in range(0, len(palette["data"]), 3)]
    few = Image.new("RGB", (4, 1))
    few.putdata([(255, 0, 0), (0, 0, 255), (255, 0, 0), (0, 255, 0)])
    exact = few.quantize(colors=2, method=Image.Quantize.MEDIANCUT).convert("RGB")
    assert bytes(x for i in indices["data"] for x in colors[i]) == exact.tobytes()
    assert len(got["digest"]["sha256"]) == 64


def test_zip_round_trip(kernel_probe):
    got = run(kernel_probe, "zip")
    items = [(row["name"], row["size"], unpack(row["data"])) for row in got["entries"]]
    assert items == [("a/b.png", 2, b"\x01\x02"), ("c.txt", 2, b"hi")]
    with ZipFile(BytesIO(unpack(got["zip"]))) as archive:
        assert [(row.filename, archive.read(row)) for row in archive.infolist()] == [
            ("a/b.png", b"\x01\x02"), ("c.txt", b"hi"),
        ]


def test_split_uv_rect_and_texture_post(kernel_probe, tmp_path):
    glb = _make_textured_glb(tmp_path / "triangle.glb")
    tile = png(Image.new("RGB", (2, 2), (200, 200, 200)))
    args = {"mesh": binary(glb), "texture": binary(tile), "rect": [0, 0, 1, 1], "name": "face"}
    out = unpack(run(kernel_probe, "mesh_split_uv_rect", args)["body"])
    assert out[:4] == b"glTF" and out != glb
    assert "rect" in run(kernel_probe, "mesh_split_uv_rect", {**args, "rect": [0, 0]}, status=400)["detail"]
    assert run(kernel_probe, "post", {"variant": "nobody", "raw": binary(tile)}, status=404)["code"] == "not_found"
    assert run(kernel_probe, "hash_sha256", {"data": binary(b"x")})["sha256"] == (
        "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
    )


def test_glbs_must_hold_their_textures(kernel_probe):
    doc = json.dumps({"asset": {"version": "2.0"}, "images": [{"uri": "outside.png"}]}).encode()
    doc += b" " * (-len(doc) % 4)
    glb = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(doc), len(doc), b"JSON") + doc
    # The native reader drops external material references instead of loading
    # them. Whether to refuse such meshes instead is an open owner decision.
    assert run(kernel_probe, "mesh_base_texture", {"mesh": binary(glb)}) == {"blob": None, "body": None}


def test_kernels_refuse_what_they_cant_take(kernel_probe, tmp_path):
    raw = binary(png(Image.new("RGB", (4, 4), (1, 2, 3))))
    mesh = binary(_make_textured_glb(tmp_path / "triangle.glb"))
    assert run(kernel_probe, "image_nope") == {"type": "undefined"}
    cases = (
        ("image_resize", {"image": raw}, "width"),
        ("image_decode_rgba_nd", {"image": binary(b"Not a picture.")}, "image"),
        ("image_resize", {"image": raw, "width": 16384, "height": 16384}, "size"),
        ("mesh_render_icons", {"mesh": mesh, "sizes": [4096]}, "sizes"),
        ("mesh_info", {"mesh": binary(b"not a glb at all, sorry")}, "glb"),
    )
    for name, args, wording in cases:
        error = run(kernel_probe, name, args, status=400)
        assert wording in error["detail"].lower(), (name, error)
    code, _, reply = kernel_probe.json("POST", ROUTE, {"op": "image_crop", "args": {
        "image": raw, "x": 2, "y": 2, "width": 3, "height": 1,
    }})
    if code == 200 and (reply["width"], reply["height"]) == (2, 1):
        raise ExpectedRegression("The native crop returns a smaller image in place of a bounds error.")
    assert code == 400 and "whole number from 1 to 2" in reply["detail"], reply
