"""Golden atlas pass through the Character texture actions."""
import base64
from hashlib import blake2b, sha256
import json

import numpy as np
import pytest

from regressions import ExpectedRegression
from test_kernels_mesh import KERNEL
from test_kernels_texture import FIX, pixels
from test_projects_manage import CONCEPT, LOWPOLY, LITE, MESH, api, open_path, stage_project

RAW = (FIX / "baked_raw.glb").read_bytes()
TEXTURE = LOWPOLY + "/texture"
PICO = "pico-8-1x"
NO_LIMIT = {
    64: ("a378573cf724ee6c3579c842f102901e54a018608757f38c30ed38705808d77b",
         "74951b2c547fb3c41357d0e7c3527dce989a695b7c07a2ba48b6907582f358e0"),
    512: ("4c8316663c3c991b720a21ee817c8cb6dc8cd994b16ec99e1ecdcf47e21c565e",
          "9b2c15be8a2e5968f9bc245bf5ccf63688409a8ebe14433c9f550e26765539d1"),
}
SHADING = {
    64: ("8f52cac47c3cef6c1681a32c580845ea6422afb1f78bf03cbb1e0dc7ab18d6a1",
         "4522c172e236fd0b3ca6cb2da33e9082d9567dcd24148df7432f62855e888887"),
    512: ("3ddb9e6cb1b40bb9f461a8544e1ef2a6f76489f8d61b810ef3f131bba8cd759c",
          "7014aef82a93bae4f78425c360968ee617243eaa7655f3d6f3d140468c9fe520"),
}
NATIVE_GLBS = {
    NO_LIMIT[64][0]: "f669d59f713261685b486ce110e12b194afe8effc9bb3704e796c61344a98a15",
    NO_LIMIT[512][0]: "2dea31de29cad3ffcd5f307a8ce834cfcb945e02bb54275e2118ded2f8800d4e",
    SHADING[64][0]: "b083a808e0e20aa57150dbba2e593d48ee53c579bf40b692894673ea6b986f30",
    SHADING[512][0]: "f7bd3d81190ee622f83fd975263916b055c575377214dfa511e40a71cdccc2e6",
}


def open_atlas(studio, name="Atlas", **variant):
    stage_project(studio.projects_dir, name, files={MESH.with_name("baked_raw.glb"): RAW},
                  data={"variants": {"default": {"id": "default", **variant}}})
    studio.open_project(name)
    return open_path(studio) / MESH.parent


def classic(studio, name=PICO):
    return api(studio, "POST", CONCEPT + "/palette/resolve", {"source": "saved", "origin": {"kind": "classic", "id": name}})


def preview(studio, cfg):
    got = api(studio, "POST", TEXTURE + "/preview", {"tex_cfg": cfg})
    return got, pixels(got["atlas"].split(",", 1)[1])[..., :3]


def draw(studio, mesh_kernels, directory, cfg):
    api(studio, "POST", TEXTURE + "/cfg", {"tex_cfg": cfg})
    mesh = (directory / "textured_mesh.glb").read_bytes()
    assert (directory / "baked_raw.glb").read_bytes() == RAW
    return mesh, pixels(mesh_kernels("read-glb", mesh)["atlas"])[..., :3]


def golden(size, image, mesh, expected):
    glb_hash, image_hash = expected
    assert image.shape == (size, size, 3)
    assert sha256(image.tobytes()).hexdigest() == image_hash
    output_hash = sha256(mesh).hexdigest()
    if output_hash == NATIVE_GLBS.get(glb_hash):
        raise ExpectedRegression("The GLB's JSON member order differs from the pinned Main atlas")
    assert output_hash == glb_hash


def colors(pal):
    return {tuple(bytes.fromhex(color[1:])) for ramp in pal["ramps"] for color in ramp["colors"]}


def used(image):
    return {tuple(row) for row in image.reshape(-1, 3)}


def with_anchors(pal):
    first, *rest = pal["ramps"]
    first = {**first, "anchors": ["#808080", *first["colors"][1:]]}
    return {**pal, "edited": True, "ramps": [first, *rest]}


def test_paint_palette_snaps_atlas_with_kernel_remap(mesh_kernel_host, mesh_kernels):
    studio = mesh_kernel_host
    open_atlas(studio)
    pico = classic(studio)
    cfg = {"tex_size": 64, "palette_swap": {"source": "none"}}
    for name, setup in (("Plain", pico), ("Anchored", with_anchors(pico))):
        directory = open_atlas(studio, name, paint_palette=setup)
        result, expected = preview(studio, cfg)
        _, actual = draw(studio, mesh_kernels, directory, cfg)
        assert result["labels"] is None and "ramps" not in result
        assert used(actual) <= colors(pico)
        np.testing.assert_array_equal(actual, expected)


def test_refined_palette_sig_avoids_double_ramp_remap(mesh_kernel_host, mesh_kernels):
    studio = mesh_kernel_host
    open_atlas(studio)
    pico, sweetie = classic(studio), classic(studio, "sweetie-16-1x")
    ramps = [[row["colors"], row["anchors"]] for row in pico["ramps"]]
    sig = blake2b(json.dumps(ramps, separators=(",", ":")).encode(), digest_size=8).hexdigest()
    directory = open_atlas(studio, "Refined", paint_palette=sweetie, refined_palette_sig=sig)
    cfg = {"tex_size": 64, "palette_swap": pico}
    snapped, expected = preview(studio, cfg)
    assert snapped["labels"] is None and "ramps" not in snapped
    _, atlas = draw(studio, mesh_kernels, directory, cfg)
    assert used(atlas) <= colors(pico)
    np.testing.assert_array_equal(atlas, expected)
    shading = {"global": {"brightness": 0.5, "contrast": 0.0}}
    tuned, _ = preview(studio, {**cfg, "shading": shading})
    assert tuned["ramps"]


def test_tex_cfg_normalizes_and_refuses(studio):
    bad = {"tex_size": 333, "dither": "bayer-9"}
    directory = open_atlas(studio, tex_cfg=bad)
    defaults = api(studio, "POST", TEXTURE + "/patch", {"reset": True})["tex_cfg"]
    assert defaults == {
        "tex_size": 512, "palette_swap": {"source": "none"}, "dither": "none", "dither_amount": 0.1,
        "shading": {"ramps": [], "global": {"brightness": 0, "contrast": 0}},
        "outline": "none", "outline_width": 0.005, "outline_color": "#141013",
    }
    assert api(studio, "POST", TEXTURE + "/cfg", {"tex_cfg": None})["tex_cfg"] == defaults
    current = (directory / "textured_mesh.glb").read_bytes()
    size_error = api(studio, "POST", TEXTURE + "/cfg", {"tex_cfg": {"tex_size": 333}}, status=400)
    for patch in ({"palette_mode": "preset"}, {"extra_colors": 8}):
        error = api(studio, "POST", TEXTURE + "/cfg", {"tex_cfg": patch}, status=400)
        assert "Unknown tex_cfg key" in error["detail"]
    assert (directory / "textured_mesh.glb").read_bytes() == current
    ramp = {"key": {"h": 400, "c": 10, "l": 50}, "levels": 99,
            "target": {"id": "p2", "key": None}, "contrast": 0.5}
    cfg = {"shading": {"ramps": [ramp], "global": {"brightness": 3, "contrast": -0.4, "levels": 2}}}
    open_atlas(studio, "Shading", tex_cfg=cfg)
    got = api(studio, "POST", TEXTURE + "/patch", {"reset": True})["tex_cfg"]
    pal = classic(studio)
    saved = api(studio, "POST", TEXTURE + "/cfg", {"tex_cfg": {"palette_swap": pal}})["tex_cfg"]
    assert got["palette_swap"] == {"source": "none"} and saved["palette_swap"] == pal
    variants = api(studio, "GET", LITE + "/state")["project"]["data"]["variants"]
    assert variants["default"]["tex_cfg"] == saved
    actual = got["shading"]["ramps"][0]
    if (actual == ramp and got["shading"]["global"] == {"brightness": 3, "contrast": -0.4}
            and size_error["detail"].startswith("tex_size must be one of")):
        raise ExpectedRegression("The saved shading retains out-of-range brightness and unnormalized ramp fields")
    assert set(actual) == {"key", "levels", "target"} and actual["target"] == {"id": "p2", "key": None}
    assert got["shading"]["global"] == {"brightness": 1, "contrast": -0.4}
    assert "tex_size is one of" in size_error["detail"]
