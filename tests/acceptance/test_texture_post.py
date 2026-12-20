"""Variant texture post-process and atlas material checks."""
import numpy as np
import pytest

from test_kernels_texture import FIX, pixels
from test_kernels_mesh import KERNEL
from test_outline_export import pack, parse
from test_projects_manage import LOWPOLY, MESH, api, open_path, stage_project

PICO = {"source": "saved", "origin": {"kind": "classic", "id": "pico-8-1x"}, "name": "pico", "ramps": [
    {"name": "Warm", "colors": ["#fff1e8", "#ffccaa", "#ff77a8", "#ff004d", "#7e2553"]},
    {"name": "Cool", "colors": ["#29adff", "#1d2b53", "#000000"]}]}


@pytest.fixture
def bake(mesh_kernel_host):
    studio = mesh_kernel_host
    raw = (FIX / "baked_raw.glb").read_bytes()
    files = {MESH.with_name(name): raw for name in ("baked_raw.glb", "textured_mesh.glb")}
    stage_project(studio.projects_dir, "Atlas", files=files, data={"palette": PICO})
    studio.open_project("Atlas")
    return studio, open_path(studio) / MESH.parent


def test_texture_post_runs_the_outfits_texture_step_on_a_raw_texture_and_saves_nothing(bake, mesh_kernels):
    studio, directory = bake
    api(studio, "POST", LOWPOLY + "/texture/cfg", {"tex_cfg": {"tex_size": 64, "shading": {"global": {"brightness": 0.2}}}})
    final = mesh_kernels("read-glb", (directory / "textured_mesh.glb").read_bytes())["atlas"]
    raw = mesh_kernels("read-glb", (directory / "baked_raw.glb").read_bytes())["atlas"]
    original = {path.name: path.stat().st_mtime_ns for path in directory.iterdir()}
    post = api(studio, "POST", KERNEL + "/texture-post", {"raw": raw, "variant": "default"})
    got, expected = pixels(post["image"]), pixels(final)[..., :3]
    assert got.shape == expected.shape == (64, 64, 3)
    np.testing.assert_array_equal(got, expected)
    assert {path.name: path.stat().st_mtime_ns for path in directory.iterdir()} == original
    api(studio, "POST", KERNEL + "/texture-post", {"raw": raw, "variant": "nope"}, status=404)


@pytest.mark.parametrize("metalness", [None, 1.0])
def test_a_drawn_texture_clears_inherited_atlas_metalness(bake, mesh_kernels, metalness):
    studio, directory = bake
    raw = directory / "baked_raw.glb"
    doc, binary = parse(raw.read_bytes())
    for material in doc["materials"]:
        pbr = material["pbrMetallicRoughness"]
        if metalness is None:
            pbr.pop("metallicFactor", None)
        else:
            pbr["metallicFactor"] = metalness
    source = pack(doc, binary)
    raw.write_bytes(source)
    api(studio, "POST", LOWPOLY + "/texture/cfg", {"tex_cfg": {"tex_size": 64}})
    final = (directory / "textured_mesh.glb").read_bytes()
    materials = parse(final)[0]["materials"]
    assert all(material["pbrMetallicRoughness"]["metallicFactor"] == 0 for material in materials)
    assert mesh_kernels("atlas-is-nonmetallic", final)["unchanged"]
    assert raw.read_bytes() == source
