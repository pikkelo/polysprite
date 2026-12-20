"""Palette library checks through the real library."""
import hashlib
import io
import struct

import numpy as np
from PIL import Image
import pytest

from regressions import ExpectedRegression
from test_projects_manage import CONCEPT, LITE, api

MINE = "/api/plugins/palette/my-palettes"
RAMP = [{"name": "Reds", "colors": ["#ff0000", "#880000"]}, {"name": "Greens", "colors": ["#00ff00"]}]
GPL = b"""GIMP Palette
Name: Fancy
Columns: 4
# a comment
255   0   0\tRed
  0 255   0 Green
  0   0 255
255   0   0 Red again
"""


def palette_folder(studio):
    return studio.data_dir / "plugin-data" / "palette" / "palettes"


@pytest.mark.parametrize("body", [
    {"name": "", "ramps": RAMP}, {"name": "   ", "ramps": RAMP}, {"name": "x", "ramps": []},
    {"name": "x", "ramps": [{"colors": ["#ff00"]}]}, {"name": "x"},
    {"name": "x", "ramps": [{"colors": ["#%06x" % i for i in range(257)]}]},
], ids=["blank", "spaces", "empty-ramps", "bad-color", "missing-ramps", "257-colors"])
def test_bad_saves_write_nothing(studio, body):
    api(studio, "POST", MINE + "/save", body, status=400)
    assert not list(palette_folder(studio).glob("*.png"))


def upload(studio, filename, payload, field="file", status=200):
    code, _, out = studio.multipart(MINE + "/import", field, filename, payload)
    assert code == status, out
    return out


def png(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    return stream.getvalue()


def riff_pal(colors):
    data = struct.pack("<HH", 0x0300, len(colors)) + b"".join(bytes([*color, 0]) for color in colors)
    sections = b"PAL data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(sections)) + sections


def imported(studio, reply):
    entries = api(studio, "GET", CONCEPT + "/palette/choices")["mine"]
    return next(entry for entry in entries if entry["id"] == reply["id"])


def test_unknown_ids_are_404_and_never_leave_the_folder(studio):
    studio.reset_workspace("character")
    marker = studio.data_dir / "secret.png"
    original = png(np.zeros((1, 1, 3), np.uint8))
    marker.write_bytes(original)
    for identifier in ("0a1b2c3d", "../secret", "SECRET", "0A1B2C3D"):
        api(studio, "POST", MINE + "/rename", {"id": identifier, "name": "x"}, status=404)
        api(studio, "POST", MINE + "/delete", {"id": identifier}, status=404)
        code, _, refusal = studio.json("POST", CONCEPT + "/palette/resolve", {
            "source": "saved", "origin": {"kind": "mine", "id": identifier},
        })
        assert code in {400, 404}, refusal
    assert marker.read_bytes() == original


def test_library_changes_dont_touch_the_project(studio):
    studio.reset_workspace("character")
    api(studio, "POST", LITE + "/edits/apply", {"edits": [
        {"action": "character.meta", "args": {"character_name": "Applied name"}, "plugin": "concept"},
    ]})
    before = api(studio, "GET", LITE + "/state")["version"]
    created = api(studio, "POST", MINE + "/save", {"name": "Sunset", "ramps": RAMP})
    pid = created["id"]
    api(studio, "POST", MINE + "/rename", {"id": pid, "name": "Dawn"})
    deleted = api(studio, "POST", MINE + "/delete", {"id": pid})
    api(studio, "POST", MINE + "/restore", {"token": deleted["undo"]})
    upload(studio, "x.hex", b"ff0000\n")
    assert api(studio, "GET", LITE + "/state")["version"] == before
    assert api(studio, "GET", LITE + "/history")["can_undo"]


def test_import_gpl(studio):
    entry = imported(studio, upload(studio, "Sunset.gpl", GPL))
    assert entry["name"] == "Sunset" and sorted(entry["colors"]) == ["#0000ff", "#00ff00", "#ff0000"]
    assert entry["ramps"] == [{"name": name, "colors": [color], "anchors": None} for name, color in
                              [("Red", "#ff0000"), ("Green", "#00ff00"), ("Violet", "#0000ff")]]
    assert upload(studio, "Sunset.gpl", GPL)["mine"][1]["name"] == "Sunset 2"


def test_import_jasc_and_riff_pal(studio):
    jasc = b"JASC-PAL\r\n0100\r\n3\r\n10 20 30\r\n40 50 60\r\n70 80 90\r\n"
    entry = imported(studio, upload(studio, "jasc.pal", jasc))
    assert sorted(entry["colors"]) == ["#0a141e", "#28323c", "#46505a"] and entry["name"] == "jasc"
    colors = [(1, 2, 3), (200, 100, 50), (1, 2, 3), (9, 9, 9)]
    entry = imported(studio, upload(studio, "riff.PAL", riff_pal(colors)))
    assert sorted(entry["colors"]) == ["#010203", "#090909", "#c86432"]


def test_import_hex(studio):
    entry = imported(studio, upload(studio, "lospec.hex", b"ff0000\r\n#00FF00\n\n  0000ff  \n"))
    assert sorted(entry["colors"]) == ["#0000ff", "#00ff00", "#ff0000"]


def test_import_png_strip_and_picture(studio):
    strip = np.array([[[255, 0, 0], [0, 255, 0], [255, 0, 0], [0, 0, 255]]], np.uint8)
    entry = imported(studio, upload(studio, "strip.png", png(strip)))
    assert sorted(entry["colors"]) == ["#0000ff", "#00ff00", "#ff0000"]
    pixels = np.zeros((4, 4, 4), np.uint8)
    pixels[:2] = (10, 20, 30, 255)
    pixels[2:, :2] = (40, 50, 60, 200)
    pixels[2:, 2:] = (70, 80, 90, 20)
    entry = imported(studio, upload(studio, "pic.png", png(pixels)))
    assert sorted(entry["colors"]) == ["#0a141e", "#28323c"]


def test_import_png_with_more_than_256_colors(studio):
    pixels = np.random.default_rng(3).integers(0, 256, (40, 40, 3), dtype=np.uint8)
    assert len(np.unique(pixels.reshape(-1, 3), axis=0)) > 256
    entry = imported(studio, upload(studio, "noise.png", png(pixels)))
    assert 2 <= len(entry["colors"]) <= 256
    # SHA-256 of the exact sorted colors returned by the CPU extractor for this image.
    digest = hashlib.sha256(" ".join(sorted(entry["colors"])).encode()).hexdigest()
    assert digest == "c35532855ae048ee8b1aadad586e52b2fb9390a0475c0529738c43b0e8216011"


def test_import_needs_a_form_with_a_file(studio):
    api(studio, "POST", MINE + "/import", {"file": "x"}, status=400)
    upload(studio, "x.hex", b"ff0000", field="image", status=400)


@pytest.mark.xfail(strict=True, raises=ExpectedRegression, reason="Palette import errors omit format guidance")
@pytest.mark.parametrize("filename, payload, words", [
    ("x.txt", b"ff0000", "isn't a palette file"),
    ("noext", b"ff0000", "isn't a palette file"),
    ("x.gpl", b"not a palette", "GIMP Palette"),
    ("x.gpl", b"GIMP Palette\n1 2\n", "line 2"),
    ("x.gpl", b"GIMP Palette\n300 0 0\n", "line 2"),
    ("x.gpl", b"GIMP Palette\nName: empty\n", "no colors"),
    ("x.pal", b"JASC-PAL\n0100\n3\n1 2 3\n", "lists 3 colors"),
    ("x.pal", b"JASC-PAL\n0100\nmany\n", "line 3"),
    ("x.pal", b"hello", "isn't a JASC-PAL"),
    ("x.pal", b"RIFF\x04\x00\x00\x00WAVE", "not a palette"),
    ("x.pal", b"RIFF\x0c\x00\x00\x00PAL data\x08\x00\x00\x00\x00\x03\x05\x00", "cut short"),
    ("x.hex", b"ff0000\nnope\n", "line 2"),
    ("x.hex", b"\n\n", "no colors"),
    ("x.png", b"\x89PNG broken", "isn't an image"),
    ("x.png", png(np.zeros((2, 2, 4), np.uint8)), "no colors"),
    ("x.png", png(np.zeros((1, 4097, 3), np.uint8)), "over 4096 pixels"),
], ids=["wrong-extension", "no-extension", "wrong-gpl-header", "short-gpl-row", "gpl-out-of-range", "empty-gpl",
        "short-jasc", "invalid-jasc-count", "wrong-pal-header", "riff-wave", "short-riff", "invalid-hex", "empty-hex",
        "broken-png", "transparent-png", "wide-png"])
def test_bad_files_are_refused(studio, filename, payload, words):
    out = upload(studio, filename, payload, status=400)
    assert words in out["detail"], out
    assert not list(palette_folder(studio).glob("*.png"))
    if "fix" not in out:
        raise ExpectedRegression("The palette import refusal omitted the user-facing format fix")
    assert out["fix"]
