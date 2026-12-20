"""Persisted texture and mesh density stamps against the native host."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from js_reference import call_pure_character_helper
from regressions import ExpectedRegression
from test_kernels_image import png
from test_projects_manage import LOWPOLY, MESH, api, open_path, project, stage_project

DETAIL = LOWPOLY + "/mesh/detail-stamps"
TEXEL = LOWPOLY + "/mesh/texel-stamps"
PAINT_BASE = LOWPOLY + "/mesh/paint-base"
ROWS_TEXT = "[[0.1,-0.00002,1.0,0.05,0.5,3],[1.0,2.0,3.0,0.1,-1.0,1000000]]"


def stamp_file(studio, name):
    return open_path(studio) / MESH.with_name(name)


def applied(rows):
    return hashlib.sha256(rows.encode()).digest()[:8].hex()


def test_sanitize_rows_and_objects():
    source = """
        import { sanitizeStamps } from './plugins/lowpoly/lib/stamps.js';
        const raw = [
          [0, 0, 0, 0.1, 0.5, 7], [0, 0, 0, 5, 3],
          { pos: [1, 2, 3], radius: 0.0001, strength: -0.25, stroke: 4.9 },
          { x: 1, y: 2, z: 3, r: 0.1, s: 1 },
          { center: [1, 2, 3], radius: 0.1, strength: 0 },
          { pos: "nope", x: 1, y: 1, z: 1, radius: 0.1, strength: 1, stroke: 2 },
          { pos: [1, 2], radius: 0.1, strength: 1 },
          { radius: "0.1", pos: [1, 2, 3], strength: 1 },
          { radius: null, r: 0.1, pos: [1, 2, 3], strength: 1 },
          [true, 0, 0, 0.1, 0.5], [0, 0, 0, 0.1], [Infinity, 0, 0, 0.1, 0.5], "junk",
        ];
        console.log(JSON.stringify({
          rows: sanitizeStamps(raw), object: sanitizeStamps({ stamps: [] }), none: sanitizeStamps(null),
          length: sanitizeStamps(Array(20005).fill([0, 0, 0, 0.1, 0.5])).length,
        }));
    """
    run = subprocess.run(["node", "--import", "./tests/plugins/library_paths.mjs", "--input-type=module", "-"], input=source, check=True,
                         cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
    result = json.loads(run.stdout)
    expected = [
        [0, 0, 0, 0.1, 0.5, 7], [0, 0, 0, 2.0, 1.0, 1000000],
        [1, 2, 3, 0.002, -0.25, 4], [1, 2, 3, 0.1, 1.0, 1000001], [1, 1, 1, 0.1, 1.0, 2],
    ]
    assert result["object"] == result["none"] == [] and result["length"] == 20000
    if result["rows"] == [*expected, [1, 2, 3, 0.1, 1.0, 1000003]]:
        raise ExpectedRegression("An explicit null radius falls through to the alternate r field")
    assert result["rows"] == expected


def test_stamps_unknown_outfit_and_bad_fields(studio):
    stage_project(studio.projects_dir, "Variants", files={MESH.with_name("fixture.txt"): b"",
                  "variants/o2/lowpoly/fixture.txt": b""})
    studio.open_project("Variants")
    assert api(studio, "GET", DETAIL + "?variant=nope", status=404)["code"] == "not_found"
    api(studio, "POST", TEXEL, {"variant": "nope", "stamps": []}, status=404)
    out = api(studio, "POST", DETAIL, {"stampz": []}, status=400)
    api(studio, "POST", DETAIL, {"variant": "o2", "stamps": [[0, 0, 0, 0.1, 0.5, 1]]})
    assert (open_path(studio) / "variants/o2/lowpoly/detail_stamps.json").is_file()
    assert not stamp_file(studio, "detail_stamps.json").exists()
    assert out["unknown"] == ["stampz"]
