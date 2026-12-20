"""The pinned Decals extension inputs through native variant storage, hooks and steps."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from bundled_plugins import textured_box_glb
from regressions import ExpectedRegression
from test_plugin_authoring import Client
from test_agent_jobs import wait
from test_projects_manage import LITE, api, open_path
from test_worker_bridge import GatedWorker

DECALS = "/api/plugins/decals"
PLUGINS = Path(__file__).resolve().parents[3] / "plugins"
LIBRARY = PLUGINS / "lowpoly/lib"

SCRIPT = """
import {outfitWarnings} from "./lib/common.js";
import {collectCharts, chartKernelArgs, laidOut, transformMeshLayers} from "./lib/mesh.js";
const has = (ctx, variant) => ctx.variantData(variant).exists("decal.txt");
definePlugin({
  actions: {
    "decals.put": { http: "POST /put", effect: "project", undo: "snapshot",
      async run(ctx, {text, variant}) {
        ctx.variantData(variant ?? "default").writeText("decal.txt", text);
        let refused = "";
        try { await ctx.call("pipeline.warnings", {change: "export"}); } catch (error) { refused = error.message; }
        return {refused};
      }
    },
    "decals.warnings": {http: "POST /warnings", effect: "read",
      run(ctx, {variant = "default", change = "mesh"}) { return outfitWarnings(ctx, variant, change); }},
    "decals.charts": {http: "GET /charts", effect: "read", async run(ctx) {
      const charts = await collectCharts(ctx, "default");
      return {charts, kernel: chartKernelArgs(charts), layout: laidOut(charts, [{rect:[0.5,0,1,0.25],faces:12}]),
              empty: laidOut(charts, [{rect:null,faces:0}])};
    }},
    "decals.layers": {http: "POST /layers", effect: "project", undo: "snapshot", run(ctx, {variant, matrix}) {
      transformMeshLayers(ctx, variant, matrix);
      return {ok: true};
    }},
    "decals.paint": {title: "Paint the decal step", effect: "project", undo: "snapshot", gpu: true,
      async run(ctx) {
        const result = await ctx.gpu.call("/anima/generate", {seed: 7});
        return {calls: result.n};
      }
    },
  },
  steps: { decals: {card: "Decals", mainAction: "decals.paint", optional: true} },
  hooks: [
    {stage: "uv.charts", run(ctx, value) {
      if (!has(ctx, value.variant)) return value;
      const bad = [{id:"Bad Id", stamps:[[0,0,0,1]]}, {id:"decals", stamps:[]},
        {id:"decals", stamps:[[0,1,0,.5]], axis:[0,0,0]}];
      const good = {id:"decals", stamps:[[0,1,0,.5],[9,9,9,-1]], axis:[0,0,2], max_angle:60};
      return {...value, charts:[...value.charts,...bad,good,{...good,max_angle:10}]};
    }},
    {stage: "outfit.warnings", run(ctx, value) {
      if (!has(ctx, value.variant)) return value;
      return {...value, stale:[...value.stale,"2 decals","",3], lost:"not a list"};
    }},
    {stage: "export.outfit", run(ctx, value) {
      if (!has(ctx, value.variant)) return value;
      const data = ctx.variantData(value.variant).readText("decal.txt");
      return {...value, files:{...value.files,[`decals/${value.base}.txt`]: new TextEncoder().encode(data)},
              notes:[...value.notes,"decals"]};
    }},
  ],
});
"""


@pytest.fixture
def decals(plugin_host):
    def start(**kwargs):
        files = {"lib/" + path.relative_to(LIBRARY).as_posix(): path.read_bytes() for path in LIBRARY.rglob("*.js")}
        return plugin_host(("decals", SCRIPT, {
            "permissions": ["projects", "gpu"], "files": files,
            "manifest": 'extra_data_types = [".glb", ".npz"]\nrequires = ["shared-2d"]\n',
        }), **kwargs)
    return start


def put(studio):
    return api(studio, "POST", DECALS + "/put", {"text": "star"})


def test_outfit_data_is_the_plugins_own_folder_in_the_outfit(decals):
    studio = decals()
    written = put(studio)
    assert "pipeline.warnings" in written["refused"]
    folder = open_path(studio) / "variants/default"
    assert (folder / "decals/decal.txt").read_text(encoding="utf-8") == "star"
    assert not (folder / "character/decal.txt").exists()
    assert api(studio, "POST", DECALS + "/warnings", {"change": "export"}) == {"lost": [], "stale": ["2 decals"]}
    status, _, error = studio.json("POST", DECALS + "/put", {"text": "x", "variant": "nope"})
    unexpected = folder.parent / "nope/decals/decal.txt"
    if status == 200 and unexpected.read_bytes() == b"x":
        raise ExpectedRegression("A private variant write creates a directory for an undeclared variant")
    assert status == 404 and not unexpected.exists(), error


def test_uv_charts_are_checked_before_the_unwrap_sees_them(decals):
    studio = decals()
    assert api(studio, "GET", DECALS + "/charts")["charts"] == []
    put(studio)
    probes = api(studio, "GET", DECALS + "/charts")
    wanted = {"stamps": [[0.0,1.0,0.0,0.5]], "axis": [0.0,0.0,2.0], "max_angle": 60.0}
    assert probes["charts"] == [{"id": "decals", **wanted}] and probes["kernel"] == [wanted]
    assert probes["layout"] == {"decals": {"rect": [0.5,0.0,1.0,0.25], "faces": 12}}
    assert probes["empty"] is None


def test_warnings_keep_only_short_phrases(decals):
    studio = decals()
    query = DECALS + "/warnings"
    assert api(studio, "POST", query, {"change": "mesh"}) == {"lost": [], "stale": []}
    put(studio)
    assert api(studio, "POST", query, {"change": "mesh"}) == {"lost": [], "stale": ["2 decals"]}


def test_a_step_run_as_a_job_runs_its_action_as_that_job(decals):
    worker = GatedWorker()
    studio = decals(worker=worker)
    status, _, accepted = studio.json("POST", LITE + "/jobs?wait=0",
                                      {"action": "decals.paint", "args": {}})
    assert status == 200, accepted
    try:
        assert worker.entered.wait(4) and worker.calls == [{"seed": 7}]
    finally:
        worker.release.set()
    done = wait(Client(studio), accepted["job_id"])
    assert done["status"] == "succeeded" and done["result"]["calls"] == 1
    assert worker.calls == [{"seed": 7}]
    assert api(studio, "POST", LITE + "/steps/run", {"step": "decals", "args": {}}) == {"calls": 1}
    assert worker.calls == [{"seed": 7}, {"seed": 7}]


def test_transform_outfit_layers_moves_what_is_there(decals):
    studio = decals()
    variant = open_path(studio) / "variants/default/decals"
    variant.mkdir(parents=True, exist_ok=True)
    layer = variant / "removed_parts.npz"
    np.savez(layer, points=np.asarray([[1,2,3],[0,0,0]], np.float32))
    matrix = [1,0,0,1,0,1,0,0,0,0,1,-2,0,0,0,1]
    route = DECALS + "/layers"
    api(studio, "POST", route, {"variant": "missing", "matrix": matrix})
    assert not (variant.parent.parent / "missing").exists()
    api(studio, "POST", route, {"variant": "default", "matrix": matrix})
    with np.load(layer) as saved:
        assert saved["points"].tolist() == [[2,2,1],[1,0,-2]]
