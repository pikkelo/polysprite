"""A test-only area that exercises the extension model end to end (never shipped).

Loaded only when POLYSPRITE_EXTRA_AREAS names tests/app_areas (sandbox runs and tests/e2e/test_page_api.py).
It declares:
- an artifact, "lod" (levels of detail, made from the mesh);
- actions to make, read, pick and clear them;
- a step, "LOD", between rig and export, whose card the app makes from the step model;
- a second method for the core Rig step, so the Rig card offers a method choice;
- a page script (ui.js) that mounts a pick-one grid in the LOD card and a tool on the rail with `ps`.

The levels are only numbers (no mesh is written); their outfit sidecar participates in Apply Undo.
"""

from __future__ import annotations

import json
from pathlib import Path

from polysprite.api import ActionError, Model, action, artifact, method, step, ui_script
from polysprite.core.fsio import atomic_write_json


def _file(ctx, oid=None) -> Path:
    return ctx.session.workspace / "outfits" / (oid or ctx.session.active_outfit()) / "lod_probe.json"


def _read(ctx, oid=None) -> dict:
    try:
        return json.loads(_file(ctx, oid).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(ctx, data: dict, oid=None) -> None:
    atomic_write_json(_file(ctx, oid), data)


def _has_mesh(o: dict) -> bool:
    return any(o.get(k) for k in ("has_lp_mesh", "has_final_mesh", "has_rigged_mesh"))


def _present(o: dict, st: dict) -> bool:
    from polysprite.core.session import Session
    session = Session()

    try:
        data = json.loads((session.workspace / "outfits" / o.get("id", "default") / "lod_probe.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return _has_mesh(o) and bool((data.get("outfits") or {}).get(o.get("id", "default"), {}).get("levels"))


artifact("lod", label="LOD", depends_on=["mesh"], present=_present)


class LodMake(Model):
    levels: int = 3


class LodPick(Model):
    index: int | None = None
    outfit_id: str | None = None


class LodState(Model):
    levels: list[int]
    picked: int | None
    rig_runs: int


def _outfit(ctx) -> tuple[dict, dict]:
    st = ctx.state()
    return st, ctx.outfit(st)


def _entry(ctx) -> tuple[dict, dict]:
    data = _read(ctx)
    _, o = _outfit(ctx)
    return data, (data.get("outfits") or {}).get(o.get("id", "default"), {})


@action("lod.generate", http="POST /lod/generate", title="Generate LOD levels", writes=["lod"], reads=["mesh"])
def generate(ctx, req: LodMake) -> LodState:
    """Make LOD levels of the active outfit's mesh: each level halves the triangles. Needs the mesh."""
    _, o = _outfit(ctx)
    if not _has_mesh(o):
        raise ActionError("LOD needs a 3D mesh first.", code="bad_request")
    faces = int((o.get("mesh_stats") or {}).get("faces") or 1000)
    levels = [max(12, faces >> i) for i in range(max(1, min(req.levels, 6)))]
    data = _read(ctx)
    data.setdefault("outfits", {})[o.get("id", "default")] = {"levels": levels, "picked": None}
    _write(ctx, data)
    return LodState(levels=levels, picked=None, rig_runs=int(data.get("rig_runs", 0)))


@action("lod.get", http="GET /lod", title="Read the LOD levels")
def get(ctx) -> LodState:
    """The active outfit's LOD levels (triangles per level) and the picked one."""
    data, e = _entry(ctx)
    return LodState(levels=e.get("levels") or [], picked=e.get("picked"), rig_runs=int(data.get("rig_runs", 0)))


@action("lod.pick", http="POST /lod/pick", title="Pick the LOD level to export", writes=["mesh"], reads=["lod"])
def pick(ctx, req: LodPick) -> LodState:
    """Pick which LOD level is exported first (null: none)."""
    oid = req.outfit_id or ctx.session.active_outfit()
    if oid not in ctx.session.outfits():
        raise ActionError("Outfit not found.", code="not_found")
    data = _read(ctx, oid)
    e = (data.get("outfits") or {}).get(oid)
    if not e or not e.get("levels"):
        raise ActionError("Make the LOD levels first.", code="bad_request")
    if req.index is not None and not 0 <= req.index < len(e["levels"]):
        raise ActionError(f"There are {len(e['levels'])} levels.", code="bad_request")
    e["picked"] = req.index
    _write(ctx, data, oid)
    ctx.session.touch()
    return LodState(levels=e["levels"], picked=e["picked"], rig_runs=int(data.get("rig_runs", 0)))


@action("lod.clear", http="POST /lod/clear", title="Forget the LOD levels", writes=["lod"])
def clear(ctx) -> dict:
    """Forget every outfit's LOD levels (tests)."""
    _write(ctx, {})
    return {"ok": True}


def _lod_lock(o: dict, st: dict) -> str:
    return "" if _has_mesh(o) else "needs a 3D mesh"


step("lod", card="LOD", produces=["lod"], needs=["mesh"], after="rig", before="export",
     main_action="lod.generate", lock=_lod_lock)


@method("rig", id="probe_rigger", label="Probe rigger")
def probe_rig(ctx, args: dict) -> dict:
    """A stand-in rigger: counts its runs, changes nothing else."""
    data = _read(ctx)
    data["rig_runs"] = int(data.get("rig_runs", 0)) + 1
    _write(ctx, data)
    return {"ok": True, "rig_runs": data["rig_runs"]}


ui_script("ui.js")
