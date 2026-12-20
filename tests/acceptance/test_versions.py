"""Project version checks."""
import json
from pathlib import Path
import subprocess

import pytest

from regressions import ExpectedRegression
from test_backend_contracts import make_png_bytes
from test_projects_manage import CONCEPT as CONCEPT_API, LOWPOLY, LITE, MESH, api, character_name, open_path, project, stage_project

VERSIONS = LITE + "/versions"
MANIFESTS = ".polysprite/versions"
CONCEPT = "data/concept/concept.png"


def open_project(studio, files, title="Kat"):
    stage_project(studio.projects_dir, title, files=files)
    studio.open_project(title)
    return open_path(studio)


def keep(studio, label="", *, by_you=False):
    return api(studio, "POST", VERSIONS + "/keep", {"label": label, "by_you": by_you})


def list_versions(studio):
    return api(studio, "GET", VERSIONS)["versions"]


def manifests(workspace):
    return sorted(path for path in (workspace / MANIFESTS).glob("*.json") if path.name != "hashes.json")


def test_replacing_steps_declare_their_version():
    checkout = Path(__file__).resolve().parents[2]
    want = {"tpose.generate": "T-Pose", "mesh.generate": "3D Mesh", "mesh.redecimate": "Rebuild",
            "texture.paint": "Texture", "texture.refine": "Refine", "texture.bake": "Re-bake",
            "rig.accept": "Auto-Rig", "outfits.delete": "Delete Outfit"}
    probe = """
        globalThis.definePlugin = declaration => declaration;
        const { default: { actions } } = await import('./plugins/lowpoly/plugin.js');
        const ids = JSON.parse(process.argv[2]);
        const labels = ids.map(id => [id, actions[id].versionLabel ?? actions[id].version_label ?? null]);
        process.stdout.write(JSON.stringify(Object.fromEntries(labels)));
    """
    result = subprocess.run(["node", "--import", "./tests/plugins/library_paths.mjs", "--input-type=module", "-", json.dumps(list(want))],
                            cwd=checkout, input=probe, text=True, capture_output=True, check=True)
    labels = json.loads(result.stdout)
    missing = {action for action, label in labels.items() if label is None}
    if missing and missing <= {"tpose.generate", "mesh.redecimate", "texture.paint", "texture.bake", "outfits.delete"}:
        assert {action: want[action] for action in want.keys() - missing} == {
            action: label for action, label in labels.items() if action not in missing
        }
        raise ExpectedRegression(f"Missing version labels: {', '.join(sorted(missing))}")
    assert labels == want


def test_a_version_is_kept_only_when_something_changed(studio):
    workspace = open_project(studio, {CONCEPT: b"c", MESH: b"mesh"})
    first = keep(studio, "Before Texture")
    assert first["kept"] and first["version"]["label"] == "Before Texture"
    again = keep(studio, by_you=True)
    assert not again["kept"] and not again["renamed"]
    assert len(list_versions(studio)) == 1
    named = keep(studio, "Before the new hair", by_you=True)
    assert named["renamed"] and not named["kept"]
    rows = list_versions(studio)
    assert [(row["label"], row["by_you"]) for row in rows] == [("Before the new hair", True)]
    assert [path.name for path in manifests(workspace)] == [f"{rows[0]['id']} Before the new hair.json"]
    (workspace / MESH).write_bytes(b"mesh 2")
    assert keep(studio)["kept"] and len(list_versions(studio)) == 2


def test_versions_are_real_copies_storing_each_content_once(studio):
    workspace = open_project(studio, {"a.bin": b"same", "b.bin": b"same", "c.bin": b"other"})
    keep(studio)
    store = workspace / MANIFESTS / "files"
    assert len(list(store.iterdir())) == 3
    (workspace / "c.bin").write_bytes(b"changed")
    keep(studio)
    assert len(list(store.iterdir())) == 4
    assert all(path.stat().st_nlink == 1 for path in store.iterdir())
    (workspace / "a.bin").write_bytes(b"edited")
    oldest = list_versions(studio)[-1]["id"]
    manifest = next(path for path in manifests(workspace) if path.name.startswith(f"{oldest} "))
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    assert (store / saved["files"]["a.bin"]).read_bytes() == b"same"


def test_restore_puts_files_back_and_removes_what_the_version_lacked(studio):
    workspace = open_project(studio, {CONCEPT: b"c1", MESH: b"mesh"})
    untouched = workspace / "data/sprite"
    untouched.mkdir()
    first = keep(studio, "Before 3D Mesh")["version"]["id"]
    (workspace / CONCEPT).write_bytes(b"c2")
    (workspace / MESH).unlink()
    blue = workspace / "variants/blue/lowpoly"
    blue.mkdir(parents=True)
    (blue / "tpose.png").write_bytes(b"t")
    (workspace / ".scratch.tmp").write_bytes(b"dotted names are never part of a version")
    api(studio, "POST", VERSIONS + "/restore", {"id": first})
    assert (workspace / CONCEPT).read_bytes() == b"c1" and (workspace / MESH).read_bytes() == b"mesh"
    assert not blue.parent.exists() and untouched.is_dir() and (workspace / ".scratch.tmp").exists()


def test_prune_keeps_twenty_automatic_and_every_kept_by_you(studio):
    workspace = open_project(studio, {"f.bin": b"0"})
    keep(studio, "Mine", by_you=True)
    for i in range(1, 25):
        (workspace / "f.bin").write_bytes(str(i).encode())
        keep(studio, f"Auto {i}")
    rows = list_versions(studio)
    assert len(rows) == 21 and rows[-1]["label"] == "Mine" and rows[0]["label"] == "Auto 24"
    named = {digest for path in manifests(workspace) for digest in json.loads(path.read_text(encoding="utf-8"))["files"].values()}
    assert {path.name for path in (workspace / MANIFESTS / "files").iterdir()} == named


def test_version_hash_cache_recomputes_invalid_digest(studio):
    workspace = open_project(studio, {CONCEPT: b"image"}, "Character")
    keep(studio)
    (workspace / CONCEPT).write_bytes(b"image 2")
    keep(studio)
    cached = workspace / MANIFESTS / "hashes.json"
    values = json.loads(cached.read_text(encoding="utf-8"))
    expected = values[CONCEPT][2]
    values[CONCEPT][2] = "incomplete"
    cached.write_text(json.dumps(values), encoding="utf-8")
    keep(studio)
    repaired = json.loads(cached.read_text(encoding="utf-8"))
    assert repaired[CONCEPT][2] == expected


def test_linked_version_store_is_rejected_before_pruning(studio):
    winapi = pytest.importorskip("_winapi", reason="This test uses a Windows directory junction")
    workspace = open_project(studio, {CONCEPT: b"image"}, "Character")
    keep(studio)
    store = workspace / MANIFESTS / "files"
    preserved = studio.sandbox / "detached-version-files"
    store.rename(preserved)
    expected = {item.name: item.read_bytes() for item in preserved.iterdir()}
    assert expected
    history = list_versions(studio)
    winapi.CreateJunction(str(preserved), str(store))
    try:
        (workspace / CONCEPT).write_bytes(b"changed image")
        rejected = api(studio, "POST", VERSIONS + "/keep", {}, status=400)
        assert "linked" in rejected["detail"]
        assert {item.name: item.read_bytes() for item in preserved.iterdir()} == expected
    finally:
        store.rmdir()
        preserved.rename(store)
    assert list_versions(studio) == history


def test_agents_restore_only_with_the_users_ok(studio):
    project(studio, "Kat")
    character_name(studio, "Kat")

    def run(tool, args):
        started = api(studio, "POST", LITE + "/jobs", {"tool": tool, "args": args})
        return api(studio, "GET", LITE + f"/jobs/{started['job_id']}?wait=20")

    kept = run("keep_version", {"label": "Before the new hair"})
    assert kept["status"] == "succeeded" and kept["result"]["kept"], kept
    listing = run("list_versions", {})
    assert listing["status"] == "succeeded", listing
    vid = listing["result"]["versions"][0]["id"]
    blocked = run("restore_version", {"id": vid})
    assert blocked["status"] == "failed" and blocked["error"]["code"] == "no_window", blocked
    api(studio, "POST", LITE + "/settings/agents", {"without_asking": True})
    restored = run("restore_version", {"id": vid})
    assert restored["status"] == "succeeded" and restored["result"]["restored"]["id"] == vid, restored
    if "fix" not in blocked["error"]:
        raise ExpectedRegression("The no_window response lacks the user-approval recovery hint")
    assert blocked["error"]["fix"]["needs_user_ok"] is True


@pytest.mark.parametrize("pristine", [
    pytest.param(True, id="unchanged-project"),
    pytest.param(False, id="round-trip"),
])
def test_http_keep_restore_copy_and_the_step_trigger(studio, pristine):
    project(studio)
    if pristine:
        code, _, out = studio.json("POST", LITE + "/versions/keep", {})
        if code == 200 and out["kept"]:
            raise ExpectedRegression("Keep made a version before the first user edit")
        assert code == 400, out
        return
    character_name(studio, "Kat")
    ws = open_path(studio)
    version = api(studio, "GET", LITE + "/state")["version"]
    kept = api(studio, "POST", LITE + "/versions/keep", {"label": "Start"})
    assert kept["kept"] and kept["version"]["label"] == "Start", kept
    assert api(studio, "GET", LITE + "/state")["version"] == version
    unchanged = api(studio, "POST", LITE + "/versions/keep", {})
    assert not unchanged["kept"] and not unchanged["renamed"]
    first = unchanged["version"]["id"]
    character_name(studio, "Kat 2")
    rows = api(studio, "GET", LITE + "/versions")
    assert rows["open"] and [row["label"] for row in rows["versions"]] == ["Start"]
    api(studio, "POST", LITE + "/versions/restore", {"id": first})
    assert api(studio, "GET", CONCEPT_API + "/state")["character"]["character_name"] == "Kat"
    rows = api(studio, "GET", LITE + "/versions")
    assert [row["label"] for row in rows["versions"]] == ["Before restore", "Start"]
    ws_name = api(studio, "GET", LITE + "/state")["project"]["path"].rsplit("/", 1)[-1]
    copied = api(studio, "POST", LITE + "/versions/copy", {"id": first})
    assert copied["name"] == f"{ws_name} (Start)", copied
    copy = ws.parent / copied["name"]
    assert (copy / "project.json").is_file() and not (copy / ".versions").exists()
    removed = api(studio, "POST", LITE + "/versions/delete", {"id": first, "project": ws_name})
    assert [row["label"] for row in removed["versions"]] == ["Before restore"]
    api(studio, "POST", LITE + "/versions/restore", {"id": "20000101-000000-000"}, status=404)


def test_a_replacing_step_keeps_a_version_first_only_when_it_replaces_something(studio):
    project(studio, "Kat")
    character_name(studio, "Kat")
    default_pose = open_path(studio) / "variants/default/lowpoly/tpose.png"
    default_pose.parent.mkdir(parents=True, exist_ok=True)
    default_pose.write_bytes(make_png_bytes((4, 4), (255, 255, 255, 255)))
    (default_pose.parent / "hp_mesh.glb").write_bytes(b"mesh")
    cape = api(studio, "POST", LOWPOLY + "/variants/create",
               {"name": "Cape", "outfit_prompt": "blue cape"})["active_variant"]
    api(studio, "DELETE", LOWPOLY + f"/variants/{cape}")
    assert api(studio, "GET", LITE + "/versions")["versions"] == []
    coat = api(studio, "POST", LOWPOLY + "/variants/create",
               {"name": "Coat", "outfit_prompt": "red coat"})["active_variant"]
    pose = open_path(studio) / "variants" / coat / "lowpoly" / "tpose.png"
    pose.parent.mkdir(parents=True, exist_ok=True)
    pose.write_bytes(make_png_bytes((4, 4), (255, 255, 255, 255)))
    api(studio, "DELETE", LOWPOLY + f"/variants/{coat}")
    rows = api(studio, "GET", LITE + "/versions")["versions"]
    if rows == []:
        raise ExpectedRegression("Deleting Coat with its T-pose kept no version")
    assert [row["label"] for row in rows] == ["Before Delete Outfit"]
