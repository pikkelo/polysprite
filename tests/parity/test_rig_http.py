"""CPU HTTP contracts for rigging, animation clips, skin weights and wiggle."""

from __future__ import annotations

import base64
import json
import sys
import unittest
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from test_backend_contracts import StudioServer  # noqa: E402

from rig_fixture import glb_chunks  # noqa: E402
from rig_stand_in import stage_models  # noqa: E402

L = "/api/plugins/lowpoly"


def apply_preview(server, result):
    code, _, applied = server.json("POST", f"{L}/mesh/rig/accept", {"candidate_id": result["candidate_id"]})
    assert code == 200, applied
    return applied
BVH = b"""HIERARCHY
ROOT Hips
{
  OFFSET 0.0 90.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.0 15.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Head
    {
      OFFSET 0.0 30.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site { OFFSET 0.0 10.0 0.0 }
    }
  }
  JOINT LeftUpLeg
  {
    OFFSET 10.0 -5.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftFoot
    {
      OFFSET 0.0 -85.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site { OFFSET 0.0 0.0 10.0 }
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.033333
0 90 0 0 0 0 0 10 0 0 0 0 0 -15 0 0 0 0
0 95 0 0 0 0 0 20 0 0 5 0 0 -30 0 0 0 0
"""  # anim3d.rs's test clip


def stage(srv, name, fixture, kind="character", paint_palette=None, **data_extra):
    """Persist the same mesh fixture at each kernel pipeline stage before opening the project."""
    glb = fixture.read_bytes()
    project = srv.projects_dir / name
    variant = project / "variants" / "default" / "lowpoly"
    variant.mkdir(parents=True, exist_ok=True)
    for filename in ("hp_mesh.glb", "base_mesh.glb", "textured_mesh.glb"):
        (variant / filename).write_bytes(glb)
    meta = {"id": "default", "name": "Default Outfit"}
    if paint_palette is not None:
        meta["paint_palette"] = paint_palette
    data = {"variants": {"default": meta}, "character": {"character_name": "Kat"}, **data_extra}
    write_project(project, kind, data)
    srv.open_project(name)


def write_project(project, kind, data):
    envelope = {"schema": 1, "title": project.name, "kind": kind, "untitled": False,
                "created": "2026-01-01T00:00:00Z", "updated": "2026-01-01T00:00:00Z",
                "active_variant": "default", "data": data, "ext": {}}
    (project / "project.json").write_text(json.dumps(envelope), encoding="utf-8")


def import_fixture(srv, name):
    raw = (srv.fixtures_dir / name).read_bytes()
    code, _, result = srv.json("POST", f"{L}/mesh/import", {
        "filename": name, "data": base64.b64encode(raw).decode(), "decimate": False, "keep_size": True,
    })
    assert code == 200, result


def outfit_files(srv: StudioServer) -> dict[str, bytes]:
    """The active project's default-outfit files by name (meshes, rig files, clips, parts.json, icons)."""
    d = srv.projects_dir / srv.project()["path"] / "variants" / "default" / "lowpoly"
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def exported_clips(srv, **options):
    """What the export card writes: the model's animation names, and the text files by name."""
    code, _, saved = srv.json("POST", f"{L}/export/save", options, timeout=90.0)
    assert code == 200, saved
    with zipfile.ZipFile(saved["path"]) as files:
        doc, _ = glb_chunks(files.read(next(name for name in files.namelist() if name.endswith(".glb"))))
        texts = {name: files.read(name).decode() for name in files.namelist() if name.endswith(".txt")}
    assert doc.get("skins") or options["rig"] == "nodes", "the rig is exported with or without clips"
    return sorted(clip["name"] for clip in doc.get("animations", [])), texts


def vertex_positions(doc, binary):
    def primitives(node_id):
        node = doc["nodes"][node_id]
        if "mesh" in node:
            yield from doc["meshes"][node["mesh"]]["primitives"]
        for child in node.get("children", []):
            yield from primitives(child)

    arrays = []
    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        for primitive in primitives(root):
            position = doc["accessors"][primitive["attributes"]["POSITION"]]
            view = doc["bufferViews"][position["bufferView"]]
            arrays.append(np.ndarray((position["count"], 3), dtype="<f4", buffer=binary,
                                     offset=view.get("byteOffset", 0) + position.get("byteOffset", 0),
                                     strides=(view.get("byteStride", 12), 4)))
    return np.concatenate(arrays)


class RigHttpTest(unittest.TestCase):
    srv: StudioServer

    @classmethod
    def setUpClass(cls):
        cls.srv = StudioServer(rigging=True, prepare=lambda srv: stage_models(srv.models_dir, srv.data_dir))
        cls.srv.reset_workspace()
        code, _, body = cls.srv.json("DELETE", f"{L}/anims/nope")
        if not (code == 404 and isinstance(body, dict) and body.get("code") == "not_found"):
            cls.srv.close()
            raise AssertionError(f"the rig area isn't served by the app layer in this exe ({code} {body})")

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def setUp(self):
        self.srv.reset_workspace("character")

    def call(self, method, path, body=None, want=200, timeout=90.0):
        code, _, data = self.srv.json(method, L + path, body, timeout=timeout)
        self.assertEqual(code, want, f"{method} {path}: {data}")
        if method == "POST" and path == "/mesh/rig" and code == 200:
            self.assertTrue(data["preview"])
            data = apply_preview(self.srv, data)
        return data

    def outfit(self) -> dict:
        st = self.srv.project()
        return st["data"]["variants"][st["active_variant"]]

    def upload_mesh(self):
        import_fixture(self.srv, "humanoid.glb")

    def outfit_file(self, name: str) -> Path:
        path = self.srv.projects_dir / self.srv.project()["path"] / "variants" / "default" / "lowpoly" / name
        self.assertTrue(path.exists(), f"no {name} in the workspace")
        return path

    def test_clips_before_and_after_the_rig(self):
        # No mesh yet: the choice is kept for the first rig
        body = self.call("POST", "/anims/update", {"variant": "default", "selected_clips": ["Walk_Cycle"],
                                                   "include_test_anims": True})
        self.assertIsNone(body["mesh_url"])
        self.assertIsNotNone(self.srv.project())
        err = self.call("POST", "/anims/update", {"selected_clips": ["Moonwalk"]}, want=400)
        self.assertIn("Moonwalk", err["detail"])

        self.upload_mesh()
        self.call("GET", "/mesh/joints?variant=default", want=400)
        self.call("POST", "/mesh/rig", {})
        joints = self.call("GET", "/mesh/joints?variant=default")
        self.assertEqual(len(joints["bones"]), 22, joints)
        self.call("GET", "/mesh/joints?preset=quadruped", want=400)

        body = self.call("POST", "/anims/update", {"variant": "default", "selected_clips": ["Idle_Breathe", "Jump_Arc"],
                                                   "include_test_anims": True})
        self.assertTrue(body["mesh_url"].startswith(f"{L}/asset/variant/rigged_mesh.glb?variant=default"), body["mesh_url"])
        self.assertEqual(sorted(body["rig_info"]["animations"]), ["Idle_Breathe", "Jump_Arc"])

        # Import a clip, then delete it: the rig is re-baked without it
        code, _, up = self.srv.multipart(f"{L}/anims/upload", "file", "Hop Test.bvh", BVH,
                                         extra_fields={"variant": "default"}, timeout=90.0)
        self.assertEqual(code, 200, up)
        imported = self.outfit_file("anims") / "hop_test.npz"
        self.assertTrue(imported.is_file())
        body = self.call("DELETE", "/anims/hop_test?variant=default")
        self.assertIsNotNone(body["mesh_url"])
        self.assertFalse(imported.exists())
        self.call("DELETE", "/anims/hop_test?variant=default", want=404)
        self.assertEqual(sorted(self.outfit()["rig_info"]["animations"]), ["Idle_Breathe", "Jump_Arc"])

    def test_weights_as_the_ui_and_agents_use_them(self):
        self.upload_mesh()
        self.call("GET", "/mesh/weights", want=400)  # not rigged yet
        self.call("POST", "/mesh/rig", {"preset": "mixamo_22", "include_test_anims": False})
        info = self.call("GET", "/mesh/weights")
        self.assertEqual(len(info["bones"]), 22)
        self.assertGreater(info["vertex_count"], 50)
        self.assertIsNone(info["weight_fixes"])
        self.assertIn("UpperArm.L", [b["label"] for b in info["bones"]])

        ed = self.call("POST", "/mesh/weights/edit", {"op": "smooth", "bone": "LeftArm", "iterations": 6,
                                                      "strength": 0.7})
        self.assertGreater(ed["changed_vertices"], 0)
        self.assertEqual(ed["weight_fixes"]["status"], "ok")
        self.call("POST", "/mesh/weights/edit", {"op": "smooth", "bone": "NonExistentBone99"}, want=400)
        self.call("POST", "/mesh/weights/edit", {"op": "smooth", "center": [0, 1, 0]}, want=400)

        # Read the written fixture independently and check that the saved rows address this mesh.
        doc, binary = glb_chunks(self.outfit_file("rigged_mesh.glb").read_bytes())
        positions = vertex_positions(doc, binary)
        vertices = len(positions)
        self.assertEqual(vertices, info["vertex_count"])
        with np.load(self.outfit_file("weight_fixes.npz"), allow_pickle=False) as fixes:
            count = len(fixes["vidx"])
            self.assertEqual(count, ed["weight_fixes"]["count"])
            self.assertTrue(((fixes["vidx"] >= 0) & (fixes["vidx"] < vertices)).all())
            self.assertEqual(int(fixes["vcount"].item()), vertices)
            bones = {doc["nodes"][joint]["name"] for joint in doc["skins"][0]["joints"]}
            self.assertLessEqual(set(fixes["bones"].ravel()), bones)
            displaced = np.linalg.norm(positions[fixes["vidx"]] - fixes["pos"].reshape(-1, 3), axis=1)
            self.assertLessEqual(np.sort(displaced)[count // 2], 0.02 * np.ptp(positions[:, 1]))
        info = self.call("GET", "/mesh/weights")
        self.assertEqual(info["weight_fixes"]["count"], count)
        self.assertEqual(info["weight_fixes"]["status"], "ok")

        # Save Edits from the viewer: one row, bone names as the viewer sanitises them
        bones = [b["name"].replace(":", "") for b in info["bones"]]
        rows = {"variant": "default", "vertex_count": info["vertex_count"], "bones": bones,
                "vidx_b64": base64.b64encode(np.array([0], "<i4").tobytes()).decode(),
                "joints_b64": base64.b64encode(np.zeros(4, "<u2").tobytes()).decode(),
                "weights_b64": base64.b64encode(np.array([1, 0, 0, 0], "<f4").tobytes()).decode()}
        sv = self.call("POST", "/mesh/weights/save", rows)
        self.assertEqual(sv["weight_fixes"]["status"], "ok")
        self.call("POST", "/mesh/weights/save", {**rows, "vertex_count": 3}, want=409)

        re_ = self.call("POST", "/mesh/weights/reapply", {})
        self.assertEqual(re_["weight_fixes"]["status"], "ok")
        cl = self.call("POST", "/mesh/weights/clear", {})
        self.assertEqual(cl["active_kind"], "rigged")
        self.assertFalse(self.outfit_file("rigged_mesh.glb").with_name("weight_fixes.npz").exists())
        self.assertIsNone(self.call("GET", "/mesh/weights")["weight_fixes"])
        self.call("POST", "/mesh/weights/reapply", {}, want=400)

    def test_wiggle(self):
        self.call("POST", "/mesh/auto-wiggle", {}, want=400)  # no mesh
        self.upload_mesh()
        self.call("POST", "/mesh/auto-wiggle", {"intensity": 5}, want=400)
        self.call("POST", "/mesh/rig", {})
        body = self.call("POST", "/mesh/auto-wiggle", {"variant": "default", "intensity": 1.0})
        self.assertIn("wiggle_active_verts", body["wiggle_info"])
        self.assertTrue(body["mesh_url"].startswith(f"{L}/asset/variant/"))

        code, hdrs, data = self.srv.raw("GET", f"{L}/mesh/wiggle-shader?engine=godot")
        self.assertEqual(code, 200)
        self.assertEqual(hdrs["content-disposition"], 'attachment; filename="polysprite_wiggle.gdshader"')
        self.assertIn(b"shader_type spatial", data)
        code, hdrs, data = self.srv.raw("GET", f"{L}/mesh/wiggle-shader?engine=unity&cutout=1")
        self.assertTrue(data.startswith(b"// Alpha cutout"))
        self.assertEqual(self.srv.raw("GET", f"{L}/mesh/wiggle-shader?engine=unreal")[0], 400)

    def test_unified_clips_and_joint_hierarchy(self):
        self.upload_mesh()
        forbidden = self.call("POST", "/mesh/rig/type", {"preset": "base"}, want=400)
        self.assertEqual(forbidden["detail"], "The Default Outfit cannot use Base Rig on itself.")
        self.call("POST", "/mesh/rig", {"include_test_anims": False})
        rig = self.call("GET", "/rig/unified")
        self.assertEqual(rig["version"], 2)
        self.assertEqual(rig["kind"], "humanoid")
        self.assertEqual(len(rig["joints"]), 22)
        self.assertEqual((rig["joints"][0]["id"], rig["joints"][0]["name"], rig["joints"][0]["parent"]),
                         ("j_0", "Hips", None))
        self.assertEqual(rig["joints"][1]["parent"], "Hips")
        self.assertEqual(len(rig["joints"][1]["pivot"]), 3)

        clip = {"name": "Step", "fps": 30, "stepped_fps": 10, "play": "once",
                "root": [[0, 0, 0], [0.5, 0, 0]], "meta": {"motion": {"take": 2}}}
        saved = self.call("POST", "/clips", {"clip": clip})["clip"]
        cid = saved["id"]
        loaded = self.call("GET", f"/clips/{cid}")
        self.assertEqual(loaded["meta"], clip["meta"])
        self.assertEqual(loaded["stepped_fps"], 10)
        self.assertEqual(loaded["play"], "once")
        self.assertFalse(loaded["loop"])
        edited = self.call("POST", f"/clips/{cid}/settings", {"play": "idle", "clear_stepped_fps": True})["clip"]
        self.assertEqual(edited["play"], "idle")
        self.assertIsNone(edited.get("stepped_fps"))
        self.assertEqual(self.call("POST", f"/clips/{cid}/rename", {"name": "Hop"})["clip"]["name"], "Hop")
        copy = self.call("POST", f"/clips/{cid}/duplicate")["clip"]
        self.assertEqual(copy["name"], "Hop copy")
        updated = self.call("PUT", f"/clips/{copy['id']}", {"clip": {**clip, "name": "Slide"}})["clip"]
        self.assertEqual(updated["name"], "Slide")
        self.assertEqual([c["name"] for c in self.call("DELETE", f"/clips/{cid}")["clips"]], ["Slide"])
        self.call("GET", f"/clips/{cid}", want=404)
        preset = self.call("POST", "/clips/preset", {"preset_id": "Walk_Cycle"})["clip"]
        self.assertEqual(preset["name"], "Walk_Cycle")

    def test_names_and_the_export_tick_belong_to_the_clip(self):
        self.upload_mesh()
        self.call("POST", "/mesh/rig", {"selected_clips": ["Idle_Breathe", "Walk_Cycle", "Run_Cycle"]})
        listed = lambda: {c["id"]: c for c in self.call("GET", "/clips")["clips"]}
        kept = ("name", "play", "stepped_fps", "in_place", "export")
        tracks = {"Head": {"r": [[0, 0, 0, 1], [0, 0.1, 0, 0.995]]}}

        # a record without the key is ticked, like a clip without a record
        (self.outfit_file("rigged_mesh.glb").parent / "anims").mkdir(exist_ok=True)
        (self.outfit_file("anims") / "clips.json").write_text('{"run_cycle": {"play": "once", "in_place": false}}', encoding="utf-8")
        self.assertEqual({c["export"] for c in listed().values()}, {True})
        self.assertEqual(exported_clips(self.srv)[0], ["Idle_Breathe", "Run_Cycle", "Walk_Cycle"])

        # a clip that is only in the model: renamed, set and unticked without a stored copy
        self.assertEqual(self.call("POST", "/clips/walk_cycle/rename", {"name": "Stroll"})["clip"]["name"], "Stroll")
        self.call("POST", "/clips/idle_breathe/settings", {"export": False})
        self.assertEqual({p.name for p in self.outfit_file("anims").iterdir()}, {"clips.json"})
        names, texts = exported_clips(self.srv)
        self.assertEqual(names, ["Run_Cycle", "Stroll"])
        self.assertIn("2 clips (", texts["CONTENTS.txt"])
        self.assertNotIn("Idle_Breathe", texts["CONTENTS.txt"])
        _, _, plain = self.srv.raw("GET", self.outfit_url())
        _, _, download = self.srv.raw("GET", self.outfit_url() + "&export=1")
        clips_in = lambda glb: sorted(c["name"] for c in glb_chunks(glb)[0]["animations"])
        self.assertEqual(clips_in(plain), ["Idle_Breathe", "Run_Cycle", "Walk_Cycle"])
        self.assertEqual(clips_in(download), names)
        self.assertEqual(exported_clips(self.srv, animations=False)[0], [])

        # replacing the motion keeps everything the new clip leaves out
        self.call("POST", "/clips/walk_cycle/settings", {"play": "once", "stepped_fps": 8, "in_place": True, "export": False})
        stored = self.call("POST", "/clips/walk_cycle/duplicate")["clip"]
        self.assertEqual((stored["id"], stored["name"]), ("stroll_copy", "Stroll copy"))
        self.call("POST", "/clips/stroll_copy/rename", {"name": "March"})
        replaced = self.call("PUT", "/clips/stroll_copy", {"clip": {"fps": 30, "joints": tracks}})["clip"]
        self.assertEqual([replaced[key] for key in kept], ["March", "once", 8, True, False])
        self.assertEqual(list(replaced["joints"]), ["Head"])
        self.call("POST", "/clips/stroll_copy/settings", {"export": True})

        # a name in use gets a number, so no clip is lost in the model
        self.assertEqual(self.call("POST", "/clips/run_cycle/rename", {"name": "March"})["clip"]["name"], "March 2")
        added = self.call("POST", "/clips", {"clip": {"name": "Idle_Breathe", "joints": tracks}})["clip"]
        self.assertEqual((added["id"], added["name"]), ("idle_breathe_2", "Idle_Breathe 2"))
        self.assertEqual(exported_clips(self.srv)[0], ["Idle_Breathe 2", "March", "March 2"])

        # the rig can bring a clip whose id or name is already in use: each stays a clip of its own
        self.call("POST", "/clips", {"clip": {"name": "jump arc", "joints": tracks}})
        self.call("POST", "/clips/jump_arc/rename", {"name": "Jump_Arc"})
        self.call("POST", "/anims/update", {"selected_clips": ["Jump_Arc", "Walk_Cycle"], "include_test_anims": True})
        clips = listed()
        self.assertEqual({id: clips[id]["name"] for id in ("jump_arc", "jump_arc_2", "walk_cycle")},
                         {"jump_arc": "Jump_Arc", "jump_arc_2": "Jump_Arc 2", "walk_cycle": "Stroll"})
        self.assertEqual([clips["walk_cycle"][key] for key in kept], ["Stroll", "once", 8, True, False])
        self.assertEqual(exported_clips(self.srv)[0], ["Idle_Breathe 2", "Jump_Arc", "Jump_Arc 2", "March"])

    def test_a_built_in_clip_can_be_deleted_and_added_again(self):
        self.upload_mesh()
        self.call("POST", "/mesh/rig", {"selected_clips": ["Idle_Breathe", "Walk_Cycle"]})
        model = self.outfit_file("rigged_mesh.glb").read_bytes()
        listed = lambda: self.call("GET", "/clips")
        names = lambda: sorted(c["name"] for c in listed()["clips"])
        missing = lambda: {p["id"] for p in listed()["presets"]}
        undo = lambda: self.srv.json("GET", "/api/lite/state")[2]["undo"]
        self.assertEqual([c["label"] for c in listed()["clips"]], ["Idle", "Walk"])
        self.assertNotIn("Walk_Cycle", missing())

        self.call("DELETE", "/clips/walk_cycle")
        self.assertEqual(names(), ["Idle_Breathe"])
        self.assertIn("Walk_Cycle", missing())
        self.call("GET", "/clips/walk_cycle", want=404)
        self.assertEqual(exported_clips(self.srv)[0], ["Idle_Breathe"])
        self.assertEqual(self.outfit_file("rigged_mesh.glb").read_bytes(), model, "the view needn't load the model again")
        self.call("POST", "/mesh/rig", {"selected_clips": ["Idle_Breathe", "Walk_Cycle"]})
        self.assertEqual(names(), ["Idle_Breathe"], "a new rig doesn't bring it back")

        self.assertEqual(self.call("POST", "/clips/preset", {"preset_id": "Walk_Cycle"})["clip"]["name"], "Walk_Cycle")
        self.assertEqual(names(), ["Idle_Breathe", "Walk_Cycle"])
        before = undo()
        self.call("POST", "/clips/preset", {"preset_id": "Walk_Cycle"})
        self.assertEqual(undo(), before, "nothing changed, so there is nothing to undo")

        # choosing the baked clips brings it back too
        self.call("DELETE", "/clips/walk_cycle")
        self.call("POST", "/anims/update", {"selected_clips": ["Walk_Cycle"], "include_test_anims": True})
        self.assertEqual(names(), ["Walk_Cycle"])

        # deleting a saved clip doesn't uncover the model's own clip of that name
        self.call("POST", "/clips/preset", {"preset_id": "Run_Cycle"})
        self.call("POST", "/mesh/rig", {"selected_clips": ["Walk_Cycle", "Run_Cycle"]})
        self.assertEqual(names(), ["Run_Cycle", "Walk_Cycle"])
        self.call("DELETE", "/clips/run_cycle")
        self.assertEqual(names(), ["Walk_Cycle"])

    def outfit_url(self):
        return f"{L}/asset/variant/rigged_mesh.glb?variant=default"

    def test_preview_requires_the_current_candidate_and_applies_joint_edits(self):
        self.upload_mesh()
        code, _, first = self.srv.json("POST", f"{L}/mesh/rig", {"include_test_anims": False})
        self.assertEqual(code, 200, first)
        self.assertTrue(first["preview"])
        self.assertFalse(self.outfit_file("rig_preview.glb").with_name("rigged_mesh.glb").exists())
        code, _, second = self.srv.json("POST", f"{L}/mesh/rig", {"include_test_anims": False})
        self.assertEqual(code, 200, second)
        self.call("POST", "/mesh/rig/accept", {"candidate_id": first["candidate_id"]}, want=409)
        self.call("POST", "/mesh/rig/accept", {"candidate_id": second["candidate_id"]})
        initial = self.call("GET", "/mesh/joints")
        head = initial["bones"].index("mixamorig:Head")
        shifted = [p[:] for p in initial["joint_positions"]]
        shifted[head][2] += 0.03
        self.call("POST", "/mesh/joints", {"joint_positions": shifted})
        edited = self.call("GET", "/mesh/joints")
        self.assertTrue(edited["has_custom_joints"])
        self.assertAlmostEqual(edited["joint_positions"][head][2], shifted[head][2], places=5)
        self.assertEqual(edited["parents"], initial["parents"])
        self.call("POST", "/mesh/joints", {"reset_joints": True})
        reset = self.call("GET", "/mesh/joints")
        self.assertFalse(reset["has_custom_joints"])
        self.assertEqual(reset["joint_positions"], initial["joint_positions"])




if __name__ == "__main__":
    unittest.main(verbosity=2)
