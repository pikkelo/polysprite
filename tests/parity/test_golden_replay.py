"""Record and replay the golden workflow on a synthetic CPU worker every run.

Existing worker recordings are replayed too. POLYSPRITE_WORKER_RECORDINGS overrides their directory.
The synthetic run uses manifest-sized sparse weights and generated pixels and tensors.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "e2e"))

import gpu_golden_path as golden  # noqa: E402
import stand_in_worker as siw  # noqa: E402


def run_golden(engine, sandbox, kind, quick):
    archive = golden.run_kind(engine.base, sandbox, kind, quick)
    errors = golden.engine_log_errors(sandbox)
    if errors:
        raise AssertionError("the engine logged errors:\n  " + "\n  ".join(errors[:10]))
    return archive


def replay(test, exe, folder):
    rec = siw.Recording(folder)
    meta = rec.meta
    files = [p for p, is_dir in rec.model_files() if not is_dir]
    dirs = [p for p, is_dir in rec.model_files() if is_dir]
    with tempfile.TemporaryDirectory(prefix="ps_golden_replay_") as sandbox:
        worker = siw.StandInWorker(recording=rec)
        engine = None
        try:
            engine = golden.cpu_engine(sandbox, exe, worker, files=files, dirs=dirs,
                                       tier=meta.get("vram_tier", "16"))
            engine.start()
            run_golden(engine, sandbox, meta["kind"], bool(meta.get("quick")))
            for note in rec.notes:
                print(f"    replay note: {note}")
            test.assertEqual(rec.missing, [], "the engine made an unrecorded worker call")
            test.assertEqual(rec.left(), {}, "replay left worker replies unused")
            test.assertEqual(worker.unknown, [])
        finally:
            if engine is not None:
                engine.stop()
            worker.close()


class GoldenReplayTests(unittest.TestCase):
    rust_exe = None

    def test_record_then_replay_a_character(self):
        exe = self.rust_exe or golden.H.find_rust_exe()
        with tempfile.TemporaryDirectory(prefix="ps_golden_record_") as tmp:
            root = Path(tmp)
            sandbox, folder = root / "studio", root / "character"
            upstream = siw.StandInWorker()
            proxy = siw.RecordingProxy(upstream.url)
            engine = None
            try:
                engine = golden.cpu_engine(sandbox, exe, upstream, worker_url=proxy.url)
                rec = siw.Recorder(folder, siw.Redactor({
                    "<sandbox>": sandbox, "<models>": sandbox / "models",
                    "<root>": golden.H.ROOT, "<tmp>": tempfile.gettempdir(),
                }))
                proxy.recorder = rec
                golden.ON_TOOL = lambda name: setattr(rec, "tool", name)
                engine.start()
                run_golden(engine, sandbox, "character", quick=True)
            finally:
                golden.ON_TOOL = None
                if engine is not None:
                    engine.stop()
                proxy.close()
                upstream.close()
            rec.save(kind="character", quick=True, max_faces=golden.MAX_FACES, vram_tier="16")
            self.assertEqual(upstream.unknown, [])
            by_tool = {(call["tool"], call["endpoint"]) for call in rec.calls}
            for step in (
                ("concept.generate", "/anima/generate"),
                ("tpose.generate", "/anima/generate"),
                ("mesh.generate", "/hy3d/generate"),
                ("texture.paint", "/anima/mvpaint"),
                ("texture.refine", "/anima/generate"),
                ("rig.auto", "/rig/generate"),
            ):
                self.assertIn(step, by_tool)
            paint, = upstream.requests("/anima/mvpaint")
            self.assertEqual((paint["res"], paint["steps"], paint["scheduler"]), (512, 4, "flow"))
            shape, = upstream.requests("/hy3d/generate")
            shape_models = Path(shape["model_dir"])
            self.assertTrue(shape_models.samefile(sandbox / "models/hy3d_shape"))
            self.assertEqual({p.name for p in shape_models.iterdir()}, {
                "dinov2_giant_1022_q8_0.gguf", "dit_turbo_q8_0.gguf", "shape_vae_q8_0.gguf",
            })
            print(f"    recorded {len(rec.calls)} worker calls, {rec.size_bytes() / 1e6:.2f} MB")
            replay(self, exe, folder)

        external = os.environ.get("POLYSPRITE_WORKER_RECORDINGS")
        kinds = siw.recording_dirs(external or golden.RECORDINGS)
        if external:
            self.assertTrue(kinds, "POLYSPRITE_WORKER_RECORDINGS has no recordings")
        for kind, folder in kinds.items():
            with self.subTest(kind=kind):
                replay(self, exe, folder)


class GoldenVramTests(unittest.TestCase):
    def test_auto_chooses_only_a_tier_that_fits(self):
        for free, tier in ((8, "8"), (15, "12"), (20, "16"), (20.5, "24")):
            with self.subTest(free=free), patch.object(golden, "gpu_memory_mb", return_value=(24576, free * 1024)):
                self.assertEqual(golden.wait_for_vram("auto", 0), tier)

    def test_gate_requires_a_free_vram_reading(self):
        with patch.object(golden, "gpu_memory_mb", return_value=None):
            self.assertIsNone(golden.wait_for_vram("auto", 0))

    def test_gate_will_not_start_below_the_required_free_vram(self):
        with patch.object(golden, "gpu_memory_mb", return_value=(24576, 7 * 1024)):
            self.assertIsNone(golden.wait_for_vram("auto", 0))
        with patch.object(golden, "gpu_memory_mb", return_value=(24576, 12 * 1024)):
            self.assertIsNone(golden.wait_for_vram("16", 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--rust-exe", type=Path)
    parser.add_argument("--synthetic", action="store_true", help=argparse.SUPPRESS)
    args, unittest_args = parser.parse_known_args()
    if args.rust_exe:
        GoldenReplayTests.rust_exe = str(args.rust_exe.resolve(strict=True))
    unittest.main(argv=[sys.argv[0], *unittest_args], verbosity=2)
