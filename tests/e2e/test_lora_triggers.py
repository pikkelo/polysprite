"""E2E test for Style LoRAs triggers & strength scale at 1366x768."""

import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

from harness import ARTIFACTS_DIR, E2ETest, Engine, Suite, free_port, http, known_bug
from rig_stand_in import _all_plugin_models, stage_binary

SHOTS = Path(ARTIFACTS_DIR) / "lora-triggers"


def _write_minimal_safetensors(path: Path, size: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
    prefix = struct.pack("<Q", len(header)) + header + b"\x00" * 16
    if size:
        stage_binary(path, size, prefix)
    else:
        path.write_bytes(prefix)


def _declared_size(rel_path: str) -> int:
    # Settings > Models counts a declared LoRA as installed only at its pinned size.
    _, model = _all_plugin_models()["anima_adapters"]
    return next(f["size_bytes"] for f in model["files"] if f["path"] == rel_path)


class StyleLorasTriggerFlow(E2ETest):
    viewport = {"width": 1366, "height": 768}
    open_page = False

    def prepare(self):
        self.sb_dir = tempfile.mkdtemp(prefix="e2e_lora_triggers_", dir=Suite.sandbox)
        models_root = Path(self.sb_dir) / "models_root"
        loras_dir = models_root / "anima" / "loras"
        _write_minimal_safetensors(loras_dir / "gamecg.safetensors", _declared_size("loras/gamecg.safetensors"))
        _write_minimal_safetensors(loras_dir / "my_style.safetensors")
        (loras_dir / "my_style.txt").write_text("my_style_tag, painted", encoding="utf-8")

        self.engine = Engine(
            os.path.join(self.sb_dir, "engine"),
            free_port(),
            str(models_root),
            rust_exe=Suite.engine.rust_exe,
        )
        self.engine.start()
        r = http(self.engine.base, "/api/lite/projects/create", {"kind": "character"})
        assert r.status == 200, r.body
        SHOTS.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        try:
            super().tearDown()
        finally:
            if getattr(self, "engine", None) is not None:
                self.engine.stop()
            if getattr(self, "sb_dir", None) and os.path.isdir(self.sb_dir):
                shutil.rmtree(self.sb_dir, ignore_errors=True)

    def _shot(self, name):
        self.page.screenshot(path=str(SHOTS / name))

    def test_models_style_loras_configure_reset_and_live_concept_preview(self):
        orig_engine = Suite.engine
        Suite.engine = self.engine
        try:
            self._run_lora_triggers_flow()
        finally:
            Suite.engine = orig_engine

    def _run_lora_triggers_flow(self):
        self.open_app()

        # Open Models & Storage and select the Style LoRAs group at the bottom of the left list.
        self.page.click("#btn-open-models")
        self.wait_overlay("#models-modal-overlay", True)
        self.wait_js("Boolean(uiState.setupStatus) && !!document.getElementById('setup-group-loras')", 10)
        self.page.click("#setup-group-loras")
        self.wait_js("document.getElementById('setup-group-panel').dataset.group === 'loras'", 5)
        self.wait_js("document.querySelectorAll('#setup-lora-list .setup-lora-row').length === 2", 10)

        # Game CG is listed first with built-in defaults; My Style reads explicit .txt sidecar.
        rows = self.page.locator("#setup-lora-list .setup-lora-row")
        self.assertEqual(rows.nth(0).get_attribute("data-lora-file"), "loras/gamecg.safetensors")
        self.assertEqual(rows.nth(0).locator(".setup-lora-badge").inner_text().strip(), "Built in")
        self.assertEqual(rows.nth(0).locator(".setup-lora-trig").input_value(), "gamecg_style, game cg")
        self.assertEqual(rows.nth(0).locator(".setup-lora-str").input_value(), "1.00")
        self.assertTrue(rows.nth(0).locator(".setup-lora-reset").is_disabled())

        my_row = rows.nth(1)
        self.assertEqual(my_row.get_attribute("data-lora-file"), "loras/my_style.safetensors")
        self.assertEqual(my_row.locator(".setup-lora-badge").inner_text().strip(), "Sidecar")
        self.assertEqual(my_row.locator(".setup-lora-trig").input_value(), "my_style_tag, painted")

        # Verify no horizontal overflow at 1366x768.
        overflow = self.js("""() => {
          const p = document.getElementById('setup-group-panel');
          return p ? (p.scrollWidth > p.clientWidth + 1) : true;
        }""")
        self.assertFalse(overflow, "Style LoRAs panel overflowed horizontally")
        self._shot("models-style-loras.png")

        # Edit My Style trigger words and multiplicative strength scale.
        trig_inp = my_row.locator(".setup-lora-trig")
        trig_inp.fill("my_style_tag, cel_glow")
        with self.page.expect_response(
            lambda res: res.url.endswith("/api/plugins/anima/settings/lora-triggers") and res.request.method == "POST"
        ) as trig_resp:
            trig_inp.dispatch_event("change")
        self.assertEqual(trig_resp.value.status, 200)
        self.wait_js(
            "document.querySelector('[data-lora-file=\"loras/my_style.safetensors\"] .setup-lora-badge')?.textContent === 'Custom'",
            10,
        )
        str_inp = my_row.locator(".setup-lora-str")
        str_inp.fill("0.85")
        with self.page.expect_response(
            lambda res: res.url.endswith("/api/plugins/anima/settings/lora-triggers") and res.request.method == "POST"
        ) as str_resp:
            str_inp.dispatch_event("change")
        self.assertEqual(str_resp.value.status, 200)
        self.assertFalse(my_row.locator(".setup-lora-reset").is_disabled())

        # Verify persistence through GET /api/plugins/anima/settings/lora-triggers.
        persisted = {item["file"]: item for item in http(self.engine.base, "/api/plugins/anima/settings/lora-triggers").json()["loras"]}
        self.assertEqual(persisted["loras/my_style.safetensors"]["triggers"], "my_style_tag, cel_glow")
        self.assertAlmostEqual(persisted["loras/my_style.safetensors"]["strength"], 0.85, places=2)

        # Open Folder button hits POST /api/open-folder with which="loras".
        with self.page.expect_response(lambda res: res.url.endswith("/api/open-folder")) as resp_info:
            self.page.click("#btn-setup-loras-folder")
        self.assertEqual(resp_info.value.status, 200)
        self.assertEqual(resp_info.value.request.post_data_json.get("which"), "loras")

        # Close modal: Concept sidebar remains clean (no inline trigger fields) and Final prompt updates live.
        self.page.click("#btn-close-models")
        self.wait_overlay("#models-modal-overlay", False)
        concept = self.gallery_frame("concept")
        self.assertEqual(concept.locator("#concept-lora-triggers, .concept-lora-trig").count(), 0)

        concept.select_option("#anima-lora", "loras/gamecg.safetensors")
        concept.locator("#concept-advanced").evaluate("el => el.open = true")
        self.wait_gallery(
            "(document.querySelector('#concept-final-prompt .final-prompt-body')?.textContent || '').includes('gamecg_style')",
            10,
        )
        concept.locator("#concept-final-prompt").scroll_into_view_if_needed()
        self._shot("concept-final-prompt.png")

        concept.select_option("#anima-lora", "loras/my_style.safetensors")
        self.wait_gallery(
            "(document.querySelector('#concept-final-prompt .final-prompt-body')?.textContent || '').includes('cel_glow')",
            10,
        )

        # A saved second style whose file is gone is named in the select and kept; picking another drops it.
        gone = "loras/gone_style.safetensors"
        concept.locator("#anima-lora").evaluate("(el, f) => showSavedStyleLora(f)", gone)
        self.assertEqual(concept.locator("#anima-lora").input_value(), gone)
        self.assertEqual(
            concept.locator("#anima-lora option:checked").inner_text().strip(), "Gone Style (missing)"
        )
        concept.select_option("#anima-lora", "loras/my_style.safetensors")
        self.assertEqual(concept.locator("#anima-lora option[data-missing]").count(), 0)

        # Reopen Models -> Style LoRAs and Reset My Style back to its sidecar default.
        self.page.click("#btn-open-models")
        self.wait_overlay("#models-modal-overlay", True)
        self.wait_js("document.querySelector('[data-lora-file=\"loras/my_style.safetensors\"]') !== null", 10)
        my_row.locator(".setup-lora-reset").click()
        self.wait_js(
            "document.querySelector('[data-lora-file=\"loras/my_style.safetensors\"] .setup-lora-badge')?.textContent === 'Sidecar'",
            10,
        )
        self.assertEqual(my_row.locator(".setup-lora-trig").input_value(), "my_style_tag, painted")
        self.assertEqual(my_row.locator(".setup-lora-str").input_value(), "1.00")
        self.assertTrue(my_row.locator(".setup-lora-reset").is_disabled())
