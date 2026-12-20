"""Model groups, downloads, the optional painter and language settings at 1366x768."""
import base64
import json
import shutil
from pathlib import Path

from harness import api, ARTIFACTS_DIR, E2ETest, Suite, http

RIGGING = ["mesh-encoder.gguf", "tokenrig.gguf", "skin-vae.gguf"]
SHOTS = Path(ARTIFACTS_DIR) / "model-downloads"


class ModelSettings(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        response = http(Suite.base(), "/api/lite/setup/info")
        assert response.status == 200, response.body
        self.status = response.json()
        self.model_presence(rig=False)
        self.requests_to_download = []
        SHOTS.mkdir(parents=True, exist_ok=True)

    def shot(self, name):
        self.page.screenshot(path=str(SHOTS / f"{name}.png"))

    def model_presence(self, rig=True):
        for model in self.status["models"]:
            for file in model["files"]:
                file["present"] = (model["id"] != "hy3d_paint" or file["optional"]) and (rig or file["rel_path"] not in RIGGING)
                file["damaged"] = False

    def open_models(self, group=None):
        self.page.route("**/api/lite/setup/info", lambda route: route.fulfill(
            status=200, content_type="application/json", body=json.dumps(self.status)))
        running = {"id": "model-test", "status": "running", "fraction": 0.4}

        def download(route):
            body = route.request.post_data_json
            self.requests_to_download.append(body)
            route.fulfill(json={"job": running})
        self.page.route("**/api/lite/models/download", download)
        self.page.route("**/api/lite/jobs/model-test**", lambda route: route.fulfill(json=running))
        self.page.click("#btn-open-models")
        self.wait_overlay("#models-modal-overlay", True)
        self.wait_js("!!uiState.setupStatus && !!document.querySelector('#setup-group-list .setup-grow')", 10)
        if group:
            self.page.click(f"#setup-group-{group}")
            self.wait_js(f"document.getElementById('setup-group-panel').dataset.group === '{group}'", 5)


class ModelDownloads(ModelSettings):
    def test_damaged_lora_is_not_an_installed_style_or_pixel_choice(self):
        broken = "loras/pixel_retro.safetensors"
        own = "loras/own.safetensors"
        for model in self.status["models"]:
            for file in model["files"]:
                if file["rel_path"] == broken:
                    file.update(present=False, damaged=True)
        self.page.route("**/settings/lora-triggers", lambda route: route.fulfill(json={
            "loras": [{"file": broken, "name": "Retro"}], "all_loras": [broken, own], "pixel_lora_file": broken,
        }))
        self.open_models("loras")
        select = self.page.locator(".setup-pixel-lora select")
        select.locator(f'option[value="{own}"]').wait_for(state="attached")
        self.assertEqual(select.input_value(), "")
        self.assertEqual(select.locator(f'option[value="{broken}"]').count(), 0)
        self.assertEqual(self.page.locator(".setup-lora-row").count(), 0)
        self.assertEqual(self.page.locator("#setup-group-loras .setup-lst").inner_text(), "1 installed")
        self.assertFalse(self.page.locator(".setup-lora-empty").is_visible())
        self.shot("installed-loras")

    def test_missing_model_opens_its_settings_group(self):
        self.open_models("tex")
        self.page.click("#btn-close-models")
        self.js("""() => toast('Diffusion model not found: ' +
            uiState.setupStatus.items.find(i => i.group === 'pics').display_path, true)""")
        self.wait_toast("Download Concept & portraits")
        self.page.click(".toast-action")
        self.wait_js("!$('models-modal-overlay').hidden && $('setup-group-panel').dataset.group === 'pics'")
        self.page.click("#btn-close-models")
        self.js("() => toast('Model not found: hy3d_shape Your edits are still pending.', true)")
        self.wait_toast("Download 3D model in Settings › Models.")
        self.page.click(".toast-action")
        self.wait_js("!$('models-modal-overlay').hidden && $('setup-group-panel').dataset.group === 'mesh'")
        self.page.click("#btn-close-models")
        self.js("() => toast('Model not found: hy3d_paint', true)")
        self.wait_toast("Download Texture")
        self.page.click(".toast-action")
        self.wait_js("!$('models-modal-overlay').hidden && $('setup-group-panel').dataset.group === 'tex'")

    def test_no_stray_hunyuan_licence_button_and_about_lists_notices(self):
        self.open_models("mesh")
        self.assertEqual(self.page.get_by_role("button", name="Hunyuan3D licence").count(), 0)
        self.page.click("#setup-group-tex")
        self.wait_js("document.getElementById('setup-group-panel').dataset.group === 'tex'", 5)
        self.assertEqual(self.page.get_by_role("button", name="Hunyuan3D licence").count(), 0)
        sources = self.page.locator("#setup-group-panel .setup-source")
        self.assertTrue(sources.count())
        self.assertTrue(sources.evaluate_all("rows => rows.every(r => r.scrollWidth <= r.clientWidth)"))
        self.page.click("#settings-tab-about")
        self.page.locator("#settings-pane-about:visible").wait_for()
        self.page.locator("#about-notices a", has_text="Tencent-Hunyuan3D-2.0-Community-License.txt").first.wait_for()
        self.assertIn("CircleStone Labs Non-Commercial License", self.page.locator(".about-summary").inner_text())
        self.assertIn("SnapRef v3", self.page.locator("#about-notices").inner_text())
        self.shot("about-licences")

    def test_general_saves_gpu_memory_mode(self):
        engine = Suite.engine
        self.context.close()
        previous = engine.extra_env

        def restore_engine():
            engine.extra_env = previous
            engine.restart()

        self.addCleanup(restore_engine)
        engine.extra_env = {**previous, "POLYSPRITE_GPU_MEMORY_TIER": ""}
        engine.restart()
        self.reload_app()
        self.page.click("#btn-open-models")
        self.page.click("#settings-tab-general")
        self.page.locator("#gpu-tier-seg .active").wait_for()
        button = self.page.locator("#gpu-tier-seg button:not(.active)").first
        tier = button.get_attribute("data-tier")
        with self.page.expect_response("**/api/lite/settings") as saved:
            button.click()
        self.assertEqual(saved.value.status, 200)
        self.page.locator(f'#gpu-tier-seg .active[data-tier="{tier}"]').wait_for()
        self.assertEqual(self.page.locator(".toast").count(), 0)
        self.shot("general-memory")

        # A new projects folder shows in its Settings row at once, and the old one comes back the same way.
        row = self.page.locator("#settings-projects-path")
        original = row.inner_text()
        other = str(Path(Suite.sandbox) / "other-projects")
        for folder in (other, original):
            self.page.route("**/api/lite/projects/folder/pick",
                            lambda route, _request, folder=folder: route.fulfill(json={"path": folder}))
            self.page.click("#btn-settings-browse-projects")
            self.wait_until(lambda: Path(row.inner_text()) == Path(folder), 10, "the Projects row")
            self.page.unroute("**/api/lite/projects/folder/pick")

    def test_top_download_takes_what_the_app_needs(self):
        loras = ["loras/pixel_painterly.safetensors", "loras/pixel_retro.safetensors"]
        adapters = next(m for m in self.status["models"] if m["id"] == "anima_adapters")
        for file in adapters["files"]:
            if file["rel_path"] in loras:
                file["present"] = False
        self.open_models("pics")
        for path in loras:
            button = self.page.locator(f"[data-optional-download='plugin:anima::anima_adapters::{path}']")
            self.assertTrue(button.is_enabled())
        names = self.page.locator("#setup-group-list .setup-gname").all_inner_texts()
        builtin = ["Language model"] if self.status["has_builtin"] else []
        self.assertEqual(names, ["Concept & portraits", "3D model", "Texture", "Rig & animate", *builtin, "Style LoRAs"])
        dot = self.page.locator("#settings-models-dot")
        self.assertTrue(dot.is_visible())
        bulk = self.page.locator("#btn-setup-download")
        self.assertTrue(bulk.is_visible())
        served = [f for m in self.status["models"] for f in m["files"] if f["rel_path"] in RIGGING]
        shown = self.js("() => setupTopDownloads(uiState.setupStatus)")
        self.assertEqual(bulk.inner_text().strip(), "Download 1.2 GB", f"served: {served}; shown: {shown}")
        self.assertIn("to download", self.page.locator("#setup-group-rig .setup-lst").inner_text())
        self.shot("missing")
        bulk.click()
        self.wait_js("uiState.setupStatus.download.active", 10)
        self.assertEqual(self.requests_to_download, [{"owner": "plugin:skintokens", "id": "skintokens", "only_files": RIGGING}])
        self.assertTrue(self.page.locator("#btn-setup-cancel").is_visible())
        self.assertIn("busy", dot.get_attribute("class") or "")
        self.shot("downloading")

    def test_a_group_downloads_its_own_files(self):
        self.open_models("rig")
        files = self.page.locator("#setup-group-panel .setup-fnm").all_inner_texts()
        self.assertEqual(files, ["Rigging Mesh encoder", "Rigging Skeleton", "Rigging Skin weights"])
        sources = self.page.locator("#setup-group-panel .setup-source").all_inner_texts()
        self.assertEqual(len(sources), 3)
        self.assertTrue(all(s.startswith("Downloads from ") for s in sources), sources)
        self.page.click("[data-group-download='rig']")
        self.wait_js("uiState.setupStatus.download.active", 10)
        self.assertEqual(self.requests_to_download, [{"owner": "plugin:skintokens", "id": "skintokens", "only_files": RIGGING}])

    def test_hunyuan_paint_is_an_optional_texture_download(self):
        self.model_presence()
        self.open_models("tex")
        self.assertTrue(self.page.locator("#settings-models-dot").is_hidden())
        self.assertTrue(self.page.locator("#btn-setup-download").is_hidden())
        opt = self.page.locator("#setup-optional .setup-fnm").all_inner_texts()
        self.assertEqual(opt[0], "Hunyuan3D-2 Paint Turbo")
        opt_sources = self.page.locator("#setup-optional .setup-frw").first.locator(".setup-source").all_inner_texts()
        self.assertGreater(len(opt_sources), 0)
        self.assertTrue(all(s.startswith("Downloads from ") for s in opt_sources), opt_sources)
        self.shot("texture-optional")
        self.page.click("[data-optional-download='plugin:hunyuan3d::hy3d_paint']")
        self.wait_js("uiState.setupStatus.download.active", 10)
        painter = next(model for model in self.status["models"] if model["id"] == "hy3d_paint")
        files = [file["rel_path"] for file in painter["files"] if not file["present"]]
        self.assertEqual(self.requests_to_download, [{"owner": "plugin:hunyuan3d", "id": "hy3d_paint", "only_files": files}])

    def test_ready_models_do_not_offer_downloads(self):
        self.model_presence()
        self.open_models("rig")
        self.assertTrue(self.page.locator("#btn-setup-download").is_hidden())
        self.assertEqual(self.page.locator("#setup-group-panel [data-group-download]").count(), 0)
        self.assertEqual(self.page.locator("#setup-group-panel .setup-source").count(), 0)
        self.assertEqual(self.page.locator("#setup-group-rig .setup-lst").inner_text().strip()[:5], "Ready")
        self.page.click("#btn-close-models")
        self.wait_overlay("#models-modal-overlay", False)
        for model in self.status["models"]:
            if model["id"] == "hy3d_paint":
                for file in model["files"]:
                    file["present"] = True
        self.open_models("tex")
        self.assertEqual(self.page.locator("#setup-group-panel .setup-source").count(), 0)


class LanguageDrawer(ModelSettings):
    def prepare(self):
        source = Path(__file__).resolve().parents[1] / "fixtures/language"
        shutil.copytree(source, Suite.path("data", "plugins", "language"), dirs_exist_ok=True)
        api("/plugins/reload", {})
        api("/plugins/enable", {"name": "language"})
        self.addCleanup(api, "/plugins/disable", {"name": "language"})
        super().prepare()

    def test_language_model_group(self):
        self.model_presence()
        builtin = self.status["has_builtin"]
        self.open_models("llm" if builtin else None)
        self.assertEqual(self.page.locator("#setup-group-llm").count(), int(builtin))
        if builtin:
            self.assertEqual(self.page.locator("#setup-group-llm .setup-gsub").inner_text(), "Writer")
        self.shot("language-model")
        # Language model default & endpoint live in Settings > Agents
        self.page.click("#settings-tab-agents")
        self.wait_js("!document.getElementById('settings-pane-agents').hidden && !!document.getElementById('setup-llm-default')", 10)
        opts = self.js("[...document.getElementById('setup-llm-default').options].map(o => o.textContent)")
        self.assertIn("Off", opts)
        self.assertFalse(any(o.startswith("Default") for o in opts), opts)
        self.page.locator("#settings-agents-llm-panel").get_by_role("button", name="Edit", exact=True).click()
        self.wait_js("!!document.getElementById('setup-ep-url')", 5)
        self.shot("language-model-endpoint")
        self.page.click("#btn-close-models")
        self.wait_overlay("#models-modal-overlay", False)

    def test_drawer_screenshot_and_lifecycle(self):
        toggle = self.page.locator("#btn-drawer-language-language")
        toggle.click()
        frame = self.page.frame_locator('iframe[data-page="language.language"]')
        def drag(x1, y1, x2, y2):
            self.page.mouse.move(x1, y1)
            self.page.mouse.down()
            self.page.mouse.move(x2, y2, steps=8)
            self.page.mouse.up()

        original = self.page.screenshot()
        # Exercise the production overlay with a 1:1 PNG of the live browser
        # workshop. The native WebView2 command is checked separately.
        self.page.evaluate("""png => {
            window.__TAURI__ = {core: {invoke(command) {
                if (command !== "capture_app_window") throw new Error(command);
                return Promise.resolve(png);
            }}};
        }""", base64.b64encode(original).decode())

        dialog = self.page.locator(".screenshot-editor")
        toolbar = dialog.locator(".screenshot-toolbar")
        frame.get_by_text("Capture").click()
        dialog.wait_for()
        self.assertEqual(dialog.locator(".screenshot-surface").bounding_box(),
                         {"x": 0, "y": 0, "width": 1366, "height": 768})
        self.assertTrue(toolbar.is_hidden())
        self.page.keyboard.press("Escape")
        dialog.wait_for(state="detached")

        frame.get_by_text("Capture").click()
        dialog.wait_for()
        dialog.locator(".screenshot-surface").wait_for()
        drag(830, 575, 350, 190)
        self.assertEqual(toolbar.get_by_role("button", name="Marker").get_attribute("aria-pressed"), "true")
        self.assertEqual(toolbar.get_by_role("button", name="Red").get_attribute("aria-pressed"), "true")
        toolbar.get_by_role("button", name="Rectangle").click()
        drag(415, 250, 510, 325)
        toolbar.get_by_role("button", name="Arrow").click()
        toolbar.get_by_role("button", name="Yellow").click()
        drag(640, 400, 565, 315)
        toolbar.get_by_role("button", name="Marker").click()
        toolbar.get_by_role("button", name="Green").click()
        drag(465, 535, 560, 535)
        self.assertEqual(toolbar.get_by_role("button", name="Rectangle").get_attribute("aria-pressed"), "false")
        self.assertEqual(toolbar.get_by_role("button", name="Green").get_attribute("aria-pressed"), "true")
        toolbar.get_by_role("button", name="Undo").click()
        self.page.keyboard.press("Control+y")
        self.page.keyboard.press("Enter")
        dialog.wait_for(state="detached")
        frame.get_by_text("Saved").wait_for()
        self.goto_3d(wait_mesh=False)
        frame.get_by_text("Saved").wait_for()
        api("/plugins/disable", {"name": "language"})
        self.js("() => window.psRefreshManifest()")
        toggle.wait_for(state="detached")
        self.assertFalse(self.js("document.body.classList.contains('app-drawer-open')"))
