"""UX 3D & Models polish (UX_ISSUES.md):
1. Completed earlier 3D step cards auto-fold on load / outfit switch at 1366x768 while preserving manual toggles.
2. Outfit step pills follow /pipeline steps (including Parts on props) and show .warn on texture_warning.
3. Parts tool naming aligns across rail tooltip, mode toggle and options row; dynamic step numbers.
4. Clean human LoRA labels (Soft Anime 3D, Pixel Art 200px), Scenes › Style default, and e.g. placeholders.
5. Models & Storage dialog keeps header live, unnumbers headings, drops licence tags, dims Apply Folder until edited, and opens folder.
6. Texture Views displays Front/Right/Back/Left/Top/Under labels, depth-fades far-side dots/rings, and enables Add This View from camera angle.
"""

import os
import re
import shutil

from harness import _b64_file, fixture, E2ETest, Suite, api, ws_concept, ws_import, ws_new, ws_open, ws_rig, ws_save


def _ensure_sandbox_loras():
    """In worktrees with an empty sandbox models folder, create temporary stub LoRAs inside the sandbox;
    when running against a populated read-only app models folder, touch nothing."""
    mroot = Suite.engine.models_root
    created = []
    if os.path.normcase(os.path.abspath(mroot)).startswith(os.path.normcase(os.path.abspath(Suite.sandbox))):
        adir = os.path.join(mroot, "models", "anima")
        os.makedirs(adir, exist_ok=True)
        for fname in (
            "loras/pixel_art.safetensors",
            "adapters/front_tpose.safetensors",
            "loras/soft_anime_3d_Anima_V1.safetensors",
            "loras/pixelart_anima_200px.safetensors",
        ):
            fp = os.path.join(adir, fname)
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            if not os.path.exists(fp):
                with open(fp, "wb") as f:
                    f.write(b"stub")
                created.append(fp)
    return created


class AutoFoldAndOutfitPills(E2ETest):
    cpu_rig = True
    def test_auto_fold_completed_cards_and_preserve_manual_toggles(self):
        self.page.set_viewport_size({"width": 1366, "height": 768})
        ws_concept()
        ws_import()
        ws_rig()
        api("/api/plugins/lowpoly/variants/create", {"name": "Armor", "outfit_prompt": "plate armor", "outfit_negative": ""})
        ws_import()  # outfit_2 has a mesh, no texture/rig yet
        api("/variants/select", {"id": "default"})
        ws_save("e2e_fold_char")

        self.reload_app()
        self.goto_3d()
        self.wait_editor("Boolean(uiState.autoFoldKey)", 10, "auto-fold applied")

        state = self.editor_js("""() => {
          const ids = ['card-step-tpose', 'card-step-mesh', 'card-step-texture', 'card-step-rig', 'card-step-export'];
          return ids.map((id) => {
            const el = document.getElementById(id);
            const head = el.querySelector('.stage-head');
            const btn = el.querySelector('.stage-action');
            const hr = head.getBoundingClientRect();
            const br = btn ? btn.getBoundingClientRect() : hr;
            return {
              id,
              collapsed: el.classList.contains('is-collapsed'),
              headBottom: Math.round(hr.bottom),
              btnBottom: Math.round(br.bottom),
            };
          });
        }""")
        by_id = {row["id"]: row for row in state}
        for cid in ("card-step-tpose", "card-step-mesh", "card-step-texture"):
            self.assertTrue(by_id[cid]["collapsed"], f"{cid} should auto-fold when earlier than last done: {by_id}")
        self.assertFalse(by_id["card-step-rig"]["collapsed"], "Last done step (Rig) stays open alongside Export")
        self.assertFalse(by_id["card-step-export"]["collapsed"], "Export stays open once earlier steps are done")
        for row in state:
            if row["collapsed"]:
                self.assertLessEqual(row["headBottom"], 768, f"{row['id']} header pushed below 768px: {row}")
                self.assertLessEqual(row["btnBottom"], 768, f"{row['id']} action button pushed below 768px: {row}")

        # Manual click unfolds 2 3D Mesh and survives routine status / pipeline refreshes
        self.editor.click("#card-step-mesh > .stage-head")
        self.wait_editor("!document.getElementById('card-step-mesh').classList.contains('is-collapsed')", 5)
        self.editor_js("() => { syncPipelineState(); return 0; }")
        self.assertFalse(self.editor_js("document.getElementById('card-step-mesh').classList.contains('is-collapsed')"),
                         "manual header toggle must not be clobbered on status refresh")

        # A card opened at the end of the list comes into view
        head = self.editor.locator("#card-step-export > .stage-head")
        head.click()
        self.wait_editor("document.getElementById('card-step-export').classList.contains('is-collapsed')", 5)
        head.click()
        self.wait_editor("""(() => { const card = document.getElementById('card-step-export');
            return card.getBoundingClientRect().bottom <= card.parentElement.getBoundingClientRect().bottom + 1; })()""", 5, "Export in view")

        # Switching to Armor (mesh done, texture next) folds T-pose and keeps last done (Mesh) + next (Texture) open
        armor_id = next(o["id"] for o in api("/api/plugins/lowpoly/editor/state")["variants"] if o["id"] != "default")
        api("/variants/select", {"id": armor_id})
        self.editor_js("async () => { await applySessionSnapshot(null); }")
        self.wait_editor(f"uiState.activeOutfit === '{armor_id}'", 5)
        self.wait_editor(f"uiState.autoFoldKey?.split('|')[2] === '{armor_id}'", 5, "auto-fold applied to Armor")
        self.assertTrue(self.editor_js("document.getElementById('card-step-tpose').classList.contains('is-collapsed')"))
        self.assertFalse(self.editor_js("document.getElementById('card-step-mesh').classList.contains('is-collapsed')"))
        self.assertFalse(self.editor_js("document.getElementById('card-step-texture').classList.contains('is-collapsed')"))
        self.assertEqual(self.editor.locator("#btn-paint-bake").inner_text().strip(), "Generate")


class PropPillsAndPartsNaming(E2ETest):
    open_page = False

    def test_prop_pills_texture_warning_and_parts_tool_naming(self):
        ws_new("prop")
        ws_import("prop.glb")
        ws_save("e2e_prop_pills")
        odir = Suite.path("projects", "e2e_prop_pills", "variants", "default", "lowpoly")
        for dst in ("uv_mesh.glb", "baked_raw.glb", "textured_mesh.glb"):
            shutil.copy(os.path.join(odir, "base_mesh.glb"), os.path.join(odir, dst))
        ws_open("e2e_prop_pills")

        self.reload_app()
        self.goto_3d()
        self.wait_editor("document.querySelectorAll('#outfit-deck-grid .outfit-dot').length >= 3", 10, "prop step pills")
        self.assertEqual(self.editor.input_value("#ref-aspect"), "1:1")

        self.editor_js("() => $('btn-autofill-refine').click()")
        self.wait_editor("$('refine-prompt').value.includes('no humans')")
        self.assertNotIn("standing", self.editor.input_value("#refine-prompt"))

        # Without warning: ✓ Mesh › ✓ Texture › Parts
        base_labels = self.editor_js("[...document.querySelectorAll('#outfit-deck-grid .outfit-card.active .outfit-dot')].map((el) => el.textContent.trim())")
        self.assertEqual(base_labels, ["✓ Mesh", "✓ Texture", "Parts"])

        # texture_warning (runtime session field on /state): Texture pill turns .warn (Texture)
        pills = self.editor_js("""async () => {
          const st = await editorState();
          st.variants[0].texture_warning = 'Touch-ups could not be re-projected cleanly.';
          await applySessionSnapshot(st);
          return [...document.querySelectorAll('#outfit-deck-grid .outfit-card.active .outfit-dot')].map((el) => ({
            text: el.textContent.trim(),
            cls: el.className,
            title: el.title || '',
          }));
        }""")
        labels = [p["text"] for p in pills]
        self.assertIn("✓ Mesh", labels)
        self.assertIn("Texture", labels)
        self.assertTrue(any("Parts" in t for t in labels), f"Parts pill missing on prop: {pills}")
        tex_pill = next(p for p in pills if "Texture" in p["text"])
        self.assertIn("warn", tex_pill["cls"])
        self.assertIn("Touch-ups", tex_pill["title"])

        # Parts tool naming aligns across rail, segmented button, and options row
        self.focus_editor()
        self.page.keyboard.press("m")
        self.wait_editor("uiState.editTool === 'sculpt_grab'", 5)
        self.assertEqual(self.editor.text_content('.grab-mode-btn[data-grab-mode="part"]').strip(), "Parts")
        self.editor.click('.grab-mode-btn[data-grab-mode="part"]')
        self.wait_editor("uiState.grabMode === 'part'", 5)
        self.assertEqual(self.editor.text_content("#touchup-tool-name").strip(), "Parts")
        self.assertEqual(self.editor_js("document.querySelector('.touchup-tool[data-tool=\"sculpt_grab\"]').title"), "Parts (M)")


class LoraLabelsAndModelsModal(E2ETest):
    def test_lora_labels_scenes_default_and_models_modal_polish(self):
        created = _ensure_sandbox_loras()
        try:
            self.page.set_viewport_size({"width": 1366, "height": 768})
            self.reload_app()
            self.goto_3d(wait_mesh=False)
            self.wait_editor("document.getElementById('ref-lora').options.length >= 3", 10, "LoRA selects populated")
            info = self.editor_js("""() => ({ opts: [...document.getElementById('ref-lora').options]
                .map(o => ({value:o.value, label:o.textContent})) })""")
            by_label = {o["label"]: o["value"] for o in info["opts"]}
            self.assertIn("Soft Anime 3D", by_label, info["opts"])
            self.assertTrue(by_label["Soft Anime 3D"].endswith("soft_anime_3d_Anima_V1.safetensors"))
            self.assertIn("Pixel Art 200px", by_label, info["opts"])
            self.assertTrue(by_label["Pixel Art 200px"].endswith("pixelart_anima_200px.safetensors"))

            # Models & Storage: live header, the groups beside the picked one's files, no licence tags, Open
            self.page.click("#btn-open-models")
            self.wait_overlay("#models-modal-overlay", True)
            self.wait_js("Boolean(uiState.setupStatus) && !!document.querySelector('#setup-group-list .setup-grow')", 10,
                         "setup status loaded")

            modal = self.js("""() => {
              const header = document.querySelector('header').getBoundingClientRect();
              const ov = document.getElementById('models-modal-overlay').getBoundingClientRect();
              const groups = [...document.querySelectorAll('#setup-group-list .setup-gname')].map((el) => el.textContent.trim());
              document.getElementById('setup-group-mesh').click();
              const meshText = document.getElementById('setup-group-panel').textContent;
              return {
                headerBottom: Math.round(header.bottom),
                overlayTop: Math.round(ov.top),
                groups,
                meshText,
                root: document.getElementById('setup-models-root-path').textContent.trim(),
                tiers: document.querySelectorAll('#gpu-tier-seg button[data-tier]').length,
              };
            }""")
            self.assertGreaterEqual(modal["overlayTop"], modal["headerBottom"] - 1,
                                    f"Models overlay should leave header live: {modal}")
            self.assertEqual(modal["groups"], ["Concept & portraits", "3D model", "Texture", "Rig & animate", "Style LoRAs"])
            for forbidden in ("Tencent Community", "Apache-2.0", "OpenRAIL", "Self-Owned", "(Shape)"):
                self.assertNotIn(forbidden, modal["meshText"])
            shape_opts = self.editor_js("[...document.getElementById('mesh-shape-model').options].map(o => o.textContent.trim())")
            for opt in shape_opts:
                self.assertNotIn("(MIT)", opt)
                self.assertNotIn("(Shape)", opt)
            self.assertTrue(modal["root"], modal)
            self.assertEqual(modal["tiers"], 5)

            # Open Folder calls POST /api/open-folder with which="models"
            with self.page.expect_response(re.compile(r"/api/open-folder$")) as resp:
                self.page.click("#btn-setup-open-folder")
            r = resp.value
            self.assertEqual(r.status, 200)
            self.assertTrue(r.json()["ok"])
            self.page.click("#btn-close-models")
            self.wait_overlay("#models-modal-overlay", False)
        finally:
            for fp in created:
                try:
                    os.remove(fp)
                except OSError:
                    pass


class TposeStylesAndPaintSource(E2ETest):
    def test_refresh_keeps_editor_card_drafts(self):
        self.goto_3d(wait_mesh=False)
        self.editor_js("""() => {
            $('ref-negative').value = 'glare';
            $('ref-use-pixel-lora').click();
            $('faces-slider').stepDown();
            $('tex-paint-pixel-lora').checked = !$('tex-paint-pixel-lora').checked;
            $('refine-denoise').stepUp();
            window.beforeRefresh = uiState.lastSnapshot;
        }""")
        draft = "[$('ref-negative').value, $('ref-use-pixel-lora').checked, $('faces-slider').value, readBakeCfg(), readRefineCfg()]"
        expected = self.editor_js(draft)
        self.js("liveSyncChanged()")
        self.wait_editor("uiState.lastSnapshot !== window.beforeRefresh")
        self.assertEqual(self.editor_js(draft), expected)

        with self.page.expect_response(re.compile(r"/api/plugins/lowpoly/seed-lock$")):
            self.editor_js("""() => {
                const outfit = getActiveOutfitObj();
                outfit.has_tpose = true;
                outfit.tpose_seed = 0;
                xsSyncSeed("tpose");
                xsSeedEls("tpose").lock.click();
            }""")
        with self.page.expect_response(re.compile(r"/api/plugins/lowpoly/seed-lock$")):
            self.editor_js("""() => {
                $('paint-seed').value = '0';
                $('paint-seed').dispatchEvent(new Event('change'));
            }""")
        self.reload_app()
        self.goto_3d(wait_mesh=False)
        for card in ("tpose", "paint"):
            row = self.editor.locator(f'[data-xs-seed="{card}"]')
            self.assertEqual(row.locator("input").input_value(), "0")
            self.assertEqual(row.locator("button").get_attribute("aria-pressed"), "true")

    def test_tpose_style_toggles_paint_source_and_ui_nits(self):
        created = _ensure_sandbox_loras()
        try:
            self.page.set_viewport_size({"width": 1366, "height": 768})
            ws_concept()
            ws_import()
            self.reload_app()
            self.goto_3d()
            self.wait_editor("document.getElementById('ref-lora').options.length >= 3", 10, "Extra style options loaded")

            self.page.set_viewport_size({"width": 1366, "height": 768})
            # Card 1 open to inspect T-Pose style controls & UI nits
            self.editor_js("() => setStageCardCollapsed(document.getElementById('card-step-tpose'), false)")
            ui = self.editor_js("""() => {
              const extraOpts = [...document.getElementById('ref-lora').options].map((o) => o.textContent.trim());
              return {
                tposeChecked: document.getElementById('ref-use-tpose-lora').checked,
                pixelChecked: document.getElementById('ref-use-pixel-lora').checked,
                extraVal: document.getElementById('ref-lora').value,
                extraOpts,
                tposeStrengthHidden: !document.getElementById('ref-lora-strength-wrap'),
                extraStrengthHidden: document.getElementById('ref-extra-lora-strength-wrap').hidden,
                activeBadges: document.querySelectorAll('.outfit-active-badge').length,
                card1Text: document.getElementById('card-step-tpose').textContent,
                paintSourceVal: document.querySelector('#paint-source .active')?.value,
                paintSourceOpts: [...document.querySelectorAll('#paint-source button')].map((o) => o.value),
              };
            }""")
            self.assertTrue(ui["tposeChecked"])
            self.assertFalse(ui["pixelChecked"])
            self.assertEqual(ui["extraVal"], "")
            self.assertNotIn("Front T-Pose", ui["extraOpts"])
            self.assertNotIn("Pixel Art", ui["extraOpts"])
            self.assertTrue(ui["tposeStrengthHidden"])
            self.assertTrue(ui["extraStrengthHidden"])
            self.assertEqual(ui["activeBadges"], 0, "ACTIVE badge should be removed from active outfit card")
            self.assertNotIn("The pixel look comes back in the Texture step.", ui["card1Text"])
            self.assertEqual(ui["paintSourceVal"], "concept")
            self.assertEqual(ui["paintSourceOpts"], ["tpose", "concept"])

            # Card 1 Shape picker: all 5 options on one row, clickable, and restored from ref_meta
            shape_ui = self.editor_js("""() => {
              const btns = [...document.querySelectorAll('#card-step-tpose .tpose-shapes button')];
              const cardRect = document.getElementById('card-step-tpose').getBoundingClientRect();
              const tops = btns.map((b) => Math.round(b.getBoundingClientRect().top));
              const rights = btns.map((b) => b.getBoundingClientRect().right);
              return {
                val: document.getElementById('ref-aspect').value,
                labels: btns.map((b) => b.textContent.trim()),
                active: btns.filter((b) => b.classList.contains('active')).map((b) => b.dataset.v),
                oneRow: tops.length === 5 && Math.max(...tops) - Math.min(...tops) <= 2,
                noOverflow: Math.max(...rights) <= cardRect.right + 1,
              };
            }""")
            self.assertEqual(shape_ui["val"], "4:3")
            self.assertEqual(shape_ui["labels"], ["3:2", "4:3", "1:1", "3:4", "2:3"])
            self.assertEqual(shape_ui["active"], ["4:3"])
            self.assertEqual(self.editor.locator("#tpose-size").text_content(), "768 × 576 px")
            self.assertTrue(shape_ui["oneRow"], f"Shape buttons wrapped: {shape_ui}")
            self.assertTrue(shape_ui["noOverflow"], f"Shape buttons overflowed Card 1: {shape_ui}")
            self.assertEqual(self.editor.locator("#ref-aspect").count(), 1)
            self.assertTrue(self.editor.locator("#ref-aspect-wrap").is_visible())
            self.page.screenshot(path=os.path.join(Suite.sandbox, "front-only-default-1366x768.png"))
            self.editor.click("#card-step-tpose .tpose-shapes button[data-v='1:1']")
            self.wait_editor("document.getElementById('ref-aspect').value === '1:1'", 3)
            self.assertEqual(self.editor_js("() => tposeAspectById(document.getElementById('ref-aspect').value)"),
                             {"id": "1:1", "width": 1024, "height": 1024})
            self.page.screenshot(path=os.path.join(Suite.sandbox, "front-only-square-1366x768.png"))
            # Megapixels is directly under Shape (outside #tpose-advanced) and stepper works
            self.assertFalse(self.editor.locator("#tpose-advanced").evaluate("node => node.open"))
            self.assertTrue(self.editor.locator("#tpose-megapixels").is_visible())
            mp_order = self.editor_js("""() => {
              const shape = document.getElementById('ref-aspect-wrap');
              const mp = document.getElementById('tpose-megapixels');
              const seed = document.querySelector('#card-step-tpose [data-xs-seed="tpose"]');
              return {
                outsideAdv: !document.getElementById('tpose-advanced').contains(mp),
                afterShape: !!(shape.compareDocumentPosition(mp) & Node.DOCUMENT_POSITION_FOLLOWING),
                beforeSeed: !!(mp.compareDocumentPosition(seed) & Node.DOCUMENT_POSITION_FOLLOWING),
              };
            }""")
            self.assertEqual(mp_order, {"outsideAdv": True, "afterShape": True, "beforeSeed": True})
            self.assertEqual(self.editor.locator("#tpose-megapixels").input_value(), "0.5")
            self.editor.click("#card-step-tpose button[data-mp='0.25']")
            self.wait_editor("document.getElementById('tpose-megapixels').value === '0.75'", 3)
            self.editor.fill("#tpose-megapixels", "0.6")
            self.wait_editor("document.getElementById('tpose-size').textContent === '768 × 768 px'", 3)
            self.assertEqual(self.editor_js("() => tposeResolutionArgs()"), {"aspect": "1:1", "megapixels": 0.6})
            self.editor.click("#card-step-tpose .tpose-shapes button[data-v='3:4']")
            self.wait_editor("document.getElementById('tpose-size').textContent === '672 × 896 px'", 3)
            self.editor_js("() => applyRefMetaToInputs({ width: 864, height: 1152, megapixels: 1 })")
            self.wait_editor("document.getElementById('tpose-size').textContent === '864 × 1152 px'", 3)
            self.editor.locator("#tpose-advanced").evaluate("node => { node.open = true; }")
            self.assertEqual(self.editor.locator("#ref-rembg").count(), 0)
            self.assertEqual(self.editor.locator("#ref-guidance").count(), 0)
            self.assertEqual(self.editor.locator("#ref-adapter").count(), 0)
            self.assertFalse(self.editor.locator("#tpose-reference").evaluate("node => node.open"))
            positions = self.editor_js("""() => ({
              clearAfter: !!(document.getElementById('tpose-advanced').compareDocumentPosition(document.getElementById('btn-clear-tpose')) & Node.DOCUMENT_POSITION_FOLLOWING),
              importAfter: !!([...document.querySelectorAll('#card-step-mesh details')].find(n => n.textContent.includes('Fix Shape')).compareDocumentPosition(document.getElementById('btn-import-mesh')) & Node.DOCUMENT_POSITION_FOLLOWING)
            })""")
            self.assertTrue(positions["clearAfter"] and positions["importAfter"])
            self.page.screenshot(path=os.path.join(Suite.sandbox, "front-settings-1366x768.png"))

            # Card 3: Paint size is directly under Quality (outside #tex-more) and syncs with Fast/Standard
            self.editor_js("() => setStageCardCollapsed(document.getElementById('card-step-texture'), false)")
            self.assertFalse(self.editor.locator("#tex-more").evaluate("node => node.open"))
            self.assertTrue(self.editor.locator("#paint-resolution-wrap").is_visible())
            paint_order = self.editor_js("""() => {
              const qual = document.getElementById('paint-quality-wrap');
              const res = document.getElementById('paint-resolution-wrap');
              const more = document.getElementById('tex-more');
              return {
                outsideMore: !more.contains(res),
                afterQuality: !!(qual.compareDocumentPosition(res) & Node.DOCUMENT_POSITION_FOLLOWING),
                beforeMore: !!(res.compareDocumentPosition(more) & Node.DOCUMENT_POSITION_FOLLOWING),
              };
            }""")
            self.assertEqual(paint_order, {"outsideMore": True, "afterQuality": True, "beforeMore": True})
            self.editor.click("#paint-quality-seg button[data-paint-quality='fast']")
            self.wait_editor("document.getElementById('paint-resolution').value === '512'", 3)
            self.editor.click("#paint-quality-seg button[data-paint-quality='standard']")
            self.wait_editor("document.getElementById('paint-resolution').value === '1024'", 3)

            # Live Paint cube updates from a 1x6 vertical strip preview instead of staying on "Starting…"
            self.editor_js("""() => {
              const c = document.createElement('canvas');
              c.width = 16;
              c.height = 96;
              const g = c.getContext('2d');
              g.fillStyle = '#44aa88';
              g.fillRect(0, 0, 16, 96);
              const strip = c.toDataURL('image/png');
              setBusy(true, 'Painting texture…', 'paint');
              syncLivePreviewPanels(2, 8, strip, { stage: 'paint_views', running: true, step: 2 }, null);
            }""")
            self.wait_editor("liveMvState.hasCubeContent && !document.getElementById('tpose-live-cube').hidden", 5, "Live Paint cube updated from strip")
            self.assertTrue(self.editor_js("document.getElementById('tpose-live-wait').hidden"))
            self.assertEqual("LIVE PAINT", self.editor.text_content("#tpose-live-badge"))
            self.editor_js("() => setBusy(false)")



            self.editor.click("#card-step-tpose .tpose-shapes button[data-v='3:4']")
            self.wait_editor("document.getElementById('ref-aspect').value === '3:4'", 3)
            self.assertEqual(self.editor_js("() => tposeAspectById(document.getElementById('ref-aspect').value)"),
                             {"id": "3:4", "width": 864, "height": 1152})
            self.editor_js("() => applyRefMetaToInputs({ width: 832, height: 1216 })")
            self.wait_editor("document.getElementById('ref-aspect').value === '2:3'", 3)
            self.assertTrue(self.editor_js("() => document.querySelector(\"#card-step-tpose .tpose-shapes button[data-v='2:3']\").classList.contains('active')"))

            self.editor_js("() => applyRefMetaToInputs({})")
            self.assertEqual(self.editor.input_value("#ref-aspect"), "4:3")

            # Toggling T-Pose hides its strength slider; toggling Pixel Art updates prompt preview;
            # picking Extra Style shows Extra Style Strength slider.
            self.editor.click("#ref-use-tpose-lora")
            self.wait_editor("!document.getElementById('ref-lora-strength-wrap') === true", 5)
            self.assertTrue(self.editor.locator("#ref-aspect-wrap").is_visible())
            self.editor.click("#ref-use-pixel-lora")
            self.editor.select_option("#ref-lora", index=1)
            self.wait_editor("document.getElementById('ref-extra-lora-strength-wrap').hidden === false", 5)
            self.wait_editor("document.getElementById('tpose-final-prompt').textContent.includes('pixel art')", 5)

            self.assertTrue(self.editor.locator('#paint-source [value=tpose]').is_disabled())
            api("/api/plugins/lowpoly/tpose/upload", {"variant": "default", "image_b64": _b64_file(fixture("concept.png"))})
            self.editor_js("async () => { await applySessionSnapshot(await editorState(), false); }")
            self.wait_editor("document.querySelector('#paint-source .active')?.value === 'tpose'", 10)
            # Changing Paint Reference persists across reload via /lowpoly/pixel-config
            with self.page.expect_response(re.compile(r"/api/plugins/lowpoly/lowpoly/pixel-config$")) as resp:
                self.editor.click("#paint-source [value=concept]")
            self.assertEqual(resp.value.status, 200)
            with self.page.expect_response(re.compile(r"/api/plugins/lowpoly/lowpoly/pixel-config$")):
                self.editor.click("#paint-quality-seg button[data-paint-quality='fast']")
            ws_save("e2e_paint_src")
            self.reload_app()
            self.goto_3d()
            self.wait_editor("document.querySelector('#paint-source .active')?.value === 'concept'", 10, "paint_source persisted")
            self.assertEqual(self.editor.get_attribute("#paint-quality-seg .active", "data-paint-quality"), "fast")
            self.assertEqual(self.editor.input_value("#paint-resolution"), "512")
            # a project that never saved a quality shows the app's default quality and size, and opening it saves nothing
            api("/api/plugins/studio/quality", {"quality": "standard"})
            try:
                self.page.goto("about:blank")
                ws_new()
                ws_import()
                ws_save("e2e_paint_default")
                saves = []
                self.page.on("request", lambda r: saves.append(r.url) if r.url.endswith("/lowpoly/pixel-config") else None)
                self.reload_app()
                self.goto_3d()
                self.page.click("#btn-open-models")
                self.page.click("#settings-tab-general")
                self.assertEqual(self.editor.get_attribute("#paint-quality-seg .active", "data-paint-quality"), "standard")
                self.page.click("#settings-quality-seg [data-quality=fast]")
                self.page.click("#btn-close-models")
                self.wait_editor("document.querySelector('#paint-quality-seg .active')?.dataset.paintQuality === 'fast'", 10, "default quality shown")
                self.page.wait_for_timeout(600)
                self.assertEqual(saves, [], "opening a project must not save the default quality into it")
                self.assertEqual(self.editor.input_value("#paint-resolution"), "512")
                self.assertIsNone(self.editor_js("async () => ((await editorState()).bake_cfg || {}).paint_quality"))
            finally:
                api("/api/plugins/studio/quality", {"quality": "standard"})
            self.page.set_viewport_size({"width":1366,"height":768})
            self.editor_js("() => { setStageCardCollapsed(document.getElementById('card-step-tpose'), true); setStageCardCollapsed(document.getElementById('card-step-mesh'), false); }")
            self.page.screenshot(path=os.path.join(Suite.sandbox, "mesh-import-position-1366x768.png"))

        finally:
            for fp in created:
                try:
                    os.remove(fp)
                except OSError:
                    pass


class TuneRigAndOverlaysFixes(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def test_tune_palette_swap_refine_outline_default_and_overlays_overflow(self):
        import base64
        import json
        from pathlib import Path
        from harness import fixture, http

        # the project is rebuilt through the API below and the app is reopened on it afterwards: close the
        # open page so its editor does not load meshes the next call replaces
        self.page.goto("about:blank")
        ws_import()
        view_bytes = Path(fixture("concept.png")).read_bytes()
        view = base64.b64encode(view_bytes).decode("ascii")
        api("/api/plugins/lowpoly/texture/bake", {"views": [view] * 6}, timeout=120)
        ws_save("e2e_tune_fixes")
        odir = Path(Suite.path("projects", "e2e_tune_fixes", "variants", "default", "lowpoly"))
        vdir = odir / "views" / "painted"
        vdir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for i in range(6):
            (vdir / f"view_{i}.png").write_bytes(view_bytes)
            manifest.append({"file": f"views/painted/view_{i}.png"})
        (odir / "mv_views.json").write_text(json.dumps(manifest), encoding="utf-8")
        ws_open("e2e_tune_fixes")

        self.reload_app()
        self.goto_3d()
        self.wait_mesh_loaded()
        self.editor_js("() => { setStageCardCollapsed(document.getElementById('card-colors'), false); }")

        # 1. Overlays popover at 1366x768: zero horizontal overflow and compact height
        self.editor.click("#hud-overlays-menu > summary")
        self.wait_editor("document.getElementById('hud-overlays-menu').open", 5, "Overlays open")
        ov = self.editor_js("""() => {
          const pop = document.querySelector('#hud-overlays-menu > .hud-popover');
          const r = pop.getBoundingClientRect();
          const sel = document.getElementById('hud-backdrop').getBoundingClientRect();
          const topRow = document.querySelector('#hud-overlays-menu .ov-top-row').getBoundingClientRect();
          return {
            scrollWidth: pop.scrollWidth,
            clientWidth: pop.clientWidth,
            width: Math.round(r.width),
            height: Math.round(r.height),
            backdropBelowTopRow: sel.top >= topRow.bottom - 1,
            backdropInside: sel.right <= r.right + 1,
          };
        }""")
        self.assertLessEqual(ov["scrollWidth"], ov["clientWidth"], f"Overlays popover overflowed horizontally: {ov}")
        self.assertTrue(ov["backdropBelowTopRow"], f"Backdrop should be on its own row: {ov}")
        self.assertTrue(ov["backdropInside"], f"Backdrop select clipped: {ov}")
        self.assertLessEqual(ov["height"], 140, f"Overlays popover too tall: {ov}")
        self.editor.click("#hud-overlays-menu > summary")

        # 2. Default outline thickness is Thin (0.005)
        self.assertAlmostEqual(self.editor_js("tshCfg().outline_width"), 0.005, places=4)
        self.editor.click("#tsh-outline button[data-v='darker']")
        self.wait_editor("!document.getElementById('tsh-outline-more').hidden", 5, "outline thickness shown")
        active_w = self.editor_js("document.querySelector('#tsh-outline-width button.active')?.dataset.v")
        self.assertEqual(active_w, "0.005", "Default outline thickness must be Thin (0.005)")

        # 3. Unsaved Tune settings modal wording (NOT 'Unsaved touch-ups') + Apply & Continue + Refine with None palette
        refine_bodies = []

        def fake_refine(route):
            refine_bodies.append(route.request.post_data_json)
            route.fulfill(status=200, content_type="application/json", body='{"ok": true, "seed": 123, "baked": true}')

        self.page.route("**/api/plugins/lowpoly/texture/refine", fake_refine)
        try:
            self.editor.click("#btn-refine-texture")
            self.wait_choice("Unsaved Tune settings")
            msg = self.page.locator("#choice-modal-msg").text_content() or ""
            self.assertIn("unsaved Tune settings", msg)
            self.assertNotIn("3D touch-up", msg)
            self.choose("Apply & Continue")
            self.wait_editor("!uiState.busy && !tshPending()", 30, "Tune applied and Refine finished")
            self.assertEqual(len(refine_bodies), 1, f"Expected one refine call: {refine_bodies}")
            self.assertNotIn("palette", refine_bodies[0], f"None palette must not send palette: null: {refine_bodies[0]}")
        finally:
            self.page.unroute("**/api/plugins/lowpoly/texture/refine", fake_refine)

        # Also confirm texture.refine schema accepts explicit palette: null without 'palette must be an object'
        res_null = http(Suite.base(), "/api/plugins/lowpoly/texture/refine", {"palette": None, "bake": False, "variant": "missing_variant"})
        self.assertNotIn("must be an object", res_null.body.decode("utf-8", "replace"))

        # 4. Tune Palette swap persists across Apply AND across page reload
        self.editor.click("#tsh-palette-btn")
        self.wait_editor("ppal.open && Boolean(ppal.choices)", 10, "Palette panel opened")
        self.editor.locator(".ppal-li").nth(1).click()
        self.wait_editor("tshPending() && tshShownCfg().palette_swap.source !== 'none'", 10, "Palette swap picked")
        # Saving to My palettes goes through this page's own proxy action
        self.editor.evaluate("() => { ppal.naming = true; return ppalSaveMine('E2E mine 3D'); }")
        self.wait_editor("(ppal.choices.mine || []).some((m) => m.name === 'E2E mine 3D')", 10, "saved to My palettes")
        # Delete it again so the list below keeps its order
        self.editor.evaluate("() => ppalMine('delete', { id: ppal.choices.mine.find((m) => m.name === 'E2E mine 3D').id })")
        self.wait_editor("!(ppal.choices.mine || []).some((m) => m.name === 'E2E mine 3D')", 10, "deleted from My palettes")
        picked_name = self.editor_js("tshShownCfg().palette_swap.name")
        self.assertTrue(picked_name and picked_name != "None", f"Unexpected palette name: {picked_name}")
        self.editor.click("#btn-save-edits")
        self.wait_editor("!uiState.busy && !tshPending()", 30, "Palette swap applied")
        self.assertEqual(self.editor_js("tshCfg().palette_swap.name"), picked_name)
        self.assertIn(picked_name, self.editor.locator("#tsh-palette-btn").text_content() or "")

        # Reload page and verify persisted palette swap still renders (does not revert to None)
        self.reload_app()
        self.goto_3d()
        self.wait_mesh_loaded()
        self.editor_js("() => { setStageCardCollapsed(document.getElementById('card-colors'), false); }")
        self.assertEqual(self.editor_js("tshCfg().palette_swap.name"), picked_name)
        self.assertIn(picked_name, self.editor.locator("#tsh-palette-btn").text_content() or "")
        self.assertAlmostEqual(self.editor_js("tshCfg().outline_width"), 0.005, places=4)

        # 5. Clear Touch-ups button stays disabled until touch-ups are applied, enables after Apply, and disables again after Clear
        self.assertTrue(self.editor_js("document.getElementById('btn-clear-paint-layer').disabled"))
        self.focus_editor()
        self.page.keyboard.press("b")
        self.wait_editor("uiState.editTool === 'paint'", 5, "Paint tool active")
        self.editor_js("() => { LiteViewer.setBrushOptions({ color: '#ff00ff', size: 40, strength: 1 }); return 0; }")
        self.center_stroke(dx=30, oy=-20)
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5, "painted touch-up")
        self.editor.click("#btn-save-edits")
        self.wait_editor("!uiState.busy && !LiteViewer.hasUnsavedEdits()", 30, "touch-up applied")
        self.wait_editor("uiState.editTool === 'orbit'", 5, "Paint tool deselected after Apply")
        self.wait_editor("!document.getElementById('btn-clear-paint-layer').disabled", 10, "Clear Touch-ups enabled after Apply")
        self.focus_editor()
        self.page.keyboard.press("b")
        self.wait_editor("uiState.editTool === 'paint'", 5, "Paint tool re-selected")
        self.editor.click("#touchup-paint-opts .opt-more > summary")
        self.editor.click("#btn-clear-paint-layer")
        self.wait_choice("Clear touch-up paint")
        self.choose("Clear Touch-up Paint")
        self.wait_editor("!uiState.busy && document.getElementById('btn-clear-paint-layer').disabled", 20, "Clear Touch-ups disabled after Clear")

        # 6. Diffusion palette swap Preview button visibility + swapped 6 views Compare modal
        for sub in ("positions", "normals", "depth"):
            ldir = odir / "views" / "layouts" / sub
            ldir.mkdir(parents=True, exist_ok=True)
            for i in range(6):
                (ldir / f"view_{i}.png").write_bytes(view_bytes)
        self.editor_js("""async () => {
          uiState.paintBackends = [{ id: 'anima_mvpaint', label: 'Anima MV-Paint', installed: true }];
          await applySessionSnapshot(await editorState(), false);
          tshRender();
          renderViewsGrid();
        }""")
        self.assertTrue(self.editor_js("Boolean(getActiveOutfitObj()?.has_mv_layouts)"))
        self.assertTrue(self.editor_js("document.getElementById('tsh-swap-preview').hidden"),
                        "Preview button must stay hidden when no new diffusion swap is pending")
        self.editor_js("""() => {
          uiState.swapped = uiState.painted.slice();
          openMultiviewPreview(0, { mode: 'flat' });
        }""")
        self.wait_editor("!document.getElementById('multiview-preview-overlay').hidden", 5, "multiview preview opened")
        self.assertEqual(self.editor.text_content("#mv-preview-title").strip(), "PALETTE SWAP COMPARE")
        self.assertEqual(self.editor.text_content("#mv-preview-before-label").strip(), "Painted (Before)")
        self.assertEqual(self.editor.text_content("#mv-preview-after-label").strip(), "Palette Swap (After)")
        self.assertFalse(self.editor_js("document.getElementById('mv-preview-before-col').hidden"))
        self.editor_js("() => closeMultiviewPreview()")

        # Pick a different palette -> #tsh-swap-preview becomes visible & enabled; Discard hides it cleanly
        self.editor.click("#tsh-palette-btn")
        self.wait_editor("ppal.open && Boolean(ppal.choices)", 10, "Palette panel opened")
        self.editor.locator(".ppal-li").nth(2).click()
        self.wait_editor("tshNeedsDiffusionSwap()", 5, "New diffusion palette swap pending")
        self.assertFalse(self.editor_js("document.getElementById('tsh-swap-preview').hidden"))
        self.assertFalse(self.editor_js("document.getElementById('tsh-swap-preview').disabled"))
        self.assertEqual(self.editor.text_content("#tsh-swap-preview").strip(), "Preview")
        self.editor.click("#btn-edit-reset")
        self.wait_editor("!tshPending()", 5, "Discard cleared pending palette swap")
        self.assertTrue(self.editor_js("document.getElementById('tsh-swap-preview').hidden"))

    def test_texture_paint_shape_default_and_refine_depth_guide_reset_buttons(self):
        """Paint defaults to low-poly (high-poly opt-in), #refine-cnet is gone, depth guide slider follows
        installed VACE depth model, and slider reset buttons stay rendered and disabled at default."""
        mroot = Suite.engine.models_root
        in_sandbox = os.path.normcase(os.path.abspath(mroot)).startswith(os.path.normcase(os.path.abspath(Suite.sandbox)))
        depth_file = os.path.join(mroot, "models", "anima", "adapters", "anima-vace-depth-q8_0.gguf")
        created_depth = False
        try:
            ws_import()
            self.reload_app()
            self.goto_3d()
            self.wait_mesh_loaded()
            self.editor_js("() => { setStageCardCollapsed(document.getElementById('card-step-texture'), false); setStageCardCollapsed(document.getElementById('card-colors'), false); }")

            # No #refine-cnet dropdown; without VACE depth model in sandbox, #refine-cnet-wrap is hidden
            self.assertIsNone(self.editor_js("document.getElementById('refine-cnet')"))
            if in_sandbox and not os.path.exists(depth_file):
                self.assertTrue(self.editor_js("document.getElementById('refine-cnet-wrap').hidden"))
                os.makedirs(os.path.dirname(depth_file), exist_ok=True)
                with open(depth_file, "wb") as f:
                    f.write(b"stub")
                created_depth = True
                self.editor_js("async () => { await loadEditorOptions(); }")

            self.assertFalse(self.editor_js("document.getElementById('refine-cnet-wrap').hidden"))

            # Open Texture -> More and Refine -> More
            self.editor_js("""() => {
              document.querySelectorAll('#card-step-texture details, #card-colors details').forEach((d) => { d.open = true; });
            }""")

            # Paint shape checkbox: unchecked by default (paint_lowpoly === true), labeled for high-poly opt-in
            paint_ui = self.editor_js("""() => {
              const cb = document.getElementById('tex-paint-lowpoly');
              return {
                checked: cb.checked,
                label: cb.closest('label').textContent.trim(),
                paintLowpoly: readBakeCfg().paint_lowpoly,
              };
            }""")
            self.assertFalse(paint_ui["checked"])
            self.assertEqual(paint_ui["label"], "Paint on the high-poly shape")
            self.assertIs(paint_ui["paintLowpoly"], True)

            # Both Refine slider reset buttons are always rendered, disabled at 0.22, enabled when changed, and reset + persist
            for slider_id, val_id, btn_id, cfg_key in (
                ("refine-denoise", "refine-denoise-val", "btn-reset-refine-denoise", "denoise"),
                ("refine-cnet-strength", "refine-cnet-val", "btn-reset-refine-cnet", "control_strength"),
            ):
                before = self.editor_js(f"""() => {{
                  const b = document.getElementById('{btn_id}');
                  const r = b.getBoundingClientRect();
                  return {{ disabled: b.disabled, w: r.width, h: r.height, val: document.getElementById('{val_id}').textContent.trim() }};
                }}""")
                self.assertTrue(before["disabled"], f"{btn_id} must start disabled at default")
                self.assertGreater(before["w"], 0, f"{btn_id} must stay rendered at default")
                self.assertEqual(before["val"], "0.22")

                self.editor_js(f"""() => {{
                  const s = document.getElementById('{slider_id}');
                  s.value = '0.50';
                  s.dispatchEvent(new Event('input'));
                  s.dispatchEvent(new Event('change'));
                }}""")
                self.assertFalse(self.editor_js(f"document.getElementById('{btn_id}').disabled"))
                self.assertEqual(self.editor_js(f"document.getElementById('{val_id}').textContent.trim()"), "0.50")

                self.editor.click(f"#{btn_id}")
                self.assertTrue(self.editor_js(f"document.getElementById('{btn_id}').disabled"))
                self.assertEqual(self.editor_js(f"document.getElementById('{val_id}').textContent.trim()"), "0.22")
                self.assertAlmostEqual(self.editor_js(f"readRefineCfg().{cfg_key}"), 0.22, places=2)

            # Checking 'Paint on the high-poly shape' persists paint_lowpoly: false across reload
            self.editor.check("#tex-paint-lowpoly")
            self.assertIs(self.editor_js("readBakeCfg().paint_lowpoly"), False)

            # Toggling #refine-use-depth off disables slider & reset button while preserving the saved strength value
            self.editor_js("""() => {
              const s = document.getElementById('refine-cnet-strength');
              s.value = '0.60';
              s.dispatchEvent(new Event('input'));
              s.dispatchEvent(new Event('change'));
            }""")
            self.assertTrue(self.editor_js("document.getElementById('refine-use-depth').checked"))
            self.assertFalse(self.editor_js("document.getElementById('refine-cnet-strength').disabled"))
            self.assertFalse(self.editor_js("document.getElementById('btn-reset-refine-cnet').disabled"))

            self.editor.uncheck("#refine-use-depth")
            self.assertTrue(self.editor_js("document.getElementById('refine-cnet-strength').disabled"))
            self.assertTrue(self.editor_js("document.getElementById('btn-reset-refine-cnet').disabled"))
            self.assertIs(self.editor_js("readRefineCfg().use_depth"), False)
            self.assertAlmostEqual(self.editor_js("readRefineCfg().control_strength"), 0.60, places=2)

            self.editor.check("#refine-use-depth")
            self.assertFalse(self.editor_js("document.getElementById('refine-cnet-strength').disabled"))
            self.assertFalse(self.editor_js("document.getElementById('btn-reset-refine-cnet').disabled"))
            self.assertIs(self.editor_js("readRefineCfg().use_depth"), True)
            self.assertAlmostEqual(self.editor_js("readRefineCfg().control_strength"), 0.60, places=2)

            self.editor.uncheck("#refine-use-depth")
            # A state from before the click arrives while the click is still being saved
            self.editor_js("""async () => {
                persistWorkspaceSettings();
                const st = uiState.lastSnapshot;
                await applySessionSnapshot({ ...st, refine_cfg: { ...st.refine_cfg, use_depth: true, seed: 4242 } });
            }""")
            self.assertFalse(self.editor_js("document.getElementById('refine-use-depth').checked"))
            self.editor_js("async () => { await ps.call('lowpoly.pixel_config', { bake_cfg: readBakeCfg(), refine_cfg: readRefineCfg() }); }")
            ws_save("e2e_tex_defaults")
            ws_open("e2e_tex_defaults")
            self.reload_app()
            self.goto_3d()
            self.wait_mesh_loaded()
            self.assertTrue(self.editor_js("document.getElementById('tex-paint-lowpoly').checked"))
            self.assertIs(self.editor_js("readBakeCfg().paint_lowpoly"), False)
            self.assertFalse(self.editor_js("document.getElementById('refine-use-depth').checked"))
            self.assertTrue(self.editor_js("document.getElementById('refine-cnet-strength').disabled"))
            self.assertIs(self.editor_js("readRefineCfg().use_depth"), False)
            self.assertAlmostEqual(self.editor_js("readRefineCfg().control_strength"), 0.60, places=2)
        finally:
            if created_depth and os.path.exists(depth_file):
                os.remove(depth_file)


