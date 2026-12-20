"""End-to-end checks for Modular & Standalone Outfits (Neon v2 UI + CPU kernels + viewer)."""

import base64
import io
from pathlib import Path
import os
import re
import zipfile

from harness import E2ETest, Suite, api, fixture, http, ws_concept, ws_import, ws_rig


def _shot(page, name):
    folder = os.environ.get("POLYSPRITE_E2E_SHOT_DIR", "").strip()
    if not folder:
        return
    os.makedirs(folder, exist_ok=True)
    page.screenshot(path=os.path.join(folder, name))


class ModularOutfitsFlow(E2ETest):
    cpu_rig = True
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_import()
        ws_rig()
        created = api("/api/plugins/lowpoly/variants/create", {"name": "Jacket", "outfit_kind": "garment"})
        oid = created["active_variant"]
        file = Path(fixture("humanoid.glb"))
        api("/api/plugins/lowpoly/mesh/import", {
            "variant": oid, "filename": file.name,
            "data": base64.b64encode(file.read_bytes()).decode("ascii"),
            "max_faces": 3000, "decimate": False,
        })

    def test_garment_mode_overlays_select_rig_and_export(self):
        self.goto_3d()
        self.wait_editor("uiState.activeOutfit === 'jacket'", 10, "garment active")

        # 0. Outfits panel renders as a compact vertical sidebar column (.deck-expanded) left of viewport
        self.assertTrue(
            self.editor_js("document.getElementById('panel-3d').classList.contains('deck-expanded')"),
            "#panel-3d must default to .deck-expanded vertical outfits sidebar",
        )
        layout_boxes = self.editor_js("""() => {
            const d = document.getElementById('outfit-deck').getBoundingClientRect();
            const v = document.querySelector('#panel-3d > .viewport-pane').getBoundingClientRect();
            return { deck: { x: d.x, y: d.y, width: d.width, height: d.height }, vp: { x: v.x, y: v.y, width: v.width, height: v.height } };
        }""")
        self.assertLessEqual(
            layout_boxes["deck"]["x"] + layout_boxes["deck"]["width"],
            layout_boxes["vp"]["x"] + 2,
            f"#outfit-deck must sit to the LEFT of .viewport-pane (not above it): {layout_boxes}",
        )
        self.assertGreaterEqual(layout_boxes["deck"]["height"], 500, f"#outfit-deck must span full vertical column: {layout_boxes}")
        self.assertLessEqual(layout_boxes["deck"]["width"], 280, f"#outfit-deck should default to compact ~248px width: {layout_boxes}")
        self.assertGreaterEqual(layout_boxes["vp"]["width"], 700, f".viewport-pane must keep plenty of width at 1366x768: {layout_boxes}")

        # 1. Card 1 Type toggle + outfit strip + garment-mode restrictions
        self.assertTrue(self.editor_js("document.getElementById('outfit-kind-garment').classList.contains('active')"))
        self.assertTrue(self.editor_js("document.body.classList.contains('outfit-garment')"))
        deck_text = self.editor.text_content("#outfit-deck-grid")
        self.assertIn("Garment", deck_text)
        self.assertNotIn("ACTIVE", deck_text)
        self.editor_js("() => { const c = document.getElementById('card-step-tpose'); if (c && c.classList.contains('is-collapsed')) setStageCardCollapsed(c, false); c?.scrollIntoView({ block: 'nearest' }); return 0; }")
        _shot(self.page, "real_01_garment_outfits.png")

        # 2. Overlays popover: compact height <= 140px + Base Outfit box + eye-toggle sync
        self.editor.click("#hud-overlays-menu > summary")
        self.wait_editor("document.getElementById('hud-overlays-menu').open", 5, "Overlays open")
        ov_box = self.editor.locator("#hud-overlays-menu .view-overlays").bounding_box()
        self.assertIsNotNone(ov_box)
        self.assertLessEqual(ov_box["height"], 140, f"Overlays popover too tall: {ov_box}")
        self.assertLessEqual(ov_box["x"] + ov_box["width"], 1366, f"Overlays overflows right edge: {ov_box}")
        self.assertGreaterEqual(ov_box["x"], 0)

        # Base Outfit checkbox starts unchecked; checking reveals style chips; X-Ray reveals opacity slider
        self.assertFalse(self.editor_js("document.getElementById('hud-ghost').checked"))
        self.editor.click("#hud-ghost")
        self.assertTrue(self.editor_js("""() => {
            const pop = document.querySelector('.view-overlays');
            return pop.scrollWidth <= pop.clientWidth;
        }"""))
        self.wait_editor("uiState.ghostEnabled === true && !document.getElementById('hud-base-style-row').hidden", 5, "Base Outfit enabled")
        self.assertTrue(self.editor_js("document.getElementById('hud-base-opacity-row').hidden"))
        self.editor.click("#hud-base-style-row [data-base-style='clay']")
        self.assertTrue(self.editor_js("document.getElementById('hud-base-opacity-row').hidden"))
        self.editor.click("#hud-base-style-row [data-base-style='xray']")
        self.wait_editor("!document.getElementById('hud-base-opacity-row').hidden", 5, "X-Ray opacity slider shown")
        ov_xray = self.editor.locator("#hud-overlays-menu .view-overlays").bounding_box()
        self.assertLessEqual(ov_xray["height"], 150, f"Overlays with X-Ray slider too tall: {ov_xray}")
        _shot(self.page, "real_03_overlays_popover.png")

        self.editor.click("#hud-base-style-row [data-base-style='wireframe']")
        self.assertTrue(self.editor_js("document.getElementById('hud-base-opacity-row').hidden"))
        # 1:1 sync with Default Outfit card eye toggle
        self.assertTrue(self.editor_js("document.querySelector('.outfit-card-eye[data-outfit-eye=\"default\"]').classList.contains('on')"))
        self.editor.click("#hud-overlays-menu > summary")
        self.editor.click(".outfit-card-eye[data-outfit-eye='default']")
        self.wait_editor("!uiState.ghostEnabled && !document.getElementById('hud-ghost').checked", 5, "Eye toggle unchecks Base Outfit")

        # 3. Grab > Select (Q): divider, no Delete button, Box selection + Scale gizmo, Push Out, Clear Body, Esc order
        self.focus_editor()
        self.page.keyboard.press("q")
        self.wait_editor("uiState.editTool === 'sculpt_grab' && uiState.grabMode === 'select'", 5, "Select tool via Q")
        self.assertFalse(self.editor_js("document.getElementById('grab-select-sep').hidden"))
        self.assertFalse(self.editor_js("document.getElementById('grab-select-opts').hidden"))
        self.assertEqual(self.editor.locator("#grab-select-opts .danger, #grab-select-opts button:has-text('Delete')").count(), 0)

        b = self.canvas_box()
        cx, cy = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
        self.stroke(cx - 120, cy - 120, cx + 120, cy + 120, steps=8)
        self.wait_editor("(LiteViewer.getVertexSelectState().count || 0) > 0", 5, "Box selected torso vertices")
        self.assertIsNotNone(self.editor_js("LiteViewer.getVertexSelectState().center"))
        _shot(self.page, "real_02_select_tool.png")

        self.editor.click("#btn-vs-push-out")
        self.wait_editor("LiteViewer.hasUnsavedEdits()", 5, "Push Out marks pending edit")
        self.editor.click("#btn-edit-reset")
        self.wait_editor("!LiteViewer.hasUnsavedEdits()", 5, "Discard clears pending push")
        # Esc clears vertex selection first, keeps Select active; second Esc exits to Orbit
        self.page.keyboard.press("Escape")
        self.wait_editor("(LiteViewer.getVertexSelectState().count || 0) === 0", 5, "First Esc clears vertex selection")
        self.assertEqual(self.editor_js("uiState.editTool"), "sculpt_grab")
        self.page.keyboard.press("Escape")
        self.wait_editor("uiState.editTool === 'orbit'", 5, "Second Esc exits Grab")

        # Clear Body pushes garment vertices clear of default base outfit
        self.editor.click("#touchup-bar .touchup-tool[data-tool='sculpt_grab']")
        self.editor.click("#touchup-grab-opts .grab-mode-btn[data-grab-mode='select']")
        self.editor.click("#btn-vs-clear-body")
        self.wait_editor("!uiState.busy", 20, "Clear Body completes")

        # 4. Card 5 Rig & Animate: Match Base default, More collapsed, Tune Joints + Joints disabled, CPU rig matches default skeleton
        self.editor_js("() => { const c = document.getElementById('card-step-rig'); if (c && c.classList.contains('is-collapsed')) setStageCardCollapsed(c, false); c?.scrollIntoView({ block: 'center' }); return 0; }")
        self.assertFalse(self.editor_js("document.getElementById('rig-skel-row').hidden"))
        self.assertTrue(self.editor_js("document.getElementById('rig-skel-base').classList.contains('active')"))
        self.assertTrue(self.editor_js("document.getElementById('rig-type-row').hidden"))
        self.assertFalse(self.editor_js("document.getElementById('rig-base-more').open"))
        self.assertTrue(self.editor.is_disabled("#btn-tune-joints"))
        self.assertTrue(self.editor.is_disabled(".touchup-tool[data-tool='joints']"))
        _shot(self.page, "real_04_rig_card.png")

        # Switching to Own Rig reveals Rig type; back to Match Base + inspect More drawer
        self.editor.click("#rig-skel-own")
        self.wait_editor("!document.getElementById('rig-type-row').hidden", 5, "Own Rig reveals Rig type")
        self.editor.click("#rig-skel-base")
        self.wait_editor("document.getElementById('rig-type-row').hidden", 5, "Match Base hides Rig type")
        self.editor.click("#rig-base-more > summary")
        self.assertTrue(self.editor.is_visible("#rig-weight-transfer"))
        self.assertTrue(self.editor.is_visible("#rig-weight-reskin"))
        self.assertTrue(self.editor.is_visible("#rig-rigid-loose"))

        self.editor.click("#btn-rig-mesh")
        self.wait_editor("!!getActiveOutfitObj()?.has_rigged_mesh && !uiState.rigPreviewId && !uiState.busy", 30, "Garment Match Base auto-applied")
        self.assertFalse(self.editor_js("uiState.skeletonVisible || document.getElementById('hud-skeleton').checked"))
        st = api("/api/plugins/lowpoly/editor/state")["variants"]
        def_ri = next(o for o in st if o["id"] == "default")["rig_info"]
        jak_ri = next(o for o in st if o["id"] == "jacket")["rig_info"]
        self.assertEqual(jak_ri["bones"], def_ri["bones"])
        self.assertEqual(jak_ri["joint_positions"], def_ri["joint_positions"])

        # 5. Card 6 Export: visual .export-tile cards, Current | All quick-pick, Output row only on >= 2, no .glb list
        self.editor_js("() => { const c = document.getElementById('card-step-export'); if (c && c.classList.contains('is-collapsed')) setStageCardCollapsed(c, false); c?.scrollIntoView({ block: 'center' }); return 0; }")
        self.assertEqual(self.editor.locator("#export-outfit-list .export-tile").count(), 2)
        self.editor.click("#btn-export-pick-current")
        self.assertTrue(self.editor_js("document.getElementById('export-bundle-row').hidden"))
        self.editor.click("#btn-export-pick-all")
        self.assertFalse(self.editor_js("document.getElementById('export-bundle-row').hidden"))
        export_text = self.editor.text_content("#card-step-export")
        self.assertNotIn("Contents:", export_text)
        _shot(self.page, "real_05_export_card.png")

        sep = http(Suite.base(), "/api/plugins/lowpoly/export/bundle?variants=default,jacket&merge_outfits=0")
        self.assertEqual(sep.status, 200)
        with zipfile.ZipFile(io.BytesIO(sep.body)) as zf:
            glbs = [n for n in zf.namelist() if n.endswith(".glb")]
            self.assertEqual(len(glbs), 2, glbs)

        merged = http(Suite.base(), "/api/plugins/lowpoly/export/bundle?variants=default,jacket&merge_outfits=1")
        self.assertEqual(merged.status, 200)
        with zipfile.ZipFile(io.BytesIO(merged.body)) as zf:
            glbs = [n for n in zf.namelist() if n.endswith(".glb")]
            self.assertEqual(len(glbs), 1, glbs)


class OutfitMode(E2ETest):
    def prepare(self):
        ws_concept()

    def test_variant_never_shows_the_garment_lock(self):
        self.goto_3d(wait_mesh=False)
        self.editor.click("#btn-new-garment")
        self.wait_editor("isActiveGarment() && !uiState.busy && $('step-status-tpose').classList.contains('locked')")
        held = []
        steps = re.compile(r"/api/plugins/lowpoly/editor/steps\b")
        self.page.route(steps, lambda route: held.append(route))
        self.editor.click("#outfit-kind-full")
        self.wait_until(lambda: held and self.editor_js("!isActiveGarment()"))
        self.assertFalse(self.editor_js("$('outfit-kind-full').classList.contains('active') && $('btn-gen-tpose').disabled"))
        held.pop().continue_()
        self.page.unroute(steps)
        self.wait_editor("$('outfit-kind-full').classList.contains('active') && !$('btn-gen-tpose').disabled")
        self.assertNotIn("Locked", self.editor.text_content("#step-status-tpose"))


class OutfitManagement(E2ETest):
    def prepare(self):
        ws_import()

    def test_make_default_and_undo(self):
        self.page.set_viewport_size(ModularOutfitsFlow.viewport)
        self.goto_3d()
        names = self.editor.locator(".outfit-card-name")
        self.editor.click("#btn-new-outfit")
        self.wait_editor("uiState.activeOutfit !== 'default' && !uiState.busy")
        variant = self.editor_js("uiState.activeOutfit")
        self.editor.get_by_role("button", name="Make Default", exact=True).click()
        self.wait_editor("uiState.activeOutfit === 'default' && !uiState.busy")
        self.assertFalse(self.editor_js("getBaseOutfitObj().has_lp_mesh"))
        self.assertEqual(names.all_text_contents(), ["Default Outfit", "Variant 2"])
        _shot(self.page, "names-after.png")
        self.editor.click("#btn-edit-undo")
        self.wait_editor(f"uiState.activeOutfit === {variant!r} && !uiState.busy")
        self.assertTrue(self.editor_js("getBaseOutfitObj().has_lp_mesh"))
        self.assertEqual(names.all_text_contents(), ["Default Outfit", "Variant 2"])

        self.editor.fill("#swap-outfit-name", "Winter Jacket")
        self.editor.press("#swap-outfit-name", "Tab")
        self.wait_editor("getActiveOutfitObj().name === 'Winter Jacket' && !uiState.busy")
        ws_import()
        promote = self.editor.get_by_role("button", name="Make Default", exact=True)
        promote.click()
        self.wait_editor("uiState.activeOutfit === 'default' && !uiState.busy")
        self.assertEqual(names.all_text_contents(), ["Winter Jacket", "Variant 2"])
        promote.click()
        self.wait_editor(f"uiState.activeOutfit === {variant!r} && !uiState.busy")
        self.assertEqual(names.all_text_contents(), ["Default Outfit", "Winter Jacket"])
        names.first.click()
        self.wait_editor("uiState.activeOutfit === 'default' && !uiState.busy")
        self.editor.locator(f'[data-outfit-eye="{variant}"]').wait_for()
        self.assertTrue(names.last.evaluate("el => el.scrollWidth <= el.clientWidth"))
        _shot(self.page, "names-custom.png")

    def test_undo_redo_empty_outfit_deletion_with_another_selected(self):
        self.goto_3d()
        self.editor.click("#btn-new-outfit")
        self.wait_editor("uiState.activeOutfit !== 'default' && !uiState.busy")
        variant = self.editor_js("uiState.activeOutfit")
        card = self.editor.locator(f'.outfit-card[data-outfit-id="{variant}"]')
        self.editor.click("#btn-edit-undo")
        card.wait_for(state="detached")
        self.editor.click("#btn-edit-redo")
        card.wait_for(state="visible")
        self.wait_editor(f"uiState.activeOutfit === {variant!r} && !uiState.busy")
        self.editor.click('.outfit-card[data-outfit-id="default"]')
        self.wait_editor("uiState.activeOutfit === 'default' && !uiState.busy")
        card.locator(".outfit-card-del").click()
        self.wait_toast("Deleted outfit")
        card.wait_for(state="detached")
        for command, state in (("undo", "visible"), ("redo", "detached")):
            self.editor.click("#btn-edit-" + command)
            card.wait_for(state=state)
            self.wait_editor("!uiState.busy")
            self.assertEqual(self.editor_js("uiState.activeOutfit"), "default")

    def test_rename_and_delete_outfit_with_concept_thumbnail(self):
        self.page.set_viewport_size(ModularOutfitsFlow.viewport)
        frame = self.gallery_frame('concept')
        self.wait_idle(20)  # an upload while a job runs is refused
        frame.set_input_files('#file-concept', fixture('concept.png'))
        self.wait_toast(r'Concept image loaded')
        self.goto_3d(wait_mesh=False)

        # Empty variant deletes in 1 click with zero modals (neither confirmDelete nor Agent ask)
        self.editor.click('#btn-new-outfit')
        self.wait_editor("uiState.activeOutfit !== 'default'")
        empty_name = self.editor_js("getActiveOutfitObj().name")
        self.editor.click('.outfit-card.active .outfit-card-del')
        self.wait_toast(f"Deleted outfit '{empty_name}'")
        self.assertFalse(self.choice_open())
        self.wait_editor("uiState.activeOutfit === 'default'")
        self.assertEqual(self.editor.locator('#outfit-deck-grid .outfit-card').count(), 1)

        # Non-empty variant (with T-pose) asks confirmation, Cancel keeps it, and skipDeleteOutfit deletes with zero modals
        # the new outfit's view is still loading while its name is typed
        self.editor_js('''() => {
            const load = window.syncViewportAndMeshUI;
            window.syncViewportAndMeshUI = async (...args) => {
                await load(...args);
                await new Promise(done => { window.finishLoad = () => { window.syncViewportAndMeshUI = load; done(); }; });
            };
        }''')
        self.editor.click('#btn-new-outfit')
        self.wait_editor("uiState.activeOutfit !== 'default' && !!window.finishLoad")
        self.editor.fill('#swap-outfit-name', 'Jacket')
        self.editor_js('finishLoad()')
        self.wait_editor('!uiState.busy', 10, 'the new outfit')
        self.assertEqual(self.editor_js('document.activeElement.id'), 'swap-outfit-name', 'the cursor stays where the user types')
        self.editor.press('#swap-outfit-name', 'Tab')
        self.wait_until(lambda: any(o['name'] == 'Jacket' for o in api('/api/plugins/lowpoly/editor/state')['variants']))
        self.wait_editor("document.querySelector('#outfit-concept-picker img')?.naturalWidth > 0")
        # The chosen concept looks selected (also after picking another), and T-Pose stays on
        ws_concept()
        self.editor_js("async () => { await applySessionSnapshot(await editorState()); }")
        self.editor.locator('#outfit-concept-picker .xs-tile').nth(0).click()
        self.wait_editor("document.querySelectorAll('#outfit-concept-picker .xs-tile').length === 2")
        self.wait_editor("document.querySelector('#outfit-concept-picker .xs-tile.sel') === document.querySelector('#outfit-concept-picker .xs-tile[aria-selected=true]')"
                         " && document.querySelectorAll('#outfit-concept-picker .xs-tile.sel').length === 1")
        self.assertEqual(self.editor.locator('#outfit-concept-picker .xs-tl').all_inner_texts(), ['#2', '#1'])
        card_shows_pick = ("document.querySelector('.outfit-card.active .outfit-card-media img')?.src"
                           " === document.querySelector('#outfit-concept-picker .xs-tile.sel img').src")
        self.wait_editor(card_shows_pick, 10, 'the card to show the picked concept')
        self.editor.locator('#outfit-concept-picker .xs-tile').nth(1).click()
        self.wait_editor("document.querySelectorAll('#outfit-concept-picker .xs-tile')[1].classList.contains('sel')")
        self.wait_editor(card_shows_pick, 10, 'the card to follow another pick')
        _shot(self.page, 'variant-two-concepts.png')
        self.assertTrue(self.editor.is_checked('#ref-use-tpose-lora'))
        self.editor.set_input_files('#file-tpose', fixture('concept.png'))
        self.wait_editor("!!getActiveOutfitObj()?.has_tpose", 10, "T-pose uploaded to Jacket")
        self.wait_editor("!uiState.busy", 10, "the upload's load to finish")

        # A T-pose job's preview shows on its outfit's card (even across a re-render) and is gone when the job ends
        # without a result (Stop, failure)
        card_img = "document.querySelector('.outfit-card.active .outfit-card-media img')?.getAttribute('src') || ''"
        real_thumb = self.editor_js(card_img)
        shown = self.editor_js("""async () => {
          const c = document.createElement('canvas');
          c.width = c.height = 8;
          const frame = c.toDataURL('image/png');
          const realJob = runEditorJob;
          let src = '';
          runEditorJob = async () => {
            syncLivePreviewPanels(1, 8, frame, { stage: 'tpose', running: true, step: 1 }, null);
            renderOutfitSelectors();
            src = document.querySelector('.outfit-card.active .outfit-card-media img')?.getAttribute('src') || '';
            return null;
          };
          try { await generateTPose(); } finally { runEditorJob = realJob; }
          return src === frame;
        }""")
        self.assertTrue(shown, "live T-pose preview missing from its outfit's card")
        self.assertEqual(self.editor_js(card_img), real_thumb, "an ended T-pose job left its preview on the card")

        self.editor.click('.outfit-card.active .outfit-card-del')
        self.wait_choice("Delete outfit 'Jacket'?")
        self.choose('Cancel')
        self.assertEqual(self.editor.locator('#outfit-deck-grid .outfit-card').count(), 2)

        self.page.click('#btn-open-models')
        self.page.click('#settings-tab-general')
        self.page.get_by_label('Delete outfits without asking').check()
        self.page.click('#btn-close-models')
        self.editor.click('.outfit-card.active .outfit-card-del')
        self.wait_toast("Deleted outfit 'Jacket'")
        self.assertFalse(self.choice_open())
        self.wait_editor("uiState.activeOutfit === 'default'")
        self.assertEqual(self.editor.locator('#outfit-deck-grid .outfit-card').count(), 1)

    def test_new_outfit_can_skip_the_unsaved_touch_ups_confirmation(self):
        self.goto_3d()
        self.focus_editor()
        self.page.keyboard.press('b')
        self.wait_editor("uiState.editTool === 'paint'")
        self.center_stroke(dx=30, oy=-20)
        self.wait_editor('LiteViewer.hasUnsavedEdits()')

        self.editor.click('#btn-new-outfit')
        self.wait_choice('Unsaved touch-ups')
        _shot(self.page, 'outfit-switch-confirm.png')
        self.choose('Cancel')
        self.assertEqual(self.editor_js('uiState.activeOutfit'), 'default')
        self.assertTrue(self.editor_js('LiteViewer.hasUnsavedEdits()'))

        self.page.click('#btn-open-models')
        self.page.click('#settings-tab-general')
        self.page.get_by_label('Discard unapplied touch-ups when switching outfits').check()
        self.page.click('#btn-close-models')
        self.editor.click('#btn-new-outfit')
        self.wait_editor("uiState.activeOutfit !== 'default'")
        self.assertFalse(self.choice_open())
        self.assertFalse(self.editor_js('LiteViewer.hasUnsavedEdits()'))
        _shot(self.page, 'outfit-switch-skipped.png')

    def test_select_outfit_cards_and_segmented_meter(self):
        self.goto_3d()
        self.wait_editor("uiState.activeOutfit === 'default'", 10, "default active")

        # Add a Variant
        self.editor.click('#btn-new-outfit')
        self.wait_editor("uiState.activeOutfit !== 'default'", 10, "variant active")
        variant_id = self.editor_js("uiState.activeOutfit")
        self.assertEqual(self.editor.locator('#outfit-deck-grid .outfit-card').count(), 2)

        # Meter visible with segments, verbose text pills hidden on .deck-expanded sidebar cards
        card_ui = self.editor_js("""() => [...document.querySelectorAll('#outfit-deck-grid .outfit-card')].map(c => ({
            active: c.classList.contains('active'),
            name: c.querySelector('.outfit-card-name')?.textContent || '',
            footDisplay: getComputedStyle(c.querySelector('.outfit-card-foot')).display,
            meterDisplay: getComputedStyle(c.querySelector('.outfit-card-meter')).display,
            segs: c.querySelectorAll('.outfit-card-meter .outfit-seg').length,
        }))""")
        self.assertEqual(len(card_ui), 2)
        for c in card_ui:
            self.assertEqual(c['footDisplay'], 'none', f".outfit-card-foot must be hidden: {c}")
            self.assertEqual(c['meterDisplay'], 'flex', f".outfit-card-meter must be visible: {c}")
            self.assertGreaterEqual(c['segs'], 4, f".outfit-seg segments missing: {c}")

        # Hovering a progress segment reveals #outfit-step-tip
        first_seg = self.editor.locator('#outfit-deck-grid .outfit-card .outfit-seg').first
        first_seg.hover()
        self.wait_editor("!document.getElementById('outfit-step-tip').hidden", 5, "step tip visible on hover")
        self.assertTrue(bool(self.editor_js("document.getElementById('outfit-step-tip').textContent.trim()")))

        # Click Default Outfit card -> switches activeOutfit back to 'default' and moves .active
        default_card = self.editor.locator('#outfit-deck-grid .outfit-card').nth(0)
        variant_card = self.editor.locator('#outfit-deck-grid .outfit-card').nth(1)
        default_card.click()
        self.wait_editor("uiState.activeOutfit === 'default'", 10, "clicking Default Outfit card switches selection")
        self.assertTrue(self.editor_js("document.querySelectorAll('#outfit-deck-grid .outfit-card')[0].classList.contains('active')"))
        self.assertFalse(self.editor_js("document.querySelectorAll('#outfit-deck-grid .outfit-card')[1].classList.contains('active')"))

        # Click Variant card -> switches back to the Variant
        variant_card.click()
        self.wait_editor(f"uiState.activeOutfit === {variant_id!r}", 10, "clicking Variant card switches selection back")
        self.assertTrue(self.editor_js("document.querySelectorAll('#outfit-deck-grid .outfit-card')[1].classList.contains('active')"))
        self.assertFalse(self.editor_js("document.querySelectorAll('#outfit-deck-grid .outfit-card')[0].classList.contains('active')"))

        # Also test a realistic human click (mousedown -> 150ms hold -> mouseup) on Default Outfit card
        # while an outfit input has unsaved typed text (blur->change->saveActiveOutfitMeta re-render race)
        self.editor.fill('#swap-outfit-name', 'red wool cloak')
        self.editor_js("applySessionSnapshot(null)")
        self.assertEqual(self.editor.locator('#swap-outfit-name').input_value(), 'red wool cloak')
        default_card.hover()
        self.page.mouse.down()
        self.page.wait_for_timeout(180)
        self.page.mouse.up()
        self.wait_editor("uiState.activeOutfit === 'default'", 10, "human-paced click on Default Outfit card after typing a name switches selection")
        self.assertTrue(self.editor_js("document.querySelectorAll('#outfit-deck-grid .outfit-card')[0].classList.contains('active')"))
        # Verify the typed name was also preserved on the variant
        st_variants = api("/api/plugins/lowpoly/editor/state")["variants"]
        var_row = next(v for v in st_variants if v["id"] == variant_id)
        self.assertEqual(var_row["name"], "red wool cloak")

        # Immediate visual busy feedback during variant create, select, and delete
        held = []
        self.page.route(re.compile(r"/api/plugins/lowpoly/variants/(create|select)$"), lambda route: held.append(route))
        self.editor.click('#btn-new-outfit')
        self.wait_until(lambda: len(held) == 1, 5, "create request in flight")
        self.assertTrue(self.editor_js("document.getElementById('btn-new-outfit').disabled"))
        self.assertTrue(self.editor_js("document.getElementById('btn-new-outfit').classList.contains('is-busy')"))
        self.assertEqual(self.editor_js("document.getElementById('btn-new-outfit').textContent"), "Adding…")
        self.assertTrue(self.editor_js("uiState.busy"))
        held.pop(0).continue_()
        self.wait_editor("uiState.activeOutfit !== 'default' && !uiState.busy", 10, "quick variant created")
        created_id = self.editor_js("uiState.activeOutfit")
        created_name = self.editor_js("getActiveOutfitObj().name")
        self.assertFalse(self.editor_js("document.getElementById('btn-new-outfit').disabled"))
        self.assertEqual(self.editor_js("document.getElementById('btn-new-outfit').textContent"), "+ Variant")

        self.editor.locator('#outfit-deck-grid .outfit-card').nth(0).click()
        self.wait_until(lambda: len(held) == 1, 5, "select request in flight")
        sel_state = self.editor_js("""() => {
            const c = document.querySelector('#outfit-deck-grid .outfit-card[data-outfit-id="default"]');
            return { busy: c?.classList.contains('is-busy'), sel: c?.classList.contains('is-selecting'), aria: c?.getAttribute('aria-busy') };
        }""")
        self.assertEqual(sel_state, {"busy": True, "sel": True, "aria": "true"})
        held.pop(0).continue_()
        self.wait_editor("uiState.activeOutfit === 'default' && !document.querySelector('#outfit-deck-grid .outfit-card.is-busy')", 10, "selected default and cleared busy")

        self.page.unroute(re.compile(r"/api/plugins/lowpoly/variants/(create|select)$"))
        self.page.route(re.compile(rf"/api/plugins/lowpoly/variants/{re.escape(created_id)}$"), lambda route: held.append(route))
        self.editor.locator(f'#outfit-deck-grid .outfit-card[data-outfit-id="{created_id}"] .outfit-card-del').click()
        self.wait_until(lambda: len(held) == 1, 5, "delete request in flight")
        del_state = self.editor_js("""id => {
            const c = document.querySelector(`#outfit-deck-grid .outfit-card[data-outfit-id="${id}"]`);
            return { busy: c?.classList.contains('is-busy'), del: c?.classList.contains('is-deleting'), aria: c?.getAttribute('aria-busy'), uiBusy: uiState.busy };
        }""", created_id)
        self.assertEqual(del_state, {"busy": True, "del": True, "aria": "true", "uiBusy": True})
        held.pop(0).continue_()
        self.wait_toast(f"Deleted outfit '{created_name}'")
        self.page.unroute(re.compile(rf"/api/plugins/lowpoly/variants/{re.escape(created_id)}$"))

    def test_garment_inpaint_studio_paint_undo_preview_and_apply(self):
        from PIL import Image
        from harness import ARTIFACTS_DIR
        self.goto_3d()
        # Upload a real PNG as Default Outfit's Base T-Pose so Garment Inpaint Studio can open
        base_buf = io.BytesIO()
        Image.new("RGBA", (128, 128), (90, 140, 210, 255)).save(base_buf, format="PNG")
        base_b64 = base64.b64encode(base_buf.getvalue()).decode("ascii")
        api("/api/plugins/lowpoly/tpose/upload", {"variant": "default", "image_b64": base_b64})
        self.editor_js("async () => { await applySessionSnapshot(await editorState(), false); return 0; }")

        # Click "+ Garment" -> opens Garment Inpaint Studio WITHOUT creating the variant yet;
        # closing/discarding leaves zero orphan garment in the deck!
        self.editor.click("#btn-new-garment")
        self.wait_editor("garmentStudio.open && !!garmentStudio.brush && !document.getElementById('garment-inpaint-overlay').hidden && !uiState.busy", 15, "Garment Inpaint Studio auto-opened")
        self.assertEqual(len(api("/api/plugins/lowpoly/editor/state")["variants"]), 1, "Variant must not be created before Apply")
        self.editor.click("#btn-garment-studio-close")
        self.wait_editor("!garmentStudio.open && document.getElementById('garment-inpaint-overlay').hidden", 5, "Studio closed cleanly")
        self.assertEqual(len(api("/api/plugins/lowpoly/editor/state")["variants"]), 1, "Discarding a new garment must not leave an orphan variant")

        # Re-open "+ Garment" to paint, zoom, preview, and Apply
        self.editor.click("#btn-new-garment")
        self.wait_editor("garmentStudio.open && !!garmentStudio.brush && !document.getElementById('garment-inpaint-overlay').hidden && !uiState.busy", 15, "Garment Inpaint Studio reopened")
        self.assertTrue(self.editor.locator("#garment-studio-panel-host .ps-inpaint-panel").is_visible())
        self.assertTrue(self.editor.locator("#garment-studio-bar-host .ps-inpaint-bar").is_visible())

        # Paint a mask stroke on the canvas -> brush MUST accept strokes and mark pixels visibly
        cv = self.editor.locator("#garment-studio-brush-wrap canvas.ps-pixel-brush-mask")
        box = cv.bounding_box()
        self.assertIsNotNone(box)
        self.assertGreaterEqual(box["width"], 200, f"Garment canvas should be large, got {box}")

        # Wheel zoom off-center (including past stage size) keeps the exact image point anchored under the cursor
        zx, zy = box["x"] + box["width"] * 0.78, box["y"] + box["height"] * 0.25
        u0 = (zx - box["x"]) / box["width"]
        v0 = (zy - box["y"]) / box["height"]
        self.page.mouse.move(zx, zy)
        for _ in range(6):
            self.page.mouse.wheel(0, -120)
        self.page.wait_for_timeout(40)
        box_z = cv.bounding_box()
        self.assertGreater(box_z["width"], box["width"] * 1.8, f"Zoom should scale canvas up: {box} -> {box_z}")
        u1 = (zx - box_z["x"]) / box_z["width"]
        v1 = (zy - box_z["y"]) / box_z["height"]
        self.assertAlmostEqual(u1, u0, delta=0.015, msg=f"Cursor-anchored X drifted: {u0} -> {u1}")
        self.assertAlmostEqual(v1, v0, delta=0.015, msg=f"Cursor-anchored Y drifted: {v0} -> {v1}")
        self.editor.click("#garment-studio-zoom-seg [data-gz='fit']")
        self.page.wait_for_timeout(20)
        cx, cy = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5
        self.page.mouse.move(cx - 20, cy)
        self.page.mouse.down()
        self.page.mouse.move(cx + 20, cy + 12, steps=6)
        self.page.mouse.up()
        self.wait_editor("garmentStudio.hasMask === true", 5, "mask painted on garment studio canvas")

        # Undo/Redo live in the top header (not the bottom bar); Undo clears mask, Redo restores mask
        self.assertEqual(self.editor.locator("#garment-studio-bar-host button:has-text('Undo')").count(), 0)
        self.assertEqual(self.editor.locator("#garment-studio-bar-host button:has-text('Redo')").count(), 0)
        self.editor.locator("#btn-garment-studio-undo").click()
        self.wait_editor("garmentStudio.hasMask === false", 5, "mask stroke undone")
        self.editor.locator("#btn-garment-studio-redo").click()
        self.wait_editor("garmentStudio.hasMask === true", 5, "mask stroke redone")

        # Mock garment-inpaint-preview -> Generate try 1, Reroll try 2, Ctrl+Z undoes inpaint, Redo restores it, Apply
        prev_buf = io.BytesIO()
        Image.new("RGBA", (128, 128), (220, 90, 70, 255)).save(prev_buf, format="PNG")
        prev_b64 = base64.b64encode(prev_buf.getvalue()).decode("ascii")
        preview_calls = []
        def on_prev(route):
            body = route.request.post_data_json
            preview_calls.append(body)
            route.fulfill(json={
                "ok": True, "interrupted": False,
                "preview_b64": prev_b64, "composited_b64": prev_b64, "raw_b64": prev_b64,
                "width": 128, "height": 128, "seed": 100 + len(preview_calls),
            })
        self.page.route("**/api/plugins/lowpoly/tpose/garment-inpaint-preview", on_prev)

        # Remember active outfit deck thumbnail before generating so we verify no live-preview leak
        before_thumb = self.editor_js("document.querySelector('#outfit-deck-grid .outfit-card.active .outfit-card-media img')?.getAttribute('src') || ''")

        # Generate works even with an empty prompt (user can paint and experiment freely before describing clothes)
        self.editor.click("#garment-studio-panel-host button[data-action='inpaint-run']")
        self.wait_editor("garmentStudio.draft?.tries?.length === 1 && !garmentStudio.busy", 10, "try 1 preview ready with empty prompt")
        self.assertEqual(preview_calls[0]["outfit_prompt"], "")
        self.assertEqual(self.editor.locator("#garment-studio-panel-host button[data-action='inpaint-run']").inner_text(), "Reroll")
        after_thumb = self.editor_js("document.querySelector('#outfit-deck-grid .outfit-card.active .outfit-card-media img')?.getAttribute('src') || ''")
        self.assertEqual(after_thumb, before_thumb, "Garment preview must not overwrite the active outfit card's T-pose thumbnail")

        # Now refine prompt, reroll try 2, test Ctrl+Z undoing the generated inpaint and Ctrl+Y redoing it, then switch back to 1/2
        self.editor.fill("#garment-studio-panel-host textarea[data-role='inpaint-prompt']", "cropped denim jacket")
        self.editor.click("#garment-studio-panel-host button[data-action='inpaint-run']")
        self.wait_editor("garmentStudio.draft?.tries?.length === 2 && !garmentStudio.busy", 10, "try 2 preview ready")
        self.assertEqual(preview_calls[1]["outfit_prompt"], "cropped denim jacket")
        self.assertEqual(self.editor.locator("#garment-studio-bar-host .ps-inpaint-bar-try-lbl").inner_text(), "2 / 2")

        # Blur textarea and press Ctrl+Z -> removes try 2; Ctrl+Y -> restores try 2
        self.editor.locator("#garment-studio-stage").click(position={"x": 10, "y": 10})
        self.page.keyboard.press("Control+z")
        self.wait_editor("garmentStudio.draft?.tries?.length === 1", 5, "Ctrl+Z undid the last generated inpaint")
        self.page.keyboard.press("Control+y")
        self.wait_editor("garmentStudio.draft?.tries?.length === 2", 5, "Ctrl+Y redid the generated inpaint")

        self.editor.locator("#garment-studio-bar-host .ps-inpaint-bar-tries button").first.click()
        self.assertEqual(self.editor.locator("#garment-studio-bar-host .ps-inpaint-bar-try-lbl").inner_text(), "1 / 2")

        # Capture 1366x768 screenshot for visual inspection
        ss_dir = Path(ARTIFACTS_DIR) / "garment-studio"
        ss_dir.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(ss_dir / "garment-inpaint-studio-1366x768.png"))

        # Apply creates the garment variant, commits cached preview, and closes studio
        self.editor.click("#btn-garment-studio-apply")
        self.wait_editor("!garmentStudio.open && document.getElementById('garment-inpaint-overlay').hidden && uiState.activeOutfit !== 'default'", 15, "garment created, applied, and studio closed")
        garment_id = self.editor_js("uiState.activeOutfit")
        st = api("/api/plugins/lowpoly/editor/state")["variants"]
        jak = next(o for o in st if o["id"] == garment_id)
        self.assertTrue(jak["has_tpose"])
        self.assertEqual(jak["outfit_prompt"], "cropped denim jacket")
