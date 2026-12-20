"""Browser E2E at 1366x768 for the Plugins modal, plugin details, developer-mode
`Allow AI Plugin Editing` gate, live workbench hot-reload + 1-click `Revert`, and Safe Mode."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import time

from harness import E2ETest, Suite, http


def _save_shot(page, filename: str) -> None:
    shot_dir = os.environ.get("POLYSPRITE_E2E_SHOT_DIR", "").strip()
    if not shot_dir:
        return
    os.makedirs(shot_dir, exist_ok=True)
    page.screenshot(path=os.path.join(shot_dir, filename))


class SafeModeEmptyState(E2ETest):
    def prepare(self):
        http(Suite.base(), "/api/lite/plugins/safe-mode", body={"on": True})
        self.addCleanup(http, Suite.base(), "/api/lite/plugins/safe-mode", body={"on": False})

    def test_safe_mode_empty_state(self):
        self.wait_js("document.querySelector('.shell-empty-text')?.innerText.includes('Leave Safe Mode')")
        self.assertFalse(self.page.is_visible(".shell-empty-actions button:not(#btn-empty-open-plugins)"))


class PluginsDialogE2E(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def _wait_page_text(self, page_id, ok, what, timeout=20.0):
        """Wait for the text of a plugin's page (its own frame, swapped on reload) to pass ok."""
        t0, text = time.time(), ""
        while time.time() - t0 < timeout:
            try:
                url = self.js(f"() => psFrames.list().some((f) => f.id === '{page_id}' && f.ready) ? psFrames.frame('{page_id}').src : ''")
                fr = next((f for f in self.page.frames if url and f.url == url), None)
                text = fr.evaluate("() => document.body.textContent || ''") if fr else ""
                if ok(text):
                    return
            except Exception:
                pass
            time.sleep(0.1)
        raise AssertionError(f"timed out waiting for {what}: {text[:200]!r}")

    def tearDown(self):
        try:
            base = Suite.base()
            http(base, "/api/lite/plugins/safe-mode", body={"on": False})
            http(base, "/api/lite/plugins/disable", body={"name": "live-demo"})
            http(base, "/api/lite/plugins/enable", body={"name": "sprite"})
            http(base, "/api/lite/plugins/ai-editing", body={"on": False})
            for folder in (
                Suite.path("data", "plugins-dev", "live-demo"),
                Suite.path("data", "plugins-dev", ".snapshots", "live-demo"),
                Suite.path("data", "plugins-dev", "sprite"),
                Suite.path("data", "plugins-dev", ".snapshots", "sprite"),
                Suite.path("data", "plugins-dev", "approval-demo"),
                Suite.path("data", "plugins-dev", ".snapshots", "approval-demo"),
            ):
                shutil.rmtree(folder, ignore_errors=True)
        finally:
            super().tearDown()

    def test_plugins_dialog_switch_dev_authoring_hot_reload_revert_and_safe_mode(self):
        self.allow_console(r"409|503")
        self.allow_engine_error(r"was turned off")
        off = http(Suite.base(), "/api/lite/plugins/disable", body={"name": "sprite"})
        self.assertEqual(off.status, 200, off.body)

        # 1. Open Plugins modal -> starts below header.topbar while GPU meter and Bell stay clickable above backdrop
        self.page.click("#btn-open-plugins")
        self.wait_overlay("#plugins-modal-overlay", True)
        self.wait_js(
            "() => document.querySelectorAll('#plugins-list .plugins-row').length >= 4",
            what="plugins list populated",
        )

        chrome = self.js(
            """() => {
              const hdr = document.querySelector("header.topbar")?.getBoundingClientRect();
              const ov = document.getElementById("plugins-modal-overlay")?.getBoundingClientRect();
              const gpu = document.getElementById("btn-gpu-meter");
              const bell = document.getElementById("btn-activity");
              const gr = gpu?.getBoundingClientRect();
              const br = bell?.getBoundingClientRect();
              const topAtGpu = gr ? document.elementFromPoint(gr.left + gr.width / 2, gr.top + gr.height / 2) : null;
              const topAtBell = br ? document.elementFromPoint(br.left + br.width / 2, br.top + br.height / 2) : null;
              return {
                hdrBottom: hdr ? hdr.bottom : 0,
                ovTop: ov ? ov.top : 0,
                gpuOk: !!topAtGpu && (topAtGpu === gpu || gpu.contains(topAtGpu)),
                bellOk: !!topAtBell && (topAtBell === bell || bell.contains(topAtBell)),
              };
            }"""
        )
        self.assertGreaterEqual(chrome["ovTop"], chrome["hdrBottom"] - 1.5, chrome)
        self.assertTrue(chrome["gpuOk"], chrome)
        self.assertTrue(chrome["bellOk"], chrome)

        # 2. Plugin metadata uses plain description, download and author labels before consent.
        titles = self.js(
            "() => Array.from(document.querySelectorAll('#plugins-list .plugins-row-title')).map((e) => e.textContent.trim())"
        )
        for expected in ("2D Sprites", "Palette Engine"):
            self.assertIn(expected, titles, titles)

        # A library says so, and names the plugins that use it.
        shared = self.page.locator("#plugins-list .plugins-row", has_text="2D Shared Code").first
        self.assertEqual(shared.locator(".plugins-src-tag").text_content(), "Library")
        shared.click()
        self.wait_js("() => document.getElementById('plugins-detail')?.textContent.includes('Code used by')",
                     what="library detail pane")
        used_by = self.js("() => document.querySelector('#plugins-detail .plugins-adds li')?.textContent")
        self.assertIn("Concept", used_by)
        _save_shot(self.page, "plugins_library.png")

        self.page.locator("#plugins-list .plugins-row", has_text="2D Sprites").first.click()
        self.wait_js(
            """() => {
              const det = document.getElementById("plugins-detail");
              return !!det && det.textContent.includes("2D Sprites") && det.textContent.includes("Description");
            }""",
            what="2D Sprites detail pane",
        )
        detail = self.js("""() => {
          const pane = document.getElementById("plugins-detail");
          const plugin = pluginsDlgState.plugins.find(p => p.name === "sprite");
          return { text: pane.textContent, author: pane.querySelector(".plugins-author-line")?.textContent,
            expectedAuthor: plugin.author, keys: Object.keys(plugin) };
        }""")
        self.assertNotIn("Capabilities", detail["text"])
        for gone in ("says_it_adds", "downloads", "process_running"):
            self.assertNotIn(gone, detail["keys"])
        self.assertEqual(detail["author"], "Author: " + detail["expectedAuthor"])
        self.assertNotIn("Author claims", detail["text"])
        self.assertNotIn("not verified", detail["text"])
        # what it may use: plain lines, no question
        perms = self.js("() => Array.from(document.querySelectorAll('#plugins-detail .plugins-perms li'))"
                        ".map((e) => e.textContent)")
        self.assertIn("Reads your other projects", perms)

        # Metadata remains text, including markup supplied by a plugin manifest.
        escaped = self.js("""() => {
          const plugin = pluginsDlgState.plugins.find(p => p.name === "sprite");
          const saved = { description: plugin.description, author: plugin.author,
            download_words: plugin.download_words };
          Object.assign(plugin, { description: '<b data-plugin-metadata="description">Description</b>',
            author: '<b data-plugin-metadata="author">Author</b>',
            download_words: '<b data-plugin-metadata="downloads">Downloads</b>' });
          try {
            renderPluginDetail();
            const pane = document.getElementById("plugins-detail");
            return { text: pane.textContent, injectedElements: pane.querySelectorAll("[data-plugin-metadata]").length };
          } finally { Object.assign(plugin, saved); renderPluginDetail(); }
        }""")
        self.assertEqual(escaped["injectedElements"], 0)
        for field, text in (("description", "Description"), ("author", "Author"), ("downloads", "Downloads")):
            self.assertIn(f'<b data-plugin-metadata="{field}">{text}</b>', escaped["text"])
        _save_shot(self.page, "live_plugins_dialog.png")

        removals = []
        self.page.on("request", lambda req: removals.append(req.url) if req.url.endswith("/plugins/remove") else None)
        self.js("""() => {
          const plugin = pluginsDlgState.plugins.find(p => p.name === "sprite");
          requestRemovePlugin({ ...plugin, source: "user" });
        }""")
        self.wait_overlay("#plugins-confirm-overlay", True)
        self.assertFalse(removals)
        _save_shot(self.page, "remove_plugin.png")
        self.page.locator("#plugins-confirm-overlay button", has_text="Cancel").click()

        # 3. Turn on: the switch, nothing to confirm -> on, with what it adds
        self.page.locator("#plugins-detail .plugins-detail-head button", has_text="Turn on").click()
        self.assertTrue(self.js("() => document.getElementById('plugins-confirm-overlay').hidden"))
        self.wait_js(
            """() => pluginsDlgState.plugins.find((p) => p.name === "sprite")?.state === "on"
              && document.getElementById("plugins-detail").textContent.includes("Adds")""",
            timeout=30.0,
            what="2D Sprites turned on",
        )

        # 4. Check More menu -> Developer mode Allow AI Plugin Editing double-lock vs non-dev mode hidden
        dev_mode = bool(self.js("() => !!pluginsDlgState.devMode"))
        self.page.click("#btn-plugins-more")
        self.wait_js("() => !document.getElementById('plugins-more-menu').hidden", what="More menu open")

        if dev_mode:
            ai_state = self.js(
                """() => ({
                  wrapHidden: !!document.getElementById("plugins-ai-editing-wrap")?.hidden,
                  devBtnHidden: !!document.getElementById("btn-plugins-open-dev-folder")?.hidden,
                  checked: !!document.getElementById("chk-plugins-ai-editing")?.checked,
                })"""
            )
            self.assertFalse(ai_state["wrapHidden"], ai_state)
            self.assertFalse(ai_state["devBtnHidden"], ai_state)
            self.assertFalse(ai_state["checked"], ai_state)
            _save_shot(self.page, "live_plugins_more_ai.png")

            # While Allow AI Plugin Editing is unchecked, dev authoring API refuses with 403
            r_locked = http(Suite.base(), "/api/lite/plugins/dev/create", body={"name": "live-demo"})
            self.assertEqual(r_locked.status, 403, r_locked.body)

            # Turn on Allow AI Plugin Editing in the UI
            self.page.click("#plugins-ai-editing-wrap")
            self.wait_js(
                "() => !!pluginsDlgState.aiEditing && !!document.getElementById('chk-plugins-ai-editing').checked",
                what="AI plugin editing enabled",
            )

            # Create dev workbench plugin via HTTP
            r_create = http(
                Suite.base(),
                "/api/lite/plugins/dev/create",
                body={"name": "live-demo", "title": "Live Demo", "template": "workbench", "enable": True},
            )
            self.assertEqual(r_create.status, 200, r_create.body)
            created = r_create.json()
            self.assertTrue(created.get("ok") and created.get("enabled"), created)

            # Close modal, navigate to Extras > Live Demo, and verify starter workbench mounts without reload
            self.page.click("#btn-plugins-close")
            self.wait_overlay("#plugins-modal-overlay", False)
            self.js("() => { window.__e2eNoReloadToken = 'stay-same-page'; return 0; }")
            self.wait_js(
                "() => Array.isArray(psPipe?.manifest?.screens) && psPipe.manifest.screens.some((s) => s.id === 'live_demo')",
                what="live_demo in manifest",
            )
            self.js("() => ps.navigate('live_demo')")
            self.wait_js("uiState.activeMode === 'live_demo'", 20.0, "live_demo shown")
            self._wait_page_text("live-demo.0", lambda t: "Ready" in t, "live_demo v1 mounted")

            # Read workbench.js, patch in LIVE-HOT-RELOADED-V2, write with reload=True -> live hot-reload in place!
            r_read = http(Suite.base(), "/api/lite/plugins/dev/file?name=live-demo&path=ui/workbench.js")
            self.assertEqual(r_read.status, 200, r_read.body)
            orig_js = r_read.json()["content"]
            self.assertIn('ps.ui.status("Ready")', orig_js)
            patched_js = orig_js.replace('ps.ui.status("Ready")', 'ps.ui.status("LIVE-HOT-RELOADED-V2")', 1)

            r_write = http(
                Suite.base(),
                "/api/lite/plugins/dev/file",
                body={"name": "live-demo", "path": "ui/workbench.js", "content": patched_js, "reload": True},
            )
            self.assertEqual(r_write.status, 200, r_write.body)
            wrote = r_write.json()
            self.assertTrue(wrote.get("ok") and wrote.get("reloaded"), wrote)

            self._wait_page_text("live-demo.0", lambda t: "LIVE-HOT-RELOADED-V2" in t, "live_demo hot-reloaded v2 without page reload")
            self.assertEqual(self.js("() => window.__e2eNoReloadToken"), "stay-same-page")

            # Reopen Plugins modal, select Live Demo, verify Revert (1) button & capture screenshot, then click Revert
            self.page.click("#btn-open-plugins")
            self.wait_overlay("#plugins-modal-overlay", True)
            self.wait_js(
                "() => Array.from(document.querySelectorAll('#plugins-list .plugins-row-title')).some((e) => e.textContent.trim() === 'Live Demo')",
                what="Live Demo in plugins list",
            )
            self.page.locator("#plugins-list .plugins-row", has_text="Live Demo").first.click()
            self.wait_js(
                """() => Array.from(document.querySelectorAll('#plugins-detail .plugins-detail-foot button'))
                  .some((b) => b.textContent.trim() === 'Revert (1)')""",
                what="Revert (1) button visible",
            )
            _save_shot(self.page, "live_plugins_dev_revert.png")

            self.page.locator("#plugins-detail .plugins-detail-foot button", has_text="Revert (1)").click()
            self.wait_js(
                """() => {
                  const p = (pluginsDlgState.plugins || []).find((x) => x.name === 'live-demo');
                  const btns = Array.from(document.querySelectorAll('#plugins-detail .plugins-detail-foot button'));
                  return !!p && Number(p.snapshot_count || 0) === 0 && !btns.some((b) => b.textContent.includes('Revert'));
                }""",
                what="Live Demo reverted to snapshot 0",
            )

            # Verify live_demo workbench reverted back to v1 ("Ready")
            self.page.click("#btn-plugins-close")
            self.wait_overlay("#plugins-modal-overlay", False)
            self._wait_page_text("live-demo.0", lambda t: "Ready" in t and "LIVE-HOT-RELOADED-V2" not in t,
                                 "live_demo hot-reloaded back to v1 on revert")
            self.assertEqual(self.js("() => window.__e2eNoReloadToken"), "stay-same-page")

            # Reopen Plugins modal, test Copy to Dev / Restore Bundled on 2D Sprites, then open More menu
            self.page.click("#btn-open-plugins")
            self.wait_overlay("#plugins-modal-overlay", True)
            self.page.locator("#plugins-list .plugins-row", has_text="2D Sprites").first.click()
            self.wait_js(
                """() => Array.from(document.querySelectorAll('#plugins-detail .plugins-detail-foot button'))
                  .some((b) => b.textContent.trim() === 'Copy to Dev')""",
                what="Copy to Dev button visible for 2D Sprites",
            )
            self.page.locator("#plugins-detail .plugins-detail-foot button", has_text="Copy to Dev").click()
            self.wait_js(
                """() => {
                  const p = (pluginsDlgState.plugins || []).find((x) => x.name === 'sprite');
                  const src = document.querySelector('#plugins-detail .plugins-detail-src')?.textContent || '';
                  const btns = Array.from(document.querySelectorAll('#plugins-detail .plugins-detail-foot button'))
                    .map((b) => b.textContent.trim());
                  return !!p && p.source === 'dev' &&
                    src.includes('Developer') && src.includes('overrides bundled') &&
                    btns.includes('Restore Bundled') && !btns.includes('Copy to Dev');
                }""",
                what="2D Sprites forked to dev with Restore Bundled",
            )
            _save_shot(self.page, "live_plugins_copy_to_dev.png")

            self.page.locator("#plugins-detail .plugins-detail-foot button", has_text="Restore Bundled").click()
            self.wait_js(
                """() => {
                  const p = (pluginsDlgState.plugins || []).find((x) => x.name === 'sprite');
                  const src = document.querySelector('#plugins-detail .plugins-detail-src')?.textContent || '';
                  const btns = Array.from(document.querySelectorAll('#plugins-detail .plugins-detail-foot button'))
                    .map((b) => b.textContent.trim());
                  return !!p && p.source === 'bundled' &&
                    src.includes('Built in') &&
                    btns.includes('Copy to Dev') && !btns.includes('Restore Bundled');
                }""",
                what="2D Sprites restored to bundled with Copy to Dev",
            )

            self.page.click("#btn-plugins-more")
            self.wait_js("() => !document.getElementById('plugins-more-menu').hidden", what="More menu reopened")
        else:
            non_dev = self.js(
                """() => ({
                  wrapHidden: !!document.getElementById("plugins-ai-editing-wrap")?.hidden,
                  devBtnHidden: !!document.getElementById("btn-plugins-open-dev-folder")?.hidden,
                  footBtns: Array.from(document.querySelectorAll("#plugins-detail .plugins-detail-foot button"))
                    .map((b) => b.textContent.trim()),
                })"""
            )
            self.assertFalse(non_dev["wrapHidden"], non_dev)
            self.assertTrue(non_dev["devBtnHidden"], non_dev)
            self.assertNotIn("Copy to Dev", non_dev["footBtns"], non_dev)
            r_create = http(Suite.base(), "/api/lite/plugins/dev/create", body={"name": "live-demo"})
            self.assertEqual(r_create.status, 403, r_create.body)
            r_toggle = http(Suite.base(), "/api/lite/plugins/ai-editing", body={"on": True})
            self.assertEqual(r_toggle.status, 200, r_toggle.body)
            http(Suite.base(), "/api/lite/plugins/ai-editing", body={"on": False})

        # 5. Enter Safe Mode -> verify #plugins-safe-chip in top header + #plugins-safe-strip + Leave Safe Mode
        self.page.click("#btn-plugins-toggle-safe")
        self.wait_js(
            """() => !document.getElementById("plugins-safe-chip").hidden &&
              !document.getElementById("plugins-safe-strip").hidden &&
              !document.getElementById("btn-plugins-leave-safe").disabled""",
            what="Safe mode active",
        )
        _save_shot(self.page, "live_plugins_safe.png")

        # 6. Leave Safe Mode -> chip and strip hide cleanly
        self.page.click("#btn-plugins-leave-safe")
        self.wait_js(
            """() => document.getElementById("plugins-safe-chip").hidden &&
              document.getElementById("plugins-safe-strip").hidden""",
            what="Safe mode left cleanly",
        )

    def test_approval_row_and_recovery_with_studio_broken_or_off(self):
        base = Suite.base()
        prefix = "/api/lite/plugins"
        agent = {"X-Polysprite-Actor": "agent"}

        def request(path, body=None, headers=None):
            response = http(base, f"{prefix}{path}", body=body, headers=headers)
            self.assertEqual(response.status, 200, response.body)
            return response.json()

        def plugin(name):
            return next(p for p in request("")["plugins"] if p["name"] == name)

        if not request("")["dev_mode"]:
            self.skipTest("developer mode is required for authoring")
        self.allow_console(r"403|404")
        request("/ai-editing", {"on": True})
        try:
            request("/dev/create", {"name": "approval-demo", "title": "Approval Demo", "template": "workbench"})
            self.page.click("#btn-open-plugins")
            self.wait_overlay("#plugins-modal-overlay", True)
            row = self.page.locator("#plugins-list .plugins-row", has_text="Approval Demo")
            row.locator(".plugins-row-title").click()
            detail = self.page.locator("#plugins-detail")
            footer = detail.locator(".plugins-detail-foot")
            pending = detail.get_by_text("AI changes need your OK", exact=True)
            access = detail.get_by_text("New access it asks for", exact=True)
            row_tag = row.locator(".plugins-src-tag")
            needs_ok = row.get_by_text("Needs OK", exact=True)
            approved_toast = self.page.get_by_text("Approved Approval Demo", exact=True)

            def check_pending(label, snapshot):
                needs_ok.wait_for()
                self.assertEqual(row_tag.inner_text(), "Needs OK")
                self.assertEqual(row.get_by_role("button", name=label).count(), 0)
                pending.wait_for()
                button = footer.get_by_role("button", name=label, exact=True)
                button.wait_for()
                self.assertRegex(button.evaluate("(el) => el.previousElementSibling.textContent"), r"^Revert \(\d+\)$")
                self.assertNotIn(snapshot[:12], detail.inner_text())
                self.assertIsNone(button.get_attribute("title"))
                self.assertIsNone(row_tag.get_attribute("title"))
                return button

            def capture(filename):
                row.evaluate("(el) => el.scrollIntoView({block: 'nearest'})")
                _save_shot(self.page, filename)

            edit = request("/dev/patch", {"name": "approval-demo", "path": "plugin.js",
                "edits": [{"target": "plugin: ctx.me.name", "replacement": "plugin: ctx.me.name, edited: true"}]}, agent)
            self.assertTrue(edit["reloaded"], edit)
            approval = plugin("approval-demo")["approval"]
            self.assertEqual(approval["permissions"], [])
            approve_code = check_pending("Approve AI changes", approval["snapshot"])
            self.assertFalse(access.is_visible())
            capture("f3_plugins_ai_changes.png")
            approve_code.click()
            approved_toast.wait_for()
            needs_ok.wait_for(state="hidden")
            self.assertIsNone(plugin("approval-demo")["approval"])
            approved_toast.wait_for(state="hidden")

            manifest = request("/dev/file?name=approval-demo&path=plugin.toml")["content"]
            edit = request("/dev/file", {"name": "approval-demo", "path": "plugin.toml",
                "content": manifest + '\npermissions = ["library"]\n'}, agent)
            self.assertFalse(edit["reloaded"], edit)
            self.assertTrue(plugin("approval-demo")["loaded"])
            approve_access = check_pending("Approve new access", edit["approval"]["snapshot"])
            access.wait_for()
            detail.get_by_text("Reads your other projects", exact=True).wait_for()
            self.assertEqual(detail.locator(".plugins-perms").get_by_text("Reads your other projects", exact=True).count(), 0)
            capture("f3_plugins_new_access.png")
            approve_access.click()
            approved_toast.wait_for()
            needs_ok.wait_for(state="hidden")
            approve_access.wait_for(state="hidden")
            self.assertIsNone(plugin("approval-demo")["approval"])
            self.assertEqual(row_tag.inner_text(), "Developer folder")
            self.assertFalse(pending.is_visible())
            detail.locator(".plugins-perms").get_by_text("Reads your other projects", exact=True).wait_for()
            approved_toast.wait_for(state="hidden")
            capture("f3_plugins_approved.png")

            # A user-created Studio copy throws at load after being turned off.
            request("/dev/fork", {"name": "studio"})
            request("/dev/file", {"name": "studio", "path": "notes.txt", "content": "Recovery snapshot."})
            request("/disable", {"name": "studio"})
            studio_js = Path(Suite.path("data", "plugins-dev", "studio", "plugin.js"))
            studio_js.write_text('throw new Error("Studio recovery fixture");\n', encoding="utf-8")
            broken = http(base, f"{prefix}/enable", body={"name": "studio"})
            self.assertEqual(broken.status, 400, broken.body)
            self.assertIn("Studio recovery fixture", broken.json()["detail"])
            self.assertFalse(plugin("studio")["loaded"])
            self.assertIn("Studio recovery fixture", plugin("studio")["problem"])
            request("/ai-editing", {"on": False})

            studio = self.page.locator("#plugins-list .plugins-row").filter(has=self.page.get_by_text("Studio", exact=True))
            studio.locator(".plugins-row-title").click()
            self.page.get_by_role("button", name="Revert (1)").click()
            self.wait_until(lambda: plugin("studio")["loaded"], what="Studio recovered from the shell")
            self.page.click("#btn-plugins-more")
            self.page.click("#btn-plugins-toggle-safe")
            self.wait_until(lambda: request("")["safe_mode"]["on"], what="safe mode with Studio off")
            self.page.click("#btn-plugins-leave-safe")
            self.wait_until(lambda: plugin("studio")["loaded"], what="Studio reloaded on leaving safe mode")

            request("/disable", {"name": "studio"})
            self.page.get_by_role("button", name="Restore Bundled").click()
            self.wait_until(lambda: plugin("studio")["source"] == "bundled", what="original restored while Studio is off")
        finally:
            http(base, f"{prefix}/safe-mode", body={"on": False})
            http(base, f"{prefix}/dev/unfork", body={"name": "studio"})
            http(base, f"{prefix}/enable", body={"name": "studio"})
