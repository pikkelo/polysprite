"""Browser E2E at 1366x768 for JavaScript plugins' UI (page API 1.0, plugin_frames.js, frame/ps_frame.js)
with the probe plugin (fixtures/plugins/probe: one page in every slot):
- Top-level screens (screen.view, screen.workbench) run in opaque-origin sandboxed iframes with strict CSP,
  forged/foreign request refusal, key forwarding, workers/WASM, and binary action args.
- Workbench extensions (step.card, step.body, 3d.rail, tool.options) mount directly inside the sandboxed 3D
  screen in open Shadow DOM with native layout/sizing, hot reload, pending edits through Apply, and direct
  in-process ps.viewer."""

from __future__ import annotations

import os
import re
import shutil
import threading
import time

from harness import E2ETest, Suite, http, ws_import

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "plugins", "probe")
SHOTS = os.environ.get("POLYSPRITE_FRAME_SHOTS", "").strip()
CARD, BODY, TOOL, OPTS, VIEW, BENCH, PANEL = (f"probe.{i}" for i in range(7))


def dev_folder():
    return Suite.path("data", "plugins-dev", "probe")


class _DirectExt:
    """Thin helper over a direct Shadow DOM extension mounted inside the 3D frame."""

    def __init__(self, editor, page_id):
        self.editor = editor
        self.page_id = page_id
        self.host = editor.locator(f'.ps-ext-host[data-extension-id="{page_id}"]')

    def evaluate(self, expr, arg=None):
        src = expr.strip()
        is_fn = bool(re.match(r"^(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>|^(?:async\s+)?function\b", src))
        if is_fn:
            js = f"""([id, arg]) => {{
                const entry = directExtensions.get(id);
                const root = entry.shadow;
                const ps = entry.extPs;
                const probe = entry.mountRoot.__probe;
                const fn = ({src});
                return fn(arg);
            }}"""
        else:
            js = f"""([id]) => {{
                const entry = directExtensions.get(id);
                const root = entry.shadow;
                const ps = entry.extPs;
                const probe = entry.mountRoot.__probe;
                return ({src});
            }}"""
        return self.editor.evaluate(js, [self.page_id, arg])


class FramesTest(E2ETest):
    dev = True  # the fixture plugin lives in data/plugins-dev
    needs_mesh = False
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        shutil.rmtree(dev_folder(), ignore_errors=True)
        shutil.copytree(FIXTURE, dev_folder())
        out = http(Suite.base(), "/api/lite/plugins/reload", body={})
        assert out.status == 200, out.json()
        out = http(Suite.base(), "/api/lite/plugins/enable", body={"name": "probe"})
        assert out.status == 200, out.json()
        if self.needs_mesh:
            ws_import()

    def tearDown(self):
        try:
            http(Suite.base(), "/api/lite/plugins/disable", body={"name": "probe"})
            shutil.rmtree(dev_folder(), ignore_errors=True)
        finally:
            super().tearDown()

    # ---- helpers

    def frame(self, page_id, timeout=20.0):
        """The Playwright frame of a top-level screen page, once it said it's ready."""
        self.wait_js(f"psFrames.list().some((f) => f.id === '{page_id}' && f.ready)", timeout, f"{page_id} ready")
        url = self.js(f"psFrames.frame('{page_id}').src")
        for _ in range(100):
            for f in self.page.frames:
                if f.url == url:
                    return f
            time.sleep(0.05)
        raise AssertionError(f"no frame for {page_id}")

    def ext(self, page_id, timeout=20.0):
        """The direct Shadow DOM extension mounted inside the 3D workbench frame."""
        self.wait_editor(f"!!directExtensions.get('{page_id}')?.mountRoot?.__probe", timeout, f"{page_id} mounted")
        return _DirectExt(self.editor, page_id)

    def fwait(self, target, expr, timeout=10.0, what=None):
        t0 = time.time()
        while True:
            try:
                v = target.evaluate(expr)
                if v:
                    return v
            except Exception:
                pass
            if time.time() - t0 > timeout:
                raise AssertionError(f"timed out waiting for {what or expr}")
            time.sleep(0.05)

    def ev(self, target, expr):
        """evaluate(expr) that fails instead of waiting forever on a promise that never settles."""
        if isinstance(target, _DirectExt):
            return target.evaluate(f"""() => Promise.race([Promise.resolve().then(() => ({expr})),
                new Promise((_, no) => setTimeout(() => no(new Error({expr!r} + ' had no answer')), 15000))])""")
        return target.evaluate(f"""() => Promise.race([Promise.resolve().then(() => ({expr})),
            new Promise((_, no) => setTimeout(() => no(new Error({expr!r} + ' had no answer')), 15000))])""")

    def shot(self, name):
        if SHOTS:
            os.makedirs(SHOTS, exist_ok=True)
            self.page.screenshot(path=os.path.join(SHOTS, name))

    def open_card(self):
        self.open_stage_card("card-step-probe.step")
        self.wait_editor(f"directExtensions.get('{CARD}')?.host.getBoundingClientRect().height > 10", 10, "the card host sized")

    def card_height(self):
        return self.editor_js(f"directExtensions.get('{CARD}').host.getBoundingClientRect().height")


class SteamKeyboard(FramesTest):
    def test_only_text_clicks_ask_for_the_keyboard_on_a_deck(self):
        engine = Suite.engine
        route = "/api/open-steam-keyboard"

        def count():
            return self.requests.count(("POST", Suite.base() + route))

        def fields(page):
            page.evaluate("""() => {
                const box = document.createElement("div");
                box.popover = "manual";
                box.style.inset = "auto auto 0 0";
                box.innerHTML = '<textarea id="typing"></textarea><input type="range"><button>Click</button>';
                document.body.append(box);
                box.showPopover();
            }""")
            return page.locator("#typing")

        def general():
            self.page.click("#btn-open-models")
            self.page.click("#settings-tab-general")
            return self.page.locator("#settings-steam-keyboard")

        self.assertTrue(general().is_hidden())
        self.page.click("#btn-close-models")
        fields(self.page).click()
        self.assertEqual(count(), 0)

        previous = engine.extra_env

        def restore():
            engine.extra_env = previous
            engine.restart()

        self.context.close()
        self.addCleanup(restore)
        engine.extra_env = {**previous, "POLYSPRITE_STEAM_DECK": "1"}
        engine.restart()
        self.reload_app()
        text = fields(self.page)
        self.wait_js("document.getElementById('settings-steam-keyboard').checked")
        text.focus()
        self.page.locator("#typing + input").click()
        self.page.locator("#typing ~ button").click()
        self.assertEqual(count(), 0)
        with self.page.expect_response("**" + route) as opened:
            text.click()
        self.assertTrue(opened.value.ok)
        self.assertEqual(count(), 1)
        self.js("() => { ps.navigate('probe_view'); }")
        field = fields(self.frame(VIEW))
        with self.page.expect_response("**" + route):
            field.click()
        self.assertEqual(count(), 2)

        def toggle():
            keyboard = general()
            self.shot("steam-keyboard-on.png" if keyboard.is_checked() else "steam-keyboard-off.png")
            with self.page.expect_response(lambda r: r.url.endswith("/api/lite/settings") and r.request.method == "POST") as saved:
                keyboard.click()
            self.assertTrue(saved.value.ok)
            self.page.click("#btn-close-models")

        toggle()
        text.click()
        field.click()
        toggle()
        self.assertEqual(count(), 2)


class FrameSandbox(FramesTest):
    needs_mesh = True

    def test_frames_are_sandboxed_sized_and_refuse_what_isnt_theirs(self):
        self.allow_console(r"Content Security Policy|violates the following")
        self.goto_3d()
        self.open_card()
        card = self.ext(CARD)

        # Direct Shadow DOM extensions run inside the sandboxed 3D frame; top-level screens are outer iframes.
        info = self.js("""() => ({
            frames: psFrames.list().map((x) => x.id).sort(),
            direct: psFrames.directExtensions('3d').map((x) => x.id).sort(),
            floating: document.querySelectorAll('#studio-stage > .ps-workbench-extension').length,
        })""")
        self.assertEqual(info["floating"], 0)
        self.assertEqual([x for x in info["frames"] if x.startswith("probe.")], sorted([VIEW, BENCH]))
        self.assertEqual([x for x in info["direct"] if x.startswith("probe.")], sorted([CARD, BODY, TOOL, OPTS, PANEL]))
        self.assertEqual(self.editor_js("document.querySelector('#card-step-texture .probe-body') === null"), True)
        self.assertTrue(self.editor_js(f"!!directExtensions.get('{BODY}')?.shadow.querySelector('.probe-body')"))

        # The host 3D screen iframe carries the opaque-origin sandbox & strict CSP.
        host_info = self.js("""() => {
            const f = psFrames.list().find((x) => x.screen === '3d');
            const el = f && psFrames.frame(f.id);
            return el ? { sandbox: el.getAttribute('sandbox'), src: el.getAttribute('src') } : null;
        }""")
        self.assertIsNotNone(host_info)
        self.assertIn("allow-scripts", host_info["sandbox"])
        self.assertNotIn("allow-same-origin", host_info["sandbox"])
        self.assertTrue(host_info["src"].startswith("/api/lite/ui/f/"), host_info)
        res = self.page.request.get(Suite.base() + host_info["src"])
        csp = res.headers.get("content-security-policy", "")
        for want in ("sandbox allow-scripts", "connect-src 'none'", "worker-src blob:", "'wasm-unsafe-eval'", "default-src 'none'"):
            self.assertIn(want, csp)
        self.assertNotIn("'unsafe-eval'", csp)

        # Opaque origin inside the 3D screen: no fetches, no parent.document, no non-blob Workers.
        self.assertEqual(self.editor_js("fetch('/api/lite/state').then(() => 'ok', () => 'blocked')"), "blocked")
        self.assertEqual(self.editor_js("(() => { try { return parent.document ? 'open' : 'x'; } catch (e) { return 'blocked'; } })()"), "blocked")
        self.assertEqual(self.editor_js("(() => { try { new Worker('x.js'); return 'ok'; } catch (e) { return 'blocked'; } })()"), "blocked")
        self.assertEqual(card.evaluate("ps.version"), "1.0")
        self.assertEqual(card.evaluate("ps.frame.plugin"), "probe")

        # Its own action; never another's, a core one, settings or a foreign edit.
        self.assertEqual(self.ev(card, "probe.call('probe.echo', { text: 'hi' })"), {"ok": {"echo": "hi", "size": 0}})
        self.assertEqual(self.ev(card, "probe.call('project.new', {})")["code"], "forbidden")
        # An action declared long: true runs as a job, also when its extension calls it.
        self.js("() => { window.probeJobs = []; psHost.jobs.onChange(() => psHost.jobs.list('plugin:probe').forEach((j) => probeJobs.push(j.label))); return 0; }")
        self.assertEqual(self.ev(card, "probe.call('probe.slow', {})"), {"ok": {"long": True}})
        self.assertIn("Slow probe", self.js("probeJobs"))
        self.assertEqual(self.ev(card, "probe.call('/api/lite/plugins/disable', {})")["code"], "forbidden")
        self.assertEqual(self.ev(card, "probe.foreignEdit()"), "forbidden")

        # Forged request on a top-level screen frame (probe_view) for another slot's op / unknown op.
        view = self.frame(VIEW)
        forged = view.evaluate("""(ops) => Promise.all(ops.map((op, i) => new Promise((resolve) => {
            const id = 9000 + i;
            const on = (e) => { if (e.data && e.data.t === 'res' && e.data.id === id) { removeEventListener('message', on); resolve(e.data.ok ? 'ok' : e.data.error.code); } };
            addEventListener('message', on);
            parent.postMessage({ v: 2, t: 'req', id, op, items: [] }, '*');
        })))""", ["wb.toolbar", "files.delete"])
        self.assertEqual(forged, ["bad_request", "bad_request"])

        # Assets: the project's, not the app's state nor another project's without the permission.
        self.assertGreater(self.ev(card, "ps.assets.bytes('/api/plugins/lowpoly/asset/variant/uv_mesh.glb?variant=default').then((b) => b.byteLength)"), 1000)
        for bad in ("/api/lite/state", "/api/settings/heuristics", "/api/lite/library/projects/x/thumb", "/api/lite/../settings"):
            self.assertEqual(self.ev(card, f"ps.assets.bytes('{bad}').then(() => 'ok', (e) => e.code)"), "forbidden", bad)
        # A message from the studio page itself isn't a frame's.
        self.js("() => { window.postMessage({ v: 2, t: 'ev', ev: 'toast', text: 'forged' }, '*'); return 0; }")
        time.sleep(0.2)
        self.assertNotIn("forged", self.js("Array.from(document.querySelectorAll('#toast-stack .toast')).map((t) => t.textContent).join('|')"))

        # Native DOM sizing: the Shadow DOM card grows and shrinks immediately with its content.
        h0 = self.card_height()
        self.assertGreater(h0, 10)
        card.evaluate("probe.grow(12)")
        self.wait_until(lambda: self.card_height() > h0 + 100, 5, "the card grew")
        h1 = self.card_height()
        samples = []
        for _ in range(4):
            time.sleep(0.05)
            samples.append(self.card_height())
        self.assertEqual(set(samples), {h1}, "the card's height moves on its own")
        card.evaluate("probe.shrink()")
        self.wait_until(lambda: abs(self.card_height() - h0) < 1, 5, "the card shrank")
        self.editor_js("() => { document.getElementById('card-step-probe.step').scrollIntoView({ block: 'end' }); return 0; }")
        time.sleep(0.15)
        self.shot("card.png")

        # Keys: studio shortcuts typed in the focused host frame reach the studio (untrusted); typing in a field stays in the frame.
        host_id = self.js("psFrames.list().find((x) => x.screen === '3d').id")
        self.js("() => { window.__keys = []; document.addEventListener('keydown', (e) => window.__keys.push([e.key, e.isTrusted])); return 0; }")
        self.js(f"() => {{ psFrames.frame('{host_id}').focus(); return 0; }}")
        self.wait_js(f"document.activeElement === psFrames.frame('{host_id}')", 5, "the host frame focused")
        self.page.keyboard.press("s")
        self.wait_js("window.__keys.some((k) => k[0] === 's')", 5, "the key forwarded")
        self.assertEqual(self.js("window.__keys.find((k) => k[0] === 's')[1]"), False)
        # Typing in a select inside the extension's Shadow DOM stays in the frame (doesn't trigger studio shortcut).
        card.evaluate("root.querySelector('select').focus()")
        self.page.keyboard.press("j")
        time.sleep(0.2)
        self.assertFalse(self.js("window.__keys.some((k) => k[0] === 'j')"))
        # A frame without the focus can't send keys.
        self.js("() => { document.activeElement.blur(); window.__keys = []; return 0; }")
        view.evaluate("parent.postMessage({ v: 2, t: 'ev', ev: 'key', key: 'z', ctrl: true }, '*')")
        time.sleep(0.2)
        self.assertEqual(self.js("window.__keys.length"), 0)
        # Toasts
        card.evaluate("ps.toast('From the probe')")
        self.wait_js("Array.from(document.querySelectorAll('#toast-stack .toast')).some((t) => t.textContent.includes('From the probe'))", 5, "toast")


class FramePlaces(FramesTest):
    needs_mesh = True

    def test_the_panel_under_the_view_is_as_high_as_what_it_shows(self):
        self.goto_3d()
        panel = self.ext(PANEL)
        heights = lambda: self.editor_js("""() => ['.viewport-stage', '#view-panel', '#touchup-panel'].map(
            (s) => document.querySelector(s).getBoundingClientRect().height)""")
        view, height, bar = heights()
        self.assertEqual(height, 0)
        panel.evaluate("probe.show(true)")
        self.wait_until(lambda: heights()[1] > 40, 5, "the panel opened")
        self.assertAlmostEqual(sum(heights()), view + bar, delta=1)
        self.assertEqual(heights()[2], bar)
        self.wait_editor("document.querySelector('#viewport > canvas').clientHeight === document.getElementById('viewport').clientHeight", 5, "the view fits above it")
        panel.evaluate("probe.show(false)")
        self.wait_until(lambda: heights() == [view, 0, bar], 5, "the view has its size back")

    def test_a_step_page_turns_its_header_button_off(self):
        self.goto_3d()
        self.open_card()
        card = self.ext(CARD)
        button = self.editor.locator("[id='btn-step-probe.step']")
        self.assertTrue(button.is_enabled())
        card.evaluate("probe.handle.mainDisabled(true)")
        self.assertTrue(button.is_disabled())
        self.ev(card, "ps.runJob('Echo', 'probe.echo', { text: 'x' })")
        self.wait_editor("!uiState.busy", 5)
        self.assertTrue(button.is_disabled(), "a job's end leaves it off")
        card.evaluate("probe.handle.mainDisabled(false)")
        self.assertTrue(button.is_enabled())


class FramePending(FramesTest):
    needs_mesh = True

    def test_pending_edit_goes_through_apply_and_turning_off_drops_frames_and_edits(self):
        self.goto_3d()
        self.open_card()
        card = self.ext(CARD)
        self.assertTrue(self.ev(card, "probe.note(5)"))
        self.wait_js("psHost.pendingCount('probe/') === 1", 5, "the edit pending")
        self.assertEqual(self.edit_pending_text(), "1 change")
        self.fwait(card, "ps.pending.count() === 1", 5, "the extension's count")
        self.assertIn("show:5", card.evaluate("probe.log"))
        # Apply asks the host for the extension edit's arguments; the server runs the plugin's own action.
        self.assertEqual(self.js("psPendingAllKeys()"), ["probe/note"])
        self.editor.click("#btn-save-edits")
        self.wait_js("psHost.pendingCount('probe/') === 0", 20, "applied")
        self.wait_js("(uiState.lastSnapshot?.ext?.probe?.note ?? uiState.lastSnapshot?.project?.ext?.probe?.note ?? uiState.lastSnapshot?.meta?.plugins?.probe?.note) === 5", 10, "the note saved")
        self.wait_editor("!uiState.busy", 20, "Apply done")
        self.wait_mesh_loaded()
        time.sleep(0.3)
        # Another edit, then the plugin goes off: its frames, direct extensions, tool and edit go with it.
        self.assertTrue(self.ev(card, "probe.note(7)"))
        self.wait_js("psHost.pendingCount('probe/') === 1", 5, "the second edit")
        out = http(Suite.base(), "/api/lite/plugins/disable", body={"name": "probe"})
        self.assertEqual(out.status, 200)
        self.wait_js("!psFrames.list().some((f) => f.owner === 'plugin:probe') && !psFrames.directExtensions('3d').some((e) => e.plugin === 'probe')", 20, "frames and extensions gone")
        self.wait_editor("!directExtensions.has('probe.0') && !document.querySelector('[data-tool=\"ps:probe.tool\"]')", 10, "direct hosts and rail button removed")
        self.assertEqual(self.js("psHost.pendingCount('probe/')"), 0)
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount().count"), 0)
        self.assertEqual(self.edit_pending_text(), "No changes")

    def test_a_job_that_changed_the_project_updates_the_page_state_without_a_snapshot(self):
        self.goto_3d()
        self.open_card()
        card = self.ext(CARD)
        self.ev(card, "ps.runJob('Note', 'probe.note', { value: 9 }, { syncState: false })")
        self.wait_until(lambda: self.ev(card, "JSON.stringify(ps.state.get()).includes('\"note\":9')"), 10, "the page's state holds the note")


class FrameHotReload(FramesTest):
    def test_a_saved_page_file_swaps_its_extension(self):
        self.goto_3d(wait_mesh=self.needs_mesh)
        self.open_card()
        self.ext(CARD)
        rev = self.editor_js(f"directExtensions.get('{CARD}').loadedRev")
        h0 = self.card_height()
        path = os.path.join(dev_folder(), "ui", "card.js")
        with open(path, "a", encoding="utf-8") as f:
            f.write("\nwindow.probeReloaded = true;\n")
        self.wait_editor(f"directExtensions.get('{CARD}')?.loadedRev !== '{rev}' && window.probeReloaded === true", 30, "the reloaded extension")
        self.assertEqual(self.editor_js(f"document.querySelectorAll('.ps-ext-host[data-extension-id=\"{CARD}\"]').length"), 1)
        self.assertLess(abs(self.card_height() - h0), 2, f"the card jumped: {h0} -> {self.card_height()}")


class FrameScreens(FramesTest):
    def test_view_and_workbench_screens(self):
        # the view screen: the frame draws what it is shown, with its toggle in the edit bar
        self.js("() => { ps.navigate('probe_view'); return 0; }")
        view = self.frame(VIEW)
        self.fwait(view, "window.probeDraws.length > 0", 10, "a draw")
        self.wait_js("Array.from(document.querySelectorAll('#panel-probe_view .xs-toggles button')).some((b) => b.textContent.trim() === 'Grid')", 5, "the Grid toggle")
        # the workbench: toolbar from data, edits with undo, apply, and the 3D view paused while it shows
        self.goto_3d(wait_mesh=self.needs_mesh)
        self.js("() => { ps.navigate('probe_bench'); return 0; }")
        bench = self.frame(BENCH)
        self.fwait(bench, "probeLog.includes('show')", 10, "shown")
        self.wait_editor("LiteViewer.isSuspended()", 5, "the 3D view paused")
        bar = "#panel-probe_bench .wb-toolbar"
        self.wait_js(f"!!document.querySelector('{bar} [data-wb-item=\"bump\"]')", 5, "the toolbar")
        self.assertEqual(self.page.text_content(f"{bar} [data-wb-item='note']").strip(), "Ready")
        self.shot("workbench.png")
        self.page.click(f"{bar} [data-wb-item='bump']")
        self.fwait(bench, "probeValue().value === 1", 5, "bumped")
        pending = "#panel-probe_bench .xs-edit .edit-pending, #panel-probe_bench .xs-edit [class*='pending']"
        self.wait_js(f"(document.querySelector(\"{pending}\")?.textContent || '').includes('1 change')", 5, "1 change")
        self.page.locator(f"{bar} [data-wb-item='side'] button", has_text="Back").click()
        self.fwait(bench, "probeLog.includes('side:b')", 5, "segmented reported")
        # Undo / Redo through the screen's history (the frame's own steps)
        self.blur()
        self.page.keyboard.press("Control+z")
        self.fwait(bench, "probeValue().value === 0", 5, "undone")
        self.page.keyboard.press("Control+y")
        self.fwait(bench, "probeValue().value === 1", 5, "redone")
        # Apply runs the frame's apply
        self.page.locator("#panel-probe_bench .xs-edit button", has_text="Apply").click()
        self.fwait(bench, "probeValue().applied === 1", 10, "applied")
        # Esc goes to the frame only while it has a selection
        bench.evaluate("probeSelect(true)")
        time.sleep(0.2)
        self.blur()
        self.page.keyboard.press("Escape")
        self.fwait(bench, "probeLog.includes('escape')", 5, "escape handed over")
        # leaving: hidden, the 3D view back
        self.goto_3d(wait_mesh=self.needs_mesh)
        self.fwait(bench, "probeLog.includes('hide')", 5, "hidden")
        self.wait_editor("!LiteViewer.isSuspended()", 5, "the 3D view back")


class FrameErrors(FramesTest):
    def prepare(self):
        self.started = int(time.time() * 1000)
        self.folder = Suite.path("data", "plugins-dev", "thrower")
        shutil.rmtree(self.folder, ignore_errors=True)
        shutil.copytree(os.path.join(os.path.dirname(FIXTURE), "thrower"), self.folder)
        assert http(Suite.base(), "/api/lite/plugins/reload", body={}).status == 200
        assert http(Suite.base(), "/api/lite/plugins/enable", body={"name": "thrower"}).status == 200
        assert http(Suite.base(), "/api/lite/plugins/ai-editing", body={"on": True}).status == 200
        self.allow_console(r"opts\.draw is required|rejected on purpose")

    def tearDown(self):
        try:
            http(Suite.base(), "/api/lite/plugins/ai-editing", body={"on": False})
            http(Suite.base(), "/api/lite/plugins/disable", body={"name": "thrower"})
            shutil.rmtree(self.folder, ignore_errors=True)
        finally:
            E2ETest.tearDown(self)

    def logged(self):
        # The server's log keeps earlier tests' lines: only this test's count, from before its page opened.
        job = http(Suite.base(), "/api/lite/jobs", body={"action": "call_action",
                   "args": {"name": "plugin.logs", "args": {"name": "thrower", "since": self.started}}}).json()
        while job.get("status") in ("queued", "running"):
            job = http(Suite.base(), f"/api/lite/jobs/{job['job_id']}?wait=10").json()
        self.assertEqual(job["status"], "succeeded", job)
        return job["result"]["lines"]

    def test_an_action_print_a_failed_mount_and_a_rejection_reach_plugin_logs(self):
        self.assertEqual(http(Suite.base(), "/api/plugins/thrower/say", body={}).status, 200)
        self.js("() => { ps.navigate('thrower_view'); return 0; }")
        self.wait_until(lambda: sum(1 for l in self.logged() if l["source"] == "page thrower.0") >= 2, 15, "the page's errors")
        lines = self.logged()
        said = [l for l in lines if l["message"] == "said hello"]
        self.assertEqual([l["source"] for l in said], ["actions/thrower.say/run"])
        page = [l["message"] for l in lines if l["source"] == "page thrower.0"]
        self.assertTrue(any("rejected on purpose" in m for m in page), page)
        mount = [m for m in page if "opts.draw is required" in m]
        self.assertTrue(mount and "page.js:2" in mount[0], page)
        self.assertNotIn("/api/lite/ui/f/", "".join(page))


class FrameInspect(FramesTest):
    def prepare(self):
        self.folder = Suite.path("data", "plugins-dev", "inspector")
        shutil.rmtree(self.folder, ignore_errors=True)
        shutil.copytree(os.path.join(os.path.dirname(FIXTURE), "inspector"), self.folder)
        assert http(Suite.base(), "/api/lite/plugins/reload", body={}).status == 200
        assert http(Suite.base(), "/api/lite/plugins/enable", body={"name": "inspector"}).status == 200
        assert http(Suite.base(), "/api/lite/plugins/ai-editing", body={"on": True}).status == 200
        self.allow_console(r"broken on purpose|Unexpected token")

    def tearDown(self):
        try:
            http(Suite.base(), "/api/lite/plugins/ai-editing", body={"on": False})
            http(Suite.base(), "/api/lite/plugins/disable", body={"name": "inspector"})
            shutil.rmtree(self.folder, ignore_errors=True)
        finally:
            E2ETest.tearDown(self)

    def inspect(self, **args):
        # The job call waits for the answer, and the browser must keep running meanwhile: wait through the page.
        body = {"action": "call_action", "args": {"name": "plugin.inspect", "args": {"name": "inspector", **args}}}
        sent = {}
        call = threading.Thread(target=lambda: sent.update(job=http(Suite.base(), "/api/lite/jobs", body=body).json()))
        call.start()
        self.wait_until(lambda: not call.is_alive(), 40, "the inspection")
        job = sent["job"]
        self.assertEqual(job["status"], "succeeded", (args, job))
        return job["result"]

    def button(self, seen, label):
        rows = [row for row in seen["outline"] if row["role"] == "button" and row["label"] == label]
        self.assertTrue(rows, seen)
        return rows[0]

    def test_a_page_is_seen_before_and_after_a_click_and_a_failing_page_reports_why(self):
        before = self.inspect(page="inspector.0")
        self.assertTrue(before["mounted"], before)
        self.assertFalse(self.button(before, "Run")["disabled"])
        picture = http(Suite.base(), before["images"][0]["url"])
        self.assertEqual((picture.status, picture.body[:4]), (200, b"\x89PNG"))
        after = self.inspect(page="inspector.0", click=["Run"], wait_ms=300)
        self.assertTrue(self.button(after, "Run")["disabled"], after)
        self.assertIn("Done", [row["label"] for row in after["outline"] if row["role"] == "text"])
        running = self.inspect(page="inspector.0", click=["Run", "Start job"], wait_ms=0)
        self.assertEqual([c["label"] for c in running["clicked"]], ["Run", "Start job"])
        self.assertTrue(self.button(running, "Start job")["disabled"], running)
        self.assertIn("Job running", [row["label"] for row in running["outline"] if row["role"] == "text"])
        broken = self.inspect(page="inspector.1")
        self.assertFalse(broken["mounted"], broken)
        self.assertTrue(any("broken on purpose" in e["message"] and "broken.js" in e["message"] for e in broken["errors"]), broken)
        # An extension page (an ES module its host mounts) is seen the same way.
        side = self.inspect(page="inspector.2", click=["Run"], wait_ms=300)
        self.assertTrue(side["mounted"], side)
        self.assertEqual(side["errors"], [])
        self.button(side, "Done")
        for source, message in (("export function mount() {\n  throw new Error('broken on purpose');\n}\n", "broken on purpose"),
                                ("export function mount() {\n  return );\n}\n", "Unexpected token")):
            with open(os.path.join(self.folder, "ui", "side.js"), "w", encoding="utf-8") as script:
                script.write(source)
            assert http(Suite.base(), "/api/lite/plugins/reload", body={}).status == 200
            side = self.inspect(page="inspector.2")
            self.assertFalse(side["mounted"], side)
            self.assertTrue(any(message in e["message"] and "side.js:2:" in e["message"] for e in side["errors"]), side)
        self.assertEqual(self.js("() => document.getElementById('ps-inspect-park').children.length"), 0)


class FrameBinary(FramesTest):
    def test_workers_wasm_a_bundled_glb_and_binary_arguments(self):
        self.allow_console(r"status of 404")  # ui/nothing.glb
        self.js("() => { ps.navigate('probe_bench'); return 0; }")
        bench = self.frame(BENCH)
        self.fwait(bench, "probeLog.includes('show')", 10, "shown")
        # a Worker from a blob: runs, compiles WebAssembly, and can't reach the network either
        got = self.ev(bench, f"probeWorker({Suite.base()!r})")
        self.assertEqual(got, {"twice": 42, "add": 22, "net": "blocked"})
        # WebAssembly from the plugin's own ui/ folder
        self.assertEqual(self.ev(bench, "probeWasm()"), 5)
        # a bundled .glb in Stage3D (its embedded texture through a blob: URL)
        self.assertEqual(self.ev(bench, "probeGlb()"), {"tris": 1, "map": True})
        # not another plugin's files, nor the kit, through the plugin's own path form
        for bad in ("ui/../plugin.js", "ui/.hidden", "plugin.js", "/api/lite/ui/f/x/p/example/ui/card.js"):
            self.assertEqual(self.ev(bench, f"ps.assets.bytes({bad!r}).then(() => 'ok', (e) => e.code)"), "forbidden", bad)
        self.assertEqual(self.ev(bench, "ps.assets.bytes('ui/nothing.glb').then(() => 'ok', (e) => e.code)"), "not_found")
        # ArrayBuffers and typed arrays to its own action, bytes back as ArrayBuffers
        got = self.ev(bench, "probeFlip(300000)")
        self.assertEqual(got, {"n": 300000, "buffer": True, "first": (300000 - 1) % 251, "last": 0, "view": (300000 - 1) % 251,
                               "more": [2, "x"]})
        self.assertEqual(self.ev(bench, "probeFlipJob()"), [3, 2, 1])
        self.assertEqual(self.ev(bench, "probeFlipTooBig()"), "too_big")
        self.goto_3d(wait_mesh=self.needs_mesh)


class FrameViewer(FramesTest):
    needs_mesh = True

    def test_tool_options_and_the_3d_view_channel(self):
        self.goto_3d()
        tool = self.ext(TOOL)
        self.editor.click('[data-tool="ps:probe.tool"]')
        self.fwait(tool, "probe.log.includes('select')", 5, "selected")
        self.wait_editor(f"!directExtensions.get('{TOOL}').host.hidden && directExtensions.get('{TOOL}').host.getBoundingClientRect().width > 40", 5, "the options row host shown")
        self.assertEqual(self.editor.text_content("#touchup-tool-name").strip(), "Probe")
        self.shot("tool-options.png")
        # a stamp brush: its strokes come back directly in-process
        self.assertEqual(self.ev(tool, "probe.stamp()"), "mask")
        self.wait_editor("LiteViewer.getStamps('probe.mask') !== undefined", 5, "the layer")
        self.assertTrue(self.ev(tool, "probe.brush.activate()"))
        self.wait_editor("uiState.editTool === 'stamp' && LiteViewer.activeStampLayer() === 'probe.mask'", 5, "stamp on")
        self.editor_js("() => { LiteViewer.setBrushOptions({ size: 60, mirrorX: false }); return 0; }")
        self.center_stroke(dx=30, oy=-40)
        self.fwait(tool, "probe.strokes.length === 1 && probe.strokes[0][1] > 0", 5, "the stroke")
        self.assertGreater(self.ev(tool, "probe.brush.get().length"), 0)
        # a surface brush with modeKeys: Ctrl swaps the mode for a stroke; texels arrive as Int32Arrays
        self.assertEqual(self.ev(tool, "probe.surface()"), "surf")
        self.assertTrue(self.ev(tool, "probe.surf.activate()"))
        self.wait_editor("uiState.editTool === 'surface' && LiteViewer.activeSurfaceBrush() === 'probe.surf'", 5, "surface on")
        self.center_stroke(dx=30, oy=-40)
        self.fwait(tool, "probe.surfStrokes.length === 1", 5, "the surface stroke")
        self.assertEqual(self.ev(tool, "probe.surfStrokes[0].mode"), "erase")
        self.assertTrue(self.ev(tool, "probe.dabs.length > 0 && probe.dabs.every((d) => d.typed)"))
        self.page.keyboard.down("Control")
        self.center_stroke(dx=30, oy=-40)
        self.page.keyboard.up("Control")
        self.fwait(tool, "probe.surfStrokes.length === 2", 5, "the Ctrl stroke")
        self.assertEqual(self.ev(tool, "probe.surfStrokes[1].mode"), "restore")
        # overlays: ImageBitmaps, keyed under the plugin
        self.assertTrue(self.ev(tool, "probe.overlay('a', '#00ff00')"))
        self.assertEqual(self.editor_js("LiteViewer.getTextureOverlays().map((o) => o.key)"), ["probe.a"])
        self.assertTrue(self.ev(tool, "probe.overlay('a', null)"))
        self.assertEqual(self.editor_js("LiteViewer.getTextureOverlays().length"), 0)
        # the camera
        self.ev(tool, "ps.viewer.camera.view('back')")
        cam = self.ev(tool, "ps.viewer.camera.get()")
        self.assertAlmostEqual(cam["azimuth"], 180, delta=0.01)
        # reload: the model shown, never another address; the viewer state event
        self.assertEqual(self.ev(tool, "ps.viewer.reload('https://evil.example/a.glb').then(() => 'ok', (e) => e.code)"), "forbidden")
        self.assertTrue(self.ev(tool, "ps.viewer.reload().then(() => true)"))
        self.wait_mesh_loaded()
        self.assertEqual(self.ev(tool, "ps.viewer.state().outfit"), "default")
        # a clip playing reaches the extension as a viewer event
        self.editor_js("""() => { const real = LiteViewer.getAnimationState; window.__realAnim = real;
            LiteViewer.getAnimationState = () => ({ ...real(), clip: 'Walk', time: 0.5, paused: false });
            LiteViewer.onAnimationStateChanged?.(LiteViewer.getAnimationState()); return 0; }""")
        self.fwait(tool, "probe.views.some((v) => v.clip === 'Walk' && v.time === 0.5 && !v.paused)", 5, "a viewer event")
        self.editor_js("() => { LiteViewer.getAnimationState = window.__realAnim; return 0; }")
        self.assertEqual(self.ev(tool, "ps.viewer.playClip().then(() => 'ok', (e) => e.code)"), "bad_request")
        # the tool off: the extension hears it
        self.editor.click('[data-tool="ps:probe.tool"]')
        self.fwait(tool, "probe.log.includes('deselect')", 5, "deselected")
        # tool.options under Paint
        self.editor.click('[data-tool="paint"]')
        self.wait_editor(f"!directExtensions.get('{OPTS}').host.hidden && directExtensions.get('{OPTS}').host.getBoundingClientRect().width > 20", 5, "the Paint options host shown")


def forge(frame, msgs, base):
    """Requests a frame's page could forge: each {op, ...} answers 'ok' or its error code."""
    return frame.evaluate("""([msgs, base]) => Promise.all(msgs.map((msg, i) => new Promise((resolve) => {
        const id = base + i;
        const on = (e) => { if (e.data && e.data.t === 'res' && e.data.id === id) { removeEventListener('message', on); resolve(e.data.ok ? 'ok' : e.data.error.code); } };
        addEventListener('message', on);
        parent.postMessage({ v: 2, t: 'req', id, ...msg }, '*');
        setTimeout(() => resolve('no answer'), 5000);
    })))""", [msgs, base])


def fake_manifest(page_id, rev):
    """Studio JS: the manifest again with one page at another rev (None: without that page), as a save would."""
    pages = "m.pages.filter((p) => p.id !== id)" if rev is None else f"m.pages.map((p) => (p.id === id ? {{ ...p, rev: '{rev}' }} : p))"
    return f"""async () => {{ const m = window.__psSavedManifest || (window.__psSavedManifest = await fetch('/api/lite/ui/manifest').then((r) => r.json())), id = '{page_id}';
        document.dispatchEvent(new CustomEvent('ps:manifest', {{ detail: {{ ...m, pages: {pages} }} }}));
        return 0; }}"""


REAL_MANIFEST = "async () => { const m = window.__psSavedManifest || (window.__psSavedManifest = await fetch('/api/lite/ui/manifest').then((r) => r.json())); document.dispatchEvent(new CustomEvent('ps:manifest', { detail: m })); return 0; }"


class FrameGuards(FramesTest):
    needs_mesh = True

    def test_jobs_keys_ops_and_assets_stay_in_bounds(self):
        self.goto_3d()
        self.open_card()
        view = self.frame(VIEW)
        # jobs: a plugin's are its own exactly ("plugin:prob" never sees "plugin:probe")
        seen = self.js("""() => { const h = psHost.jobs.enqueue('probe.echo', {}, { owner: 'plugin:probe', key: 'probe/x' });
            const out = [psHost.jobs.list('plugin:prob').length, psHost.jobs.list('plugin:probe').length, psHost.jobs.list('plugin:probes').length];
            h.cancel(); return out; }""")
        self.assertEqual(seen, [0, 1, 0])
        # a local job id is used once while its job runs
        self.assertEqual(forge(view, [{"op": "jobs.enqueue", "action": "probe.echo", "job": "j1", "args": {}}] * 2, 7000), ["ok", "bad_request"])
        # prototype names are no ops
        self.assertEqual(forge(view, [{"op": op} for op in ("constructor", "__proto__", "toString", "hasOwnProperty")], 7100),
                         ["bad_request"] * 4)

        # keys: only Esc, Ctrl+S/Z/Y and the rail's tool letters reach the studio; no repeats; a few a second
        self.assertFalse(self.js("psHost.railKeys().has('q')"))
        host_id = self.js("psFrames.list().find((x) => x.screen === '3d').id")
        self.js("() => { window.__keys = []; document.addEventListener('keydown', (e) => !e.isTrusted && window.__keys.push([e.key, e.ctrlKey])); return 0; }")
        self.js(f"() => {{ psFrames.frame('{host_id}').focus(); return 0; }}")
        self.wait_js(f"document.activeElement === psFrames.frame('{host_id}')", 5, "the host frame focused")
        self.editor.evaluate("""() => { const k = (key, o) => parent.postMessage({ v: 2, t: 'ev', ev: 'key', key, ...(o || {}) }, '*');
            k('Delete'); k('Backspace'); k('ArrowRight'); k('q'); k('S', { shift: true }); k('s', { repeat: true }); k('s', { alt: true });
            k('Enter'); k('a', { ctrl: true }); k('s'); k('y', { ctrl: true }); return 0; }""")
        self.wait_js("window.__keys.length >= 2", 5, "the allowed keys")
        time.sleep(0.2)
        self.assertEqual(self.js("window.__keys"), [["s", False], ["y", True]])
        self.js("() => { window.__keys = []; return 0; }")
        self.editor.evaluate("() => { for (let i = 0; i < 60; i++) parent.postMessage({ v: 2, t: 'ev', ev: 'key', key: 'y', ctrl: true }, '*'); return 0; }")
        time.sleep(0.4)
        n = self.js("window.__keys.length")
        self.assertTrue(1 <= n <= 20, n)

        # assets: at most 4 fetches at once for a frame; the rest wait their turn and all arrive
        self.js("""() => { const real = window.fetch; window.__realFetch = real; const s = (window.__fetches = { now: 0, max: 0 });
            window.fetch = async (...a) => { const mine = String(a[0]).includes('/uv_mesh.glb'); if (mine) { s.now++; s.max = Math.max(s.max, s.now); }
                try { if (mine) await new Promise((r) => setTimeout(r, 60)); return await real(...a); } finally { if (mine) s.now--; } };
            return 0; }""")
        try:
            got = self.ev(view, "Promise.all(Array.from({ length: 10 }, (_, i) => ps.assets.bytes('/api/plugins/lowpoly/asset/variant/uv_mesh.glb?variant=default&_=' + i).then((b) => b.byteLength))).then((l) => l.filter((x) => x > 1000).length)")
            self.assertEqual(got, 10)
            most = self.js("window.__fetches.max")
            self.assertTrue(2 <= most <= 4, most)
        finally:
            self.js("() => { window.fetch = window.__realFetch; return 0; }")


class FrameLifecycle(FramesTest):
    needs_mesh = True

    def test_moved_cards_quick_swaps_and_dropped_workbench_steps(self):
        self.goto_3d(wait_mesh=self.needs_mesh)
        self.open_card()
        card = self.ext(CARD)
        one = f"document.querySelectorAll('.ps-ext-host[data-extension-id=\"{CARD}\"]').length === 1"

        # Reordering the cards keeps the direct Shadow DOM host alive (no iframe reload at all!).
        self.editor_js("() => { window.__probeCard.__alive = 1; return 0; }")
        moved = self.editor_js("""() => { const bar = psSidebar3d(); const cur = Array.from(bar.querySelectorAll(':scope > .stage-card'));
            const c = document.getElementById('card-step-probe.step');
            psReorderCards(bar, cur, [c, ...cur.filter((x) => x !== c)]);
            return bar.querySelector(':scope > .stage-card') === c; }""")
        self.assertTrue(moved)
        self.editor_js("() => { psPipelineApply(); return 0; }")
        self.assertNotEqual(self.editor_js("psSidebar3d().querySelector(':scope > .stage-card').id"), "card-step-probe.step")
        self.assertEqual(self.editor_js("window.__probeCard.__alive"), 1)
        self.assertTrue(self.editor_js(one))

        # Two quick rev swaps of an extension leave one host, and removing it leaves none.
        self.js(fake_manifest(CARD, "aaaa0001"))
        self.js(fake_manifest(CARD, "aaaa0002"))
        self.wait_editor(f"directExtensions.get('{CARD}')?.loadedRev === 'aaaa0002' && {one}", 20, "the newest extension")
        self.js(fake_manifest(CARD, "aaaa0003"))
        self.js(fake_manifest(CARD, None))
        self.wait_editor(f"!directExtensions.has('{CARD}') && document.querySelectorAll('.ps-ext-host[data-extension-id=\"{CARD}\"]').length === 0", 10, "no host left")
        self.js(REAL_MANIFEST)
        self.wait_editor(f"!!directExtensions.get('{CARD}')?.mountRoot?.__probe && {one}", 20, "the extension back")

        # A workbench frame's undo steps go with it; view keys never name the prototype.
        self.js("() => { ps.navigate('probe_bench'); return 0; }")
        bench = self.frame(BENCH)
        self.fwait(bench, "probeLog.includes('show')", 10, "shown")
        bench.evaluate("probeBump(1)")
        self.wait_js("xsStates.get('probe_bench').undo.some((s) => s.frame)", 5, "the frame's step")
        self.assertEqual(forge(bench, [{"op": "wb.view", "key": k, "value": 1} for k in ("__proto__", "constructor", "wire")], 7400),
                         ["bad_request", "bad_request", "ok"])
        self.assertTrue(self.js("Object.getPrototypeOf(xsStates.get('probe_bench').view) === Object.prototype"))
        self.js(fake_manifest(BENCH, "bbbb0001"))
        self.wait_js(f"psFrames.list().some((f) => f.id === '{BENCH}' && f.rev === 'bbbb0001' && f.ready)", 20, "the new workbench frame")
        self.assertFalse(self.js("[...xsStates.get('probe_bench').undo, ...xsStates.get('probe_bench').redo].some((s) => s.frame)"))
        self.js(REAL_MANIFEST)
        self.goto_3d(wait_mesh=self.needs_mesh)
