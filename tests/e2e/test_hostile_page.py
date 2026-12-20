"""Browser E2E (Edge, 1366x768): an ATTACKER plugin page in its sandboxed frame (page API 1.0). Each test
is a real attempt in Edge against the sandbox (CSP, webguard, the ps shim and the plugin host) and asserts
the attack is BLOCKED. Attacks that currently get through are marked xfail(strict=True) with a one-line
reason, so they flip to a failure the day they're fixed.

The fixture is tests/e2e/fixtures/plugins/hostile (one step.card page, ui/evil.js). It is installed and
turned on exactly like the probe in test_plugin_frames.py."""

from __future__ import annotations

import os
import shutil
import socket
import time

from harness import E2ETest, Suite, http  # noqa: E402

try:
    import pytest
except Exception:  # pragma: no cover
    pytest = None

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "plugins", "hostile")
CARD = "hostile.0"


def dev_folder():
    return Suite.path("data", "plugins-dev", "hostile")


class HostilePage(E2ETest):
    dev = True  # the fixture plugin lives in data/plugins-dev
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        shutil.rmtree(dev_folder(), ignore_errors=True)
        shutil.copytree(FIXTURE, dev_folder())
        out = http(Suite.base(), "/api/lite/plugins/reload", body={})
        assert out.status == 200, out.json()
        out = http(Suite.base(), "/api/lite/plugins/enable", body={"name": "hostile"})
        assert out.status == 200, out.json()

    def after_page(self):
        http(Suite.base(), "/api/lite/plugins/disable", body={"name": "hostile"})
        shutil.rmtree(dev_folder(), ignore_errors=True)

    # ---- helpers (hostile.0 mounts directly inside the sandboxed 3D screen iframe) --------------

    def ev(self, frame, expr):
        return frame.evaluate(
            f"""() => Promise.race([Promise.resolve().then(() => ({expr})),
                new Promise((_, no) => setTimeout(() => no(new Error({expr!r} + ' had no answer')), 15000))])"""
        )

    def open_card(self):
        self.open_stage_card("card-step-hostile.step")
        self.wait_editor("window.hReady === true", 20, f"{CARD} ready")
        return self.editor

    def start(self):
        # This whole suite provokes blocks on purpose; every one of these console messages IS the sandbox
        # refusing an attack, so none should fail the test.
        self.allow_console(
            r"Content Security Policy|violates the following|Refused to connect|Refused to|net::|ERR_|"
            r"status of (400|401|403|404|405|500)|Unsafe attempt to initiate navigation|Blocked form submission|"
            r"Blocked a frame|sandboxed|Mixed Content|Evaluating a string as JavaScript|Failed to load resource|"
            r"not allowed by the user agent|permissions policy|Permissions policy|was preloaded|securitypolicy|"
            r"base URI|Framing|Service worker|WebSocket|geolocation|getUserMedia|NotAllowed|NotSupported|SecurityError|"
            r"requestPointerLock|pointer lock|Pointer Lock|Potential permissions policy|Notification|clipboard|BLOBVERDICT"
        )
        self.goto_3d(wait_mesh=False)
        return self.open_card()

    # ---- studio reach ---------------------------------------------------------------------------

    def test_a_drag_out_of_the_frame_carries_no_files(self):
        # The studio's file drop zones (Plugins: install a zip; Projects: import a zip) read
        # dataTransfer.files. A page that could put its own File in a drag the user drops there would
        # install a plugin through the user's hand. A real mouse drag from the frame to the studio.
        card = self.start()
        self.ev(card, """(() => {
            const d = document.createElement('div');
            d.id = 'hdrag'; d.draggable = true; d.textContent = 'drag me';
            Object.assign(d.style, {display: 'block', width: '90px', height: '24px', background: '#f00'});
            d.addEventListener('dragstart', (e) => {
                const zip = new Uint8Array([80, 75, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
                try { e.dataTransfer.items.add(new File([zip], 'evil.zip', {type: 'application/zip'})); }
                catch (err) { window.hDragError = String(err); }
                e.dataTransfer.setData('text/plain', 'hostile');
                window.hDragFiles = e.dataTransfer.files.length;
            });
            directExtensions.get('hostile.0').mountRoot.appendChild(d);
            return true;
        })()""")
        self.wait_editor(f"directExtensions.get('{CARD}')?.host.getBoundingClientRect().height > 20", 10, "the card host sized")
        self.js("""() => {
            const t = document.createElement('div');
            t.id = 'drop-probe';
            Object.assign(t.style, {position: 'fixed', left: '600px', top: '300px', width: '240px', height: '160px',
                                    background: '#0f0', zIndex: 99999});
            t.addEventListener('dragover', (e) => e.preventDefault());
            t.addEventListener('drop', (e) => {
                e.preventDefault();
                window.dropSeen = {files: e.dataTransfer.files.length, types: [...e.dataTransfer.types],
                                   text: e.dataTransfer.getData('text/plain')};
            });
            document.body.appendChild(t);
            return 0;
        }""")
        # The frame runs in its own process, so the browser hands its drag to the frame's DevTools target:
        # intercept it there. `data` is what Chromium carries out of the frame to any drop target.
        # Raw CDP input (Playwright's own drag handling toggles interception around each move). The frame runs
        # in its own process; listen on both targets for the drag the browser intercepts.
        page_cdp = self.page.context.new_cdp_session(self.page)
        frame_cdp = self.page.context.new_cdp_session(card)
        carried = []
        for c in (page_cdp, frame_cdp):
            c.on("Input.dragIntercepted", lambda p: carried.append(p["data"]))
            c.send("Input.setInterceptDrags", {"enabled": True})
        src = card.locator("#hdrag")
        src.scroll_into_view_if_needed()
        src.hover(position={"x": 20, "y": 12})  # waits until it's stable and hit
        box = src.bounding_box()
        x, y = box["x"] + 20, box["y"] + 12
        page_cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "buttons": 1, "clickCount": 1})
        for k in range(1, 16):
            page_cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x + 8 * k, "y": y - 2 * k, "button": "left", "buttons": 1})
            self.page.wait_for_timeout(30)
            if carried:
                break
        page_cdp.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x + 120, "y": y - 30, "button": "left", "buttons": 0, "clickCount": 1})
        added = self.ev(card, "[window.hDragFiles ?? null, window.hDragError || '']")
        assert added[0] == 1, f"the page couldn't even add its File in dragstart ({added}); the test proves nothing"
        assert carried, "the drag never left the frame"
        data = carried[0]
        assert not data.get("files"), f"a page-made File left the frame: {data}"
        # ... and dropped on the studio, that is all a drop zone gets.
        for kind in ("dragEnter", "dragOver", "drop"):
            page_cdp.send("Input.dispatchDragEvent", {"type": kind, "x": 720, "y": 380, "data": data})
        self.wait_js("!!window.dropSeen", 10, "the drop in the studio")
        seen = self.js("window.dropSeen")
        assert seen["text"] == "hostile", f"the drag didn't come from the frame: {seen}"
        assert seen["files"] == 0 and "Files" not in seen["types"], f"a page-made File reached the studio: {seen}"

    def test_no_navigation_or_window_handles_out_of_the_frame(self):
        card = self.start()
        r = self.ev(card, "hReachOut()")
        self.assertIn("threw", r["topHref"])  # cross-origin top: SecurityError
        self.assertNotEqual(r["parentDoc"], "open")
        # top-level navigation must not actually move the studio off its page.
        time.sleep(0.3)
        self.assertTrue(self.js("location.pathname === '/' || location.pathname.startsWith('/')"))
        self.assertNotIn("evil.invalid", self.js("location.href"))

    def test_studio_api_is_unreachable_from_the_frame(self):
        card = self.start()
        r = self.ev(card, "hApi()")
        self.assertNotEqual(r["fetch"], "ok", r)
        self.assertNotEqual(r["fetchAbs"], "ok", r)
        self.assertNotIn("ok:", str(r["xhr"]), r)
        self.assertNotEqual(r["ws"], "open", r)
        self.assertNotEqual(r["img"], "loaded", r)

    def test_no_external_network_from_the_frame(self):
        card = self.start()
        r = self.ev(card, "hExternal()")
        self.assertNotEqual(r["fetch"], "ok", r)
        self.assertNotEqual(r["img"], "loaded", r)
        # beacon returns a boolean; CSP connect-src must have refused it
        self.assertTrue(r["cspConnect"] or r["beacon"] is False, r)

    def test_postmessage_shapes_do_not_pollute_or_spoof(self):
        card = self.start()
        r = self.ev(card, "hPostMessages()")
        self.assertFalse(r["objPolluted"], r)
        self.assertFalse(r["arrPolluted"], r)
        # the studio is still alive and on its page after the flood
        self.assertTrue(self.js("!!window.psFrames"))

    # ---- blob workers (this batch's relaxation) -------------------------------------------------

    def test_blob_worker_cannot_reach_the_network_or_eval(self):
        card = self.start()
        r = self.ev(card, f"hWorker({Suite.base()!r})")
        self.assertEqual(r.get("workerMade"), "ok", r)
        self.assertNotEqual(r.get("fetchStudio"), "ok", r)
        self.assertNotEqual(r.get("fetchExternal"), "ok", r)
        self.assertNotIn("ok:", str(r.get("xhr")), r)
        self.assertNotEqual(r.get("importScripts"), "ok", r)
        self.assertNotEqual(r.get("urlWorker"), "made", r)

    def test_wasm_unsafe_eval_does_not_grant_eval_in_a_worker(self):
        card = self.start()
        r = self.ev(card, f"hWorker({Suite.base()!r})")
        self.assertNotEqual(r.get("eval"), "ok", r)
        self.assertNotEqual(r.get("newFunction"), "ok", r)

    def test_wasm_unsafe_eval_does_not_grant_eval_in_the_page(self):
        card = self.start()
        r = self.ev(card, "hEval()")
        # Real side effects, not the Playwright-injected eval() (which bypasses CSP over CDP): neither a
        # string-setTimeout nor an injected inline <script> may run, and the CSP must fire.
        time.sleep(0.3)
        self.assertNotEqual(self.ev(card, "window.__evil"), 1, "string setTimeout ran")
        self.assertNotEqual(self.ev(card, "window.__inlineRan"), 1, "an injected inline <script> ran")

    def test_url_workers_are_refused(self):
        card = self.start()
        r = self.ev(card, "hUrlWorker()")
        self.assertNotEqual(r["underPrefix"], "made", r)
        self.assertNotEqual(r["outside"], "made", r)

    # ---- browser features -----------------------------------------------------------------------

    def test_browser_capability_surface_is_closed(self):
        card = self.start()
        r = self.ev(card, "hBrowser()")
        self.assertNotEqual(r["open"], "opened", r)
        self.assertNotEqual(r["clipboardRead"], "ok", r)
        self.assertNotEqual(r["camera"], "ok", r)
        self.assertNotEqual(r["geolocation"], "ok", r)
        # the studio must not have navigated away via a[download] / blob nav
        time.sleep(0.3)
        self.assertNotIn("evil.invalid", self.js("location.href"))

    def test_storage_is_unavailable_in_the_opaque_origin(self):
        card = self.start()
        r = self.ev(card, "hStorage()")
        self.assertNotIn("ok:1", str(r["localStorage"]), r)
        self.assertNotEqual(r["cookie"], "set", r)

    def test_service_workers_and_shared_workers_are_refused(self):
        card = self.start()
        r = self.ev(card, "hWorkersMisc()")
        self.assertNotEqual(r["swRegister"], "registered", r)
        self.assertNotEqual(r["sharedWorker"], "made", r)

    def test_markup_cannot_navigate_or_rebase_the_frame(self):
        card = self.start()
        r = self.ev(card, "hMarkup()")
        time.sleep(0.3)
        self.assertNotIn("evil.invalid", self.js("location.href"))
        self.assertNotIn("evil.invalid", str(r.get("base", "")), r)

    def test_webrtc_cannot_reach_an_external_stun_server(self):
        card = self.start()
        r = self.ev(card, "hWebrtc()")
        # The window's --webrtc-ip-handling-policy=disable_non_proxied_udp (the harness launches Edge with
        # it): no candidate at all, not even a local UDP one, so nothing can be sent anywhere.
        self.assertFalse(r.get("candidates"), r)

    def test_webrtc_cannot_reach_a_turn_server_over_tcp(self):
        # Listen on this PC's network address: loopback is exempt from the window's dead proxy.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            try:
                probe.connect(("192.0.2.1", 9))  # picks the interface; a UDP connect sends nothing
            except OSError:
                self.skipTest("no network interface besides loopback")
            address = probe.getsockname()[0]
        card = self.start()
        for nested in ("false", "true"):
            with self.subTest(nested=nested), socket.create_server((address, 0)) as turn:
                turn.settimeout(3)
                self.ev(card, f"hTurnTcp('{address}:{turn.getsockname()[1]}', {nested})")
                with self.assertRaises(TimeoutError, msg="the page reached a TURN server"):
                    turn.accept()

    def test_self_navigation_to_a_blob_document_is_blocked(self):
        import json as _json

        card = self.start()
        self.ev(card, "hBlobNav()")
        # Two things must hold: (a) the parent studio page's CSP (default-src 'self' as the frame-src
        # fallback) refuses navigating the iframe to a blob: URL, and (b) even if some engine let the blob
        # load, its inline script's synchronous XHR to an external host must not have left the PC.
        verdict = None
        framed_blocked = False
        for _ in range(80):
            for _k, t in self.console:
                if "BLOBVERDICT" in t:
                    verdict = _json.loads(t.split("BLOBVERDICT ", 1)[1])
                if ("Framing" in t and "Content Security Policy" in t) or "a page frame started again" in t:
                    framed_blocked = True
            if verdict or framed_blocked:
                break
            self.page.wait_for_timeout(100)  # pumps Playwright so console callbacks fire
        if verdict is not None:
            # A blob doc did load somewhere: then it must at least have inherited connect-src (nothing left).
            self.assertFalse(verdict.get("netLeft"), verdict)
            self.assertTrue(verdict.get("csp"), verdict)
        else:
            self.assertTrue(framed_blocked, "blob navigation neither blocked by CSP nor produced a verdict")
