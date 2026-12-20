r"""Plugin page isolation checks in a real window's
browser. `test_frame_check.py` runs them in Edge (the WebView2 engine) with the e2e suite; run this file
against the SteamOS/Linux app (CEF), started with `--remote-debugging-port=<cdp port>` in developer mode:

    .work\venv\tests\Scripts\python.exe tests\e2e\cef_frame_check.py --base http://127.0.0.1:7866 --cdp http://127.0.0.1:9333

It turns on the `framecheck` fixture plugin (copy tests/e2e/fixtures/plugins/framecheck into the app's
data/plugins-dev first), imports a mesh, opens the plugin's card and reads what the page saw."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CARD = "framecheck.0"


def check_frame(page, browser_cdp, timeout=20.0):
    """{A2, A4, A7, A13: (ok, detail)} for the framecheck direct extension inside the sandboxed 3D frame."""
    t0 = time.time()
    while not page.evaluate("() => psFrames.list().some((f) => f.screen === '3d' && f.ready)"):
        if time.time() - t0 > timeout:
            raise AssertionError("the 3D host frame never got ready")
        time.sleep(0.1)
    host_id = page.evaluate("() => psFrames.list().find((f) => f.screen === '3d').id")
    url = page.evaluate(f"() => psFrames.frame('{host_id}').src")
    frame = None
    for _ in range(100):
        frame = next((f for f in page.frames if f.url == url), None)
        if frame:
            break
        time.sleep(0.05)
    assert frame, f"no frame at {url}"
    t0 = time.time()
    while True:
        seen = frame.evaluate("() => window.fcResult")
        if seen and seen["style"]:
            break
        if time.time() - t0 > timeout:
            assert seen, "the Frame check extension never mounted"
            break
        time.sleep(0.05)
    targets = browser_cdp.send("Target.getTargets")["targetInfos"]
    oopif = [t for t in targets if t.get("type") == "iframe" and t.get("url") == url]
    gl = seen["webgl"]
    return {
        "A2 own script, style, image and font load under the frame CSP": (
            seen["script"] and seen["style"] and seen["image"],
            f"script {seen['script']}, style {seen['style']}, image {seen['image']}"),
        "A4 @font-face loads (CORS, Origin null)": (seen["font"], seen["fontWords"]),
        "A7 WebGL works in the frame": (gl["ok"], f"pixel {gl.get('pixel')} on {gl.get('renderer') or gl.get('why')}"),
        "A13 the frame runs in its own process": (bool(oopif), f"{len(oopif)} iframe target(s); origin {seen['origin']}"),
    }


def report(results):
    for name, (ok, detail) in results.items():
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}: {detail}")
    return all(ok for ok, _ in results.values())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:7866", help="the studio")
    ap.add_argument("--cdp", default="http://127.0.0.1:9333", help="the window's DevTools endpoint")
    a = ap.parse_args(argv)
    sys.path.insert(0, HERE)
    from harness import http, multipart
    from playwright.sync_api import sync_playwright

    out = http(a.base, "/api/lite/plugins/enable", body={"name": "framecheck"})
    assert out.status == 200, f"turning on framecheck: HTTP {out.status} {out.body[:300]!r} (developer mode on, fixture copied?)"
    fixtures = tempfile.mkdtemp(prefix="frame_check_")
    subprocess.run([sys.executable, os.path.join(HERE, "make_fixtures.py"), fixtures], check=True, capture_output=True)
    data, ctype = multipart({"max_faces": "3000", "decimate": "false"}, "file", os.path.join(fixtures, "humanoid.glb"))
    out = http(a.base, "/api/lite/mesh/upload", raw_body=data, headers={"Content-Type": ctype}, method="POST", timeout=300)
    assert out.status == 200, f"importing a mesh: HTTP {out.status} {out.body[:300]!r}"
    with sync_playwright() as pw:
        browser = pw.chromium.connect_over_cdp(a.cdp)
        pages = [p for c in browser.contexts for p in c.pages if p.url.startswith(a.base)]
        assert pages, f"no studio page at {a.base} among {[p.url for c in browser.contexts for p in c.pages]}"
        page = pages[0]
        print(f"[frame-check] {browser.version} at {page.url}")
        page.reload()
        page.wait_for_function("() => typeof psFrames !== 'undefined' && !!document.getElementById('mode-tab-3d')", timeout=60000)
        page.click("#mode-tab-3d")
        page.wait_for_function("() => !!editModel && !!uiState.loadedMeshUrl && !uiState.busy", timeout=60000)
        page.wait_for_function("() => !!document.getElementById('card-step-framecheck.step')", timeout=20000)
        page.evaluate("() => { const c = document.getElementById('card-step-framecheck.step'); setStageCardCollapsed(c, false); "
                      "c.scrollIntoView({ block: 'nearest' }); }")
        results = check_frame(page, browser.new_browser_cdp_session())
        ok = report(results)
        browser.close()  # detaches; the app keeps running
    print(json.dumps({k: v[0] for k, v in results.items()}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
