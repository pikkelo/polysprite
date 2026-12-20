"""Browser E2E (Edge, 1366x768): the plugin-page frame checks A2, A4, A7, A13 (cef_frame_check.py, which also
runs them against the SteamOS/Linux app's Chromium)."""

from __future__ import annotations

import os
import shutil

from cef_frame_check import check_frame
from harness import E2ETest, Suite, http, ws_import

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "plugins", "framecheck")


def dev_folder():
    return Suite.path("data", "plugins-dev", "framecheck")


class FrameCheck(E2ETest):
    dev = True
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        shutil.rmtree(dev_folder(), ignore_errors=True)
        shutil.copytree(FIXTURE, dev_folder())
        out = http(Suite.base(), "/api/lite/plugins/reload", body={})
        assert out.status == 200, out.json()
        out = http(Suite.base(), "/api/lite/plugins/enable", body={"name": "framecheck"})
        assert out.status == 200, out.json()
        ws_import()

    def after_page(self):
        http(Suite.base(), "/api/lite/plugins/disable", body={"name": "framecheck"})
        shutil.rmtree(dev_folder(), ignore_errors=True)

    def test_page_files_font_webgl_and_process(self):
        self.goto_3d()
        self.wait_editor("!!document.getElementById('card-step-framecheck.step')", 10, "the Frame check card")
        self.editor_js("() => { const c = document.getElementById('card-step-framecheck.step'); setStageCardCollapsed(c, false); "
                       "c.scrollIntoView({ block: 'nearest' }); return 0; }")
        results = check_frame(self.page, self.page.context.browser.new_browser_cdp_session())
        failed = {k: d for k, (ok, d) in results.items() if not ok}
        self.assertFalse(failed, failed)
