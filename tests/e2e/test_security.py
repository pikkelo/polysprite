"""Security regressions and HTML-escaping sanity: crafted project text renders as text, toasts and
the About Markdown never inject markup / attributes, a forged Host or cross-site Origin gets 403."""

import base64
import json
import os
import re

from harness import E2ETest, Suite, api, fixture, ws_concept, ws_save

EVIL = '<img src=x onerror="window.__xss=(window.__xss||0)+1">'
NO_INJECTION_JS = """() => ({
  xss: window.__xss || 0,
  imgX: document.querySelectorAll('img[src="x"]').length,
  handlers: Array.from(document.querySelectorAll('*')).filter(e => e.getAttributeNames().some(n => /^on/i.test(n))).length,
})"""


class CraftedProject(E2ETest):
    def prepare(self):
        ws_concept()
        with open(fixture("concept.png"), "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("ascii")
        api("/api/plugins/sprite/add", {"mode": "portraits", "image_b64": img_b64, "label": EVIL, "expr_id": "smile"})
        api("/api/plugins/sprite/add", {"mode": "scenes", "image_b64": img_b64, "title": EVIL, "prompt": EVIL})
        ws_save("e2e_xss")
        pdir = Suite.path("projects", "e2e_xss")
        with open(os.path.join(pdir, "project.json"), encoding="utf-8") as f:
            meta = json.load(f)
        data = meta["data"]
        data["character"].update({"character_name": EVIL, "appearance_tags": EVIL, "notes": EVIL})
        data["variants"]["default"]["name"] = EVIL
        with open(os.path.join(pdir, "project.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        api("/projects/create", {"kind": "character"})

    def test_crafted_project_html_renders_as_text(self):
        self.pick_project("e2e_xss")
        self.wait_idle()
        self.wait_gallery("uiState.character?.character_name?.includes('<img') || false")
        self.assertEqual(self.gallery_frame("concept").input_value("#char-name"), EVIL)  # kept as plain text
        for tab in ("sprites", "3d", "concept"):
            self.click_mode(tab)
            self.wait_idle()
        self.click_mode("sprites")
        sf = self.screen_frame("sprites")
        self.wait_until(lambda: sf.locator(".sp-tabs button").count() == 4, 15, "sprites loaded")
        for mode in ("Portraits", "Scenes"):
            sf.locator(".sp-tabs button", has_text=mode).click()
            self.wait_until(lambda: "<img" in sf.evaluate("document.body.textContent"), 10, f"crafted {mode} label")
            self.assertEqual(sf.evaluate(NO_INJECTION_JS), {"xss": 0, "imgX": 0, "handlers": 0})
        self.click_mode("3d")
        self.page.wait_for_timeout(300)  # let any injected image fire its onerror
        r = self.js(NO_INJECTION_JS)
        self.assertEqual(r, {"xss": 0, "imgX": 0, "handlers": 0}, r)
        self.assertEqual(self.editor.evaluate(NO_INJECTION_JS), {"xss": 0, "imgX": 0, "handlers": 0})
        self.assertEqual(self.gallery_frame("concept").evaluate(NO_INJECTION_JS), {"xss": 0, "imgX": 0, "handlers": 0})


class ToastsAndAbout(E2ETest):
    def test_toasts_show_html_as_text(self):
        self.js("() => { toast('<b id=\"bold-x\">info</b>'); toast(%s, true); return 0; }" % json.dumps(EVIL))
        self.assertIn('<b id="bold-x">info</b>', self.toasts())
        self.assertIn(EVIL, self.error_toasts())
        self.assertEqual(self.js("document.querySelectorAll('#bold-x').length"), 0)
        # a server error message with markup (FastAPI detail) shows as text too, also in Activity
        self.allow_console(r"status of 400")
        self.page.route(re.compile(r"/api/plugins/concept/character/meta$"), lambda route: route.fulfill(
            status=400, content_type="application/json", body=json.dumps({"detail": EVIL + " bad name"})))
        concept = self.gallery_frame("concept")
        concept.fill("#char-name", "X")
        concept.locator("#char-name").blur()
        self.wait_toast(re.escape(EVIL + " bad name"), error=True)
        self.page.wait_for_timeout(300)
        self.assertEqual(self.js(NO_INJECTION_JS), {"xss": 0, "imgX": 0, "handlers": 0})

    def test_about_renders_markdown_with_clean_links(self):
        self.page.click("#btn-open-models")
        self.wait_overlay("#models-modal-overlay", True)
        self.page.click("#settings-tab-about")
        self.wait_js("!document.getElementById('settings-pane-about').hidden", 5, "Settings > About open")
        self.wait_js("document.querySelectorAll('#about-notices a').length > 0 || /Could not/.test(document.getElementById('about-notices').textContent)", 15)
        about = self.js("""() => { const n = document.getElementById('about-notices');
          const as = Array.from(n.querySelectorAll('a'));
          const ok = new Set(['href', 'target', 'rel', 'class', 'data-md-file', 'title']);
          return { links: as.length, nested: n.querySelectorAll('a a').length,
                   badAttrs: as.filter(a => a.getAttributeNames().some(x => !ok.has(x))).map(a => a.outerHTML).slice(0, 3),
                   badHref: as.filter(a => /[<>"\\s]/.test(a.getAttribute('href') || '')).length,
                   headings: n.querySelectorAll('h1, h2, h3').length, tables: n.querySelectorAll('table').length,
                   raw: /^#|\\n## /.test(n.textContent) }; }""")
        self.assertGreater(about["links"], 0)
        self.assertGreater(about["headings"], 0)
        self.assertEqual(about["nested"], 0)
        self.assertEqual(about["badAttrs"], [])
        self.assertEqual(about["badHref"], 0)
        self.assertFalse(about["raw"], "Markdown shown raw instead of rendered")
        self.page.keyboard.press("Escape")
        self.wait_overlay("#models-modal-overlay", False)
        md = self.js("""() => { const d = document.createElement('div');
          d.innerHTML = mdInline('see [lic](LICENSES/a"https://evil.example/x onmouseover=alert(1) "y) and **https://ok.example/z** and [w](https://w.example/p) <script>x</script>');
          const as = Array.from(d.querySelectorAll('a'));
          return { n: as.length, nested: d.querySelectorAll('a a').length, scripts: d.querySelectorAll('script').length,
                   handlers: Array.from(d.querySelectorAll('*')).filter(e => e.getAttributeNames().some(x => /^on/i.test(x))).length }; }""")
        self.assertEqual((md["nested"], md["scripts"], md["handlers"]), (0, 0, 0), md)
        self.assertGreaterEqual(md["n"], 1)
