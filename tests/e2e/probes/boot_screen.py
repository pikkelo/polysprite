"""Standalone native boot/workspace overlay probe; no studio process, GPU or bound port."""
from pathlib import Path
from urllib.parse import unquote, urlsplit
import mimetypes
import time

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "tests/e2e/_artifacts/ux-polish"
ORIGIN = "http://127.0.0.1:49161"
APP = """<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="/static/vendor/fonts/fonts.css">
<link rel="stylesheet" href="/static/css/startup.css"><div id="startup-restore"></div>
<script src="/static/js/startup_screen.js"></script><main id="workspace"><button>Workspace control</button></main><aside id="already-inert" inert>Existing disabled area</aside>"""
BRIDGE = r"""
window.__bootState = {port:49161, running:true, ready:false,
  log_tail:"GPU initialization details must stay hidden during normal startup"};
window.__retryCount = 0;
window.__copied = "";
Object.defineProperty(navigator,"clipboard", {value:{writeText:async text => {window.__copied=text;}}});
window.__TAURI__ = {core:{invoke:async cmd => {
  if(cmd === "retry_engine") {
    window.__retryCount++;
    window.__bootState = {port:49161,running:true,ready:false,log_tail:"Retry details"};
  }
  return {...window.__bootState};
}}};
window.addEventListener("beforeunload",()=>{
  if(document.getElementById("boot-screen")) {
    localStorage.setItem("bootLastStatus",document.getElementById("status-msg").textContent);
    localStorage.setItem("bootStarted",String(window.psStartup.startedAt));
    localStorage.setItem("bootElapsed",document.getElementById("status-meta").textContent);
  }
});
"""


def run():
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge",headless=True,
            args=["--use-angle=d3d11-warp"])
        context = browser.new_context(viewport={"width":1366,"height":768},device_scale_factor=1)
        navigations=[]
        def serve(route):
            relative = unquote(urlsplit(route.request.url).path).lstrip("/")
            if not relative:
                navigations.append(route.request.url)
                route.fulfill(status=200,content_type="text/html",body=APP)
                return
            if relative.startswith("static/"):
                relative=relative[len("static/"):]
            path = (ROOT / "app" / "ui" / relative).resolve()
            assert path.is_relative_to((ROOT / "app" / "ui").resolve())
            route.fulfill(status=200,body=path.read_bytes(),
                content_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        context.route(ORIGIN+"/**",serve)
        context.add_init_script(BRIDGE)
        page = context.new_page()
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        seed=int(time.time()*1000)-5000
        page.goto(ORIGIN+f"/boot.html?boot_started={seed}")
        expect(page.locator("#status-msg")).to_have_text("Starting…")
        expect(page.locator(".seg.lit").first).to_be_visible()
        expect(page.locator("#diag-panel")).to_be_hidden()
        assert page.evaluate("psStartup.startedAt")==seed
        assert float(page.locator("#status-meta").inner_text()[:-1])>=5
        assert "Low-Poly & Pixel Character Studio" in page.locator("body").inner_text()
        assert "GPU initialization" not in page.locator("body").inner_text()
        page.screenshot(path=str(ARTIFACTS/"boot-loading.png"))
        page.evaluate(r"""() => { window.__bootState={port:49161,running:false,
            error:"Studio could not start.\nInstall the missing runtime, then retry.",
            log_tail:"Missing runtime DLL: example.dll\nRoot: sandbox/app"}; }""")
        expect(page.locator("#diag-panel")).to_be_visible()
        expect(page.locator("#status-msg")).to_have_text("Studio could not start.")
        expect(page.locator("#diag-console")).to_contain_text("Install the missing runtime, then retry.")
        frozen=page.locator("#status-meta").inner_text()
        page.wait_for_timeout(220)
        assert page.locator("#status-meta").inner_text()==frozen
        page.screenshot(path=str(ARTIFACTS/"boot-error.png"))
        page.keyboard.press("Tab")
        expect(page.get_by_role("button",name="Copy Log",exact=True)).to_be_focused()
        page.keyboard.press("Enter")
        expect(page.get_by_role("button",name="Copied",exact=True)).to_be_visible()
        assert "example.dll" in page.evaluate("window.__copied")
        page.keyboard.press("Tab")
        expect(page.get_by_role("button",name="Retry Launch",exact=True)).to_be_focused()
        page.keyboard.press("Space")
        expect(page.locator("#diag-panel")).to_be_hidden()
        expect(page.locator("#status-msg")).to_have_text("Starting…")
        assert page.evaluate("window.__retryCount")==1
        assert page.evaluate("psStartup.startedAt")>seed
        page.evaluate(r"""() => {window.__bootState={port:49161,running:false,exit_code:7,
            root_dir:"sandbox/app",log_tail:"Install the required runtime."};}""")
        expect(page.locator("#diag-console")).to_contain_text("Engine exited early (code 7).")
        expect(page.locator("#diag-console")).to_contain_text("Root:   sandbox/app")
        page.get_by_role("button",name="Retry Launch",exact=True).click()
        expect(page.locator("#diag-panel")).to_be_hidden()
        assert page.evaluate("window.__retryCount")==2
        started=page.evaluate("psStartup.startedAt")
        page.evaluate("() => { window.__bootState.ready=true; }")
        expect(page.locator("#startup-restore")).to_be_visible()
        expect(page.locator("#status-msg")).to_have_text("Opening workspace…")
        assert "boot_started="+str(started) in navigations[-1]
        assert page.url==ORIGIN+"/",page.url
        assert page.evaluate("psStartup.startedAt")==started
        assert page.evaluate("localStorage.getItem('bootLastStatus')")=="Opening workspace…"
        assert page.locator(".seg.ready").count()==0
        page.screenshot(path=str(ARTIFACTS/"boot-workspace.png"))
        expect(page.locator("#workspace")).to_have_js_property("inert",True)
        assert page.locator("#workspace").evaluate("e=>getComputedStyle(e).display")!="none"
        workspace_box=page.locator("#workspace").bounding_box()
        page.evaluate("""() => {
          window.__workspaceKeys=0;
          window.addEventListener('keydown',()=>window.__workspaceKeys++);
          const late=document.createElement('button');late.id='late-control';late.textContent='Later control';
          document.body.appendChild(late);
        }""")
        expect(page.locator("#late-control")).to_have_js_property("inert",True)
        page.keyboard.press("ArrowLeft")
        page.keyboard.press("Control+s")
        assert page.evaluate("window.__workspaceKeys")==0
        page.locator("#late-control").evaluate("e=>e.focus()")
        assert page.evaluate("document.activeElement.id")!="late-control"
        page.evaluate("psStartup.complete()")
        expect(page.locator("#startup-restore")).to_be_hidden()
        expect(page.locator("#workspace")).to_have_js_property("inert",False)
        expect(page.locator("#late-control")).to_have_js_property("inert",False)
        expect(page.locator("#already-inert")).to_have_js_property("inert",True)
        assert page.locator("#workspace").bounding_box()==workspace_box
        page.keyboard.press("ArrowLeft")
        assert page.evaluate("window.__workspaceKeys")==1
        # Query cleanup preserves unrelated arguments and anchors, including direct app opening.
        page.goto(ORIGIN+f"/?other=kept&boot_started={seed}#selected")
        assert page.url==ORIGIN+"/?other=kept#selected"
        assert page.evaluate("psStartup.startedAt")==seed
        expect(page.locator("#startup-restore")).to_be_visible()
        # Invalid/future timestamps cannot make elapsed negative or poison the clock.
        page.goto(ORIGIN+"/?boot_started=Infinity")
        assert page.evaluate("Number.isFinite(psStartup.startedAt) && psStartup.startedAt > 0")
        page.goto(ORIGIN+"/?boot_started=9999999999999")
        assert page.evaluate("psStartup.startedAt <= Date.now()")
        assert not errors,errors
        browser.close()
    print("Shared startup native/workspace handoff, elapsed, diagnostics, Copy Log and Retry passed at1366x768.")


if __name__ == "__main__":
    run()
