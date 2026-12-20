"""Stage3D (`window.Stage3D` / `ps.ui.stage3d`) and `window.ps` v1.2 workbench primitives:
(a) two simultaneous Stage3D instances in a splitPane,
(b) multi-GLB actors + bone attachment + clip seek/step + ortho/PS1/studio backdrop,
(c) dispose() releasing WebGL contexts cleanly while LiteViewer still loads and renders on #panel-3d,
plus ps.ui.{textarea,splitPane,canvas2d} and ps.runJob busy-locking / error toasts."""

import base64
import os

import numpy as np

from harness import ROOT, E2ETest, Suite, fixture, ws_import, ws_rig


def _b64_file(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


class Stage3DWorkbench(E2ETest):
    cpu_rig = True
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_import("humanoid.glb")
        ws_rig()

    def test_two_stages_multi_actor_bone_attach_seek_and_dispose(self):
        self.assertEqual(self.js("ps.version"), "1.0")
        self.assertTrue(
            self.js(
                "typeof window.Stage3D === 'function' && "
                "typeof ps.ui.stage3d === 'function' && "
                "typeof ps.ui.textarea === 'function' && "
                "typeof ps.ui.splitPane === 'function' && "
                "typeof ps.ui.canvas2d === 'function' && "
                "typeof ps.runJob === 'function'"
            )
        )

        prop_b64 = _b64_file(fixture("prop.glb"))

        # (a) & (b): Mount two independent ps.ui.stage3d instances inside ps.ui.splitPane, load multi-GLB
        # actors + bone attachment + clip seek/step + ortho/PS1/studio backdrop, and capture sprite preview.
        res = self.js(
            """async (propB64) => {
              const b64ToBuf = (b64) => {
                const bin = atob(b64);
                const bytes = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                return bytes.buffer;
              };

              const host = document.body;
              const savedPad = host.style.padding;

              const bench = document.createElement("div");
              bench.id = "test-stage3d-bench";
              bench.style.cssText = "position:fixed;inset:0;z-index:9999;background:#111;display:flex;flex-direction:column;width:100vw;height:100vh;gap:0;";

              const bar = document.createElement("div");
              bar.className = "edit-bar";
              const title = document.createElement("strong");
              title.className = "pane-label";
              title.textContent = "Stage3D Split View";
              const seg = ps.ui.segmented(
                [{ id: "workshop", label: "Workshop" }, { id: "studio", label: "Studio" }, { id: "night", label: "Night" }],
                { value: "workshop", onChange: (v) => stageA.setOptions({ backdrop: v }) }
              );
              const spacer = document.createElement("span");
              spacer.className = "edit-bar-spacer";
              const status = ps.ui.status("2 stages · 3 actors", "done");
              status.style.margin = "0";
              bar.append(title, seg, spacer, status);

              const stageA = ps.ui.stage3d(null, { backdrop: "workshop", captureKeys: true });
              const stageB = ps.ui.stage3d(null, { backdrop: "studio", ortho: true, ps1: true });
              const split = ps.ui.splitPane(stageA, stageB, { ratio: 0.62 });
              split.style.flex = "1 1 auto";

              const foot = document.createElement("div");
              foot.className = "options-row";
              const snap2d = ps.ui.canvas2d({ width: 28, height: 28, pixelated: true, checkerboard: true });
              const note = ps.ui.textarea({ rows: 1, value: "Multi-actor scene + PS1 ortho preview", readOnly: true });
              note.style.width = "280px";
              note.style.height = "28px";
              note.style.padding = "2px 6px";
              note.style.resize = "none";
              foot.append(snap2d.el, note);

              bench.append(bar, split, foot);
              host.appendChild(bench);

              stageA.resize();
              stageB.resize();

              const heroUrl = "/api/plugins/lowpoly/asset/variant/rigged_mesh.glb?variant=default";
              const propBuf = b64ToBuf(propB64);

              await stageA.addActor("env", propBuf.slice(0), {
                position: [0.9, 0, -0.8],
                rotationY: -0.35,
              });
              const heroInfo = await stageA.addActor("hero", heroUrl, {
                position: [-0.55, 0, 0.55],
                rotationY: 0.28,
              });
              await stageA.addActor("held", propBuf, {
                scale: 0.22,
                attachTo: { actorId: "hero", bone: "RightHand", offset: [0, 0.04, 0], rotation: [0, 1.57, 0] },
              });

              await stageB.addActor("hero_ps1", heroUrl, {
                position: [0, 0, 0],
                rotationY: -0.4,
              });

              const bones = stageA.listBones("hero");
              const clips = stageA.listClips("hero");
              const chosenClip = clips.includes("Wave_Hello")
                ? "Wave_Hello"
                : clips.includes("Walk_Cycle")
                  ? "Walk_Cycle"
                  : clips[0];

              stageA.playClip("hero", chosenClip, { paused: true, loop: true, speed: 1.0 });
              stageA.seekClip("hero", 0);
              stageA.setCamera({ yaw: 18, pitch: 16 });
              stageA.fitView(1.18);
              const heldAt0 = stageA.getActor("held");
              const urlAt0 = stageA.toDataURL();

              // Seek halfway through clip + step 2 frames: bone-attached prop must follow the hand bone!
              stageA.seekClip("hero", 0.5, { normalized: true });
              stageA.stepFrame("hero", 24, 2);
              const heldAtMid = stageA.getActor("held");
              const clipState = stageA.getClipState("hero");
              const urlAtMid = stageA.toDataURL();

              stageB.playClip("hero_ps1", chosenClip, { paused: true });
              stageB.seekClip("hero_ps1", 0.35, { normalized: true });
              stageB.setCamera({ ortho: true, yaw: -24, pitch: 14 });
              stageB.fitView(1.22);
              const urlB = stageB.toDataURL();

              // A clip's data plays like the model's own clip, again and again, also on a model without clips
              const hand = () => {
                const bone = stageB._actors.get("hero_ps1").bones.find((b) => b.name.endsWith("RightHand"));
                return bone.getWorldPosition(bone.position.clone()).toArray();
              };
              const handAt = (clip) => {
                if (!stageB.playClip("hero_ps1", clip, { paused: true })) return null;
                stageB.seekClip("hero_ps1", 0.35, { normalized: true });
                return hand();
              };
              const fromModel = handAt(chosenClip);
              const { animation, ...data } = await (await fetch(`/api/plugins/lowpoly/clips/${chosenClip}`)).json();
              const walk = { ...data, name: "Away", loop: false, root: data.joints[Object.keys(data.joints)[0]].r.map((_, i) => [i, 0, 0]) };
              const fromData = [handAt(data), handAt(walk), handAt(data), handAt(chosenClip)];
              stageB.playClip("hero_ps1", walk, { paused: true });
              const dataState = stageB.getClipState("hero_ps1");
              let part = null;
              stageA._actors.get("env").root.traverse((n) => { if (n.isMesh) part ||= n; });
              const rest = part.position.y;
              const rise = { name: "Rise", fps: 30, loop: false, joints: { [part.name]: { t: [[0, 0, 0], [0, 1, 0]] } } };
              const played = stageA.playClip("env", rise, { paused: true });
              stageA.seekClip("env", 1, { normalized: true });
              const risen = part.position.y - rest;
              stageA.playClip("env", "bind");

              // Draw stageB's low-res PS1 frame into the 2D pixel canvas primitive
              const im = new Image();
              im.src = urlB;
              await im.decode();
              snap2d.ctx.drawImage(im, 0, 0, 28, 28);

              const countOpaque = async (dataUrl) => {
                const img = new Image();
                img.src = dataUrl;
                await img.decode();
                const c = document.createElement("canvas");
                c.width = img.width;
                c.height = img.height;
                const g = c.getContext("2d");
                g.drawImage(img, 0, 0);
                const d = g.getImageData(0, 0, c.width, c.height).data;
                let opaque = 0;
                for (let i = 3; i < d.length; i += 16) {
                  if (d[i] > 16) opaque++;
                }
                return { w: c.width, h: c.height, opaque };
              };
              const statsA = await countOpaque(urlAtMid);
              const statsB = await countOpaque(urlB);

              const dx = heldAtMid.worldPosition[0] - heldAt0.worldPosition[0];
              const dy = heldAtMid.worldPosition[1] - heldAt0.worldPosition[1];
              const dz = heldAtMid.worldPosition[2] - heldAt0.worldPosition[2];
              const boneDelta = Math.hypot(dx, dy, dz);

              window.__testStages = { stageA, stageB, bench, host, savedPad };
              return {
                heroTris: heroInfo.tris,
                boneCount: bones.length,
                clips,
                chosenClip,
                attachedTo: heldAtMid.attachedTo,
                boneDelta,
                clipTime: clipState.time,
                clipDuration: clipState.duration,
                frameChangedOnSeek: urlAt0 !== urlAtMid,
                backdropA: stageA.el.dataset.backdrop,
                backdropB: stageB.el.dataset.backdrop,
                stageBOrtho: !!stageB.camera.isOrthographicCamera,
                stageBPs1: !!stageB.getOptions().ps1,
                stageAClient: [stageA.el.clientWidth, stageA.el.clientHeight],
                stageBClient: [stageB.el.clientWidth, stageB.el.clientHeight],
                statsA,
                statsB,
                fromModel,
                fromData,
                dataState,
                unknownClip: stageB.playClip("hero_ps1", "No such clip"),
                partName: part.name,
                propClips: stageA.listClips("env"),
                played,
                risen,
                smoothDisabledOn2d: snap2d.ctx.imageSmoothingEnabled === false,
              };
            }""",
            prop_b64,
        )

        self.assertGreater(res["heroTris"], 50)
        self.assertGreaterEqual(res["boneCount"], 15)
        self.assertGreaterEqual(len(res["clips"]), 2)
        self.assertEqual(res["attachedTo"]["actorId"], "hero")
        self.assertIn("RightHand", res["attachedTo"]["bone"])
        self.assertGreater(res["boneDelta"], 1e-3, f"attached prop did not move with bone on seek: {res}")
        self.assertGreater(res["clipDuration"], 0.1)
        self.assertGreater(res["clipTime"], 0.0)
        self.assertTrue(res["frameChangedOnSeek"], "seeking clip did not change rendered pixels")
        self.assertEqual(res["backdropA"], "workshop")
        self.assertEqual(res["backdropB"], "studio")
        self.assertTrue(res["stageBOrtho"])
        self.assertTrue(res["stageBPs1"])
        self.assertGreater(res["stageAClient"][0], 250)
        self.assertGreater(res["stageBClient"][0], 180)
        self.assertGreater(res["statsA"]["opaque"], 100, f"stageA rendered blank: {res['statsA']}")
        self.assertGreater(res["statsB"]["opaque"], 50, f"stageB rendered blank: {res['statsB']}")
        # PS1 0.45 pixelRatio renders a smaller pixel buffer than stageA's native pixelRatio
        self.assertLess(res["statsB"]["h"], res["statsA"]["h"])
        self.assertTrue(res["smoothDisabledOn2d"])
        same, away, again, model = res["fromData"]
        for hand in (same, again, model):
            np.testing.assert_allclose(hand, res["fromModel"], atol=1e-3)
        self.assertGreater(np.abs(np.subtract(away, same)).max(), 1)
        self.assertEqual((res["dataState"]["clip"], res["dataState"]["loop"]), ("Away", False))
        self.assertFalse(res["unknownClip"])
        self.assertEqual(res["propClips"], [])
        self.assertTrue(res["played"], res["partName"])
        self.assertAlmostEqual(res["risen"], 1, places=3)

        shot_path = os.environ.get("POLYSPRITE_STAGE3D_SCREENSHOT", "").strip()
        if shot_path:
            os.makedirs(os.path.dirname(os.path.abspath(shot_path)), exist_ok=True)
            self.page.screenshot(path=shot_path, full_page=False)

        # Verify setOptions(studio/ortho) & removeActor/clearActors before full dispose()
        mid = self.js(
            """() => {
              const { stageA, stageB } = window.__testStages;
              stageA.setOptions({ backdrop: "studio", wireframe: true, flatShading: true, contactShadow: false });
              stageA.setCamera({ ortho: true, yaw: 45, pitch: 20, distance: 3.5 });
              const removedEnv = stageA.removeActor("env");
              const stillHasHero = !!stageA.getActor("hero");
              const glA = stageA.renderer.getContext();
              const glB = stageB.renderer.getContext();
              const aliveBefore = !glA.isContextLost() && !glB.isContextLost();
              stageA.dispose();
              stageB.dispose();
              const lostAfter = glA.isContextLost() && glB.isContextLost();
              const detached = !stageA.canvas.parentNode && !stageB.canvas.parentNode;
              const { bench, host, savedPad } = window.__testStages;
              bench.remove();
              host.style.padding = savedPad;
              delete window.__testStages;
              return { removedEnv, stillHasHero, aliveBefore, lostAfter, detached };
            }"""
        )
        self.assertTrue(mid["removedEnv"])
        self.assertTrue(mid["stillHasHero"])
        self.assertTrue(mid["aliveBefore"])
        self.assertTrue(mid["lostAfter"], "dispose() must release WebGL contexts cleanly")
        self.assertTrue(mid["detached"])

        # (c) LiteViewer on #panel-3d still loads and renders cleanly after Stage3D instances disposed!
        self.goto_3d(wait_mesh=True)
        lv = self.editor_js(
            """async () => {
              const cv = document.querySelector("#viewport canvas");
              const gl = cv.getContext("webgl2") || cv.getContext("webgl");
              return {
                hasCanvas: !!cv && cv.width > 0 && cv.height > 0,
                contextLost: gl ? gl.isContextLost() : true,
                boneCount: inspectGltfScene(currentGroup).boneCount,
              };
            }"""
        )
        self.assertTrue(lv["hasCanvas"])
        self.assertFalse(lv["contextLost"], "LiteViewer WebGL context must remain active")
        self.assertGreater(lv["boneCount"], 0)

        b = self.canvas_box()
        clip_b64 = base64.b64encode(self.page.screenshot(clip=b)).decode("ascii")
        center_diff = self.js(
            """async (b64) => {
              const img = new Image(); img.src = "data:image/png;base64," + b64; await img.decode();
              const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
              const g = c.getContext("2d"); g.drawImage(img, 0, 0);
              const d = g.getImageData(0, 0, c.width, c.height).data;
              const at = (x, y) => { const i = (y * c.width + x) * 4; return [d[i], d[i + 1], d[i + 2]]; };
              const bg = at(2, 2); let n = 0, diff = 0;
              for (let y = Math.floor(c.height * 0.3); y < c.height * 0.7; y += 3)
                for (let x = Math.floor(c.width * 0.4); x < c.width * 0.6; x += 3) {
                  const p = at(x, y); n++;
                  if (Math.abs(p[0] - bg[0]) + Math.abs(p[1] - bg[1]) + Math.abs(p[2] - bg[2]) > 24) diff++;
                }
              return diff / Math.max(1, n);
            }""",
            clip_b64,
        )
        self.assertGreater(center_diff, 0.05, "LiteViewer failed to draw mesh on #panel-3d after Stage3D dispose")


class Stage3DPrimitives(E2ETest):
    viewport = {"width": 1366, "height": 768}

    def test_ps_ui_primitives_and_run_job_busy_and_error_toast(self):
        out = self.js(
            """async () => {
              let inputVal = "";
              let changeVal = "";
              const ta = ps.ui.textarea({
                rows: 4,
                value: "init",
                placeholder: "Write notes",
                onInput: (v) => (inputVal = v),
                onChange: (v) => (changeVal = v),
              });
              ta.value = "edited";
              ta.dispatchEvent(new Event("input"));
              ta.dispatchEvent(new Event("change"));
              let typed = "";
              const line = ps.ui.input({ value: "a", onInput: (v) => (typed = v) });
              line.value = "one line";
              line.dispatchEvent(new Event("input"));

              const sp = ps.ui.splitPane(document.createElement("div"), document.createElement("div"), {
                ratio: 0.35,
                vertical: true,
              });
              const r0 = sp.getRatio();
              sp.setRatio(0.7);
              const r1 = sp.getRatio();

              let sawBusyDuringJob = false;
              const okRes = await ps.runJob("Saving character bio…", async () => {
                sawBusyDuringJob = !!uiState.busy;
                return ps.call("character.meta", { character_name: "Workbench Hero" });
              });
              const busyAfterOk = !!uiState.busy;

              const failRes = await ps.runJob("Failing action…", "nonexistent.plugin_action", {});
              const busyAfterFail = !!uiState.busy;

              return {
                rows: ta.rows,
                placeholder: ta.placeholder,
                inputVal,
                changeVal,
                line: [line.tagName, line.type, typed],
                r0,
                r1,
                sawBusyDuringJob,
                okValid: !!okRes,
                busyAfterOk,
                failRes,
                busyAfterFail,
              };
            }"""
        )
        self.assertEqual(out["rows"], 4)
        self.assertEqual(out["placeholder"], "Write notes")
        self.assertEqual(out["inputVal"], "edited")
        self.assertEqual(out["changeVal"], "edited")
        self.assertEqual(out["line"], ["INPUT", "text", "one line"])
        self.assertAlmostEqual(out["r0"], 0.35, places=3)
        self.assertAlmostEqual(out["r1"], 0.70, places=3)
        self.assertTrue(out["sawBusyDuringJob"], "ps.runJob must set uiState.busy while running")
        self.assertTrue(out["okValid"])
        self.assertFalse(out["busyAfterOk"])
        self.assertIsNone(out["failRes"])
        self.assertFalse(out["busyAfterFail"], "ps.runJob must clear uiState.busy after an error")
        self.wait_toast(r"No action 'nonexistent\.plugin_action'", error=True)


class KitStandalone(E2ETest):
    """Stage3D and the ps.ui components load on their own, as in a plugin page: three.js, its two loaders,
    viewer/kit.js, stage3d.js and ps_ui.js, with no studio script (tests/e2e/pages/kit_standalone.html)."""

    open_page = False
    viewport = {"width": 1366, "height": 768}

    def test_stage3d_and_ps_ui_need_only_the_kit(self):
        with open(os.path.join(ROOT, "tests", "e2e", "pages", "kit_standalone.html"), "rb") as f:
            html = f.read()
        with open(fixture("humanoid.glb"), "rb") as f:
            glb = f.read()
        self.context = self.new_context()
        page = self.context.new_page()
        page.on("console", lambda m: self.console.append((m.type, m.text)))
        page.on("pageerror", lambda e: self.console.append(("pageerror", str(e))))
        self.page = page
        page.route("**/kit-standalone/page.html", lambda r: r.fulfill(status=200, body=html, content_type="text/html"))
        page.route("**/kit-standalone/model.glb", lambda r: r.fulfill(status=200, body=glb, content_type="model/gltf-binary"))
        page.goto(Suite.base() + "/kit-standalone/page.html", wait_until="load")

        out = self.js(
            """async () => {
              const scripts = [...document.scripts].map((s) => new URL(s.src).pathname);
              const studio = ["LiteViewer", "ps", "uiState", "toast", "api", "psPipe"].filter((n) => n in window);
              const fetched = [];
              const fetchBytes = Stage3D.fetchBytes;
              Stage3D.fetchBytes = (url) => {
                fetched.push(url);
                return fetchBytes(url);
              };
              const root = document.getElementById("ps-root");
              const card = PsUi.card("Stage", { foldable: false });
              const box = document.createElement("div");
              box.style.cssText = "width:480px;height:360px;position:relative;";
              card.body.append(box, PsUi.slider({ label: "Size", min: 0, max: 2, step: 0.1, value: 1.2 }));
              root.appendChild(card);
              const st = PsUi.stage3d(box, { backdrop: "studio" });
              const info = await st.addActor("hero", "/kit-standalone/model.glb");
              st.fitView();
              st.renderNow();
              const img = new Image();
              img.src = st.toDataURL();
              await img.decode();
              const cv = document.createElement("canvas");
              cv.width = img.width;
              cv.height = img.height;
              const g = cv.getContext("2d");
              g.drawImage(img, 0, 0);
              const d = g.getImageData(0, 0, cv.width, cv.height).data;
              let drawn = 0;
              for (let i = 3; i < d.length; i += 4) if (d[i] > 0) drawn++;
              window.kitStage = st;
              return {
                scripts,
                studio,
                fetched,
                actor: !!info,
                drawn,
                live: Stage3D.liveCount(),
                kitFrozen: Object.isFrozen(ViewKit),
                kitKeys: Object.keys(ViewKit).length,
                cardFrame: getComputedStyle(card).borderImageSource !== "none" || getComputedStyle(card).backgroundImage !== "none",
              };
            }"""
        )
        self.assertEqual(out["scripts"], ["/static/vendor/three.min.js", "/static/vendor/OrbitControls.js",
                                          "/static/vendor/GLTFLoader.js", "/static/js/viewer/kit.js",
                                          "/static/js/stage3d.js", "/static/js/ps_ui.js"])
        self.assertEqual(out["studio"], [], "no studio globals in the page")
        self.assertEqual(out["fetched"], ["/kit-standalone/model.glb"], "addActor reads a URL through Stage3D.fetchBytes")
        self.assertTrue(out["actor"])
        self.assertGreater(out["drawn"], 500, "the model and floor are drawn")
        self.assertEqual(out["live"], 1)
        self.assertTrue(out["kitFrozen"])
        self.assertEqual(out["kitKeys"], 33)
        self.assertTrue(out["cardFrame"], "the card has the studio's frame from theme CSS")
        shots = os.environ.get("POLYSPRITE_E2E_SHOT_DIR", "").strip()
        if shots:
            os.makedirs(shots, exist_ok=True)
            page.screenshot(path=os.path.join(shots, "kit_standalone.png"))
        self.assertEqual(self.js("() => { window.kitStage.dispose(); return Stage3D.liveCount(); }"), 0)


class ViewerSuspend(E2ETest):
    """LiteViewer.suspend() stops the 3D view's render loop and resume() restarts it with nothing lost."""

    def prepare(self):
        ws_import("humanoid.glb")

    def test_suspend_stops_frames_and_resume_keeps_the_view(self):
        self.goto_3d()
        out = self.editor_js(
            """async () => {
              const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
              let frames = 0;
              const prev = LiteViewer.onViewChanged;
              LiteViewer.onViewChanged = (v) => {
                frames++;
                if (typeof prev === "function") prev(v);
              };
              await sleep(200);
              const running = frames;
              LiteViewer.setCameraView(20, 45);
              await sleep(200);
              const cam = LiteViewer.getCameraState();
              LiteViewer.suspend();
              const suspended = LiteViewer.isSuspended();
              frames = 0;
              await sleep(400);
              const whileSuspended = frames;
              LiteViewer.resume();
              LiteViewer.resume();
              await sleep(600);
              const resumed = frames;
              const after = LiteViewer.getCameraState();
              LiteViewer.onViewChanged = prev;
              return { running, suspended, whileSuspended, resumed, cam, after, isSuspended: LiteViewer.isSuspended() };
            }"""
        )
        self.assertGreater(out["running"], 3)
        self.assertTrue(out["suspended"])
        self.assertEqual(out["whileSuspended"], 0, "no frames while suspended")
        self.assertGreater(out["resumed"], 0)
        self.assertFalse(out["isSuspended"])
        for key in ("elevation", "azimuth", "distance"):
            self.assertAlmostEqual(out["cam"][key], out["after"][key], places=3, msg="the view is where it was")
        self.assertEqual(out["cam"]["ortho"], out["after"]["ortho"])
