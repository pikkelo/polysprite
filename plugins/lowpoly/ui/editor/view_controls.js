// Display-only controls share the viewer state; menus never create pending edits.
const viewControls = (() => {
  let initialized = false;
  let lastOrientation = "";
  let lastLight = "";
  let lightSeq = 0;
function pixelIcon(kind){
  const pixels=new Set();
  const line=(x,y,ex,ey)=>{const dx=Math.abs(ex-x),sx=x<ex?1:-1,dy=-Math.abs(ey-y),sy=y<ey?1:-1;let err=dx+dy;for(;;){pixels.add(`${x},${y}`);if(x===ex&&y===ey)break;const e=2*err;if(e>=dy){err+=dy;x+=sx;}if(e<=dx){err+=dx;y+=sy;}}};
  const square=(x,y,size)=>{line(x,y,x+size,y);line(x+size,y,x+size,y+size);line(x+size,y+size,x,y+size);line(x,y+size,x,y);};
  if(kind==='reset'){line(2,6,2,3);line(2,3,5,1);line(5,1,11,1);line(11,1,14,4);line(14,4,14,11);line(14,11,11,14);line(11,14,4,14);line(4,14,1,11);line(0,4,4,4);line(1,5,3,5);line(2,6,2,6);square(6,6,4);}
  else{const bx=kind==='ortho'?6:8,by=1,bs=kind==='ortho'?8:5;square(bx,by,bs);square(1,6,8);line(1,6,bx,by);line(9,6,bx+bs,by);line(9,14,bx+bs,by+bs);}
  return `<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" shape-rendering="crispEdges" fill="currentColor">${[...pixels].map(p=>{const[x,y]=p.split(',');return `<rect x="${x}" y="${y}" width="1" height="1"/>`;}).join('')}</svg>`;
}

  function sync() {
    if (!initialized) return;
    const st = LiteViewer.state;
    $("hud-shading-options").hidden = !!st.unlit;
    const hasMesh = !$("edit-bar").classList.contains("no-mesh");
    for (const [id, key, invert] of [["hud-texture", "noTexture", true], ["hud-wire", "wireframe"],
      ["hud-ps1", "ps1"], ["hud-grid", "showGrid"], ["hud-wiggle", "wiggle"]]) {
      const input = $(id);
      input.checked = invert ? !st[key] : !!st[key];
      input.classList.toggle("active", input.checked);
      input.disabled = !hasMesh;
    }
    const backdrop = document.documentElement.dataset.backdrop || "workshop";
    const customBackdrop = backdrop.startsWith("#");
    $("hud-backdrop").value = customBackdrop ? "custom" : backdrop;
    $("hud-backdrop-color").hidden = !customBackdrop;
    if (customBackdrop) $("hud-backdrop-color").value = backdrop;
    $("hud-ghost").checked = !!uiState.ghostEnabled;
    $("hud-skeleton").checked = !!uiState.skeletonVisible;
    $("hud-skeleton").classList.toggle("active", !!uiState.skeletonVisible);
    if ($("hud-base-box")) $("hud-base-box").classList.toggle("active", !!uiState.ghostEnabled);
    const baseStyleRow = $("hud-base-style-row");
    const baseOpRow = $("hud-base-opacity-row");
    const baseStyle = typeof effectiveBaseOverlayStyle === "function" ? effectiveBaseOverlayStyle() : (uiState.baseOverlayStyle || "clay");
    if (baseStyleRow) {
      baseStyleRow.hidden = !uiState.ghostEnabled;
      baseStyleRow.querySelectorAll("[data-base-style]").forEach((button) => {
        const selected = button.dataset.baseStyle === baseStyle;
        button.classList.toggle("active", selected);
        button.setAttribute("aria-pressed", String(selected));
        button.disabled = !hasMesh;
      });
    }
    if (baseOpRow) {
      baseOpRow.hidden = !(uiState.ghostEnabled && baseStyle === "xray");
      const pct = Math.round((uiState.baseOverlayOpacity ?? 0.35) * 100);
      const opEl = $("hud-base-opacity");
      if (opEl) {
        opEl.value = String(pct);
        opEl.disabled = !hasMesh;
      }
      if ($("hud-base-opacity-val")) $("hud-base-opacity-val").textContent = `${pct}%`;
    }
    $("light-ball").hidden = !(st.unlit && st.light && !st.noTexture);
    document.querySelectorAll("[data-view-light]").forEach((button) => {
      const selected = !!st.unlit && st.light === button.dataset.viewLight;
      button.classList.toggle("active", selected);
      button.setAttribute("aria-pressed", String(selected));
      button.disabled = !hasMesh;
    });
    document.querySelectorAll("[data-view-option]").forEach((button) => {
      const selected = !!st[button.dataset.viewOption] === (button.dataset.value === "true")
        && !(button.dataset.viewOption === "unlit" && st.unlit && st.light);
      button.classList.toggle("active", selected);
      button.setAttribute("aria-pressed", String(selected));
      button.disabled = !hasMesh;
    });

    const ortho = !!st.ortho;
    const label = ortho ? "Orthographic · Switch to perspective" : "Perspective · Switch to orthographic";
    const projection = $("hud-ortho");
    projection.classList.toggle("active", ortho);
    projection.setAttribute("aria-pressed", String(ortho));
    projection.setAttribute("aria-label", label);
    projection.title = label;
    if (projection.dataset.projection !== String(ortho)) {
      projection.innerHTML = pixelIcon(ortho ? "ortho" : "perspective");
      projection.dataset.projection = String(ortho);
    }
    $("view-navigation").querySelectorAll("button").forEach((button) => { button.disabled = !hasMesh; });
  }

  // The shadow texture of the outfit on screen, read again whenever it may have changed.
  async function refreshLight() {
    if (!LiteViewer.state.light) return;
    const mine = ++lightSeq;
    const project = ps.state.get()?.project;
    const current = () => mine === lightSeq && project?.path === ps.state.get()?.project?.path;
    try {
      const data = await ps.call("texture.lighting", { variant: project?.active_variant || "default" });
      if (current()) await LiteViewer.setLightData(data, current);
    } catch (err) {
      if (current()) toast(err.message, true);
    }
  }

  // The ball shows the light as it falls on the model from here: lit and dark halves, and where it comes from.
  function drawLight() {
    const ball = $("light-ball");
    const to = ball.hidden ? null : LiteViewer.getLightInView();
    if (!to) return;
    const key = [to.x, to.y, to.z].map((v) => v.toFixed(2)).join();
    if (key === lastLight) return;
    lastLight = key;
    const size = ball.width;
    const ctx = ball.getContext("2d");
    const css = getComputedStyle(ball);
    const [edge, dark, lit, spot] = ["--ps-bg-0", "--ps-line-2", "--ps-text", "--ps-accent"].map((name) => css.getPropertyValue(name).trim());
    ctx.clearRect(0, 0, size, size);
    for (let py = 0; py < size; py++) {
      for (let px = 0; px < size; px++) {
        const x = (px + 0.5) / (size / 2 - 1) - size / (size - 2);
        const y = size / (size - 2) - (py + 0.5) / (size / 2 - 1);
        const r = Math.hypot(x, y);
        if (r > size / (size - 2)) continue;
        const facing = r < 1 ? x * to.x + y * to.y + Math.sqrt(1 - r * r) * to.z : 0;
        ctx.fillStyle = r >= 1 ? edge : to.z > 0 && Math.hypot(x - to.x, y - to.y) < 0.2 ? spot : facing > 0 ? lit : dark;
        ctx.fillRect(px, py, 1, 1);
      }
    }
  }

  // The light goes where the pointer is: over the ball it shines on that spot, past the rim from behind.
  function aimLight(event) {
    const box = $("light-ball").getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width * 2 - 1;
    const y = 1 - (event.clientY - box.top) / box.height * 2;
    const far = Math.hypot(x, y);
    const r = far <= 1 ? far : Math.max(0, 2 - far);
    const scale = far ? r / far : 0;
    LiteViewer.setLightInView(x * scale, y * scale, Math.sqrt(1 - r * r) * (far <= 1 ? 1 : -1));
  }

  function syncCamera(angles) {
    if (!angles || $("view-navigation").hidden) return;
    drawLight();
    const orientation = `${angles.elevation.toFixed(3)},${angles.azimuth.toFixed(3)}`;
    if (orientation === lastOrientation) return;
    lastOrientation = orientation;
    $("view-cube").style.transform = `rotateX(${-angles.elevation}deg) rotateY(${-angles.azimuth}deg)`;
    $("view-cube").querySelectorAll("[data-cam-view]").forEach((face) => {
      const [el, az] = face.dataset.camView.split(",").map(Number);
      const delta = Math.abs(((angles.azimuth - az + 540) % 360) - 180);
      const selected = Math.abs(angles.elevation - el) < .2 && (Math.abs(el) === 90 || delta < .2);
      face.setAttribute("aria-pressed", String(selected));
    });
  }

  function saveView() {
    const { showGrid, ps1, unlit, light } = LiteViewer.state;
    saveEditorPreference("view3d", JSON.stringify({ showGrid, ps1, unlit, light }));
  }

  async function init() {
    if (initialized) return;
    const saved = await ps.preferences.get("view3d").then(JSON.parse).catch(() => null);
    if (saved) {
      for (const key of ["showGrid", "ps1", "unlit"]) LiteViewer.setOption(key, saved[key]);
      LiteViewer.setLight(saved.light);
    }
    initialized = true;
    document.querySelectorAll(".view-menu > summary").forEach((summary) => {
      summary.addEventListener("click", (event) => {
        if (summary.getAttribute("aria-disabled") === "true") event.preventDefault();
      });
    });
    for (const [id, key] of [["hud-texture", "noTexture"], ["hud-wire", "wireframe"],
      ["hud-ps1", "ps1"], ["hud-grid", "showGrid"], ["hud-wiggle", "wiggle"]]) {
      $(id).onchange = () => {
        LiteViewer.toggle(key);
        if (key === "showGrid" || key === "ps1") saveView();
        sync();
      };
    }
    document.querySelectorAll("[data-view-option]").forEach((button) => {
      button.onclick = () => {
        const key = button.dataset.viewOption;
        const val = button.dataset.value === "true";
        LiteViewer.setOption(key, val);
        if (key === "unlit") {
          LiteViewer.setLight("");
          saveView();
        }
        if (key === "nearestFilter" && $("tex-nearest")) $("tex-nearest").checked = val;
        sync();
      };
    });
    document.querySelectorAll("[data-view-light]").forEach((button) => {
      button.onclick = () => {
        LiteViewer.setOption("unlit", true);
        LiteViewer.setLight(button.dataset.viewLight);
        saveView();
        sync();
        refreshLight();
      };
    });
    const ball = $("light-ball");
    ball.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      ball.setPointerCapture(event.pointerId);
      aimLight(event);
    });
    ball.addEventListener("pointermove", (event) => { if (ball.hasPointerCapture(event.pointerId)) aimLight(event); });
    ball.addEventListener("keydown", (event) => {
      const turn = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
      if (!turn) return;
      event.preventDefault();
      event.stopPropagation();
      const to = LiteViewer.getLightInView().applyAxisAngle(new THREE.Vector3(-turn[1], turn[0], 0), Math.PI / 12);
      LiteViewer.setLightInView(to.x, to.y, to.z);
    });
    document.querySelectorAll("[data-base-style]").forEach((button) => {
      button.onclick = () => {
        uiState.baseOverlayStyle = button.dataset.baseStyle || "clay";
        if (typeof syncBaseAndLayeredOutfits === "function") syncBaseAndLayeredOutfits();
        sync();
      };
    });
    if ($("hud-base-opacity")) {
      $("hud-base-opacity").oninput = () => {
        uiState.baseOverlayOpacity = Math.max(0.05, Math.min(1, (parseFloat($("hud-base-opacity").value) || 35) / 100));
        if (typeof syncBaseAndLayeredOutfits === "function") syncBaseAndLayeredOutfits();
        sync();
      };
    }
    const pickBackdropColor = () => ps.theme.setBackdrop($("hud-backdrop-color").value);
    $("hud-backdrop").onchange = () => ($("hud-backdrop").value === "custom" ? pickBackdropColor() : ps.theme.setBackdrop($("hud-backdrop").value));
    $("hud-backdrop-color").oninput = pickBackdropColor;
    // Settings changes it too, and the floor, the light and the cut's side view take their colors from it.
    new MutationObserver(() => { sync(); LiteViewer.applyLook(); })
      .observe(document.documentElement, { attributes: true, attributeFilter: ["data-backdrop"] });
    $("hud-ortho").onclick = () => { LiteViewer.toggle("ortho"); sync(); };
    $("hud-reset").innerHTML = pixelIcon("reset");
    $("hud-reset").onclick = () => LiteViewer.resetCamera();
    LiteViewer.onProjectionChanged = sync;
    LiteViewer.onViewChanged = syncCamera;

    const stage = $("view-cube-stage");
    let drag = null;
    const snap = (face) => {
      const [el, az] = face.dataset.camView.split(",").map(Number);
      LiteViewer.setCameraView(el, az);
    };
    stage.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || drag) return;
      drag = { id: event.pointerId, startX: event.clientX, startY: event.clientY,
        x: event.clientX, y: event.clientY, moved: false, face: event.target.closest("[data-cam-view]") };
      stage.setPointerCapture(event.pointerId);
      stage.focus({ preventScroll: true });
    });
    stage.addEventListener("pointermove", (event) => {
      if (!drag || drag.id !== event.pointerId) return;
      if (!drag.moved && Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) < 4) return;
      drag.moved = true;
      LiteViewer.orbitCameraStep((drag.x - event.clientX) * .5, (drag.y - event.clientY) * .5);
      drag.x = event.clientX;
      drag.y = event.clientY;
    });
    stage.addEventListener("pointerup", (event) => {
      if (!drag || drag.id !== event.pointerId) return;
      const { face, moved } = drag;
      drag = null;
      if (stage.hasPointerCapture(event.pointerId)) stage.releasePointerCapture(event.pointerId);
      if (face && !moved) snap(face);
    });
    stage.addEventListener("pointercancel", () => { drag = null; });
    stage.addEventListener("lostpointercapture", () => { drag = null; });
    stage.querySelectorAll("[data-cam-view]").forEach((face) => {
      face.addEventListener("click", (event) => { if (event.detail === 0) snap(face); });
    });
    stage.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home"].includes(event.key)) return;
      event.preventDefault();
      event.stopPropagation();
      if (event.key === "Home") LiteViewer.resetCamera();
      else LiteViewer.orbitCameraStep(event.key === "ArrowLeft" ? -15 : event.key === "ArrowRight" ? 15 : 0,
        event.key === "ArrowUp" ? -15 : event.key === "ArrowDown" ? 15 : 0);
    });
    sync();
    syncCamera(LiteViewer.getViewAngles());
  }
  return { init, sync, refreshLight };
})();
