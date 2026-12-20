/* Shell-owned capture and markup for the full app surface. */
(() => {
  "use strict";

  const colors = {
    Red: "#ff5c64", Yellow: "#ffda58", Green: "#6de59a", Blue: "#71a6ff", White: "#ffffff",
  };
  const button = (name, command, icon, shortcut = "", primary = false) =>
    `<button type="button" class="small${primary ? " primary" : ""}" aria-label="${name}" title="${name}${shortcut}" data-command="${command}"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-${icon}"/></svg></button>`;

  function bounds([x1, y1], [x2, y2]) {
    return [Math.min(x1, x2), Math.min(y1, y2), Math.abs(x1 - x2), Math.abs(y1 - y2)];
  }

  function paintMark(ctx, {tool, color, points}) {
    const [x, y] = points[0];
    const [endX, endY] = points.at(-1);
    ctx.strokeStyle = ctx.fillStyle = colors[color];
    ctx.lineWidth = 4;
    ctx.lineJoin = "miter";
    ctx.lineCap = "square";
    if (tool === "Rectangle") {
      ctx.strokeRect(x, y, endX - x, endY - y);
      return;
    }
    if (points.length === 1) {
      ctx.fillRect(x - 2, y - 2, 4, 4);
      return;
    }
    ctx.beginPath();
    ctx.moveTo(x, y);
    for (const [px, py] of points.slice(1)) ctx.lineTo(px, py);
    if (tool === "Arrow") {
      const angle = Math.atan2(endY - y, endX - x);
      const head = Math.min(16, Math.hypot(endX - x, endY - y));
      for (const side of [-1, 1]) {
        const arm = angle + side * Math.PI / 6;
        ctx.moveTo(endX - Math.cos(arm) * head, endY - Math.sin(arm) * head);
        ctx.lineTo(endX, endY);
      }
    }
    ctx.stroke();
  }

  async function editScreenshot(saved, save, signal) {
    const width = saved?.editor.width ?? window.innerWidth;
    const height = saved?.editor.height ?? window.innerHeight;
    const editor = saved?.editor ?? {width, height, crop: null, marks: [], cursor: 0, tool: "Marker", color: "Red"};
    let original = saved?.original;
    if (!original) {
      const bridge = window.__TAURI__?.core || window.__TAURI_INTERNALS__;
      if (!bridge?.invoke) throw new Error("Screenshots are available in the desktop app.");
      const png = await bridge.invoke("capture_app_window", {}).catch(error => {
        throw new Error(error?.message || String(error));
      });
      // Ignore a frame that closed while the native capture was pending.
      if (signal.aborted) return null;
      if (typeof Uint8Array.fromBase64 === "function") original = Uint8Array.fromBase64(png).buffer;
      else {
        const binary = atob(png);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
        original = bytes.buffer;
      }
    }
    const bitmap = await createImageBitmap(new Blob([original], {type: "image/png"}));
    if (signal.aborted) {
      bitmap.close();
      return null;
    }
    const sx = bitmap.width / width;
    const sy = bitmap.height / height;

    const dialog = document.createElement("dialog");
    dialog.className = "screenshot-editor";
    dialog.setAttribute("aria-label", "Mark screenshot");
    dialog.innerHTML = `
      <div class="screenshot-surface" tabindex="-1" autofocus>
        <canvas aria-hidden="true"></canvas><canvas aria-hidden="true"></canvas>
        <div class="screenshot-selection" aria-hidden="true" hidden></div>
      </div>
      <div class="screenshot-toolbar hud-group" role="group" aria-label="Screenshot tools" hidden>
        ${button("Marker", "Marker", "paint")}
        ${button("Rectangle", "Rectangle", "rectangle")}
        ${button("Arrow", "Arrow", "arrow")}
        <span class="screenshot-divider" aria-hidden="true"></span>
        ${Object.entries(colors).map(([name, ink]) =>
          `<button type="button" class="small screenshot-swatch" data-command="${name}" style="--ink:${ink}" title="${name}" aria-label="${name}"></button>`).join("")}
        <span class="screenshot-divider" aria-hidden="true"></span>
        ${button("Undo", "undo", "revert", " (Ctrl+Z)")}
        ${button("Attach", "attach", "confirm", " (Enter)", true)}
        ${button("Cancel", "cancel", "cancel", " (Esc)")}
      </div>
      <p class="screenshot-error hud-popover" role="alert" hidden></p>`;
    const surface = dialog.querySelector(".screenshot-surface");
    const [photo, marks] = dialog.querySelectorAll("canvas");
    const selection = dialog.querySelector(".screenshot-selection");
    const toolbar = dialog.querySelector(".screenshot-toolbar");
    const error = dialog.querySelector(".screenshot-error");
    const undo = toolbar.querySelector('[data-command="undo"]');
    const buttons = [...toolbar.querySelectorAll("button")];
    photo.width = marks.width = bitmap.width;
    photo.height = marks.height = bitmap.height;
    photo.getContext("2d").drawImage(bitmap, 0, 0);
    bitmap.close();
    const ctx = marks.getContext("2d");
    let scale = 1;
    let gesture = null;
    let saving = false;
    let finish;
    const result = new Promise(resolve => { finish = resolve; });

    const px = (value) => `${value}px`;
    function layout() {
      scale = Math.min(1, dialog.clientWidth / width, dialog.clientHeight / height);
      surface.style.width = px(width * scale);
      surface.style.height = px(height * scale);
      const region = editor.crop || (gesture && bounds(gesture.start, gesture.end));
      selection.hidden = !region;
      if (!region) return;
      const [x, y, w, h] = region.map(value => value * scale);
      Object.assign(selection.style, {left: px(x), top: px(y), width: px(w), height: px(h)});
      if (!editor.crop) return;
      const gap = 7;
      const margin = 8;
      const below = y + h + gap;
      const above = y - toolbar.offsetHeight - gap;
      const maxTop = dialog.clientHeight - toolbar.offsetHeight - margin;
      const top = below <= maxTop ? below : above >= margin ? above : maxTop;
      toolbar.style.top = px(top);
      toolbar.style.left = px(Math.max(margin, Math.min(x + w - toolbar.offsetWidth,
        dialog.clientWidth - toolbar.offsetWidth - margin)));
    }

    function drawMarks(target, crop, mark) {
      target.save();
      target.beginPath();
      target.rect(...crop);
      target.clip();
      for (let i = 0; i < editor.cursor; i++) paintMark(target, editor.marks[i]);
      if (mark) paintMark(target, mark);
      target.restore();
    }

    function render() {
      toolbar.hidden = !editor.crop;
      for (const b of buttons) {
        const command = b.dataset.command;
        if (Object.hasOwn(colors, command) || ["Marker", "Rectangle", "Arrow"].includes(command)) {
          b.setAttribute("aria-pressed", String(command === editor.color || command === editor.tool));
        }
        b.disabled = saving;
      }
      undo.disabled ||= editor.cursor === 0;
      layout();
      ctx.resetTransform();
      ctx.clearRect(0, 0, marks.width, marks.height);
      ctx.scale(sx, sy);
      if (editor.crop) drawMarks(ctx, editor.crop, gesture?.mark);
    }

    async function accept() {
      if (saving || gesture) return;
      if (!editor.crop) editor.crop = [0, 0, width, height];
      saving = true;
      error.hidden = true;
      render();
      try {
        const [x, y, w, h] = editor.crop;
        const left = Math.round(x * sx);
        const top = Math.round(y * sy);
        const output = document.createElement("canvas");
        output.width = Math.max(1, Math.round((x + w) * sx) - left);
        output.height = Math.max(1, Math.round((y + h) * sy) - top);
        const flat = output.getContext("2d");
        flat.drawImage(photo, -left, -top);
        flat.setTransform(sx, 0, 0, sy, -left, -top);
        drawMarks(flat, editor.crop);
        const png = await new Promise(resolve => output.toBlob(resolve, "image/png"));
        if (!png) throw new Error("Couldn't create the screenshot.");
        if (!signal.aborted) finish(await save({editor, png: await png.arrayBuffer(), original: saved ? null : original}));
      } catch (err) {
        error.textContent = err?.message || String(err);
        error.hidden = false;
      } finally {
        saving = false;
        render();
      }
    }

    function undoMark(redo = false) {
      editor.cursor = Math.max(0, Math.min(editor.marks.length, editor.cursor + (redo ? 1 : -1)));
      render();
    }

    function point(event, region = [0, 0, width, height]) {
      const [x, y, w, h] = region;
      const rect = surface.getBoundingClientRect();
      return [
        Math.max(x, Math.min(x + w, Math.round((event.clientX - rect.left) / scale))),
        Math.max(y, Math.min(y + h, Math.round((event.clientY - rect.top) / scale))),
      ];
    }

    surface.addEventListener("pointerdown", event => {
      if (event.button !== 0 || saving || gesture) return;
      const start = point(event);
      if (editor.crop) {
        const [x, y, w, h] = editor.crop;
        if (start[0] < x || start[1] < y || start[0] > x + w || start[1] > y + h) return;
      }
      const mark = editor.crop ? {tool: editor.tool, color: editor.color, points: [start]} : null;
      gesture = {id: event.pointerId, start, end: start, mark};
      surface.setPointerCapture(event.pointerId);
      render();
    });
    function move(event) {
      const next = point(event, editor.crop || undefined);
      if (next[0] === gesture.end[0] && next[1] === gesture.end[1]) return;
      gesture.end = next;
      const mark = gesture.mark;
      if (mark?.tool === "Marker") mark.points.push(next);
      else if (mark) mark.points[1] = next;
      render();
    }
    surface.addEventListener("pointermove", event => {
      if (gesture?.id === event.pointerId) move(event);
    });
    surface.addEventListener("pointerup", event => {
      if (gesture?.id !== event.pointerId) return;
      move(event);
      const {start, end, mark} = gesture;
      gesture = null;
      if (mark) {
        if (mark.tool === "Marker" || mark.points.length > 1) {
          editor.marks.splice(editor.cursor, editor.marks.length, mark);
          editor.cursor++;
        }
      } else {
        const region = bounds(start, end);
        editor.crop = region[2] > 0 && region[3] > 0 && Math.hypot(region[2], region[3]) > 4
          ? region : [0, 0, width, height];
      }
      render();
    });
    surface.addEventListener("lostpointercapture", event => {
      if (gesture?.id !== event.pointerId) return;
      gesture = null;
      render();
    });

    toolbar.addEventListener("click", event => {
      const command = event.target.closest("button")?.dataset.command;
      if (!command || saving || gesture) return;
      if (command === "attach") return accept();
      if (command === "cancel") return finish(null);
      if (command === "undo") return undoMark();
      if (Object.hasOwn(colors, command)) editor.color = command;
      else editor.tool = command;
      render();
    });
    const unregister = window.psKeyDispatch.register("screenshot-editor", event => {
      if (!dialog.open) return false;
      if (event.key === "Escape") {
        event.preventDefault();
        if (!saving) finish(null);
      } else if (event.key === "Enter") {
        event.preventDefault();
        accept();
      } else if ((event.ctrlKey || event.metaKey) && /^[zy]$/i.test(event.key)) {
        event.preventDefault();
        if (!saving && !gesture) undoMark(event.key.toLowerCase() === "y" || event.shiftKey);
      }
      return true;
    }, {phase: "capture", priority: 1000});
    dialog.addEventListener("cancel", event => {
      event.preventDefault();
      if (!saving) finish(null);
    });
    const abort = () => finish(null);
    signal.addEventListener("abort", abort, {once: true});
    window.addEventListener("resize", layout);
    document.body.append(dialog);
    try {
      dialog.showModal();
      render();
      return await result;
    } finally {
      dialog.close();
      dialog.remove();
      unregister();
      window.removeEventListener("resize", layout);
      signal.removeEventListener("abort", abort);
    }
  }

  window.psEditScreenshot = editScreenshot;
})();
