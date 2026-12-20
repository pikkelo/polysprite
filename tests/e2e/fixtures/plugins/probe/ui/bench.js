// The Probe workbench: a toolbar, edits with undo, a selection.
(function () {
  "use strict";
  const log = (window.probeLog = []);
  let value = 0;
  let applied = 0;
  let wbRef = null;
  const out = document.createElement("div");
  out.className = "probe-bench";
  const paint = () => (out.textContent = `Value ${value}`);
  const bump = (by) => {
    const before = value;
    value += by;
    paint();
    wbRef.pushUndo({ what: "Bump", undo: () => ((value = before), paint()), redo: () => ((value = before + by), paint()) });
    wbRef.edits({ count: value === applied ? 0 : 1 });
  };
  window.probeBump = (by) => bump(by || 1);
  window.probeValue = () => ({ value, applied });
  window.probeSelect = (on) => wbRef.selection(on);
  // Workers, WebAssembly, a bundled model and binary arguments
  window.probeWorker = (studioUrl) => new Promise((resolve) => {
    const src = `onmessage = async (e) => {
      let net = "open";
      try { await fetch(e.data.url); } catch (_) { net = "blocked"; }
      const m = await WebAssembly.instantiate(e.data.wasm);
      postMessage({ twice: e.data.n * 2, add: m.instance.exports.add(e.data.n, 1), net });
    };`;
    const w = new Worker(URL.createObjectURL(new Blob([src], { type: "text/javascript" })));
    w.onmessage = (e) => (w.terminate(), resolve(e.data));
    w.onerror = (e) => resolve({ error: String(e.message || "worker failed") });
    ps.assets.bytes("ui/tiny.wasm").then((wasm) => w.postMessage({ n: 21, url: `${studioUrl}/api/lite/state`, wasm }));
  });
  window.probeWasm = async () => (await WebAssembly.instantiate(await ps.assets.bytes("ui/tiny.wasm"))).instance.exports.add(2, 3);
  window.probeGlb = async () => {
    const el = document.createElement("div");
    el.style.cssText = "position:absolute;left:0;top:0;width:96px;height:96px";
    wbRef.root.appendChild(el);
    const st = ps.ui.stage3d(el);
    try {
      await st.addActor("box", "ui/box.glb");
      const a = st._actors.get("box");
      return { tris: a.tris, map: a.hadEmbeddedMap };
    } finally {
      st.dispose();
      el.remove();
    }
  };
  window.probeFlip = async (n) => {
    const data = new Uint8Array(n);
    for (let i = 0; i < n; i++) data[i] = i % 251;
    const got = await ps.call("probe.flip", { data, more: [data.buffer.slice(0, 2), "x"] });
    const back = new Uint8Array(got.back);
    return {
      n: got.n, buffer: got.back instanceof ArrayBuffer, first: back[0], last: back[back.length - 1],
      view: got.view instanceof ArrayBuffer ? new Uint8Array(got.view)[0] : null, more: got.more,
    };
  };
  window.probeFlipJob = () => new Promise((resolve) => {
    ps.jobs.enqueue("probe.flip", { data: new Uint8Array([1, 2, 3]).buffer }, {
      onDone: (r) => resolve(Array.from(new Uint8Array(r.back))),
      onError: (e) => resolve(e.code || e.message),
    });
  });
  window.probeFlipTooBig = () => ps.call("probe.flip", { data: new ArrayBuffer(64 * 1024 * 1024 + 1) }).then(() => "ok", (e) => e.code);
  ps.mount("screen.workbench", null, {
    toggles: [{ id: "wire", label: "Wire", value: false }],
    mount(wb) {
      wbRef = wb;
      window.probeWb = wb;
      wb.root.appendChild(out);
      paint();
      wb.toolbar.set([
        { id: "bump", kind: "button", label: "Bump", onClick: () => bump(1) },
        { kind: "sep" },
        { id: "side", kind: "segmented", choices: [["a", "Front"], ["b", "Back"]], value: "a", onChange: (v) => log.push(`side:${v}`) },
        { id: "note", kind: "status", text: "Ready" },
      ]);
    },
    onShow: () => log.push("show"),
    onHide: () => log.push("hide"),
    onToggle: (k, v) => log.push(`toggle:${k}:${v}`),
    onEscape: () => {
      log.push("escape");
      wbRef.selection(false);
      return true;
    },
    edits: {
      discard: () => {
        const was = value;
        value = applied;
        paint();
        wbRef.edits({ count: 0 });
        return () => {
          value = was;
          paint();
          wbRef.edits({ count: value === applied ? 0 : 1 });
        };
      },
      apply: async () => {
        applied = value;
        wbRef.edits({ count: 0 });
        log.push(`apply:${value}`);
      },
    },
  });
})();
