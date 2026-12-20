// The Probe step's card: a field, a growing list, calls, and a pending edit (ES module in Shadow DOM).
export function mount(root, ps) {
  const log = [];
  const box = document.createElement("div");
  const size = ps.ui.select([{ id: "8", label: "8 px" }, { id: "16", label: "16 px" }], { value: "8" });
  box.appendChild(ps.ui.field("Size", size));
  const lines = document.createElement("div");
  lines.className = "probe-lines";
  box.appendChild(lines);

  const grow = (n) => {
    for (let i = 0; i < n; i++) {
      const p = document.createElement("p");
      p.textContent = `Line ${lines.children.length + 1}`;
      lines.appendChild(p);
    }
    return lines.children.length;
  };
  const shrink = () => lines.replaceChildren();

  const handle = ps.mount("step.card", box, { args: () => ({ size: Number(size.value) }) });
  const offState = ps.on("state", () => log.push("state"));
  const offPeers = ps.peers.on((d) => log.push(`peer:${d}`));

  const api = {
    ps,
    log,
    handle,
    grow,
    shrink,
    call: (id, req) => ps.call(id, req).then((v) => ({ ok: v }), (e) => ({ code: e.code, message: e.message })),
    note: (v) =>
      ps.pending.add({
        key: "note",
        label: "Note",
        value: v,
        previous: 0,
        action: "probe.note",
        step: "probe.step",
        args: (value) => ({ value }),
        show: (value) => log.push(`show:${value}`),
      }),
    foreignEdit: () =>
      ps.pending.add({ key: "x", label: "X", value: 1, previous: 0, action: "project.new", args: () => ({}) }).then(
        () => "ok",
        (e) => e.code,
      ),
  };
  root.__probe = api;
  window.__probeCard = api;

  return () => {
    offState?.();
    offPeers?.();
    handle?.unmount?.();
    if (window.__probeCard === api) window.__probeCard = null;
  };
}
