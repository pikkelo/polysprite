// An extra control in the Paint tool's options row (ES module in Shadow DOM).
export function mount(root, ps) {
  const b = ps.ui.hudButton("Probe", { onClick: () => ps.toast("Probe") });
  const handle = ps.mount("tool.options", b);
  const api = { ps };
  root.__probe = api;
  window.__probeOpts = api;
  return () => {
    handle?.unmount?.();
    if (window.__probeOpts === api) window.__probeOpts = null;
  };
}
