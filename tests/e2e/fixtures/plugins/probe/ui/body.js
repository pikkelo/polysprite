// A line under the Texture card (ES module in Shadow DOM).
export function mount(root, ps) {
  const p = document.createElement("div");
  p.className = "probe-body";
  p.textContent = "Probe";
  const handle = ps.mount("step.body", p);
  return () => handle?.unmount?.();
}
