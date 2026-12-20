// The Probe panel between the view and the bar: it has no height until it shows something.
export function mount(root, ps) {
  const some = ps.ui.checkbox("Some ticked");
  const row = ps.ui.frame({ title: "Probe panel" }, some, ps.ui.button("Use Probe", { primary: true }));
  some.querySelector("input").indeterminate = true;
  root.__probe = { show: (on) => root.replaceChildren(...(on ? [row] : [])) };
}
