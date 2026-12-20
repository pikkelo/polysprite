// The viewport backdrop is one value, on <html data-backdrop>: a preset of theme.css by name, or a "#rrggbb" color.
window.psBackdrop = {
  valid: (value) => ["workshop", "studio", "night"].includes(value) || /^#[0-9a-f]{6}$/.test(value),
  show(value) {
    const root = document.documentElement;
    root.dataset.backdrop = this.valid(value) ? value : "workshop";
    root.style.setProperty("--ps-backdrop-color", root.dataset.backdrop);
  },
};

// Restore it before first paint (no flash, strict CSP external script).
{
  let saved = null;
  try {
    saved = localStorage.getItem("polysprite.backdrop");
  } catch (_) {}
  window.psBackdrop.show(saved);
}
