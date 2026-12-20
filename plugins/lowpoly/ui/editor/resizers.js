function clampSideW(px) {
  const maxW = Math.max(300, Math.min(640, Math.floor(window.innerWidth * 0.52)));
  return Math.round(Math.max(260, Math.min(maxW, px)));
}

function clampSidebarW(_is3d, px) {
  return clampSideW(px);
}

function bindPanelResizer(sash, key, getWidth, applyWidth, clampWidth, direction = 1) {
  sash.tabIndex = 0;
  const reset = () => {
    saveEditorPreference(key, "");
    applyWidth(null);
    window.dispatchEvent(new Event("resize"));
  };
  sash.addEventListener("dblclick", reset);
  sash.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home"].includes(event.key)) return;
    event.preventDefault();
    event.stopPropagation();
    if (event.key === "Home") return reset();
    const width = clampWidth(getWidth() + direction * (event.key === "ArrowLeft" ? -10 : 10));
    applyWidth(width);
    saveEditorPreference(key, String(width));
    window.dispatchEvent(new Event("resize"));
  });
  sash.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    event.preventDefault();
    const startX = event.clientX, startWidth = getWidth();
    let width = startWidth;
    sash.classList.add("dragging");
    document.body.classList.add("is-resizing-sidebar");
    sash.setPointerCapture(event.pointerId);
    const move = (e) => {
      width = clampWidth(startWidth + direction * (e.clientX - startX));
      applyWidth(width);
    };
    const end = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", end);
      window.removeEventListener("pointercancel", end);
      sash.classList.remove("dragging");
      document.body.classList.remove("is-resizing-sidebar");
      saveEditorPreference(key, String(Math.round(width)));
      window.dispatchEvent(new Event("resize"));
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", end);
    window.addEventListener("pointercancel", end);
  });
}

const saveEditorPreference = (key, value) => ps.preferences.set(key, value).catch(() => {});

async function initEditorResizers() {
  const panel = $("panel-3d");
  const sidebar = psSidebar3d();
  const deck = $("outfit-deck");
  const root = document.documentElement;
  function add(host, element, key, css, className, label, clamp) {
    const apply = width => {
      if (width === null) root.style.removeProperty(css);
      else root.style.setProperty(css, clamp(width) + "px");
    };
    const bar = document.createElement("div");
    bar.className = className;
    bar.setAttribute("role", "separator");
    bar.setAttribute("aria-orientation", "vertical");
    bar.setAttribute("aria-label", label);
    bar.title = "Drag to resize panel · Double-click to reset";
    bindPanelResizer(bar, key, () => element.getBoundingClientRect().width, apply, clamp);
    host.appendChild(bar);
    return ps.preferences.get(key).then(value => {
      const width = parseInt(value, 10);
      if (Number.isFinite(width)) apply(width);
    }).catch(() => {});
  }
  const clampSide = width => clampSidebarW(true, width);
  const clampDeck = width => Math.round(Math.max(220, Math.min(640, panel.clientWidth - sidebar.getBoundingClientRect().width - 400, width)));
  await Promise.all([
    add(panel, sidebar, "sideW3d", "--ps-side-w-3d", "sidebar-resizer", "Resize sidebar", clampSide),
    add(deck, deck, "outfitW", "--ps-outfit-w", "outfit-deck-resizer", "Resize outfits", clampDeck),
  ]);
}
