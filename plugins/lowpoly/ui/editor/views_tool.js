/* ==== TEXTURE-VIEWS: the 6 views Generate paints ====
 * 3 Texture › Views shows the 6 standard painted/refined views (Front, Right, Back, Left, Top,
 * Under) as thumbnails. Clicking a painted thumbnail edits it
 * (picture_edit.js); its corner button opens the large painted/refined comparison.
 * Names are as you see the model from the front: Right is the side on your right (azimuth 90). */
const VIEWS_BASE = [
  [0, 0, "Front"],
  [0, 90, "Right"],
  [0, 180, "Back"],
  [0, 270, "Left"],
  [90, 0, "Top"],
  [-90, 180, "Under"],
];

function viewsNorm(e, a) {
  const el = Math.round(Number(e) || 0);
  const az = ((Math.round((Number(a) || 0) / 30) * 30) % 360 + 360) % 360;
  if (el >= 90) return [90, 0];
  if (el <= -90) return [-90, 180];
  return [el, az];
}

function viewsKey(e, a) {
  return viewsNorm(e, a).join(",");
}

function viewName(e, a) {
  const [el, az] = viewsNorm(e, a);
  const hit = VIEWS_BASE.find(([be, ba]) => be === el && ba === az);
  if (hit) return hit[2];
  return `${az}°`;
}

// Index of each painted view by its key (the last Texture Model's cameras)
function viewsPaintedIndex() {
  const out = new Map();
  (uiState.paintedCameras || []).forEach(([e, a], i) => {
    const k = viewsKey(e, a);
    if (!out.has(k)) out.set(k, i);
  });
  return out;
}

// 3 Texture › Views: the 6 base views
function renderViewsGrid() {
  const box = $("views-box");
  const grid = $("views-grid");
  if (!box || !grid) return;
  const o = typeof getActiveOutfitObj === "function" ? getActiveOutfitObj() : null;
  const hasMesh = !!(o && (o.has_lp_mesh || o.has_final_mesh || o.has_rigged_mesh));
  box.hidden = !hasMesh;
  const hasRefined = !!(uiState.hasRefined && uiState.refined && uiState.refined.length);
  const hasSwapped = !hasRefined && !!(uiState.swapped && uiState.swapped.length);
  if (!(hasRefined && uiState.viewMode === "refined")) uiState.viewMode = "painted";
  const seg = $("views-src-seg");
  if (seg) {
    seg.hidden = !hasRefined;
    seg.querySelectorAll("[data-views-src]").forEach((b) => b.classList.toggle("active", b.dataset.viewsSrc === uiState.viewMode));
  }
  const imgs = uiState.viewMode === "refined" && hasRefined
    ? uiState.refined
    : hasSwapped
      ? uiState.swapped
      : uiState.painted || [];
  const painted = viewsPaintedIndex();
  grid.innerHTML = "";
  VIEWS_BASE.forEach(([e, a, name]) => {
    const key = viewsKey(e, a);
    const idx = painted.get(key);
    // A front-only refine preview has just the front: the other views show their paint.
    const b64 = idx !== undefined ? imgs[idx] || (uiState.painted || [])[idx] || null : null;
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = `vt${b64 ? "" : " new"}`;
    tile.dataset.viewKey = key;
    const im = document.createElement("span");
    im.className = "vt-im";
    if (b64) {
      const img = document.createElement("img");
      img.src = b64;
      img.alt = "";
      im.appendChild(img);
      const zm = document.createElement("span");
      zm.className = "vt-zoom";
      zm.title = "Compare large";
      zm.textContent = "⤢";
      zm.onclick = (event) => {
        event.stopPropagation();
        openMultiviewPreview(idx);
      };
      im.appendChild(zm);
      tile.title = `Edit ${name}`;
      tile.dataset.picIdx = String(idx);
      tile.onclick = () => openPicture(`view:${o.id}:${picViewSet()}:${idx}`);
    } else {
      tile.disabled = true;
      tile.title = `${name} · Not painted yet`;
    }
    const lb = document.createElement("span");
    lb.className = "vt-lb";
    lb.textContent = name;
    tile.append(im, lb);
    grid.appendChild(tile);
  });
  if (typeof updateRefineButtonState === "function") updateRefineButtonState();
  if (typeof picOnState === "function") picOnState();
}

function initViewsGrid() {
  const seg = $("views-src-seg");
  if (seg) {
    seg.addEventListener("click", (e) => {
      const b = e.target.closest("[data-views-src]");
      e.preventDefault(); // inside the summary: don't fold the box
      e.stopPropagation();
      if (!b) return;
      uiState.viewMode = b.dataset.viewsSrc;
      renderViewsGrid();
    });
  }
  renderViewsGrid();
}
/* ==== /TEXTURE-VIEWS ==== */
