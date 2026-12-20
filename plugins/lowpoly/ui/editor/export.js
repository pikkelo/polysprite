/* ==== UX-A: Export card (step 5) ==== */
function outfitBestKind(o) {
  if (!o) return null;
  if (o.has_rigged_mesh) return "rigged";
  if (o.has_final_mesh) return "final";
  if (o.has_lp_mesh) return "lp";
  return null;
}
function exportKindLabel(kind, outfit) {
  if (kind === "rigged") return outfit?.rig_info?.animations?.length ? "rigged + animated" : "rigged";
  return { final: "textured", lp: "untextured" }[kind];
}

function renderExportCard(p = computePipelineState()) {
  const list = $("export-outfit-list");
  if (!list) return;
  if (!uiState.exportUnchecked) uiState.exportUnchecked = new Set();
  const outfits = uiState.outfits || [];
  list.innerHTML = "";
  let exportable = 0;
  let readyCount = 0;
  const fallbackUrl = uiState.conceptUrl || null;
  outfits.forEach((o) => {
    const kind = outfitBestKind(o);
    if (kind) readyCount += 1;
    const checked = !!kind && !uiState.exportUnchecked.has(o.id);
    if (checked) exportable += 1;

    const tile = document.createElement("label");
    tile.className = "export-tile" + (checked ? " sel" : "") + (kind ? "" : " off");
    tile.title = kind
      ? `${o.name || o.id} (${exportKindLabel(kind, o)}) — click to ${checked ? "skip" : "include"}`
      : `${o.name || o.id} — no mesh yet`;

    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.className = "export-tile-input";
    chk.value = o.id;
    chk.disabled = !kind;
    chk.checked = checked;
    chk.onchange = () => {
      if (chk.checked) uiState.exportUnchecked.delete(o.id);
      else uiState.exportUnchecked.add(o.id);
      renderExportCard();
    };
    tile.appendChild(chk);

    if (checked) {
      const mark = document.createElement("span");
      mark.className = "export-tile-chk";
      mark.setAttribute("aria-hidden", "true");
      mark.textContent = "✓";
      tile.appendChild(mark);
    }

    const thumb = document.createElement("span");
    thumb.className = "export-tile-thumb";
    if (o.has_tpose && o.tpose_url) {
      const im = document.createElement("img");
      im.src = o.tpose_url;
      im.alt = "";
      im.draggable = false;
      thumb.appendChild(im);
    } else if (fallbackUrl) {
      const im = document.createElement("img");
      im.src = fallbackUrl;
      im.alt = "";
      im.draggable = false;
      thumb.appendChild(im);
    } else {
      const empty = document.createElement("span");
      empty.className = "export-tile-thumb-empty";
      empty.textContent = "—";
      thumb.appendChild(empty);
    }
    tile.appendChild(thumb);

    const nm = document.createElement("span");
    nm.className = "export-tile-nm";
    nm.textContent = o.name || o.id;
    tile.appendChild(nm);

    const role = document.createElement("span");
    role.className = "export-tile-role";
    role.textContent = !kind
      ? "No mesh"
      : uiState.kind === "prop"
        ? exportKindLabel(kind, o)
        : o.id === "default"
          ? "Base"
          : o.outfit_kind === "garment"
            ? "Garment"
            : "Outfit";
    tile.appendChild(role);

    list.appendChild(tile);
  });

  const olRow = $("export-outline-row");
  if (olRow) {
    const anyOutline = outfits.some((o) => outfitBestKind(o) && o.tex_cfg && o.tex_cfg.outline && o.tex_cfg.outline !== "none");
    olRow.hidden = !anyOutline;
  }

  const bundleRow = $("export-bundle-row");
  if (bundleRow) {
    bundleRow.hidden = exportable < 2 || uiState.kind === "prop";
    const mode = uiState.exportBundle === "merged" ? "merged" : "separate";
    for (const [id, val] of [["export-bundle-separate", "separate"], ["export-bundle-merged", "merged"]]) {
      const b = $(id);
      if (!b) continue;
      b.classList.toggle("active", mode === val);
      b.setAttribute("aria-pressed", String(mode === val));
    }
  }
  if ($("btn-export-pick-current")) $("btn-export-pick-current").disabled = readyCount === 0;
  if ($("btn-export-pick-all")) $("btn-export-pick-all").disabled = readyCount === 0;
  if (!uiState.busy) {
    $("btn-export-zip").disabled = exportable === 0;
    $("btn-export-zip").title = exportable
      ? `Save a .zip (into the exports folder) with ${exportable} outfit${exportable === 1 ? "" : "s"} and a contents list`
      : "Locked: needs a 3D mesh (step 2)";
  }
}

function exportZip() {
  const ids = Array.from(document.querySelectorAll("#export-outfit-list input:checked")).map((c) => c.value);
  if (!ids.length) return toast("Tick at least one outfit with a mesh.", true);
  const q = {
    variants: ids,
    engine: $("export-engine").value || "godot",
    nearest: $("tex-nearest").checked,
    shader: $("export-include-shader").checked,
    animations: $("export-include-animations").checked,
    atlas: $("export-include-atlas").checked,
    outline: !$("export-include-outline") || $("export-include-outline").checked,
  };
  if (uiState.kind === "prop") {
    // Prop export options: any control in #export-prop-opts with data-export-param="name" -> ?name=value
    document.querySelectorAll("#export-prop-opts [data-export-param]").forEach((el) => {
      const val = el.type === "checkbox" ? el.checked : el.value;
      if (val !== undefined && val !== null && val !== "") q[el.dataset.exportParam] = val;
    });
  } else if (ids.length >= 2 && uiState.exportBundle === "merged") {
    q.merge_outfits = true;
  }
  return exportSaveZip(ids, q); // POLISH-B (B27, B33)
}

// ==== POLISH-B (B27, B33): Export first says what is out of date (plugins' parts the export leaves
// out), then writes the zip into the app's exports folder (POST /export/save) so the card can name the
// file and offer Show in Folder.
async function exportStaleParts(ids) {
  const out = [];
  for (const oid of ids) {
    const o = (uiState.outfits || []).find((x) => x.id === oid);
    if (!o) continue;
    const { stale } = await outfitWarnings("export", oid);
    if (stale.length) out.push({ name: o.name || oid, stale });
  }
  return out;
}

function exportSaveZip(ids, q) {
  return guardInFlight("exportSaveZip", () => exportSaveZipRun(ids, q)); // BUGBASH-F12
}
async function exportSaveZipRun(ids, q) {
  if (uiState.busy) return toast("A job is running: export when it finishes.", true);
  setBusy(true, "Checking export…", "export");
  let stale;
  try {
    stale = await exportStaleParts(ids);
  } catch (err) {
    setBusy(false);
    toast(err.message, true);
    return;
  }
  if (stale.length) {
    setBusy(false);
    const names = stale.map((x) => (stale.length > 1 || ids.length > 1 ? `${x.name}: ` : "") + x.stale.join(", ")).join(" · ");
    const pick = await askChoice({
      title: "Some parts are out of date",
      message: [`${names}: made for an older mesh, so the export leaves them out.`],
      choices: [CHOICE_CANCEL, { id: "skip", label: "Export Without Them", primary: true }],
    });
    if (!pick) return;
  }
  setBusy(true, "Exporting outfits…", "export");
  try {
    const res = await runEditorJob(uiState.busyLabel, "export.save", q);
    if (!res || res.interrupted) {
      if (res?.interrupted) notifyStopped();
      return;
    }
    uiState.lastExport = res;
    renderLastExport();
    document.dispatchEvent(new CustomEvent("ps:exported", { detail: { outfits: ids.length, file: res.file, folder: res.folder, path: res.path } })); // theme.js: "Boxed!"
    toast(`Saved ${res.file} in the exports folder.`);
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

function renderLastExport() {
  const box = $("export-last");
  if (!box) return;
  const r = uiState.lastExport;
  box.hidden = !r;
  if (!r) return;
  $("export-last-file").textContent = r.file;
  $("export-last-file").title = `${r.path}\n${(r.files || []).length} files inside`;
}
// ==== /POLISH-B ====

async function initExportCard() {
  if (!$("btn-export-zip")) return;
  $("btn-export-zip").onclick = exportZip;
  if ($("btn-export-pick-current")) {
    $("btn-export-pick-current").onclick = () => {
      const active = uiState.activeOutfit || "default";
      uiState.exportUnchecked = new Set(
        (uiState.outfits || []).filter((o) => o.id !== active).map((o) => o.id)
      );
      renderExportCard();
    };
  }
  if ($("btn-export-pick-all")) {
    $("btn-export-pick-all").onclick = () => {
      uiState.exportUnchecked = new Set();
      renderExportCard();
    };
  }
  document.querySelectorAll("[data-export-bundle]").forEach((btn) => {
    btn.onclick = () => {
      uiState.exportBundle = btn.dataset.exportBundle === "merged" ? "merged" : "separate";
      renderExportCard();
    };
  });
  if ($("btn-export-show")) $("btn-export-show").onclick = () => uiState.lastExport && ps.assets.revealExport(uiState.lastExport.file); // POLISH-B (B33)
  try {
    const eng = await ps.preferences.get("exportEngine");
    if (eng && $("export-engine").querySelector(`option[value="${eng}"]`)) $("export-engine").value = eng;
  } catch (_) {}
  for (const [id, key] of [["export-include-shader", "exportShader"], ["export-include-animations", "exportAnimations"]]) {
    $(id).checked = (await ps.preferences.get(key).catch(() => null)) !== false;
    $(id).addEventListener("change", () => ps.preferences.set(key, $(id).checked).catch(() => {}));
  }
  $("export-engine").addEventListener("change", () => {
    try {
      ps.preferences.set("exportEngine", $("export-engine").value).catch(() => {});
    } catch (_) {}
  });
}
