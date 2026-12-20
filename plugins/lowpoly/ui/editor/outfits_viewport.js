/* ======================================================================== */
/* Tab 4: Outfits, Cloth Swap, Aligned Mesh, Bake & Auto-Rig                */
/* ======================================================================== */

function getActiveOutfitObj() {
  return (uiState.outfits || []).find((o) => o.id === uiState.activeOutfit) || null;
}

function getBaseOutfitObj() {
  return (uiState.outfits || []).find((o) => o.id === "default") || null;
}

function outfitHasAnyMesh(o) {
  return !!(o && (o.has_rigged_mesh || o.has_final_mesh || o.has_lp_mesh || o.has_hp_mesh));
}

function bestOutfitMeshUrl(o) {
  if (!o) return null;
  const stage = o.has_rigged_mesh ? "rigged" : o.has_final_mesh ? "final" : o.has_lp_mesh ? "lp" : o.has_hp_mesh ? "hp" : null;
  return stage ? o.mesh_assets[stage] : null;
}

function defaultBaseOverlayStyle() {
  const baseObj = getBaseOutfitObj();
  return baseObj && (baseObj.has_final_mesh || baseObj.has_rigged_mesh) ? "textured" : "clay";
}

function effectiveBaseOverlayStyle() {
  return uiState.baseOverlayStyle || defaultBaseOverlayStyle();
}

function isActiveGarment() {
  const o = getActiveOutfitObj();
  return !!(o && o.id !== "default" && o.outfit_kind === "garment" && uiState.kind !== "prop");
}

function syncGarmentModeUI() {
  const activeObj = getActiveOutfitObj();
  const kind = activeObj?.outfit_kind === "garment" ? "garment" : "full";
  for (const [id, val] of [["outfit-kind-full", "full"], ["outfit-kind-garment", "garment"]]) {
    const btn = $(id);
    if (!btn) continue;
    const active = kind === val;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
  const isGarment = isActiveGarment();
  document.body.classList.toggle("outfit-garment", isGarment);
  if ($("swap-prompt-fields")) {
    const tposeMode = effectiveOutfitTposeMode(activeObj);
    const isConceptMode = uiState.activeOutfit !== "default" && !isGarment && tposeMode === "from_concept";
    $("swap-prompt-fields").hidden = isConceptMode || isGarment;
  }
  updateExtensionPositions();
  syncGarmentInpaintBox();
}

function buildOutfitStepPills(o) {
  const isProp = uiState.kind === "prop";
  const has3d = !!(o.has_hp_mesh || o.has_lp_mesh || o.has_final_mesh || o.has_rigged_mesh);
  const partsDone =
    typeof propPartsDone === "function"
      ? propPartsDone(o)
      : !!(o.has_rigged_mesh || (o.rig_info && o.rig_info.preset === "prop_parts"));
  const model = typeof psPipelineSteps === "function" ? psPipelineSteps() : null;
  const isActive = o.id === (uiState.activeOutfit || "default");

  const corePill = (id, fallbackLabel) => {
    if (id === "tpose") {
      return {
        id,
        label: isProp ? "View" : fallbackLabel || "T-Pose",
        done: !!o.has_tpose,
        warn: o.tpose_warning || "",
      };
    }
    if (id === "mesh") {
      return { id, label: fallbackLabel || "Mesh", done: has3d, warn: "" };
    }
    if (id === "texture") {
      return {
        id,
        label: fallbackLabel || "Texture",
        done: !!o.has_final_mesh,
        warn: o.has_final_mesh && o.texture_warning ? o.texture_warning : "",
      };
    }
    if (id === "rig") {
      return { id, label: fallbackLabel || "Rig", done: !!o.has_rigged_mesh, warn: "" };
    }
    if (id === "parts") {
      return { id, label: fallbackLabel || "Parts", done: partsDone, warn: "" };
    }
    return null;
  };

  if (!model) {
    const ids = isProp
      ? [...(o.has_tpose ? ["tpose"] : []), "mesh", "texture", "parts"]
      : ["tpose", "mesh", "texture", "rig"];
    return ids.map((id) => corePill(id)).filter(Boolean);
  }

  const pills = [];
  let addedParts = false;
  const hasModelParts = model.some((s) => s.id === "parts");
  for (const s of model) {
    if (s.id === "export") continue;
    if (isProp && s.id === "rig") continue;
    if (isProp && s.id === "tpose" && !o.has_tpose) continue;
    const known = corePill(s.id, s.card);
    if (known) {
      pills.push(known);
    } else {
      const done = isActive
        ? !!s.done
        : Array.isArray(s.produces) && s.produces.length > 0 && s.produces.every((a) => !!(o[`has_${a}`] || o[a]));
      pills.push({ id: s.id, label: s.card || s.id, done, warn: "" });
    }
    if (isProp && !hasModelParts && s.id === "texture") {
      pills.push(corePill("parts", "Parts"));
      addedParts = true;
    }
  }
  if (isProp && !hasModelParts && !addedParts) {
    pills.push(corePill("parts", "Parts"));
  }
  return pills;
}

function liveTposeCardImage(url) {
  const im = document.createElement("img");
  im.src = url;
  im.alt = "Live T-Pose preview";
  im.draggable = false;
  im.dataset.live = "tpose";
  return im;
}

// A T-pose job's preview frame: kept in state and drawn only on the card of the outfit the job runs for.
function setLiveTposePreview(url) {
  const live = uiState.liveTposePreview;
  if (!live) return;
  live.url = url;
  const media = document.querySelector(
    `#outfit-deck-grid .outfit-card[data-outfit-id="${CSS.escape(live.variantId)}"] .outfit-card-media`
  );
  if (!media) return;
  const im = media.querySelector('img[data-live="tpose"]');
  if (im) im.src = url;
  else media.replaceChildren(liveTposeCardImage(url));
}

function renderOutfitSelectors() {
  const outfits = uiState.outfits || [];
  const deck = $("outfit-deck-grid");
  if (deck) {
    const tip = $("outfit-step-tip");
    if (tip) tip.hidden = true;
    deck.innerHTML = "";
    outfits.forEach((o) => {
      const isActive = o.id === uiState.activeOutfit;
      const isSelecting = o.id === _selectingOutfitId;
      const isDeleting = o.id === _deletingOutfitId;
      const card = document.createElement("div");
      card.className = "outfit-card"
        + (isActive ? " active" : "")
        + (isSelecting ? " is-busy is-selecting" : "")
        + (isDeleting ? " is-busy is-deleting" : "");
      if (isSelecting || isDeleting) card.setAttribute("aria-busy", "true");
      card.dataset.outfitId = o.id;

      const head = document.createElement("div");
      head.className = "outfit-card-head";
      const titleRow = document.createElement("div");
      titleRow.className = "outfit-card-title-row";
      const nameEl = document.createElement("span");
      nameEl.className = "outfit-card-name";
      nameEl.textContent = o.name || o.id;
      titleRow.appendChild(nameEl);
      if (uiState.kind !== "prop" && (o.id === "default" ? outfits.length > 1 : true)) {
        const roleTag = document.createElement("span");
        roleTag.className = "outfit-card-role";
        roleTag.textContent = o.id === "default" ? "Base" : o.outfit_kind === "garment" ? "Garment" : "Variant";
        titleRow.appendChild(roleTag);
      }
      head.appendChild(titleRow);

      const acts = document.createElement("span");
      acts.className = "outfit-card-acts";

      function cardAction(label, icon, style, run) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "ghost " + style;
        button.title = label;
        button.setAttribute("aria-label", label);
        const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        svg.setAttribute("class", "ps-ico");
        svg.setAttribute("aria-hidden", "true");
        const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
        use.setAttribute("href", "#ps-icon-" + icon);
        svg.appendChild(use);
        button.appendChild(svg);
        button.onclick = (e) => {
          e.stopPropagation();
          run(o.id);
        };
        acts.appendChild(button);
        return button;
      }

      if (!isActive && outfitHasAnyMesh(o)) {
        const isShown = o.id === "default" ? !!uiState.ghostEnabled : !!uiState.layeredOutfits?.has(o.id);
        const eyeBtn = cardAction(isShown ? "Hide in view" : "Wear together in view",
          isShown ? "eye" : "eye-off", "outfit-card-eye", toggleOutfitEye);
        eyeBtn.classList.toggle("on", isShown);
        eyeBtn.dataset.outfitEye = o.id;
        eyeBtn.setAttribute("aria-pressed", String(isShown));
      }
      if (o.id !== "default") {
        const actions = [];
        if (uiState.kind === "character" && o.outfit_kind !== "garment") {
          actions.push(cardAction("Make Default", "crown", "outfit-card-eye", makeDefaultOutfit));
        }
        actions.push(cardAction("Delete outfit", "trash", "outfit-card-del", deleteOutfit));
        for (const button of actions) {
          button.dataset.lockBusy = "";
          button.disabled = !!uiState.busy;
        }
      }
      if (acts.childElementCount) head.appendChild(acts);

      const media = document.createElement("div");
      media.className = "outfit-card-media checkerboard";
      const conceptFallbackUrl = !o.tpose_url ? uiState.conceptUrl || null : null;
      const liveUrl = uiState.liveTposePreview?.variantId === o.id ? uiState.liveTposePreview.url : null;
      if (liveUrl) {
        media.appendChild(liveTposeCardImage(liveUrl));
      } else if (o.has_tpose && o.tpose_url) {
        const im = document.createElement("img");
        im.src = o.tpose_url;
        im.alt = o.name || o.id;
        im.draggable = false;
        media.appendChild(im);
        const cutBtn = document.createElement("button");
        cutBtn.type = "button";
        cutBtn.className = "inline-cutout-btn";
        cutBtn.textContent = "Edit";
        cutBtn.title = uiState.kind === "prop" ? "Edit the view" : "Edit the T-pose";
        cutBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
        cutBtn.addEventListener("click", async (e) => {
          e.stopPropagation();
          if (o.id !== uiState.activeOutfit) await selectOutfit(o.id);
          openPicture(`outfit:${o.id}`);
        });
        media.appendChild(cutBtn);
      } else if (conceptFallbackUrl) {
        const im = document.createElement("img");
        im.src = conceptFallbackUrl;
        im.alt = `${o.name || o.id} (Concept)`;
        im.title = uiState.kind === "prop" ? "Using Concept (no clean view)" : "Using Concept (no T-Pose)";
        if (uiState.conceptUrl) im.className = "zoom-pixel";
        im.draggable = false;
        media.appendChild(im);
        const tag = document.createElement("span");
        tag.className = "thumb-tag";
        tag.textContent = "Concept";
        tag.title = im.title;
        media.appendChild(tag);
      } else {
        const empty = document.createElement("span");
        empty.className = "thumb-empty";
        empty.textContent = uiState.kind === "prop" ? "No clean view (optional)" : "No T-Pose yet";
        media.appendChild(empty);
      }
      const picture = media.querySelector("img");
      if (picture) {
        const syncAspect = () => {
          if (picture.naturalWidth && picture.naturalHeight) {
            media.style.setProperty("--outfit-aspect", `${picture.naturalWidth} / ${picture.naturalHeight}`);
          }
        };
        picture.addEventListener("load", syncAspect);
        if (picture.complete) syncAspect();
      }

      const foot = document.createElement("div");
      foot.className = "outfit-card-foot";
      const meter = document.createElement("div");
      meter.className = "outfit-card-meter";
      meter.setAttribute("role", "group");
      meter.setAttribute("aria-label", "Progress");
      const pipe = buildOutfitStepPills(o);
      card.title = `${o.name || o.id}: ${pipe
        .map((p) => `${p.label} ${p.warn ? `warning (${p.warn})` : p.done ? "done" : "not yet"}`)
        .join(" → ")}`;
      pipe.forEach((p, i) => {
        if (i) {
          const arrow = document.createElement("span");
          arrow.className = "outfit-dot-arrow";
          arrow.textContent = "›";
          foot.appendChild(arrow);
        }
        const d = document.createElement("span");
        d.className = "outfit-dot" + (p.warn ? " warn" : p.done ? " on" : "");
        d.textContent = (!p.warn && p.done ? "✓ " : "") + p.label;
        if (p.warn) d.title = p.warn;
        foot.appendChild(d);

        const seg = document.createElement("span");
        seg.className = "outfit-seg" + (p.warn ? " warn" : p.done ? " on" : "");
        seg.dataset.step = p.id;
        const tipText = p.warn
          ? `${p.label}: ${p.warn}`
          : p.done
            ? `✓ ${p.label}`
            : `${p.label}: not yet`;
        seg.dataset.tip = tipText;
        seg.title = "";
        seg.setAttribute("aria-label", tipText);
        meter.appendChild(seg);
      });

      card.appendChild(head);
      card.appendChild(media);
      card.appendChild(foot);
      card.appendChild(meter);
      deck.appendChild(card);
    });
  }

}

/* ==== Compact outfit bar (single standard outfit layout above the viewport) ==== */
function syncGarmentInpaintBox() {
  if (typeof garmentSyncCardSummary === "function") garmentSyncCardSummary();
}

function tposeLabel() {
  return uiState.kind === "prop" ? "Clean View" : "T-Pose";
}

async function uploadDirectTPoseFile(file) {
  if (!file) return;
  setBusy(true, `Uploading ${tposeLabel()}…`);
  try {
    await ps.call("tpose.upload", {
      variant: uiState.activeOutfit || "default",
      image_b64: await fileBase64(file),
    });
    await applySessionSnapshot(await editorState(), false);
    toast(`${tposeLabel()} image uploaded.`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
    if ($("file-tpose")) $("file-tpose").value = "";
  }
}

async function initOutfitStrip() {
  // The outfit name in the strip follows the name field while typing (it is saved on change)
  $("swap-outfit-name")?.addEventListener("input", () => {
    const nm = $("swap-outfit-name").value.trim();
    const el = document.querySelector("#outfit-deck-grid .outfit-card.active .outfit-card-name");
    if (el && nm) el.textContent = nm;
  });
  document.querySelectorAll("#outfit-source-row [data-tpose-mode]").forEach((btn) => {
    btn.onclick = () => updateOutfitSource(btn.dataset.tposeMode);
  });
  if (typeof initGarmentInpaintStudio === "function") initGarmentInpaintStudio();

  const deck = $("outfit-deck-grid");
  if (deck) {
    const hideStepTip = () => {
      const tip = $("outfit-step-tip");
      if (tip) tip.hidden = true;
    };
    const showStepTip = (seg) => {
      const tip = $("outfit-step-tip");
      if (!tip || !seg || !seg.dataset.tip) {
        hideStepTip();
        return;
      }
      tip.textContent = seg.dataset.tip;
      tip.classList.toggle("is-done", seg.classList.contains("on"));
      tip.classList.toggle("is-warn", seg.classList.contains("warn"));
      tip.hidden = false;
      const box = seg.getBoundingClientRect();
      const left = Math.round(box.left + box.width / 2 - tip.offsetWidth / 2);
      tip.style.left = `${Math.max(4, Math.min(left, window.innerWidth - tip.offsetWidth - 4))}px`;
      tip.style.top = `${Math.min(Math.round(box.bottom + 4), window.innerHeight - tip.offsetHeight - 4)}px`;
    };
    let pointerDown = null;
    deck.addEventListener("pointerover", (e) => {
      const seg = e.target?.closest?.(".outfit-seg");
      if (seg) showStepTip(seg);
      else hideStepTip();
    });
    deck.addEventListener("pointerleave", hideStepTip);
    deck.addEventListener("pointerdown", (e) => {
      hideStepTip();
      if (e.button !== 0 || e.target?.closest?.("button")) {
        pointerDown = null;
        return;
      }
      const card = e.target?.closest?.(".outfit-card");
      const id = card?.dataset.outfitId || null;
      pointerDown = id ? { id, card, x: e.clientX, y: e.clientY } : null;
    });
    deck.addEventListener("pointercancel", () => { pointerDown = null; });
    deck.addEventListener("pointerup", (e) => {
      if (!pointerDown || e.button !== 0 || e.target?.closest?.("button")) return;
      // If a concurrent re-render (e.g. input blur->change saving meta or SSE state sync) detached
      // the card between pointerdown and pointerup, Chromium drops the click event entirely: recover here.
      if (!pointerDown.card.isConnected) {
        const down = pointerDown;
        pointerDown = null;
        if (Math.hypot(e.clientX - down.x, e.clientY - down.y) <= 8) {
          const under = e.target?.closest?.(".outfit-card")?.dataset.outfitId
            || document.elementFromPoint(e.clientX, e.clientY)?.closest?.(".outfit-card")?.dataset.outfitId;
          if (under === down.id) selectOutfit(down.id);
        }
      }
    });
    deck.addEventListener("click", (e) => {
      const down = pointerDown;
      pointerDown = null;
      if (e.target?.closest?.("button")) return;
      let targetId = e.target?.closest?.(".outfit-card")?.dataset.outfitId || null;
      if (!targetId && down) {
        const under = document.elementFromPoint(e.clientX, e.clientY)?.closest?.(".outfit-card")?.dataset.outfitId;
        if (under === down.id) targetId = down.id;
      }
      if (targetId) selectOutfit(targetId);
    });
    deck.addEventListener("scroll", hideStepTip, { passive: true });
    deck.addEventListener("wheel", (e) => {
      hideStepTip();
      if (deck.scrollWidth <= deck.clientWidth) return;
      if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
        deck.scrollLeft += e.deltaY;
        e.preventDefault();
      }
    }, { passive: false });
  }
}

let _pendingOutfitMetaSave = null;
let _selectingOutfitId = null;
let _deletingOutfitId = null;

function clearSelectingOutfitCards() {
  document.querySelectorAll("#outfit-deck-grid .outfit-card.is-selecting").forEach((el) => {
    el.classList.remove("is-busy", "is-selecting");
    el.removeAttribute("aria-busy");
  });
}

async function createNewOutfitQuick(kind = "full") {
  if (uiState.busy) return;
  const isGarment = kind === "garment";
  const nextNum = (uiState.outfits || []).length + 1;
  const name = isGarment ? `Garment ${nextNum}` : `Variant ${nextNum}`;
  if (!(await confirmMeshReplace("Switching to a new outfit", { switchingOutfits: true }))) return;
  if (isGarment) {
    const baseObj = getBaseOutfitObj();
    if (baseObj && baseObj.has_tpose && baseObj.tpose_url && typeof openGarmentInpaintStudio === "function") {
      openGarmentInpaintStudio({ pendingNewName: name });
      return;
    }
  }
  const btn = $(isGarment ? "btn-new-garment" : "btn-new-outfit");
  const otherBtn = $(isGarment ? "btn-new-outfit" : "btn-new-garment");
  const prevText = btn ? btn.textContent : "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Adding…";
    btn.classList.add("is-busy");
  }
  if (otherBtn) otherBtn.disabled = true;
  setBusy(true, isGarment ? "Adding garment…" : "Adding variant…");
  try {
    const st = await ps.call("outfits.create", {
      name,
      outfit_kind: isGarment ? "garment" : "full",
      outfit_prompt: "",
      outfit_negative: "",
    });
    await applySessionSnapshot(st);
    toast(isGarment
      ? `Created garment '${name}'. Paint its mask over the base T-pose and describe the item.`
      : `Created variant '${name}'. Describe its clothes on the left.`);
    if (!document.activeElement?.matches("input, textarea")) $("swap-outfit-prompt").focus();
  } catch (err) {
    toast(err.message, true);
  } finally {
    if (btn) {
      btn.textContent = prevText;
      btn.classList.remove("is-busy");
    }
    setBusy(false);
    syncGarmentInpaintBox();
  }
}

async function saveActiveOutfitMeta(silent = true) {
  const targetVariant = uiState.activeOutfit;
  if (!targetVariant || targetVariant === "default") return;
  const name = ($("swap-outfit-name")?.value || "").trim();
  const outfit_prompt = ($("swap-outfit-prompt")?.value || "").trim();
  const outfit_negative = ($("swap-outfit-negative")?.value || "").trim();
  const saveTask = (async () => {
    try {
      const st = await ps.call("outfits.update", {
        variant: targetVariant,
        name: name || undefined,
        outfit_prompt,
        outfit_negative,
      });
      if (!_selectingOutfitId && uiState.activeOutfit === targetVariant) {
        await applySessionSnapshot(st);
      }
      if (!silent) toast("Saved outfit details.");
    } catch (err) {
      toast(err.message, true);
    }
  })();
  _pendingOutfitMetaSave = saveTask;
  try {
    await saveTask;
  } finally {
    if (_pendingOutfitMetaSave === saveTask) _pendingOutfitMetaSave = null;
  }
}

async function selectOutfit(outfitId) {
  if (!outfitId || outfitId === uiState.activeOutfit || _selectingOutfitId === outfitId) return;
  // BUGBASH-F2/F6: outfit cards are divs (data-lock-busy can't disable them): no switching mid-job / mid-load
  if (uiState.busy) {
    toast("A job is running: switch outfits when it finishes.");
    renderOutfitSelectors();
    return;
  }
  if (!(await confirmMeshReplace("Switching outfits", { switchingOutfits: true }))) {
    renderOutfitSelectors(); // put the outfit picker back on the active outfit
    return;
  }
  closeMultiviewPreview();
  _selectingOutfitId = outfitId;
  clearSelectingOutfitCards();
  const card = document.querySelector(`#outfit-deck-grid .outfit-card[data-outfit-id="${CSS.escape(outfitId)}"]`);
  if (card) {
    card.classList.add("is-busy", "is-selecting");
    card.setAttribute("aria-busy", "true");
  }
  try {
    if (_pendingOutfitMetaSave) await _pendingOutfitMetaSave;
    const st = await ps.call("outfits.select", { variant: outfitId });
    uiState.activeMeshStage = null;
    await applySessionSnapshot(st);
  } catch (err) {
    toast(err.message, true);
  } finally {
    if (_selectingOutfitId === outfitId) {
      _selectingOutfitId = null;
      clearSelectingOutfitCards();
    }
  }
}

async function makeDefaultOutfit(variant) {
  if (uiState.busy || _selectingOutfitId) return;
  if (uiState.outfits.some(o => o.outfit_kind === "garment") &&
      await ps.preferences.get("skipMakeDefault").catch(() => null) !== "1") {
    const pick = await askChoice({
      title: "Change the Default Outfit?",
      message: ["Garments still fit the old body. Check them with Clear Body and re-apply Match Base."],
      choices: [CHOICE_CANCEL, { id: "swap", label: "Make Default", primary: true }],
    });
    if (pick !== "swap") return;
  }
  if (!(await confirmMeshReplace("Changing the Default Outfit", { switchingOutfits: true }))) return;
  closeMultiviewPreview();
  if (uiState.busy) return;
  setBusy(true, "Changing the Default Outfit…");
  try {
    if (_pendingOutfitMetaSave) await _pendingOutfitMetaSave;
    const st = await ps.call("outfits.make_default", { variant });
    uiState.activeMeshStage = null;
    await applySessionSnapshot(st);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function deleteOutfit(targetId) {
  if (!targetId || targetId === "default" || uiState.busy) return;
  const o = (uiState.outfits || []).find((x) => x.id === targetId) || {};
  const parts = [];
  if (o.has_tpose) parts.push("T-pose");
  if (o.has_hp_mesh || o.has_lp_mesh) parts.push("3D mesh");
  if (o.has_final_mesh || o.has_baked_mesh) parts.push("texture");
  if (o.knife_cuts > 0) parts.push(`${o.knife_cuts} knife cut${o.knife_cuts === 1 ? "" : "s"}`);
  if (o.paint_layer_texels) parts.push("paint touch-ups");
  if (o.has_rigged_mesh) parts.push("rig & clips");
  if (Array.isArray(o.custom_anims) && o.custom_anims.length) parts.push(`${o.custom_anims.length} imported clip(s)`);
  const unsavedHere = targetId === uiState.activeOutfit && viewerHasUnsavedEdits();
  if (parts.length || unsavedHere) {
    const lines = [
      parts.length ? `This removes its ${parts.join(", ")}.` : "It has no generated files yet.",
      "Undo restores the outfit and its saved files.",
      unsavedHere ? "Unsaved 3D touch-ups will be lost." : "",
    ];
    const skip = await ps.preferences.get("skipDeleteOutfit").catch(() => null) === "1";
    if (!skip && !(await confirmDelete({ title: `Delete outfit '${o.name || targetId}'?`, lines, label: "Delete Outfit" }))) return;
  }
  _deletingOutfitId = targetId;
  const card = document.querySelector(`#outfit-deck-grid .outfit-card[data-outfit-id="${CSS.escape(targetId)}"]`);
  if (card) {
    card.classList.add("is-busy", "is-deleting");
    card.setAttribute("aria-busy", "true");
  }
  setBusy(true, "Deleting outfit…");
  try {
    const st = await ps.call("outfits.delete", { variant: targetId });
    uiState.activeMeshStage = null;
    await applySessionSnapshot(st);
    toast(`Deleted outfit '${o.name || targetId}'.`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    if (_deletingOutfitId === targetId) _deletingOutfitId = null;
    if (card && card.isConnected) {
      card.classList.remove("is-busy", "is-deleting");
      card.removeAttribute("aria-busy");
    }
    setBusy(false);
    syncGarmentInpaintBox();
  }
}

function effectiveOutfitTposeMode(o) {
  if (!o || o.id === "default") return "from_concept";
  if (o.outfit_kind === "garment") return "cloth_swap";
  return o.tpose_mode === "from_concept" ? "from_concept" : "cloth_swap";
}

function renderOutfitConceptPicker(activeObj) {
  const picker = $("outfit-concept-picker");
  if (!picker) return;
  const list = uiState.concepts || [];
  const chosenId = (activeObj && activeObj.source_concept_id) || uiState.mainConceptId || (list[list.length - 1] && list[list.length - 1].id) || "";
  picker.replaceChildren();
  if (!list.length) {
    const empty = document.createElement("span");
    empty.className = "mono-dim";
    empty.textContent = "No concepts yet";
    picker.appendChild(empty);
    return;
  }
  list.forEach((c, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "xs-tile" + (c.id === chosenId ? " sel" : "");
    btn.setAttribute("role", "option");
    btn.setAttribute("aria-selected", String(c.id === chosenId));
    btn.title = `Concept #${idx + 1}` + (c.palette && c.palette.source !== "none" && c.palette.name ? ` · ${c.palette.name}` : "");
    const picture = document.createElement("span");
    picture.className = "xs-ti";
    const im = document.createElement("img");
    im.src = c.url;
    im.alt = `Concept #${idx + 1}`;
    im.draggable = false;
    picture.appendChild(im);
    const label = document.createElement("span");
    label.className = "xs-tl";
    label.textContent = `#${idx + 1}`;
    btn.append(picture, label);
    if (c.palette && c.palette.source !== "none" && Array.isArray(c.palette.colors) && c.palette.colors.length) {
      const bar = document.createElement("span");
      bar.className = "xs-tile-pal";
      c.palette.colors.slice(0, 12).forEach((hex) => {
        const sw = document.createElement("i");
        sw.style.background = hex;
        bar.appendChild(sw);
      });
      btn.appendChild(bar);
    }
    btn.onclick = () => updateOutfitSource(null, c.id);
    picker.appendChild(btn);
  });
}

async function updateOutfitSource(mode, conceptId) {
  if (uiState.activeOutfit === "default" || uiState.busy) return;
  const activeObj = getActiveOutfitObj();
  const nextMode = mode || effectiveOutfitTposeMode(activeObj);
  const body = { variant: uiState.activeOutfit, tpose_mode: nextMode };
  if (conceptId !== undefined && conceptId !== null) body.source_concept_id = conceptId;
  else if (nextMode === "from_concept" && activeObj && !activeObj.source_concept_id && uiState.mainConceptId) {
    body.source_concept_id = uiState.mainConceptId;
  }
  try {
    const st = await ps.call("outfits.update", body);
    await applySessionSnapshot(st);
  } catch (err) {
    toast(err.message, true);
  }
}

function renderTPoseSection(preserveDraft = true) {
  const isNonDefault = uiState.activeOutfit !== "default";
  const activeObj = getActiveOutfitObj();
  const isGarment = isActiveGarment();
  const tposeMode = effectiveOutfitTposeMode(activeObj);
  const isSwap = isNonDefault && tposeMode === "cloth_swap";
  const isConceptMode = isNonDefault && !isGarment && tposeMode === "from_concept";

  $("tpose-build").hidden = isSwap || uiState.kind === "prop";
  $("cloth-swap-fields").hidden = !isNonDefault;
  if ($("outfit-source-row")) $("outfit-source-row").hidden = !isNonDefault || isGarment;
  for (const [id, val] of [["outfit-source-swap", "cloth_swap"], ["outfit-source-concept", "from_concept"]]) {
    const btn = $(id);
    if (!btn) continue;
    const active = tposeMode === val;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
  if ($("outfit-concept-wrap")) $("outfit-concept-wrap").hidden = !isConceptMode;
  if ($("swap-prompt-fields")) $("swap-prompt-fields").hidden = isConceptMode || isGarment;
  if (isConceptMode) renderOutfitConceptPicker(activeObj);

  $("swap-advanced-wrap").hidden = !isSwap;
  $("ref-source-row").hidden = isSwap;
  $("btn-gen-tpose").title = isNonDefault ? "Generate this outfit's T-pose" : "Generate the T-pose";
  const editBtn = $("btn-edit-tpose");
  editBtn.hidden = !$("panel-3d").classList.contains("no-variants") || !activeObj?.has_tpose;
  editBtn.onclick = () => openPicture(`outfit:${uiState.activeOutfit}`);
  const clrBtn = $("btn-clear-tpose");
  if (clrBtn) clrBtn.hidden = !(activeObj && activeObj.has_tpose);

  if (activeObj) {
    const focused = preserveDraft ? document.activeElement : null;
    const name = $("swap-outfit-name");
    const prompt = $("swap-outfit-prompt");
    const negative = $("swap-outfit-negative");
    if (name !== focused) name.value = activeObj.name || activeObj.id;
    if (prompt !== focused) prompt.value = activeObj.outfit_prompt || "";
    if (negative !== focused) negative.value = activeObj.outfit_negative || "";
  }
  syncGarmentModeUI();
  if (typeof xsSyncSeed === "function") xsSyncSeed("tpose");
  schedulePromptPreview();
}

async function uploadCustomRefFile(file) {
  if (!file) return;
  setBusy(true, "Uploading reference character…");
  try {
    const out = await ps.call("tpose.upload_ref", { image_b64: await fileBase64(file) });
    uiState.customRefUrl = out.custom_ref_url ? await ps.assets.url(out.custom_ref_url).catch(() => null) : null;
    $("ref-source").value = "custom";
    toast(`Reference loaded (${out.size[0]}×${out.size[1]})`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
    $("file-ref").value = "";
  }
}

function tposeSeedPicked() {
  const o = (uiState.outfits || []).find((x) => x.id === uiState.activeOutfit);
  if (!o || !o.has_tpose || o.tpose_seed === undefined || o.tpose_seed === null || o.tpose_seed < 0) return null;
  const label = uiState.kind === "prop"
    ? "Clean View"
    : (o.id === "default" ? "T-Pose" : (o.name || o.id));
  return { seed: o.tpose_seed, label };
}

let _tposeMp = null;
function tposeMpCtl() {
  if (!_tposeMp && typeof xsMegapixelsInit === "function") {
    _tposeMp = xsMegapixelsInit({
      inputId: "tpose-megapixels",
      aspectId: "ref-aspect",
      outId: "tpose-size",
      containerSel: "#card-step-tpose",
      getBounds: () => ({
        min: (TPOSE_RESOLUTION && TPOSE_RESOLUTION.min) || 0.25,
        max: (TPOSE_RESOLUTION && TPOSE_RESOLUTION.max) || 2,
        def: (TPOSE_RESOLUTION && TPOSE_RESOLUTION.default_megapixels) || 0.5,
      }),
      computeSize: (aspect, mp) => {
        if (!TPOSE_RESOLUTION) return null;
        const [w, h] = (aspect || DEFAULT_TPOSE_ASPECT).split(":").map(Number);
        const grid = w === h ? TPOSE_RESOLUTION.square_alignment : TPOSE_RESOLUTION.alignment;
        const unit = Math.max(grid, Math.round(Math.sqrt(mp * 1000000 / (w * h)) / grid) * grid);
        return { width: w * unit, height: h * unit };
      },
    });
  }
  return _tposeMp;
}

function tposeMegapixels() { return tposeMpCtl() ? tposeMpCtl().value() : 0.5; }

function tposeResolutionArgs() {
  const min = (TPOSE_RESOLUTION && TPOSE_RESOLUTION.min) || 0.25;
  const max = (TPOSE_RESOLUTION && TPOSE_RESOLUTION.max) || 2;
  return {
    aspect: $("ref-aspect").value || DEFAULT_TPOSE_ASPECT,
    megapixels: Math.max(min, Math.min(max, tposeMegapixels())),
  };
}

function syncTposeSize() { if (TPOSE_RESOLUTION) tposeMpCtl()?.sync(); }
function initTposeSizeControls() { tposeMpCtl()?.bind(); }

async function generateTPose() {
  const activeObj = getActiveOutfitObj();
  const isNonDefault = uiState.activeOutfit !== "default";
  const tposeMode = effectiveOutfitTposeMode(activeObj);
  const isSwap = isNonDefault && tposeMode === "cloth_swap";
  const sourceConceptId = !isSwap && isNonDefault
    ? ((activeObj && activeObj.source_concept_id) || uiState.mainConceptId || null)
    : null;
  const outfitName = ($("swap-outfit-name")?.value || "").trim();
  const outfitPrompt = $("swap-outfit-prompt").value.trim();
  const outfitNegative = $("swap-outfit-negative").value.trim();

  const isPropView = uiState.kind === "prop";
  uiState.liveTposePreview = { variantId: uiState.activeOutfit || "default", url: null };
  setBusy(true, `Generating ${tposeLabel()}…`, "tpose");
  try {
    await withSuppressedStateSnapshot(async () => {
      if (isNonDefault) {
        await ps.call("outfits.update", {
          variant: uiState.activeOutfit,
          name: outfitName || undefined,
          outfit_prompt: outfitPrompt,
          outfit_negative: outfitNegative,
          tpose_mode: tposeMode,
          source_concept_id: sourceConceptId || undefined,
        });
      }
      const useTposeLora = $("ref-use-tpose-lora") ? $("ref-use-tpose-lora").checked : true;
      const usePixelLora = $("ref-use-pixel-lora") ? $("ref-use-pixel-lora").checked : false;
      const extraLoraFile = $("ref-lora")?.value ?? "";
      const extraLoraStrength = effectiveStyleLoraStrength("ref-lora", "ref-extra-lora-strength");
      const rawSwapStrength = parseFloat($("swap-lora-strength")?.value ?? "1.0");
      const swapStrength = Number.isFinite(rawSwapStrength) ? rawSwapStrength : 1.0;
      const resolution = tposeResolutionArgs();
      const out = await runEditorJob(uiState.busyLabel, "tpose.generate", {
        variant: uiState.activeOutfit,
        mode: isSwap ? "cloth_swap" : "from_concept",
        concept_id: sourceConceptId || undefined,
        outfit_prompt: outfitPrompt,
        outfit_negative: outfitNegative,
        lock_base_seed: $("ref-lock-seed").checked,
        use_3d_lora_on_swap: useTposeLora,
        swap_lora_3d_strength: swapStrength,
        prompt: $("ref-prompt").value,
        negative: $("ref-negative").value,
        auto_tags: xsAutoTagsValue("tpose-auto-tags"),
        auto_negative: xsAutoTagsValue("tpose-auto-avoid"),
        ref_source: $("ref-source").value || "concept",
        use_tpose_lora: useTposeLora,
        use_pixel_lora: usePixelLora,
        ...tposeBuildArgs(),
        style_x: usePixelLora ? readPixelStyleAxis("ref-style-x") : undefined,
        style_y: usePixelLora ? readPixelStyleAxis("ref-style-y") : undefined,
        extra_lora_file: extraLoraFile,
        extra_lora_strength: extraLoraStrength,
        ref_strength: parseFloat($("ref-strength").value || "1.0"),
        ref_end: 1.0,
        ref_megapixels: parseFloat($("ref-megapixels").value || "0.25"),
        remove_bg: true,
        ...resolution,
        seed: parseInt($("ref-seed").value || "-1", 10),
      });
      if (!out || out.interrupted) {
        if (out?.interrupted) {
          renderTPoseSection();
          notifyStopped();
        }
        return;
      }
      if (out.variants) {
        await applySessionSnapshot(out);
      } else {
        const snap = await editorState();
        await applySessionSnapshot(snap);
      }
      if (out.tpose_warning) toast(out.tpose_warning, true);
      else toast(isPropView ? "Clean View ready: Auto meshes it now." : "T-pose ready.");
    });
  } catch (err) {
    renderTPoseSection();
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    const shown = uiState.liveTposePreview?.url;
    uiState.liveTposePreview = null;
    setBusy(false);
    if (shown) renderOutfitSelectors(); // Stop or failure: the card shows the outfit's real T-pose again
    syncGarmentInpaintBox();
  }
}

async function clearTPose() {
  if (uiState.busy) return;
  setBusy(true, `Clearing ${tposeLabel()}…`);
  try {
    const st = await ps.call("tpose.clear", { variant: uiState.activeOutfit || "default" });
    await applySessionSnapshot(st);
    toast("Cleared — mesh will use the concept.");
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false);
    syncGarmentInpaintBox();
  }
}

function viewLabelForIndex(idx) {
  const cam = (uiState.paintedCameras || [])[idx]; // TEXTURE-VIEWS: the view's name
  if (cam) return viewName(cam[0], cam[1]);
  if (typeof MvPreviewCube !== "undefined" && idx >= 0 && idx < MvPreviewCube.FACES.length) {
    return MvPreviewCube.FACES[idx].label;
  }
  return `View ${idx + 1}`;
}

function mvPreviewHeadingPrefix() {
  const hasRefined = !!(uiState.hasRefined && uiState.refined && uiState.refined.length);
  const hasSwapped = !hasRefined && !!(uiState.swapped && uiState.swapped.length);
  const isNormals = uiState.viewMode === "normals" && uiState.normals && uiState.normals.length;
  if (hasRefined && !isNormals && uiState.painted && uiState.painted.length) return "REFINE COMPARE";
  if (hasSwapped && !isNormals && uiState.painted && uiState.painted.length) return "PALETTE SWAP COMPARE";
  return isNormals ? "NORMAL VIEWS" : "PAINTED VIEWS";
}

function syncMvPreviewHighlight(idx) {
  if (idx === undefined || idx === null || idx < 0) return;
  uiState.mvPreviewIdx = idx;
  const tabsEl = $("mv-preview-tabs");
  if (tabsEl) {
    tabsEl.querySelectorAll(".view-tab").forEach((b, i) => {
      b.classList.toggle("active", i === idx);
    });
  }
  const titleEl = $("mv-preview-title");
  if (titleEl) titleEl.textContent = mvPreviewHeadingPrefix();
}

function closeMultiviewPreview() {
  uiState.mvPreviewOpen = false;
  if (typeof MvPreviewCube !== "undefined") MvPreviewCube.stop();
  const ov = $("multiview-preview-overlay");
  if (ov) ov.hidden = true;
}

function openMultiviewPreview(viewIdx = 0, opts = {}) {
  const hasRefined = !!(uiState.hasRefined && uiState.refined && uiState.refined.length);
  const hasSwapped = !hasRefined && !!(uiState.swapped && uiState.swapped.length);
  const afterViews = hasRefined ? uiState.refined : hasSwapped ? uiState.swapped : null;
  const count = Math.max(
    (uiState.painted || []).length,
    (uiState.refined || []).length,
    (uiState.swapped || []).length,
    (uiState.normals || []).length
  );
  if (!count) return;
  let idx = Math.max(0, Math.min(count - 1, viewIdx || 0));
  const wasOpen = uiState.mvPreviewOpen;
  const prevMode = uiState.mvPreviewMode || "cube";
  const hasCube = typeof MvPreviewCube !== "undefined" && !!$("mv-preview-after-cube");
  const baseFaceIndices = hasCube
    ? MvPreviewCube.resolveBaseFaceIndices(uiState.paintedCameras, count)
    : [];
  let faceIdx = hasCube ? baseFaceIndices.indexOf(idx) : -1;

  let mode;
  if (!hasCube) {
    mode = "flat";
  } else if (opts.mode === "cube" || opts.mode === "flat") {
    mode = opts.mode;
    if (mode === "cube" && faceIdx < 0) {
      const firstFace = baseFaceIndices.findIndex((vi) => vi >= 0);
      if (firstFace >= 0) {
        faceIdx = firstFace;
        idx = baseFaceIndices[firstFace];
      }
    }
  } else if (!wasOpen) {
    mode = faceIdx >= 0 ? "cube" : "flat";
  } else {
    mode = faceIdx < 0 ? "flat" : prevMode;
  }

  uiState.mvPreviewOpen = true;
  uiState.mvPreviewIdx = idx;
  uiState.mvPreviewMode = mode;

  const tabsEl = $("mv-preview-tabs");
  tabsEl.innerHTML = "";
  for (let i = 0; i < count; i++) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "view-tab" + (i === idx ? " active" : "");
    b.textContent = viewLabelForIndex(i);
    b.onclick = () => openMultiviewPreview(i);
    tabsEl.appendChild(b);
  }

  const modeSeg = $("mv-preview-mode-seg");
  if (modeSeg) {
    modeSeg.hidden = !hasCube;
    modeSeg.querySelectorAll("[data-mv-mode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.mvMode === mode);
    });
  }

  const beforeCol = $("mv-preview-before-col");
  const body = $("mv-preview-body");
  const isNormals = uiState.viewMode === "normals" && uiState.normals && uiState.normals.length > 0;
  const compareMode =
    Boolean(afterViews) &&
    !isNormals &&
    uiState.painted &&
    uiState.painted.length > 0 &&
    (mode === "cube" || (uiState.painted[idx] && afterViews[idx]));

  if (compareMode) {
    beforeCol.hidden = false;
    body.classList.remove("single-col");
    $("mv-preview-before-label").textContent = "Painted (Before)";
    $("mv-preview-after-label").textContent = hasRefined ? "Refined (After)" : "Palette Swap (After)";
  } else {
    beforeCol.hidden = true;
    body.classList.add("single-col");
    $("mv-preview-after-label").textContent = isNormals ? "Normal Map" : hasSwapped ? "Palette Swap" : "Painted View";
  }

  syncMvPreviewHighlight(idx);

  const beforeFrame = $("mv-preview-before-frame");
  const afterFrame = $("mv-preview-after-frame");
  const beforeCube = $("mv-preview-before-cube");
  const afterCube = $("mv-preview-after-cube");
  const foot = $("mv-preview-foot");

  if (mode === "cube") {
    beforeFrame.hidden = true;
    afterFrame.hidden = true;
    beforeCube.hidden = !compareMode;
    afterCube.hidden = false;

    // `fb`: a front-only refine preview has just the front, so the other faces show their paint
    const pickSrc = (arr, fb = null) => baseFaceIndices.map((vi) => (vi >= 0 && ((arr && arr[vi]) || (fb && fb[vi]))) || null);
    const beforeFaces = compareMode ? pickSrc(uiState.painted) : null;
    const afterFaces = compareMode
      ? pickSrc(afterViews, uiState.painted)
      : isNormals
        ? pickSrc(uiState.normals)
        : hasSwapped
          ? pickSrc(uiState.swapped, uiState.painted)
          : pickSrc((uiState.painted && uiState.painted.length) ? uiState.painted : uiState.normals);

    MvPreviewCube.setFaces(beforeFaces, afterFaces, baseFaceIndices);
    $("multiview-preview-overlay").hidden = false;
    MvPreviewCube.syncLayout();
    requestAnimationFrame(() => MvPreviewCube.syncLayout());

    const targetFace = faceIdx >= 0 ? faceIdx : 0;
    if (!wasOpen || prevMode !== "cube") {
      MvPreviewCube.introToFace(targetFace);
    } else {
      MvPreviewCube.focusFace(targetFace, { tilted: false });
    }
    if (foot) {
      foot.textContent = "Drag to spin · Click face or tab to focus · Scroll to zoom · Double-click to reset · Esc to close";
    }
  } else {
    if (hasCube) MvPreviewCube.stop();
    beforeCube.hidden = true;
    afterCube.hidden = true;
    beforeFrame.hidden = !compareMode;
    afterFrame.hidden = false;

    if (compareMode) {
      $("mv-preview-before-img").src = uiState.painted[idx];
      $("mv-preview-after-img").src = afterViews[idx] || uiState.painted[idx];
    } else {
      const b64 = isNormals
        ? uiState.normals[idx]
        : (hasSwapped && uiState.swapped[idx]) || (uiState.painted && uiState.painted[idx]) || (uiState.normals && uiState.normals[idx]) || "";
      $("mv-preview-after-img").src = b64 ? b64 : "";
    }

    if (!wasOpen || prevMode !== "flat") {
      if (beforeFrame?._resetZoom) beforeFrame._resetZoom();
      if (afterFrame?._resetZoom) afterFrame._resetZoom();
    }
    $("multiview-preview-overlay").hidden = false;
    if (foot) {
      foot.textContent = "Scroll wheel to zoom · Drag to pan · Double-click to reset · Esc to close";
    }
  }
}

function updateDownloadLink(el, enabled, url) {
  el.classList.toggle("disabled-link", !enabled);
  el.href = "#";
  el.onclick = event => {
    event.preventDefault();
    if (!enabled || !url) return;
    const outline = $("export-include-outline")?.checked;
    ps.assets.download(url + "&export=1" + (outline ? "&outline=1" : "")).catch(err => toast(err.message, true));
  };
}

async function loadMeshIntoViewer(url, preserveCamera = false) {
  try {
    const info = await LiteViewer.loadGLB(url, preserveCamera);
    if (info && info.superseded) return false; // BUGBASH-F2: a newer load owns the viewer and its controls
    updateViewerRigControls(info || {});
    if (info) {
      $("touchup-bar").hidden = false;
    }
    syncEditButtonsState();
    publishEditorPendingEdits().catch(err => toast(err.message, true));
    renderRecentSwatches();
  } catch (error) {
    // A failed model is not a completed workspace; let startup or the calling action show it.
    uiState.loadedMeshUrl = null;
    uiState.loadedOutfitId = null;
    throw error instanceof Error ? error : new Error("Could not load the workspace model.");
  }
}

async function syncBaseAndLayeredOutfits(current = () => true) {
  const baseObj = getBaseOutfitObj();
  const activeId = uiState.activeOutfit || "default";
  const canGhost = activeId !== "default" && outfitHasAnyMesh(baseObj);
  if (!canGhost) uiState.ghostEnabled = false;
  const hudGhost = $("hud-ghost");
  if (hudGhost) {
    hudGhost.disabled = !canGhost;
    hudGhost.checked = !!uiState.ghostEnabled;
    hudGhost.classList.toggle("active", !!uiState.ghostEnabled);
  }
  const style = effectiveBaseOverlayStyle();
  const opacity = uiState.baseOverlayOpacity ?? 0.35;
  const baseUrl = uiState.ghostEnabled ? bestOutfitMeshUrl(baseObj) : null;
  if (typeof LiteViewer?.setBaseOverlay === "function") {
    await LiteViewer.setBaseOverlay(baseUrl, { style, opacity });
  } else if (typeof LiteViewer?.setGhostGLB === "function") {
    await LiteViewer.setGhostGLB(baseUrl);
  }

  if (!current()) return;
  const outfits = uiState.outfits || [];
  const validIds = new Set(outfits.filter((o) => o.id !== "default" && outfitHasAnyMesh(o)).map((o) => o.id));
  if (uiState.layeredOutfits) {
    for (const id of [...uiState.layeredOutfits]) {
      if (!validIds.has(id)) uiState.layeredOutfits.delete(id);
    }
  }
  const items = outfits
    .filter((o) => o.id !== "default" && o.id !== activeId && uiState.layeredOutfits?.has(o.id) && outfitHasAnyMesh(o))
    .map((o) => ({ id: o.id, url: bestOutfitMeshUrl(o), style: "textured" }));
  if (typeof LiteViewer?.setLayeredOutfits === "function") {
    await LiteViewer.setLayeredOutfits(items);
  }
  if (typeof viewControls !== "undefined" && viewControls.sync) viewControls.sync();
}

async function toggleGhostCompare() {
  if ($("hud-ghost")?.disabled) return;
  uiState.ghostEnabled = !uiState.ghostEnabled;
  if (typeof viewControls !== "undefined" && viewControls.sync) viewControls.sync();
  renderOutfitSelectors();
  await syncBaseAndLayeredOutfits();
  renderOutfitSelectors();
}

async function toggleOutfitEye(outfitId) {
  if (!outfitId || outfitId === (uiState.activeOutfit || "default")) return;
  if (outfitId === "default") return toggleGhostCompare();
  if (!uiState.layeredOutfits) uiState.layeredOutfits = new Set();
  if (uiState.layeredOutfits.has(outfitId)) uiState.layeredOutfits.delete(outfitId);
  else uiState.layeredOutfits.add(outfitId);
  renderOutfitSelectors();
  await syncBaseAndLayeredOutfits();
  renderOutfitSelectors();
}

// What the active outfit has, from the latest editor state (its project-level fields before any outfit exists).
function outfitFacts() {
  const o = getActiveOutfitObj();
  const st = uiState.lastSnapshot || {};
  const hasFinal = o ? !!o.has_final_mesh : !!st.has_final;
  const hasRawBake = o ? !!o.has_baked_mesh : !!st.has_baked;
  return {
    hasHp: o ? !!o.has_hp_mesh : !!st.has_hp,
    hasLp: o ? !!o.has_lp_mesh : !!st.has_lp,
    hasFinal,
    hasRigged: o ? !!o.has_rigged_mesh : !!st.has_rigged_mesh,
    hasRawBake,
    hasBaked: hasRawBake || hasFinal,
    hasPainted: !!(st.painted && st.painted.length),
  };
}

async function syncViewportAndMeshUI(st, forceReload, current) {
  const activeObj = getActiveOutfitObj();
  const baseObj = getBaseOutfitObj();
  const { hasHp, hasLp, hasFinal, hasRigged, hasRawBake, hasBaked } = outfitFacts();
  syncContextualBusyButtons();
  updateRefineButtonState();

  updateDownloadLink($("btn-dl-lp"), hasLp, activeObj?.mesh_assets.lp);
  updateDownloadLink($("btn-dl-final"), hasFinal, activeObj?.mesh_assets.final);
  updateDownloadLink($("btn-dl-rigged"), hasRigged, activeObj?.mesh_assets.rigged);

  if (!activeObj?.rig_candidate || activeObj.rig_candidate.id !== uiState.rigPreviewHost) {
    uiState.rigPreviewHost = null; uiState.rigPreviewId = null; $("viewport")?.classList.remove("rig-preview");
  }

  // Keep jiggle preview state in sync with the displayed rig.
  const rigInfo = displayedRigInfo() || null;
  renderRigType();
  if (rigInfo && typeof rigInfo.wiggle_active_verts === "number") {
    uiState.wiggleActiveVerts = rigInfo.wiggle_active_verts;
  }

  // Always auto-select the best/latest available mesh stage for the outfit
  const avail = { hp: hasHp, lp: hasLp, final: hasFinal, rigged: hasRigged };
  const stage = uiState.rigPreviewHost ? "rig_preview" : avail.rigged ? "rigged" : avail.final ? "final" : avail.lp ? "lp" : avail.hp ? "hp" : null;
  uiState.activeMeshStage = stage;

  syncGarmentModeUI();
  await syncBaseAndLayeredOutfits(current);
  if (!current()) return;

  if (stage) {
    const activeOutfitId = uiState.activeOutfit || "default";
    const url = activeObj.mesh_assets[stage];
    if (forceReload || uiState.loadedMeshUrl !== url) {
      const preserveCamera = Boolean(uiState.loadedOutfitId === activeOutfitId && uiState.loadedMeshUrl);
      if (uiState.loadedOutfitId !== activeOutfitId) resetMirrorCenter();
      uiState.loadedMeshUrl = url;
      uiState.loadedOutfitId = activeOutfitId;
      // BUGBASH-F2: superseded by a newer load: leave the viewer UI to it (this snapshot is stale)
      if ((await loadMeshIntoViewer(url, preserveCamera)) === false) return false;
    }
    $("touchup-bar").hidden = false;
  } else {
    uiState.loadedMeshUrl = null;
    uiState.loadedOutfitId = null;
    updateViewerRigControls({ hasRig: false, boneCount: 0, animations: [] });
    if (typeof LiteViewer.clear === "function") LiteViewer.clear();
    $("touchup-bar").hidden = true;
  }
}

function renderAnimPackUI() {
  if (animState()?.duration > 0) showSavedClipSettings();
  refreshClips();
}

// What the menu calls the model's animation `name`: the name the user gave it, or its library label.
function clipDisplayName(name) {
  const clip = (uiState.clips || []).find((c) => c.animation === name);
  if (clip) return clip.label;
  const lib = Array.isArray(uiState.animLibrary) && uiState.animLibrary.length ? uiState.animLibrary : DEFAULT_ANIM_LIBRARY;
  const hit = lib.find((c) => c.id === name);
  if (hit) return hit.label || name;
  return (uiState.customAnims || []).some((a) => a.name === name) ? `★ ${name}` : name;
}

// ==== VIEW-SHADING: an outfit's first (untextured) mesh shows as flat, lit clay; texturing it switches
// back to Unlit (and turns Flat off again if this switched it on) ====
function setViewerShading({ flat, unlit }) {
  if (!LiteViewer || !LiteViewer.state) return;
  if (typeof flat === "boolean") LiteViewer.setOption("flatShading", flat);
  if (typeof unlit === "boolean") LiteViewer.setOption("unlit", unlit);
  $("hud-flat").classList.toggle("active", !!LiteViewer.state.flatShading);
  $("hud-unlit").classList.toggle("active", !!LiteViewer.state.unlit);
  viewControls.sync();
}

function viewerShadingForFirstMesh() {
  uiState.autoFlatShade = !LiteViewer?.state?.flatShading;
  setViewerShading({ flat: true, unlit: false });
}

function viewerShadingForTexture() {
  setViewerShading({ unlit: true, flat: uiState.autoFlatShade ? false : undefined });
  uiState.autoFlatShade = false;
}
// ==== /VIEW-SHADING ====

function updateViewerRigControls(info) {
  if (LiteViewer && LiteViewer.state) {
    $("hud-nearest").classList.toggle("active", !!LiteViewer.state.nearestFilter);
    $("hud-unlit").classList.toggle("active", !!LiteViewer.state.unlit);
    if ($("hud-wiggle")) $("hud-wiggle").classList.toggle("active", !!LiteViewer.state.wiggle);
  }
  if (info && typeof info.wiggleVerts === "number") {
    uiState.wiggleActiveVerts = info.wiggleVerts;
  }
  const hasRig = !!(info && (info.hasRig || (info.boneCount && info.boneCount > 0)));
  const anims = (info && info.animations) || [];
  $("hud-skeleton").disabled = !hasRig;
  if (!hasRig) {
    uiState.skeletonVisible = false;
    $("hud-skeleton").classList.remove("active");
  } else if (typeof LiteViewer.setSkeletonVisible === "function") {
    LiteViewer.setSkeletonVisible(uiState.skeletonVisible);
  }
  viewControls.sync();

  const sel = $("anim-select");
  const prev = sel.value;
  const restLabel = uiState.kind === "prop" ? "Still" : "Bind Pose";
  sel.innerHTML = `<option value="bind">${restLabel}</option>`;
  anims.forEach((name) => {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = clipDisplayName(name);
    opt.title = name;
    sel.appendChild(opt);
  });
  sel.disabled = !hasRig || anims.length === 0 || uiState.editTool === "joints";
  if (prev && anims.includes(prev)) {
    sel.value = prev;
    if (uiState.editTool === "orbit" && !uiState.knifeOn && typeof LiteViewer.playAnimation === "function") {
      LiteViewer.playAnimation(prev);
    } else if (ANIM_PAUSE_TOOLS.has(uiState.editTool) && typeof LiteViewer.playAnimation === "function") {
      // ANIM-PAUSE: a surface tool keeps the clip paused at the same frame across a model reload
      const pose = uiState.animPose && uiState.animPose.clip === prev ? uiState.animPose : null;
      LiteViewer.playAnimation(prev);
      LiteViewer.setAnimationPaused(true);
      if (pose) LiteViewer.seekAnimation(pose.time);
    } else {
      sel.value = "bind"; // ANIM-PAUSE: the reloaded model is in the bind pose for this tool
    }
  }
  uiState.bakedClips = hasRig ? new Set(anims) : null;
  renderAnimPackUI();
  syncAnimTransport();
}

/* ==== UX-B: animation transport (play/pause, scrub, frame step, speed, loop) ==== */
const ANIM_FPS = 30;
// ANIM-PAUSE: tools that pause the clip (the others show the bind pose); mirrors viewer.js PAUSE_TOOLS
const ANIM_PAUSE_TOOLS = new Set(["paint", "erase", "transparent", "bucket", "eyedropper", "detail", "wiggle", "weights"]); // WEIGHT-PAINT: weights too
let _animTransportRaf = 0;

function animState() {
  return typeof LiteViewer?.getAnimationState === "function" ? LiteViewer.getAnimationState() : null;
}

// BOXED-WAVE: the Boxed! celebration plays the Wave clip when the rig has it. The clip list may still
// be loading right after rigging, so it retries for a few seconds.
function playCelebrationClip(tries = 12) {
  const sel = $("anim-select");
  const opt = sel && !sel.disabled
    ? Array.from(sel.options).find((o) => o.value === "Wave_Hello" || /^wave/i.test(o.value))
    : null;
  if (!opt || !LiteViewer?.playAnimation) {
    if (tries > 0) setTimeout(() => playCelebrationClip(tries - 1), 300);
    return;
  }
  if (uiState.busy || uiState.knifeOn || uiState.editTool === "joints") return;
  if (uiState.editTool !== "orbit") setActiveEditTool("orbit");
  sel.value = opt.value;
  LiteViewer.playAnimation(opt.value);
  syncAnimTransport();
}

// Reads the clips again: the menu above the view shows the names the user gave them, and not the deleted ones.
async function refreshClips() {
  const baked = uiState.bakedClips;
  if (!uiState.project?.path || !baked) return;
  try {
    const { clips } = await ps.call("clips.list");
    if (baked !== uiState.bakedClips) return;
    uiState.clips = clips;
  } catch (err) {
    console.warn("clips:", err);
    return;
  }
  const sel = $("anim-select");
  // The menu can be waiting for a saved clip's tracks while the previous clip still plays.
  const selectedId = sel.selectedOptions[0]?.dataset.clipId;
  const selected = uiState.clips.find(c => c.id === selectedId);
  for (const option of Array.from(sel.options)) {
    if (option.value === "bind" || option.dataset.transient === "1") continue;
    if (!baked.has(option.value)) option.remove();
    else option.hidden = true;
  }
  for (const clip of uiState.clips) {
    let option = Array.from(sel.options).find(o => !o.dataset.transient && o.value === clip.animation);
    if (!option) {
      option = new Option(clip.label, clip.animation);
      option.dataset.clipId = clip.id;
      sel.add(option);
    }
    option.textContent = clip.label;
    option.hidden = false;
  }
  if (selected) sel.value = selected.animation;
  else syncAnimSelectTransient(sel, animState());
  syncAnimTransport();
}

function syncAnimSelectTransient(sel, st) {
  if (!sel) return;
  const v = (st && st.clip) || "bind";
  const transient = sel.querySelector('option[data-transient="1"]');
  const name = st?.clipId ? (uiState.clips || []).find((c) => c.id === st.clipId)?.animation ?? st.label : v;
  if (Array.from(sel.options).some((o) => o.dataset.transient !== "1" && o.value === name)) {
    if (transient) transient.remove();
    sel.value = name;
    return;
  }
  let opt = transient;
  if (!opt) {
    opt = document.createElement("option");
    opt.dataset.transient = "1";
    sel.appendChild(opt);
  }
  opt.value = v;
  opt.textContent = (st && st.label) || v;
  sel.value = v;
}

// What a clip does at its end. The viewer only knows loop or not, so Once and Idle are told apart here.
let animEnd = "loop";

// Owns every control of the player bar and the hint that gives way to it.
function syncAnimTransport() {
  const bar = $("anim-transport");
  const sel = $("anim-select");
  if (!bar || !sel) return;
  const st = animState();
  const show = !!st && uiState.editTool !== "joints" && !!st.clip && st.clip !== "bind" && st.duration > 0;
  sel.disabled = uiState.editTool === "joints" || (!show && !Array.from(sel.options).some((o) => !o.hidden && o.value !== "bind"));
  bar.hidden = !show;
  $("touchup-hint").hidden = show;
  if (!show) {
    $("anim-more").open = false;
    return;
  }
  const current = {
    speed: st.speed,
    play: st.loop ? "loop" : animEnd === "idle" ? "idle" : "once",
    fps: st.steppedFps || 0,
    inPlace: st.inPlace,
  };
  bar.querySelectorAll("[data-anim-option]").forEach((btn) => {
    const on = String(current[btn.dataset.animOption]) === btn.dataset.value;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-pressed", String(on));
  });
  drawAnimFrame(st);
  if (!_animTransportRaf) _animTransportRaf = requestAnimationFrame(tickAnimTransport);
}

// The part of the bar that changes while the clip plays.
function drawAnimFrame(st) {
  const total = Math.max(1, Math.round(st.duration * ANIM_FPS));
  const frame = Math.min(total, Math.round(st.time * ANIM_FPS));
  const scrub = $("anim-scrub");
  if (document.activeElement !== scrub || !scrub.dataset.dragging) scrub.value = String(st.time / st.duration);
  // Padded so the slider beside it keeps its width while the count grows
  $("anim-frame").textContent = `${String(frame).padStart(String(total).length)} / ${total}`;
  $("anim-frame").title = `${st.time.toFixed(2)} s of ${st.duration.toFixed(2)} s at ${ANIM_FPS} fps`;
  const play = $("anim-play");
  const playing = st.playing && (st.loop || st.time < st.duration - 1e-3);
  play.classList.toggle("active", playing);
  play.title = playing ? "Pause (Space)" : "Play (Space)";
  play.setAttribute("aria-label", playing ? "Pause" : "Play");
}

function tickAnimTransport() {
  _animTransportRaf = 0;
  const st = animState();
  if ($("anim-transport").hidden || !st) return;
  if (st.clip === "bind" || !st.duration) {
    syncAnimTransport();
    return;
  }
  drawAnimFrame(st);
  _animTransportRaf = requestAnimationFrame(tickAnimTransport);
}

function toggleAnimPlay() {
  const st = animState();
  if (!st || st.clip === "bind") return;
  const ended = !st.loop && st.time >= st.duration - 1e-3;
  LiteViewer.setAnimationPaused(ended ? false : !st.paused);
  syncAnimTransport();
}

function stepAnimFrame(dir) {
  const st = animState();
  if (!st || st.clip === "bind") return;
  LiteViewer.setAnimationPaused(true);
  const total = Math.max(1, Math.round(st.duration * ANIM_FPS));
  const frame = Math.max(0, Math.min(total, Math.round(st.time * ANIM_FPS) + dir));
  LiteViewer.seekAnimation(frame / ANIM_FPS);
  syncAnimTransport();
}

// Speed belongs to the view; the others are saved with the clip.
const ANIM_OPTIONS = {
  speed: { show: (v) => LiteViewer.setAnimationSpeed(Number(v)) },
  play: {
    show: (v) => { animEnd = v; LiteViewer.setAnimationLoop(v === "loop"); },
    args: (v) => ({ play: v }),
  },
  fps: {
    show: (v) => LiteViewer.setAnimationSteppedFps(Number(v)),
    args: (v) => (Number(v) ? { stepped_fps: Number(v) } : { clear_stepped_fps: true }),
  },
  inPlace: {
    show: (v) => LiteViewer.setAnimationInPlace(v === "true"),
    args: (v) => ({ in_place: v === "true" }),
  },
};

// The saved clip the view plays, whichever control picked it; null for a take that isn't saved yet.
async function savedPlayingClip() {
  const { clips } = await ps.call("clips.list");
  const st = animState();
  return clips.find((c) => c.id === st.clipId || (!st.preview && c.animation === st.clip)) || null;
}

let animSaves = 0;

// A clip plays with the settings saved for it, not those of the clip before it.
async function showSavedClipSettings() {
  try {
    const clip = await savedPlayingClip();
    if (!clip || animSaves) return; // a change still being saved is newer
    ANIM_OPTIONS.play.show(clip.play);
    ANIM_OPTIONS.fps.show(clip.stepped_fps);
    const st = animState();
    if (clip.in_place && !st.clipId) {
      const tracks = await ps.call("clips.get", { clip_id: clip.id });
      if (animState().clip === st.clip) LiteViewer.setAnimationInPlace(true, tracks);
    } else if (st.inPlace !== clip.in_place) {
      LiteViewer.setAnimationInPlace(clip.in_place);
    }
    syncAnimTransport();
  } catch (err) {
    console.warn("clip settings:", err);
  }
}

async function changeAnimOption(name, value) {
  const option = ANIM_OPTIONS[name];
  option.show(value);
  syncAnimTransport();
  if (!option.args) return;
  animSaves++;
  try {
    const clip = await savedPlayingClip();
    if (!clip) return;
    await ps.call("clips.settings", { clip_id: clip.id, ...option.args(value) });
  } catch (err) {
    toast(err.message, true);
    return;
  } finally {
    animSaves--;
  }
  showSavedClipSettings();
}

function initAnimTransport() {
  if (!$("anim-transport") || $("anim-transport").dataset.ready) return;
  $("anim-transport").dataset.ready = "1";
  $("anim-play").onclick = toggleAnimPlay;
  $("anim-step-back").onclick = () => stepAnimFrame(-1);
  $("anim-step-fwd").onclick = () => stepAnimFrame(1);
  const scrub = $("anim-scrub");
  scrub.addEventListener("pointerdown", () => {
    scrub.dataset.dragging = "1";
    LiteViewer.setAnimationPaused(true);
  });
  scrub.addEventListener("pointerup", () => delete scrub.dataset.dragging);
  scrub.addEventListener("input", () => {
    const st = animState();
    if (!st) return;
    LiteViewer.setAnimationPaused(true);
    LiteViewer.seekAnimation(Number(scrub.value) * st.duration);
  });
  $("anim-transport").querySelectorAll("[data-anim-option]").forEach((btn) => {
    btn.onclick = () => changeAnimOption(btn.dataset.animOption, btn.dataset.value);
  });
  $("anim-select").addEventListener("change", () => setTimeout(syncAnimTransport, 0));
  // ANIM-PAUSE: the viewer paused the clip or went to the bind pose by itself (tool switch, knife,
  // parts): the dropdown and the transport follow
  LiteViewer.onAnimationStateChanged = (st) => {
    const sel = $("anim-select");
    if (!st || !sel) return;
    if (st.reason !== "preview") ps.viewer?.emit("clipState", { ...st, variant: uiState.activeOutfit });
    const v = st.clip || "bind";
    syncAnimSelectTransient(sel, st);
    if (v !== "bind" && st.paused) uiState.animPose = { clip: sel.value, time: st.time };
    syncAnimTransport();
    if (v !== "bind" && st.reason === "clip") showSavedClipSettings();
  };
  // Space = play/pause and , / . = frame step, only in orbit mode (Space is hold-to-pan in brush tools).
  window.addEventListener("keydown", (e) => {
    if (uiState.activeMode !== "3d" || $("anim-transport").hidden) return;
    // WEIGHT-PAINT: , / . also step frames while painting weights (Space stays hold-to-pan there)
    if (uiState.editTool !== "orbit" && !(uiState.editTool === "weights" && (e.key === "," || e.key === "."))) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    let el = document.activeElement;
    while (el && el.shadowRoot && el.shadowRoot.activeElement) el = el.shadowRoot.activeElement;
    const tag = el ? el.tagName : "";
    if (tag === "TEXTAREA" || tag === "SELECT" || (tag === "INPUT" && el.type !== "range" && el.type !== "checkbox") || (el && el.isContentEditable)) return;
    if (document.querySelector(".models-modal-overlay:not([hidden])")) return; // BUGBASH-F8: any open dialog
    if (e.code === "Space") {
      e.preventDefault();
      if (tag === "BUTTON") el.blur();
      toggleAnimPlay();
    } else if (e.key === ",") {
      e.preventDefault();
      stepAnimFrame(-1);
    } else if (e.key === ".") {
      e.preventDefault();
      stepAnimFrame(1);
    }
  });
}
window.addEventListener("DOMContentLoaded", initAnimTransport);
